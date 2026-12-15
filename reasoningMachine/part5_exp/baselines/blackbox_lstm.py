"""
                             per-action scorer LSTM,     CM-FRIM              TBPTT       .

Per-action scorer: h_t = LSTM(s_t, p_t), z_t(a) = MLP([x_t(a), h_t]),
                  Q_t(a) = Linear(z_t(a)),    = softmax(Q).

         "mean pool +                "                  :                        ,       per-action
            ,                            h_t       .
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


class BlackBoxLSTM(nn.Module):
    """
    Per-action scorer LSTM                   .

              CM-FRIM             : s_t(19), f_t(4,13), legal_t(4), p_t(4).
          :   _t(4)             .
    """

    def __init__(self, d_x=37, d_s=19, H=136, A=4):
        super().__init__()
        self.H = H
        self.A = A
        self.action_scorer = nn.Sequential(
            nn.Linear(d_x + H, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.lstm = nn.LSTM(input_size=d_s, hidden_size=H, num_layers=1, batch_first=True)
        self._h_cache = None
        self._c_cache = None

    def reset_context(self):
        self._h_cache = None
        self._c_cache = None

    def detach_context(self):
        if self._h_cache is not None:
            self._h_cache = self._h_cache.detach()
        if self._c_cache is not None:
            self._c_cache = self._c_cache.detach()

    def forward(self, s_t, f_t, legal_t, p_t=None):
        batch, device = s_t.shape[0], s_t.device

        #        x_t(a)
        s_exp = s_t.unsqueeze(1).expand(-1, 4, -1)
        eye = torch.eye(4, device=device).unsqueeze(0).expand(batch, -1, -1)
        l_exp = legal_t.unsqueeze(-1)
        x_t = torch.cat([s_exp, f_t, eye, l_exp], dim=-1)  # (batch, 4, 39)

        # LSTM: u_t = s_t (                                 )
        u_t = s_t.unsqueeze(1)  # (batch, 1, 19)
        if self._h_cache is not None and self._h_cache.dim() == 2:
            h_prev = self._h_cache.unsqueeze(0)
            c_prev = self._c_cache.unsqueeze(0)
        else:
            h_prev, c_prev = self._h_cache, self._c_cache

        out, (h_t, c_t) = self.lstm(u_t, (h_prev, c_prev)
                                     if h_prev is not None else None)
        self._h_cache = h_t.squeeze(0)       # TBPTT: chunk 内连续传播, chunk 边界由 detach_context 截断
        self._c_cache = c_t.squeeze(0)
        h = self._h_cache  # (batch, H)

        # Per-action scoring: concat x_t(a) with h, score each action
        h_exp = h.unsqueeze(1).expand(-1, 4, -1)  # (batch, 4, H)
        z = torch.cat([x_t, h_exp], dim=-1)        # (batch, 4, 39+H)
        scores = self.action_scorer(z).squeeze(-1)  # (batch, 4)
        pi = F.softmax(scores, dim=-1)
        return {"pi": pi, "Q": scores}


def train_blackbox(train_loader, val_loader, device, epochs=30, lr=1e-3):
    """TBPTT        BlackBox LSTM (    CM-FRIM                      )."""
    model = BlackBoxLSTM().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5, fused=(device.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    best_val_nll = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_acc, total_frames = 0.0, 0.0, 0
        pbar = tqdm(train_loader, desc=f"  BB epoch {epoch}/{epochs}", leave=False)
        for batch_data in pbar:
            model.reset_context()
            s_seq = batch_data["s_t"].to(device)
            f_seq = batch_data["f_t"].to(device)
            l_seq = batch_data["legal_t"].to(device)
            labels = batch_data["label"].to(device)
            mask = batch_data["mask"].to(device)
            B, T_max = s_seq.shape[0], s_seq.shape[1]

            # TBPTT chunks
            chunk_size = 32  # smaller chunk for simpler model
            for cs in range(0, T_max, chunk_size):
                ce = min(cs + chunk_size, T_max)
                optimizer.zero_grad()
                chunk_nll, chunk_frames, chunk_correct = 0.0, 0, 0.0
                with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                    for t in range(cs, ce):
                        out = model.forward(
                            s_t=s_seq[:, t, :], f_t=f_seq[:, t, :, :],
                            legal_t=l_seq[:, t, :],
                        )
                        nll = -out["pi"][range(B), labels[:, t]].log()
                        chunk_nll += (nll * mask[:, t]).sum()
                        chunk_frames += mask[:, t].sum().item()
                        chunk_correct += ((out["pi"].argmax(-1) == labels[:, t]).float() * mask[:, t]).sum()
                loss = chunk_nll / max(chunk_frames, 1)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                model.detach_context()
                total_loss += loss.item()
                total_acc += chunk_correct
                total_frames += chunk_frames
        scheduler.step()

        #       
        model.eval()
        val_nll, val_frames = 0.0, 0
        with torch.no_grad():
            for batch_data in val_loader:
                model.reset_context()
                s_seq = batch_data["s_t"].to(device)
                f_seq = batch_data["f_t"].to(device)
                l_seq = batch_data["legal_t"].to(device)
                labels = batch_data["label"].to(device)
                mask = batch_data["mask"].to(device)
                B, T_max = s_seq.shape[0], s_seq.shape[1]
                for t in range(T_max):
                    out = model.forward(
                        s_t=s_seq[:, t, :], f_t=f_seq[:, t, :, :],
                        legal_t=l_seq[:, t, :],
                    )
                    nll = -out["pi"][range(B), labels[:, t]].log()
                    val_nll += (nll * mask[:, t]).sum().item()
                    val_frames += mask[:, t].sum().item()
        val_nll /= max(val_frames, 1)
        print(f"  BlackBox epoch {epoch:3d}: train_loss={total_loss/max(len(train_loader),1):.4f} "
              f"val_nll={val_nll:.4f} acc={total_acc/max(total_frames,1):.3f}")
        if val_nll < best_val_nll:
            best_val_nll = val_nll
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, {"val_nll": best_val_nll}


def evaluate_blackbox(model, dataloader, device) -> dict:
    """       BlackBox LSTM                    NLL     accuracy."""
    model.eval()
    total_nll, total_acc, n_frames = 0.0, 0.0, 0
    with torch.no_grad():
        for batch_data in tqdm(dataloader, desc="  blackbox eval", leave=False):
            model.reset_context()
            s_seq = batch_data["s_t"].to(device)
            f_seq = batch_data["f_t"].to(device)
            l_seq = batch_data["legal_t"].to(device)
            labels = batch_data["label"].to(device)
            mask = batch_data["mask"].to(device)
            B, T_max = s_seq.shape[0], s_seq.shape[1]
            for t in range(T_max):
                valid = mask[:, t].bool()
                if not valid.any():
                    continue
                out = model.forward(
                    s_t=s_seq[:, t, :], f_t=f_seq[:, t, :, :],
                    legal_t=l_seq[:, t, :],
                )
                total_nll += -out["pi"][valid][range(valid.sum()), labels[valid, t]].log().sum().item()
                total_acc += (out["pi"][valid].argmax(-1) == labels[valid, t]).float().sum().item()
                n_frames += valid.sum().item()
    return {"nll": total_nll / max(n_frames, 1), "accuracy": total_acc / max(n_frames, 1)}
