"""
BlackBox Transformer — causal Transformer over temporal sequence.

Uses a sliding window (K=64) of past state frames with causal self-attention,
producing per-action Q values at each timestep. Proper TBPTT with detach_context.

Architecture:
    s_t (B, 19) → Linear(19, d_model) → append to sliding window buffer
    → causal Transformer over window → last token h_last
    → per-action scorer: Q_t(a) = MLP([x_t(a), h_last])
    → π = softmax(Q)

Parameter count: ~284K (d_model=128, nhead=4, n_layers=2)
"""

import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


class BlackBoxTransformer(nn.Module):
    """Causal Transformer for action-value approximation (late-fusion per-action scorer).

    Maintains a sliding window of projected state embeddings, applies causal
    self-attention, and produces per-action Q values via a late-fusion MLP scorer
    (same pattern as BlackBox LSTM: concat[x_t(a), h_last] → MLP → Q_t(a)).

    Args:
        d_s: State feature dimension (default 19).
        d_f: Action feature dimension (default 13).
        d_model: Transformer embedding dimension (default 128).
        nhead: Number of attention heads (default 4).
        n_layers: Number of transformer encoder layers (default 2).
        window_size: Sliding window length (default 64).
        dropout: Dropout rate (default 0.1).
    """
    def __init__(self, d_s=19, d_f=13, d_model=128, nhead=4, n_layers=2,
                 window_size=64, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.window_size = window_size
        self.d_s = d_s
        self.d_f = d_f
        A = 4
        d_x = d_s + d_f + A + 1  # x_t(a) = [s_t, f_t(a), e_a, legal_t(a)]
        self.d_x = d_x
        self.state_proj = nn.Linear(d_s, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, window_size + 1, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256,
            batch_first=True, dropout=dropout)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.action_scorer = nn.Sequential(
            nn.Linear(d_x + d_model, 64), nn.ReLU(), nn.Linear(64, 1))
        self._buffer = None  # sliding window of projected states: (B, L, d_model)

    def reset_context(self):
        """Clear the sliding-window buffer for a new episode."""
        self._buffer = None

    def detach_context(self):
        """Detach the buffer from the computation graph for TBPTT."""
        if self._buffer is not None:
            self._buffer = self._buffer.detach()

    def forward(self, s_t, f_t, legal_t, p_t=None):
        """s_t: (B, d_s), f_t: (B, A, d_f), legal_t: (B, A).

        Returns dict with pi (B, 4), Q (B, 4).
        """
        B, dev = s_t.shape[0], s_t.device
        A = f_t.shape[1]

        # Build per-action input: x_t(a) = [s_t, f_t(a), e_a, legal_t(a)]
        s_exp = s_t.unsqueeze(1).expand(-1, A, -1)               # (B, A, d_s)
        eye = torch.eye(A, device=dev).unsqueeze(0).expand(B, -1, -1)
        l_exp = legal_t.unsqueeze(-1)
        x_t = torch.cat([s_exp, f_t, eye, l_exp], dim=-1)        # (B, A, d_x)

        # Sliding-window Transformer over state sequence
        tok = self.state_proj(s_t).unsqueeze(1)                   # (B, 1, d_model)

        if self._buffer is None or self._buffer.shape[0] != B:
            self._buffer = torch.zeros(B, 0, self.d_model, device=dev)
        self._buffer = torch.cat([self._buffer, tok], dim=1)      # (B, L, d_model)
        if self._buffer.shape[1] > self.window_size:
            self._buffer = self._buffer[:, -self.window_size:, :]

        L = self._buffer.shape[1]
        z = self._buffer + self.pos_embed[:, :L, :]
        causal_mask = torch.triu(torch.ones(L, L, device=dev, dtype=torch.bool), diagonal=1)
        out = self.transformer(z, mask=causal_mask)               # (B, L, d_model)

        h_last = out[:, -1, :]                                     # (B, d_model)

        # Late-fusion per-action scorer
        h_exp = h_last.unsqueeze(1).expand(-1, A, -1)              # (B, A, d_model)
        Q = self.action_scorer(torch.cat([x_t, h_exp], dim=-1)
                               ).squeeze(-1)                        # (B, A)
        pi = F.softmax(Q, dim=-1)
        return {"pi": pi, "Q": Q}


def train_blackbox_transformer(train_loader, val_loader, device, epochs=30, lr=1e-3,
                               seq_length=64):
    """Chunk-wise TBPTT training.

    Each chunk accumulates NLL across timesteps, does one backward at the end,
    then detaches the sliding-window buffer.  This avoids "backward through the
    graph a second time" by never mixing freed-graph tokens with live ones inside
    the causal-attention window.
    """
    model = BlackBoxTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5,
                            fused=(device.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    best_val_nll = float("inf"); best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_nll, total_acc, total_frames = 0.0, 0.0, 0
        pbar = tqdm(train_loader, desc=f"  BB-TF epoch {epoch}/{epochs}", leave=False)
        for batch in pbar:
            s_seq = batch["s_t"].to(device); f_seq = batch["f_t"].to(device)
            l_seq = batch["legal_t"].to(device); labels = batch["label"].to(device)
            mask = batch["mask"].to(device); B, T_max = s_seq.shape[0], s_seq.shape[1]
            model.reset_context()
            for cs in range(0, T_max, seq_length):
                ce = min(cs + seq_length, T_max)
                opt.zero_grad()
                chunk_nll, chunk_correct, chunk_frames = 0.0, 0.0, 0
                for t in range(cs, ce):
                    valid = mask[:, t].bool()
                    if valid.sum() == 0: continue
                    with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                        out = model(s_t=s_seq[:, t], f_t=f_seq[:, t, :, :],
                                    legal_t=l_seq[:, t, :])
                        pc = out["pi"][valid].clamp_min(1e-8)
                        nll = -pc[torch.arange(valid.sum(), device=device),
                                  labels[valid, t]].log().sum()
                    chunk_nll += nll
                    chunk_correct += (out["pi"][valid].argmax(-1) == labels[valid, t]).float().sum()
                    chunk_frames += valid.sum().item()
                if chunk_frames == 0: continue
                (chunk_nll / chunk_frames).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                model.detach_context()  # detach AFTER backward, BEFORE next chunk
                total_nll += chunk_nll.item()
                total_acc += chunk_correct.item()
                total_frames += chunk_frames
            pbar.set_postfix({"nll": f"{total_nll/max(total_frames,1):.3f}",
                              "acc": f"{total_acc/max(total_frames,1):.3f}"})

        model.eval(); vn, va, vf = 0.0, 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                s_seq = batch["s_t"].to(device); f_seq = batch["f_t"].to(device)
                l_seq = batch["legal_t"].to(device); labels = batch["label"].to(device)
                mask = batch["mask"].to(device); B, T_max = s_seq.shape[0], s_seq.shape[1]
                model.reset_context()
                for t in range(T_max):
                    valid = mask[:, t].bool()
                    if valid.sum() == 0: continue
                    out = model(s_t=s_seq[:, t], f_t=f_seq[:, t, :, :],
                                legal_t=l_seq[:, t, :])
                    pc = out["pi"][valid].clamp_min(1e-8)
                    vn += -pc[torch.arange(valid.sum(), device=device), labels[valid, t]].log().sum().item()
                    va += (out["pi"][valid].argmax(-1) == labels[valid, t]).float().sum().item()
                    vf += valid.sum().item()
                model.detach_context()
        vn /= max(vf, 1); va /= max(vf, 1)
        train_nll = total_nll / max(total_frames, 1)
        train_acc = total_acc / max(total_frames, 1)
        print(f"  BB-TF epoch {epoch:3d}/{epochs} | train_nll={train_nll:.4f} acc={train_acc:.3f} | "
              f"val_nll={vn:.4f} val_acc={va:.3f}")

        if vn < best_val_nll:
            best_val_nll = vn; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        scheduler.step()

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"best_val_nll": best_val_nll}


def evaluate_blackbox_transformer(model, loader, device):
    """Evaluate BlackBox Transformer on a dataset. Returns {nll, accuracy}."""
    model.eval(); total_nll, total_acc, total_frames = 0.0, 0.0, 0
    with torch.no_grad():
        for batch in loader:
            s_seq = batch["s_t"].to(device); f_seq = batch["f_t"].to(device)
            l_seq = batch["legal_t"].to(device); labels = batch["label"].to(device)
            mask = batch["mask"].to(device); B, T_max = s_seq.shape[0], s_seq.shape[1]
            model.reset_context()
            for t in range(T_max):
                valid = mask[:, t].bool()
                if valid.sum() == 0: continue
                out = model(s_t=s_seq[:, t], f_t=f_seq[:, t, :, :],
                            legal_t=l_seq[:, t, :])
                pc = out["pi"][valid].clamp_min(1e-8)
                total_nll += -pc[torch.arange(valid.sum(), device=device), labels[valid, t]].log().sum().item()
                total_acc += (out["pi"][valid].argmax(-1) == labels[valid, t]).float().sum().item()
                total_frames += valid.sum().item()
            model.detach_context()
    return {"nll": total_nll / max(total_frames, 1), "accuracy": total_acc / max(total_frames, 1)}
