"""
CM-FRIM 训练循环 — TBPTT + fuzzy-OR 联合优化.

对照文档: ArticleWriting/补充说明2-架构与训练方案.md §4.
"""

import os, sys, json, time, argparse, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from .config import CMFRIMConfig, small_debug_config, production_config
from .model import CMFRIM
from .rules import initialize_seed_rules


# =========================================================================
# Data
# =========================================================================

class SequenceDataset(Dataset):
    """完整游戏序列数据集。使用 is_first_frame 边界分段，每 __getitem__ 返回一整局游戏。"""

    def __init__(self, npz_path: str, seq_length: int = 64):
        data = np.load(npz_path, allow_pickle=True)

        s_t_all = torch.as_tensor(data["state_features"], dtype=torch.float32)
        f_t_all = torch.as_tensor(data["action_features"], dtype=torch.float32)
        legal_all = torch.as_tensor(data["legal_mask"], dtype=torch.float32)
        p_t_all = torch.as_tensor(data["prev_move"], dtype=torch.float32)
        labels_all = torch.as_tensor(data["labels"], dtype=torch.long)
        is_first = torch.as_tensor(data["is_first_frame"], dtype=torch.bool)

        # Segment into games at is_first_frame=True boundaries
        boundaries = torch.where(is_first)[0].tolist()
        N = len(s_t_all)
        boundaries.append(N)  # end sentinel

        self.games = []
        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]
            if end - start < 4:
                continue
            self.games.append({
                "s_t": s_t_all[start:end],
                "f_t": f_t_all[start:end],
                "legal_t": legal_all[start:end],
                "p_t": p_t_all[start:end],
                "label": labels_all[start:end],
            })

        self.seq_length = seq_length
        total_frames = sum(g["s_t"].shape[0] for g in self.games)
        lengths = [g["s_t"].shape[0] for g in self.games]
        n_filtered = len(boundaries) - 1 - len(self.games)
        print(f"  SequenceDataset: {len(self.games)} 局游戏 "
              f"({n_filtered} 局 <4帧 已过滤), "
              f"{total_frames} 帧 "
              f"(最短={min(lengths)}, 最长={max(lengths)}, 平均={total_frames//len(self.games)}), "
              f"TBPTT 截断窗口={seq_length} 帧")

    def __len__(self):
        return len(self.games)

    def __getitem__(self, idx):
        return self.games[idx]

    @property
    def f_t(self):
        return self.games[0]["f_t"]


def collate_games(batch):
    """Pad variable-length games to T_max."""
    T_max = max(b["s_t"].shape[0] for b in batch)
    B = len(batch)
    d_s = batch[0]["s_t"].shape[-1]
    d_f = batch[0]["f_t"].shape[-1]
    A = batch[0]["f_t"].shape[1]

    s_t = torch.zeros(B, T_max, d_s)
    f_t = torch.zeros(B, T_max, A, d_f)
    legal_t = torch.zeros(B, T_max, A)
    p_t = torch.zeros(B, T_max, A)
    label = torch.zeros(B, T_max, dtype=torch.long)
    mask = torch.zeros(B, T_max)

    for i, b in enumerate(batch):
        T = b["s_t"].shape[0]
        s_t[i, :T] = b["s_t"]
        f_t[i, :T] = b["f_t"]
        legal_t[i, :T] = b["legal_t"]
        p_t[i, :T] = b["p_t"]
        label[i, :T] = b["label"]
        mask[i, :T] = 1.0

    return {"s_t": s_t, "f_t": f_t, "legal_t": legal_t,
            "p_t": p_t, "label": label, "mask": mask}


# =========================================================================
# Annealing
# =========================================================================

def linear_schedule(start, end, epoch, start_epoch, end_epoch):
    if epoch <= start_epoch:
        return start
    if epoch >= end_epoch:
        return end
    frac = (epoch - start_epoch) / max(end_epoch - start_epoch, 1)
    return start + (end - start) * frac


# =========================================================================
# Evaluation
# =========================================================================

@torch.no_grad()
def evaluate(model, loader, device, max_batches=None, return_pruning_tensors=False):
    model.eval()
    total_nll, total_acc, total_frames = 0.0, 0.0, 0
    pruning_data = {"S": [], "p": [], "labels": [], "legal_t": []} if return_pruning_tensors else None

    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        s_seq = batch["s_t"].to(device)
        f_seq = batch["f_t"].to(device)
        l_seq = batch["legal_t"].to(device)
        labels = batch["label"].to(device)
        mask = batch["mask"].to(device)

        B, T_max = s_seq.shape[0], s_seq.shape[1]
        model.reset_context()
        x_seq = CMFRIM.build_x_t_batch(s_seq, f_seq, l_seq).to(device)

        for t in range(T_max):
            out = model(s_seq[:, t], f_seq[:, t], l_seq[:, t],
                       p_t=batch["p_t"][:, t].to(device) if "p_t" in batch else None,
                       x_t=x_seq[:, t])
            valid = mask[:, t].bool()
            if valid.sum() == 0:
                continue
            pi_c = out["pi"][valid].clamp_min(1e-8)
            total_nll += -pi_c[torch.arange(valid.sum(), device=device),
                               labels[valid, t]].log().sum().item()
            total_acc += (out["pi"][valid].argmax(-1) == labels[valid, t]).float().sum().item()
            total_frames += valid.sum().item()

            if return_pruning_tensors and "S" in out:
                pruning_data["S"].append(out["S"][valid].cpu())
                pruning_data["p"].append(out["p"][valid].cpu())
                pruning_data["labels"].append(labels[valid, t].cpu())
                pruning_data["legal_t"].append(l_seq[valid, t].cpu())

        model.detach_context()

    result = {"nll": total_nll / max(total_frames, 1),
              "acc": total_acc / max(total_frames, 1)}
    if return_pruning_tensors and pruning_data["S"]:
        result["pruning"] = {
            k: torch.cat(v, dim=0).numpy() for k, v in pruning_data.items()
        }
    return result


# =========================================================================
# Detailed evaluation (for experiment scripts)
# =========================================================================

@torch.no_grad()
def sequence_evaluate_detailed(model, loader, device, max_frames=None):
    """
    Per-frame evaluation returning numpy arrays of pi, labels, legal_t, m_t, kappa_t.

    Returns dict with keys:
        pi, labels, legal_t, m_t, kappa_t, h_t
    """
    model.eval()
    all_pi, all_labels, all_legal, all_m, all_kappa, all_h = [], [], [], [], [], []

    for batch in loader:
        s_seq = batch["s_t"].to(device)
        f_seq = batch["f_t"].to(device)
        l_seq = batch["legal_t"].to(device)
        labels = batch["label"].to(device)
        mask = batch["mask"].to(device)

        B, T_max = s_seq.shape[0], s_seq.shape[1]
        model.reset_context()
        x_seq = CMFRIM.build_x_t_batch(s_seq, f_seq, l_seq).to(device)

        for t in range(T_max):
            valid = mask[:, t].bool()
            if valid.sum() == 0:
                continue
            out = model(s_seq[:, t], f_seq[:, t], l_seq[:, t],
                       x_t=x_seq[:, t])
            all_pi.append(out["pi"][valid].cpu())
            all_labels.append(labels[valid, t].cpu())
            all_legal.append(l_seq[valid, t].cpu())
            all_m.append(out["m_t"][valid].cpu())
            all_kappa.append(out["kappa_t"][valid].cpu())
            all_h.append(out["h_t"][valid].cpu())

        model.detach_context()
        if max_frames and sum(len(p) for p in all_pi) >= max_frames:
            break

    return {
        "pi": torch.cat(all_pi, dim=0).numpy(),
        "labels": torch.cat(all_labels, dim=0).numpy(),
        "legal_t": torch.cat(all_legal, dim=0).numpy(),
        "m_t": torch.cat(all_m, dim=0).numpy(),
        "kappa_t": torch.cat(all_kappa, dim=0).numpy(),
        "h_t": torch.cat(all_h, dim=0).numpy(),
    }


@torch.no_grad()
def sequence_evaluate_extended(model, loader, device, max_frames=None):
    """
    Per-frame extended evaluation returning numpy arrays including
    predicates, routing, and context states.

    Returns dict with keys:
        labels, s_t, f_t, legal_t, p_t,
        c_k, tau_k, mu, m_t, kappa_t, h_t, omega
    """
    model.eval()
    keys = ["labels", "s_t", "f_t", "legal_t", "p_t",
            "c_k", "tau_k", "mu", "m_t", "kappa_t", "h_t", "omega"]
    accum = {k: [] for k in keys}

    for batch in loader:
        s_seq = batch["s_t"].to(device)
        f_seq = batch["f_t"].to(device)
        l_seq = batch["legal_t"].to(device)
        p_seq = batch.get("p_t", torch.zeros_like(l_seq)).to(device)
        labels = batch["label"].to(device)
        mask = batch["mask"].to(device)

        B, T_max = s_seq.shape[0], s_seq.shape[1]
        model.reset_context()
        x_seq = CMFRIM.build_x_t_batch(s_seq, f_seq, l_seq).to(device)

        for t in range(T_max):
            valid = mask[:, t].bool()
            if valid.sum() == 0:
                continue
            out = model(s_seq[:, t], f_seq[:, t], l_seq[:, t],
                       x_t=x_seq[:, t])

            accum["labels"].append(labels[valid, t].cpu())
            accum["s_t"].append(s_seq[valid, t].cpu())
            accum["f_t"].append(f_seq[valid, t].cpu())
            accum["legal_t"].append(l_seq[valid, t].cpu())
            accum["p_t"].append(p_seq[valid, t].cpu())
            accum["c_k"].append(out["c_k"][valid].cpu())
            accum["tau_k"].append(out["tau_k"][valid].cpu())
            accum["mu"].append(out["mu"][valid].cpu())
            accum["m_t"].append(out["m_t"][valid].cpu())
            accum["kappa_t"].append(out["kappa_t"][valid].cpu())
            accum["h_t"].append(out["h_t"][valid].cpu())
            accum["omega"].append(out.get("alpha", out.get("omega", torch.zeros(valid.sum(), 0, device=device)))[valid].cpu())

        model.detach_context()
        if max_frames and sum(len(v) for v in accum["labels"]) >= max_frames:
            break

    result = {}
    for k in keys:
        if accum[k]:
            result[k] = torch.cat(accum[k], dim=0).numpy()
        else:
            result[k] = np.array([])
    return result


# =========================================================================
# Training
# =========================================================================

def train(config, train_loader, tune_loader, val_loader, output_dir, device_str,
          feature_map=None, directions=None, predicate_groups=None,
          is_action_mask=None, is_state_mask=None,
          seed_anchor_mask=None, use_amp=True):
    device = torch.device(device_str)

    # Feature map sanity checks
    if feature_map:
        base_ds = val_loader.dataset  # val_loader is NOT wrapped in Subset
        d_s = base_ds[0]["s_t"].shape[-1]
        d_f = base_ds.f_t.shape[-1]
        A = base_ds.f_t.shape[1]
        legal_idx = d_s + d_f + A
        d_x = legal_idx + 1

        # P7 legal correction
        if len(feature_map) > 7 and feature_map[7] != legal_idx:
            feature_map[7] = legal_idx

        # Validate all indices
        for k, idx in enumerate(feature_map):
            assert 0 <= idx < d_x, f"feature_map[{k}]={idx} out of bounds for d_x={d_x}"

        # Verify legal feature mapping
        s_seq_sample = base_ds[0]["s_t"].unsqueeze(0)
        f_seq_sample = base_ds[0]["f_t"].unsqueeze(0)
        l_seq_sample = base_ds[0]["legal_t"].unsqueeze(0)
        x_seq = CMFRIM.build_x_t_batch(s_seq_sample, f_seq_sample, l_seq_sample)
        assert torch.allclose(x_seq[..., legal_idx], l_seq_sample, atol=1e-6), \
            "legal feature mapping verification failed"

        # State predicate invariance
        if is_state_mask is not None:
            for k in range(len(feature_map)):
                if is_state_mask[k]:
                    idx = feature_map[k]
                    vals = x_seq[..., idx]
                    max_diff = (vals - vals[..., :1]).abs().max().item()
                    assert max_diff < 1e-6, (
                        f"P{k} declared as state predicate but varies across actions: {max_diff}"
                    )

    # Model
    model = CMFRIM(config, feature_map=feature_map or [],
                   directions=directions or [],
                   d_x=d_x,
                   predicate_groups=predicate_groups,
                   is_action_mask=is_action_mask,
                   is_state_mask=is_state_mask,
                   seed_anchor_mask=seed_anchor_mask).to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr,
                                   weight_decay=config.weight_decay,
                                   fused=(device_str == "cuda"))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.total_epochs)

    # AMP
    use_amp = use_amp and device_str == "cuda"
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    # EMA state for adaptive lambda_div and lambda_L1
    nll_ema, div_ema = 0.0, 0.0
    pred_ema, zero_act_ema = 0.0, 0.0
    ema_beta = config.div_ema_beta
    update_rate = config.div_update_rate
    lambda_div = config.lambda_div
    lambda_L1 = 0.0

    best_val = float("inf")
    best_val_acc = 0.0
    patience_counter = 0
    best_epoch = 0
    early_stop_active = False
    os.makedirs(output_dir, exist_ok=True)
    train_start = time.time()

    # Seed rule initialization: 16 seeds + 56 variants + ~56 random
    rng = torch.Generator(device='cpu').manual_seed(config.seed)
    n_seeds = initialize_seed_rules(model.rules, model.rules.seed_anchor_mask, rng)
    # Update l1_mask after seed_anchor_mask was filled by initialize_seed_rules
    model.rules.l1_mask = (~model.rules.seed_anchor_mask).float()
    print(f"  Seeds: {n_seeds} rules initialized (anchor predicates L1-protected)")

    # Tri-state uniqueness check before training (use final margin for structural assessment)
    tri = model.rules.get_tri_state(config.rho_gate_margin)
    n_unique_start = torch.unique(tri, dim=0).shape[0]
    print(f"  Tri-state unique rules: {n_unique_start}/{config.R}")
    if n_unique_start < int(0.75 * config.R):
        print(f"  WARNING: Rule uniqueness {n_unique_start} < {int(0.75*config.R)} "
              f"(spec requires >= 0.75*R). Seed rule initialization may be needed.")

    print(f"设备: {device_str}  K={config.K} R={config.R} H={config.H} M={config.M} "
          f"games/batch={config.batch_size} seq_len={config.seq_length} epochs={config.total_epochs}")
    if device_str == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Per-epoch logging
    csv_path = os.path.join(output_dir, "training_log.csv")
    log_path = os.path.join(output_dir, "training_log.json")
    log_data = []
    # Clear old logs on fresh start (resume not supported)
    for p in [csv_path, log_path]:
        if os.path.exists(p):
            os.remove(p)

    for epoch in range(1, config.total_epochs + 1):
        t0 = time.time()

        # Annealing
        gamma = linear_schedule(config.gamma_start, config.gamma_end,
                                epoch, 1, int(config.total_epochs * config.anneal_frac))
        rho_gate_margin = linear_schedule(config.rho_gate_margin_start, config.rho_gate_margin,
                                          epoch,
                                          max(1, int(config.total_epochs * config.rho_gate_margin_warmup_start_frac)),
                                          max(2, int(config.total_epochs * config.rho_gate_margin_warmup_end_frac)))

        model.set_annealing(gamma=gamma,
                            lambda_L1=lambda_L1, lambda_div=lambda_div,
                            rho_gate_margin=rho_gate_margin)

        # Adaptive lambda calibration (every 5 epochs)
        if epoch % config.div_calibrate_every == 0 and epoch > 0:
            model.eval()
            tune_nll, tune_div, tune_preds, tune_zero = 0.0, 0.0, 0.0, 0.0
            n_tune = 0
            with torch.no_grad():
                for i, batch in enumerate(tune_loader):
                    if i >= 4:
                        break
                    s_seq = batch["s_t"].to(device)
                    f_seq = batch["f_t"].to(device)
                    l_seq = batch["legal_t"].to(device)
                    labels = batch["label"].to(device)
                    mask = batch["mask"].to(device)
                    B, T_max = s_seq.shape[0], s_seq.shape[1]

                    model.reset_context()
                    x_seq = CMFRIM.build_x_t_batch(s_seq, f_seq, l_seq).to(device)
                    acc_frames = 0

                    for t in range(T_max):
                        out = model(s_seq[:, t], f_seq[:, t], l_seq[:, t],
                                   x_t=x_seq[:, t])
                        valid = mask[:, t].bool()
                        if valid.sum() == 0:
                            continue
                        nf = valid.sum().item()
                        pi_c = out["pi"][valid].clamp_min(1e-8)
                        tune_nll += -pi_c[torch.arange(valid.sum(), device=device),
                                          labels[valid, t]].log().sum().item()

                        # L_div on this batch: use A_act * g_state per spec §3.3
                        a_v = out.get("A_act", out.get("e_act"))[valid]
                        if "log_g_state" in out:
                            g_v = torch.exp(out["log_g_state"][valid]).unsqueeze(-1)
                            E_v = a_v * g_v
                        else:
                            E_v = a_v

                        if E_v.shape[0] > 0 and E_v.shape[1] > 1:
                            R_dim = E_v.shape[1]
                            E_flat = E_v.permute(1, 0, 2).reshape(R_dim, -1)
                            E_flat = F.normalize(E_flat, p=2, dim=-1, eps=1e-8)
                            sim = E_flat @ E_flat.T
                            eye = torch.eye(R_dim, device=device, dtype=torch.bool)
                            tune_div += F.relu(sim.masked_fill(eye, 0.0) - config.div_threshold).pow(2).mean().item()

                        z_h = out["z_hard"]  # (R, K)
                        act_preds = (z_h * model.is_action_mask.to(z_h.device)).sum(dim=-1).float()
                        state_preds = (z_h * model.is_state_mask.to(z_h.device)).sum(dim=-1).float()
                        tune_preds += (act_preds + state_preds).mean().item() * nf
                        tune_zero += (act_preds == 0).float().mean().item() * nf
                        acc_frames += nf

                    model.detach_context()  # after time loop, before next batch
                    n_tune += acc_frames

                if n_tune > 0:
                    current_nll = tune_nll / n_tune
                    current_div = tune_div / max(i + 1, 1)
                    current_preds = tune_preds / n_tune
                    current_zero = tune_zero / max(i + 1, 1)

                    nll_ema = ema_beta * nll_ema + (1 - ema_beta) * current_nll
                    div_ema = ema_beta * div_ema + (1 - ema_beta) * current_div
                    pred_ema = ema_beta * pred_ema + (1 - ema_beta) * current_preds
                    zero_act_ema = ema_beta * zero_act_ema + (1 - ema_beta) * current_zero

                    if nll_ema > 0 and div_ema > 0:
                        target_lam = config.div_target_ratio * nll_ema / (div_ema + 1e-8)
                        target_lam = float(np.clip(target_lam, 0.0, config.lambda_div_max))
                        lambda_div = (1 - update_rate) * lambda_div + update_rate * target_lam

                    # Adaptive lambda_L1
                    base_l1 = linear_schedule(0.0, config.lambda_L1, epoch,
                                              max(1, int(config.total_epochs * config.lambda_L1_start_frac)),
                                              max(2, int(config.total_epochs * config.lambda_L1_end_frac)))
                    if pred_ema > 0:
                        err = (pred_ema - config.target_total_preds) / config.target_total_preds
                        target_l1 = base_l1 * math.exp(config.k_l1 * err)
                        if zero_act_ema > 0.25:
                            target_l1 = min(target_l1, 0.5 * base_l1)
                        if zero_act_ema > 0.50:
                            target_l1 = min(target_l1, 0.25 * base_l1)
                        target_l1 = float(np.clip(target_l1, 0.0, config.lambda_L1))
                        lambda_L1 = (1 - update_rate) * lambda_L1 + update_rate * target_l1
                    else:
                        lambda_L1 = base_l1

                    model.set_annealing(gamma=gamma,
                                        lambda_L1=lambda_L1, lambda_div=lambda_div,
                                        rho_gate_margin=rho_gate_margin)

        if gamma >= 1.0 and not early_stop_active:
            early_stop_active = True
            best_val = float("inf")
            patience_counter = 0
            print("  [线性退火完成, 启动早停]")

        # Training
        model.train()
        total_loss, total_nll, total_acc, total_frames = 0.0, 0.0, 0.0, 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:3d}/{config.total_epochs}",
                    unit="game", leave=False)
        for batch_data in pbar:
            model.reset_context()
            s_seq = batch_data["s_t"].to(device)
            f_seq = batch_data["f_t"].to(device)
            l_seq = batch_data["legal_t"].to(device)
            labels = batch_data["label"].to(device)
            mask = batch_data["mask"].to(device)

            B, T_max = s_seq.shape[0], s_seq.shape[1]
            x_seq = CMFRIM.build_x_t_batch(s_seq, f_seq, l_seq).to(device)

            for chunk_start in range(0, T_max, config.seq_length):
                chunk_end = min(chunk_start + config.seq_length, T_max)
                optimizer.zero_grad()

                chunk_nll, chunk_frames, chunk_correct = 0.0, 0, 0.0
                a_list, g_list, z_soft_list = [], [], []

                with torch.amp.autocast('cuda', enabled=use_amp):
                    for t in range(chunk_start, chunk_end):
                        out = model(s_seq[:, t], f_seq[:, t], l_seq[:, t],
                                   x_t=x_seq[:, t])
                        valid = mask[:, t].bool()
                        if valid.sum() == 0:
                            continue

                        pi_c = out["pi"][valid].clamp_min(1e-8)
                        chunk_nll += -pi_c[torch.arange(valid.sum(), device=device),
                                           labels[valid, t]].log().sum()
                        nf = valid.sum().item()
                        chunk_frames += nf
                        chunk_correct += (out["pi"][valid].argmax(-1) == labels[valid, t]).float().sum()

                        # Collect A_act and g_state for L_div (§3.3)
                        if "A_act" in out and out["A_act"][valid].shape[0] > 0:
                            a_list.append(out["A_act"][valid])
                            g_list.append(torch.exp(out["log_g_state"][valid]).unsqueeze(-1))
                        elif "e_act" in out and out["e_act"][valid].shape[0] > 0:
                            # Fallback for legacy model forward
                            a_list.append(out["e_act"][valid])
                        z_soft_list.append(out["z_soft"])

                if chunk_frames == 0:
                    continue

                avg_nll = chunk_nll / chunk_frames

                # L1 (masked)
                if z_soft_list:
                    z_s = torch.stack([z.mean(dim=0) for z in z_soft_list]).mean(dim=0)  # (R, K)
                    l1_mask = model.rules.l1_mask.to(device)
                    L1 = (z_s * l1_mask).sum() / l1_mask.sum().clamp_min(1.0)
                else:
                    L1 = torch.tensor(0.0, device=device)

                # L_div (per spec §3.3: use A_act * g_state)
                if a_list and a_list[0].shape[1] > 1:
                    a_cat = torch.cat(a_list, dim=0)  # (N, R, A)
                    if g_list:
                        g_cat = torch.cat(g_list, dim=0)  # (N, R, 1)
                        E = a_cat * g_cat  # (N, R, A)
                    else:
                        E = a_cat
                    R_dim = E.shape[1]
                    E_flat = E.permute(1, 0, 2).reshape(R_dim, -1)
                    E_flat = F.normalize(E_flat, p=2, dim=-1, eps=1e-8)
                    sim = E_flat @ E_flat.T
                    eye = torch.eye(R_dim, device=device, dtype=torch.bool)
                    L_div = F.relu(sim.masked_fill(eye, 0.0) - config.div_threshold).pow(2).mean()
                else:
                    L_div = torch.tensor(0.0, device=device)

                chunk_loss = avg_nll + lambda_L1 * L1 + lambda_div * L_div

                scaler.scale(chunk_loss).backward()
                if config.grad_clip_norm > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()

                model.detach_context()

                total_loss += chunk_loss.item()
                total_nll += avg_nll.item()
                total_acc += chunk_correct.item()
                total_frames += chunk_frames

            pbar.set_postfix({
                "loss": f"{total_loss / max(len(pbar), 1):.3f}",
                "acc": f"{total_acc / max(total_frames, 1):.3f}",
            })

        pbar.close()
        scheduler.step()

        # Per-epoch logging init (must precede diagnostics)
        epoch_log = {}

        # Diagnostics (§4.4: forward pass on D_tune subset, mask=True frames only)
        with torch.no_grad():
            model.eval()
            diag_S, diag_p, diag_alpha = [], [], []
            diag_has_action_soft, diag_tau, diag_Q = [], [], []
            diag_log_no_fire = []
            n_diag_frames = 0

            for i_diag, batch in enumerate(tune_loader):
                if i_diag >= 2:  # first 2 batches suffices for diagnostics
                    break
                s_seq = batch["s_t"].to(device)
                f_seq = batch["f_t"].to(device)
                l_seq = batch["legal_t"].to(device)
                mask = batch["mask"].to(device)

                B_diag, T_max_diag = s_seq.shape[0], s_seq.shape[1]
                model.reset_context()
                x_seq = CMFRIM.build_x_t_batch(s_seq, f_seq, l_seq).to(device)

                for t in range(T_max_diag):
                    out = model(s_seq[:, t], f_seq[:, t], l_seq[:, t],
                               x_t=x_seq[:, t])
                    valid = mask[:, t].bool()
                    if valid.sum() == 0:
                        continue
                    nf = valid.sum().item()
                    n_diag_frames += nf

                    # Collect diagnostics on valid (mask=True) frames
                    if "S" in out:
                        diag_S.append(out["S"][valid])         # (N, A)
                    if "p" in out:
                        diag_p.append(out["p"][valid])         # (N, R, A)
                    if "alpha" in out:
                        diag_alpha.append(out["alpha"][valid])  # (N, R)
                    if "has_action_soft" in out:
                        diag_has_action_soft.append(out["has_action_soft"][valid])
                    diag_tau.append(out["tau_k"][valid])        # (N, K)
                    diag_Q.append(out["Q"][valid])             # (N, A)

                    # Precompute log(1-p) sum for marginal contribution
                    if "p" in out:
                        p_clamped = out["p"][valid].clamp(0.0, 1.0 - 1e-4)
                        diag_log_no_fire.append(torch.log1p(-p_clamped).sum(dim=1))

                model.detach_context()

            if n_diag_frames > 0 and diag_S:
                S_all = torch.cat(diag_S, dim=0)
                p_all = torch.cat(diag_p, dim=0)
                alpha_all = torch.cat(diag_alpha, dim=0)
                has_act_all = torch.cat(diag_has_action_soft, dim=0) if diag_has_action_soft else None
                tau_all = torch.cat(diag_tau, dim=0)
                Q_all = torch.cat(diag_Q, dim=0)
                log_nf_all = torch.cat(diag_log_no_fire, dim=0) if diag_log_no_fire else None

                lambda_rule_val = out.get("lambda_rule",
                                          torch.tensor(float("nan"), device=device))

                # Saturation diagnostics
                epoch_log["S_mean"] = S_all.mean().item()
                epoch_log["S_max"] = S_all.max(-1).values.mean().item()
                epoch_log["S_near_one_frac"] = (S_all > 0.95).float().mean().item()
                epoch_log["S_near_zero_frac"] = (S_all < 0.05).float().mean().item()

                # p diagnostics
                epoch_log["p_mean"] = p_all.mean().item()
                epoch_log["p_max"] = p_all.max().item()
                epoch_log["p_nontrivial_frac"] = (p_all > 0.01).float().mean().item()

                # alpha, lambda diagnostics
                epoch_log["alpha_mean"] = alpha_all.mean().item()
                epoch_log["lambda_rule_mean"] = lambda_rule_val.mean().item()

                # Policy entropy (standard form)
                prob = torch.softmax(Q_all, dim=-1)
                epoch_log["policy_entropy"] = (
                    -(prob * torch.log_softmax(Q_all, dim=-1)).sum(dim=-1)
                ).mean().item()

                # Mean firing rules
                epoch_log["mean_firing_rules"] = (
                    (p_all.max(-1).values > 0.05).float().sum(-1).mean().item()
                )

                # Noisy-OR marginal contribution (§4.4)
                eps = 1e-8
                if log_nf_all is not None and p_all.shape[1] > 0:
                    delta = p_all * torch.exp(
                        log_nf_all[:, None, :]
                        - torch.log1p(-p_all.clamp(0.0, 1.0 - 1e-4))
                    )  # (N, R, A)
                    a_hat = Q_all.argmax(-1)  # (N,)
                    N_diag = delta.shape[0]
                    delta_hat = delta[torch.arange(N_diag, device=device), :, a_hat]  # (N, R)
                    denom = delta_hat.sum(dim=-1, keepdim=True)
                    valid_contrib = denom.squeeze(-1) > eps
                    share = delta_hat / denom.clamp_min(eps)
                    eff_per_frame = torch.zeros_like(denom.squeeze(-1))
                    eff_per_frame[valid_contrib] = 1.0 / (
                        share[valid_contrib].pow(2).sum(dim=-1) + eps
                    )
                    effective_contrib = eff_per_frame[valid_contrib].mean().item() if valid_contrib.any() else 0.0
                    top_rule_share = share[valid_contrib].max(dim=-1).values.mean().item() if valid_contrib.any() else 0.0

                    epoch_log["effective_contrib"] = effective_contrib
                    epoch_log["top_rule_share"] = top_rule_share

                # has_action_soft diagnostics
                if has_act_all is not None:
                    epoch_log["has_action_soft_mean"] = has_act_all.mean().item()
                    # Empty rules: has_action_soft for rules with no action predicates
                    z_h_diag = out["z_hard"]  # (R, K)
                    act_mask = model.is_action_mask.to(z_h_diag.device)
                    empty_rules = (z_h_diag * act_mask.unsqueeze(0)).sum(dim=-1) == 0
                    if empty_rules.any():
                        epoch_log["has_action_soft_empty_rules"] = (
                            has_act_all[:, empty_rules].mean().item()
                        )

                # tau diagnostics
                epoch_log["tau_min"] = tau_all.min().item()
                epoch_log["tau_median"] = tau_all.median().item()
                epoch_log["tau_max"] = tau_all.max().item()

                # Residual diagnostics (if residual MLP is used)
                if "delta_res" in out and out["delta_res"] is not None:
                    epoch_log["residual_abs_mean"] = out["delta_res"].abs().mean().item()

            # Legacy diagnostics (no forward pass needed)
            tri = model.rules.get_tri_state(rho_gate_margin)
            n_unique = torch.unique(tri, dim=0).shape[0]
            z_h_legacy, _ = model.rules.get_all_hard_gates(rho_gate_margin)
            act_mask_legacy = model.is_action_mask.to(z_h_legacy.device)
            state_mask_legacy = model.is_state_mask.to(z_h_legacy.device)
            n_act_preds = (z_h_legacy * act_mask_legacy.unsqueeze(0)).sum(dim=-1)
            n_state_preds = (z_h_legacy * state_mask_legacy.unsqueeze(0)).sum(dim=-1)
            n_zero_act = (n_act_preds == 0).sum().item()
            n_zero_state = (n_state_preds == 0).sum().item()

            epoch_log["n_unique_tri"] = n_unique
            epoch_log["mean_total_preds"] = (n_act_preds + n_state_preds).float().mean().item()
            epoch_log["n_zero_action_rules"] = n_zero_act
            epoch_log["n_zero_state_rules"] = n_zero_state

        # Validation
        val_stats = evaluate(model, val_loader, device, max_batches=config.val_subset_ratio)

        n_batches = max(len(train_loader), 1)
        avg_loss = total_loss / n_batches
        avg_nll = total_nll / n_batches
        avg_acc = total_acc / max(total_frames, 1)

        elapsed = time.time() - t0
        print(f"Epoch {epoch:3d}/{config.total_epochs} | loss={avg_loss:.4f} "
              f"nll={avg_nll:.4f} acc={avg_acc:.3f} | "
              f"val nll={val_stats['nll']:.4f} acc={val_stats['acc']:.3f} | "
              f"γ={gamma:.3f} "
              f"λ_L1={lambda_L1:.4f} λ_div={lambda_div:.4f} | {elapsed:.1f}s")

        # Logging — merge with diagnostics already in epoch_log
        epoch_log.update({
            "epoch": epoch, "train_loss": avg_loss, "train_nll": avg_nll,
            "train_acc": avg_acc,
            "val_nll": val_stats["nll"], "val_acc": val_stats["acc"],
            "gamma": gamma,
            "lambda_L1": lambda_L1, "lambda_div": lambda_div,
            "lambda_lapse": model.lambda_lapse,
            "elapsed_s": elapsed,
            "learning_rate": scheduler.get_last_lr()[0],
        })
        log_data.append(epoch_log)
        with open(log_path, "w") as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)

        # CSV
        csv_fields = list(epoch_log.keys())
        csv_exists = os.path.exists(csv_path)
        with open(csv_path, "a" if csv_exists else "w") as f:
            import csv as csv_mod
            writer = csv_mod.DictWriter(f, fieldnames=csv_fields)
            if not csv_exists:
                writer.writeheader()
            writer.writerow(epoch_log)

        # Best checkpoint
        is_better = (val_stats["nll"] < best_val and val_stats["acc"] >= best_val_acc - 0.01)
        if is_better:
            best_val = val_stats["nll"]
            best_val_acc = val_stats["acc"]
            patience_counter = 0
            best_epoch = epoch
            torch.save({
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "config": config.to_dict(), "feature_map": feature_map,
                "directions": directions, "predicate_groups": predicate_groups,
                "is_action_mask": is_action_mask, "is_state_mask": is_state_mask,
                "seed_anchor_mask": seed_anchor_mask,
                "runtime": {
                    "gamma": gamma,
                    "lambda_lapse": model.lambda_lapse,
                    "lambda_div": lambda_div, "lambda_L1": lambda_L1,
                    "nll_ema": nll_ema, "div_ema": div_ema,
                    "pred_ema": pred_ema, "zero_act_ema": zero_act_ema,
                    "c_support": getattr(config, "c_support", 0.5),
                    "or_eps": 1e-4,
                    "tau_min": 0.05, "tau_max": 5.0,
                    "d_s": base_ds[0]["s_t"].shape[-1],
                    "d_f": base_ds.f_t.shape[-1],
                    "d_x": d_x,
                    "feature_map": feature_map,
                },
            }, os.path.join(output_dir, "best.pt"))
        elif early_stop_active:
            patience_counter += 1
        if early_stop_active and patience_counter >= config.early_stopping_patience:
            print(f"Early stopping (best: epoch {best_epoch})")
            break

    # Final checkpoint
    torch.save({
        "model_state_dict": model.state_dict(), "config": config.to_dict(),
        "feature_map": feature_map, "directions": directions,
        "predicate_groups": predicate_groups,
        "is_action_mask": is_action_mask, "is_state_mask": is_state_mask,
        "seed_anchor_mask": seed_anchor_mask,
        "runtime": {
            "gamma": gamma,
            "lambda_lapse": model.lambda_lapse,
            "lambda_div": lambda_div, "lambda_L1": lambda_L1,
            "nll_ema": nll_ema, "div_ema": div_ema,
            "pred_ema": pred_ema, "zero_act_ema": zero_act_ema,
            "c_support": getattr(config, "c_support", 0.5),
            "or_eps": 1e-4,
            "tau_min": 0.05, "tau_max": 5.0,
            "d_s": base_ds[0]["s_t"].shape[-1],
            "d_f": base_ds.f_t.shape[-1],
            "d_x": d_x,
            "feature_map": feature_map,
        },
    }, os.path.join(output_dir, "final.pt"))

    # Summary
    summary = {
        "best_epoch": best_epoch, "best_val_nll": best_val,
        "best_val_acc": best_val_acc,
        "total_training_time_s": time.time() - train_start,
        "config": config.to_dict(),
    }
    with open(os.path.join(output_dir, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Post-training lapse calibration
    print("\nPost-training lapse calibration on D_tune...")
    model.eval()
    lambda_candidates = np.arange(0.0, config.lambda_lapse_max + 0.0001, 0.02)
    best_lapse = config.lambda_lapse
    best_lapse_nll = float("inf")
    for lam in lambda_candidates:
        model.set_lapse(float(lam))
        tune_eval = evaluate(model, tune_loader, device, max_batches=None)
        if tune_eval["nll"] < best_lapse_nll:
            best_lapse_nll = tune_eval["nll"]
            best_lapse = float(lam)
    model.set_lapse(best_lapse)
    print(f"  Best lambda_lapse = {best_lapse:.2f} (NLL = {best_lapse_nll:.4f})")

    torch.save({
        "model_state_dict": model.state_dict(), "config": config.to_dict(),
        "feature_map": feature_map, "directions": directions,
        "predicate_groups": predicate_groups,
        "is_action_mask": is_action_mask, "is_state_mask": is_state_mask,
        "seed_anchor_mask": seed_anchor_mask,
        "runtime": {
            "gamma": 1.0,
            "lambda_lapse": best_lapse, "lambda_div": lambda_div,
            "lambda_L1": lambda_L1,
            "c_support": getattr(config, "c_support", 0.5),
            "or_eps": 1e-4,
            "tau_min": 0.05, "tau_max": 5.0,
        },
    }, os.path.join(output_dir, "final_calibrated.pt"))

    print(f"完成。最佳 epoch {best_epoch}, val nll={best_val:.4f} acc={best_val_acc:.3f}")
    print(f"最终 lambda_lapse = {model.lambda_lapse:.3f}")
    return model, {"best_epoch": best_epoch, "best_val_nll": best_val,
                    "best_val_acc": best_val_acc}


# =========================================================================
# Main
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="CM-FRIM 训练 (TBPTT + fuzzy-OR)")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/models/default")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--config", type=str, default="production",
                        choices=["production", "debug"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seq-length", type=int, default=None)
    parser.add_argument("--mode-dim", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    if args.config == "debug":
        config = small_debug_config()
    else:
        config = production_config()

    if args.epochs: config.total_epochs = args.epochs
    if args.batch_size: config.batch_size = args.batch_size
    if args.lr: config.lr = args.lr
    if args.seq_length: config.seq_length = args.seq_length
    if args.mode_dim: config.M = args.mode_dim
    config.device = args.device

    # Feature map and predicate masks
    feature_map = [
        20, 20, 21, 23, 24, 29, 31, 38, 28,
        0, 0, 3, 7, 10, 16, 15,
    ]
    directions = [
        +1, +1, -1, -1, -1, +1, +1, +1, +1, +1, +1, +1, -1, -1, +1, +1,
    ]
    predicate_groups = [[0, 1], [9, 10]]
    is_action_mask = torch.tensor(
        [True]*9 + [False]*7, dtype=torch.bool)
    is_state_mask = torch.tensor(
        [False]*9 + [True]*7, dtype=torch.bool)

    # Truncate for debug config
    if config.K < len(feature_map):
        feature_map = feature_map[:config.K]
        directions = directions[:config.K]
        is_action_mask = is_action_mask[:config.K]
        is_state_mask = is_state_mask[:config.K]
        predicate_groups = [g for g in predicate_groups if all(i < config.K for i in g)]

    # Data
    train_ds = SequenceDataset(os.path.join(args.data_dir, "train.npz"),
                               seq_length=config.seq_length)
    val_ds = SequenceDataset(os.path.join(args.data_dir, "val.npz"),
                             seq_length=config.seq_length)

    # Split D_tune from training set (~12.5%)
    n_tune = max(1, len(train_ds) // 8)
    indices = torch.randperm(len(train_ds)).tolist()
    tune_indices = indices[:n_tune]
    fit_indices = indices[n_tune:]

    fit_ds = torch.utils.data.Subset(train_ds, fit_indices)
    tune_ds = torch.utils.data.Subset(train_ds, tune_indices)

    fit_loader = DataLoader(fit_ds, batch_size=config.batch_size, shuffle=True,
                            drop_last=False, collate_fn=collate_games)
    tune_loader = DataLoader(tune_ds, batch_size=config.batch_size, shuffle=False,
                             drop_last=False, collate_fn=collate_games)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False,
                            collate_fn=collate_games)
    print(f"训练: {len(fit_ds)} 局 (fit) + {len(tune_ds)} 局 (tune), 验证: {len(val_ds)} 局")

    # Seed rule initialization (16 seeds + 56 variants + ~56 random)
    # Must happen BEFORE model construction so seed_anchor_mask is known
    seed_anchor_mask = torch.zeros(config.R, config.K, dtype=torch.bool)

    train(config, fit_loader, tune_loader, val_loader, args.output_dir, args.device,
          feature_map=feature_map, directions=directions,
          predicate_groups=predicate_groups,
          is_action_mask=is_action_mask, is_state_mask=is_state_mask,
          seed_anchor_mask=seed_anchor_mask, use_amp=not args.no_amp)


if __name__ == "__main__":
    main()
