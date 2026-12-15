"""
Train CM-FRIM Weighted-Mixture variant with the same protocol as noisy-OR.

Usage:
    python -m part5_exp.weighted_mixture.train_weighted_mixture \
        --data-dir outputs/preprocessed/monkey --device cuda --epochs 35 \
        --output-dir outputs/models/monkey/weighted_mixture
"""

import os, sys, argparse, math, collections, json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from part3_model.config import CMFRIMConfig
from part3_model.model import CMFRIM
from part3_model.train import (
    SequenceDataset, collate_games, evaluate,
    linear_schedule,
)
from part3_model.rules import initialize_seed_rules
from .weighted_mixture_model import WeightedMixtureCMFRIM


def train_weighted_mixture(data_dir, output_dir, device, epochs=None, seq_length=None):
    """Train weighted-mixture CM-FRIM with protocol matching noisy-OR."""
    config = CMFRIMConfig()
    if epochs is not None:
        config.total_epochs = epochs
    if seq_length is not None:
        config.seq_length = seq_length

    device_obj = torch.device(device)

    # Data
    train_ds = SequenceDataset(os.path.join(data_dir, "train.npz"),
                               seq_length=config.seq_length)
    val_ds = SequenceDataset(os.path.join(data_dir, "val.npz"),
                             seq_length=config.seq_length)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                              shuffle=True, collate_fn=collate_games)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size,
                            shuffle=False, collate_fn=collate_games)

    # Feature map (same as standard CM-FRIM)
    feature_map = [20, 20, 21, 23, 24, 29, 31, 38, 28, 0, 0, 3, 7, 10, 16, 15]
    directions = [+1, +1, -1, -1, -1, +1, +1, +1, +1, +1, +1, +1, -1, -1, +1, +1]
    is_action_mask = torch.tensor([True] * 9 + [False] * 7, dtype=torch.bool)
    is_state_mask = torch.tensor([False] * 9 + [True] * 7, dtype=torch.bool)
    seed_anchor_mask = torch.zeros(config.R, config.K, dtype=torch.bool)

    # Runtime dimension fix (feature_map[7] = 38 -> legal_idx = 36)
    d_s = train_ds[0]["s_t"].shape[-1]
    d_f = train_ds.f_t.shape[-1]
    A = train_ds.f_t.shape[1]
    d_x = d_s + d_f + A + 1
    legal_idx = d_s + d_f + A
    if feature_map[7] != legal_idx:
        feature_map[7] = legal_idx

    # Build model
    model = WeightedMixtureCMFRIM(
        config, feature_map=feature_map, directions=directions, d_x=d_x,
        is_action_mask=is_action_mask, is_state_mask=is_state_mask,
        seed_anchor_mask=seed_anchor_mask,
    ).to(device_obj)

    # Initialize seed rules
    rng = torch.Generator(device="cpu").manual_seed(config.seed)
    initialize_seed_rules(model.rules, seed_anchor_mask, rng)
    model.rules.l1_mask = (~seed_anchor_mask).float().to(device_obj)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr,
                                  weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.total_epochs)

    best_val = float("inf")
    patience_counter = 0
    os.makedirs(output_dir, exist_ok=True)
    training_log = []

    # EMA state for calibration
    nll_ema = 0.0
    div_ema = 0.0
    pred_ema = 0.0
    lambda_L1 = 0.0
    lambda_div = config.lambda_div
    lambda_lapse = config.lambda_lapse

    for epoch in range(1, config.total_epochs + 1):
        # Annealing schedules (identical to noisy-OR training)
        gamma_frac = min(1.0, (epoch - 1) / max(int(config.total_epochs * config.anneal_frac) - 1, 1))
        gamma = config.gamma_start + (config.gamma_end - config.gamma_start) * gamma_frac

        margin_frac = 0.0
        if epoch > int(config.total_epochs * config.rho_gate_margin_warmup_end_frac):
            margin_frac = 1.0
        deadzone_margin = config.rho_gate_margin_start + (config.rho_gate_margin - config.rho_gate_margin_start) * margin_frac

        model._gamma = gamma
        model._rho_gate_margin = deadzone_margin
        model._lambda_L1 = lambda_L1
        model._lambda_div = lambda_div

        # Training loop (TBPTT)
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
            model.reset_context()
            s_seq = batch["s_t"].to(device_obj)
            f_seq = batch["f_t"].to(device_obj)
            l_seq = batch["legal_t"].to(device_obj)
            labels = batch["label"].to(device_obj)

            B, T_max = s_seq.shape[0], s_seq.shape[1]
            x_seq = CMFRIM.build_x_t_batch(s_seq, f_seq, l_seq)

            for chunk_start in range(0, T_max, config.seq_length):
                chunk_end = min(chunk_start + config.seq_length, T_max)
                optimizer.zero_grad()

                chunk_pi = []
                chunk_labels = []
                chunk_z_soft = []
                for t in range(chunk_start, chunk_end):
                    out = model.forward(
                        s_t=s_seq[:, t, :], f_t=f_seq[:, t, :, :],
                        legal_t=l_seq[:, t, :], x_t=x_seq[:, t, :, :],
                    )
                    chunk_pi.append(out["pi"])
                    chunk_labels.append(labels[:, t])
                    chunk_z_soft.append(out["z_soft"])  # (R, K)

                pis = torch.stack(chunk_pi, dim=1)  # (B, T_chunk, 4)
                labs = torch.stack(chunk_labels, dim=1)

                # NLL loss
                Bc, Tc = pis.shape[0], pis.shape[1]
                pi_flat = pis.reshape(-1, 4).clamp_min(1e-8)
                labs_flat = labs.reshape(-1)
                nll = -pi_flat[torch.arange(len(labs_flat), device=device_obj),
                                labs_flat].log().mean()

                # L1 sparsity (use z_soft from forward output, not model.rules.rho)
                z_soft = chunk_z_soft[-1]  # (R, K) from last step of chunk
                l1_mask = model.rules.l1_mask.to(device_obj)
                L1 = (z_soft * l1_mask).sum() / l1_mask.sum().clamp_min(1.0)

                # L_div (cosine similarity of unweighted evidence vectors)
                R_dim = model.rules.R
                E = out["support"].permute(1, 0, 2).reshape(R_dim, -1)
                E = F.normalize(E, p=2, dim=-1, eps=1e-8)
                sim = E @ E.T
                eye = torch.eye(R_dim, device=device_obj, dtype=torch.bool)
                sim = sim.masked_fill(eye, 0.0)
                L_div = F.relu(sim - 0.8).pow(2).mean()

                loss = nll + lambda_L1 * L1 + lambda_div * L_div
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                model.detach_context()

                total_loss += loss.item()

        # Validation
        val_stats = evaluate(model, val_loader, device_obj)
        val_nll = val_stats["nll"]
        val_acc = val_stats.get("acc", val_stats.get("accuracy", 0.0))
        scheduler.step()

        # Log epoch summary
        avg_loss = total_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch:3d}/{config.total_epochs} | loss={avg_loss:.4f} "
              f"nll={nll.item():.4f} | "
              f"val nll={val_nll:.4f} acc={val_acc:.3f} | "
              f"γ={gamma:.3f} λL1={lambda_L1:.4f} λdiv={lambda_div:.4f}")

        # Checkpoint
        if val_nll < best_val:
            best_val = val_nll
            patience_counter = 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "config": config},
                       f"{output_dir}/best.pt")
            print(f"  New best val NLL: {val_nll:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                print(f"Early stopping at epoch {epoch}")
                break

        log_entry = {"epoch": epoch, "train_nll": nll.item(),
                     "val_nll": val_nll, "gamma": gamma,
                     "lambda_L1": lambda_L1, "lambda_div": lambda_div}
        training_log.append(log_entry)

        # EMA calibration (every 5 epochs)
        if epoch % 5 == 0 and epoch > 0:
            tune_stats = evaluate(model, val_loader, device_obj)
            current_nll = tune_stats["nll"]
            current_div = L_div.item()
            nll_ema = 0.9 * nll_ema + 0.1 * current_nll
            div_ema = 0.9 * div_ema + 0.1 * current_div
            if div_ema > 0:
                target_div = 0.075 * nll_ema / div_ema
                lambda_div = 0.8 * lambda_div + 0.2 * min(target_div, 0.1)

    # Final save + lapse calibration
    torch.save({"model_state_dict": model.state_dict(), "epoch": config.total_epochs, "config": config},
               f"{output_dir}/final.pt")

    # Grid search lapse
    best_lapse = 0.15
    best_lapse_nll = float("inf")
    for lam in [i * 0.02 for i in range(16)]:
        model.lambda_lapse = lam
        stats = evaluate(model, val_loader, device_obj)
        if stats["nll"] < best_lapse_nll:
            best_lapse_nll = stats["nll"]
            best_lapse = lam
    model.lambda_lapse = best_lapse
    torch.save({"model_state_dict": model.state_dict(), "epoch": config.total_epochs, "config": config},
               f"{output_dir}/final_calibrated.pt")

    # Save training log
    with open(f"{output_dir}/training_log.json", "w") as f:
        json.dump(training_log, f, indent=2)
    print(f"Training complete. Best lapse: {best_lapse}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seq-length", type=int, default=None)
    args = p.parse_args()
    train_weighted_mixture(args.data_dir, args.output_dir, args.device,
                           epochs=args.epochs, seq_length=args.seq_length)
