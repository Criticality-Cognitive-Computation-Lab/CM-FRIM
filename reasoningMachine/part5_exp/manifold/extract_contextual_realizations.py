"""
Extract contextual realizations (semantic, availability, joint) from a trained CM-FRIM checkpoint.

For each context state z_t in the validation set, computes:
  - s_t[j,k] = mu_k(probe_x[j], probe_a[j]; z_t)    -- semantic realization
  - a_t[r]   = logit(alpha_r(z_t))                    -- availability realization
  - v_t      = concat(s_t, a_t)                       -- joint realization

Usage:
    python -m part5_exp.manifold.extract_contextual_realizations \
        --checkpoint outputs/models/monkey/best.pt \
        --data-dir outputs/preprocessed/monkey \
        --device cuda --probe-size 128 \
        --output-dir outputs/experiments/exp_manifold/monkey
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from part3_model.train import SequenceDataset, collate_games
from part5_exp.utils import load_model_and_config


def _build_probe_set(model, train_ds, probe_size, rng):
    """Build probe set: sample J=probe_size (x_j, a_j) pairs stratified by game.

    Returns:
        probe_x:   torch.Tensor (J, A, d_x) -- full per-action input tensors
        probe_a:   torch.Tensor (J,) -- action (label) for each probe
        indices:   list of (game_idx, frame_idx) tuples
    """
    n_games = len(train_ds)
    base_per_game = max(1, probe_size // n_games)
    extra = probe_size - base_per_game * n_games

    probe_x_list, probe_a_list, indices = [], [], []

    for g in range(n_games):
        game = train_ds[g]
        T = game["s_t"].shape[0]
        n_sample = base_per_game + (1 if g < extra else 0)
        n_sample = min(n_sample, T)
        chosen = rng.choice(T, size=n_sample, replace=False)

        for f in chosen:
            # Construct x_t for this frame using Model._build_x_t
            # Build x_t manually: s_t_exp, f_t, eye, legal_t
            s_t = game["s_t"][f:f + 1]            # (1, d_s)
            f_t = game["f_t"][f:f + 1]            # (1, A, d_f)
            legal_t = game["legal_t"][f:f + 1]    # (1, A)
            x_t = model._build_x_t(s_t, f_t, legal_t)  # (1, A, d_x)
            device_x = next(model.parameters()).device
            probe_x_list.append(x_t.to(device_x))
            probe_a_list.append(int(game["label"][f].item()))
            indices.append((int(g), int(f)))

    probe_x = torch.cat(probe_x_list, dim=0)        # (J, A, d_x)
    probe_a = torch.tensor(probe_a_list, dtype=torch.long, device=probe_x.device)
    return probe_x, probe_a, indices


def _process_game(model, game_batch, probe_x, probe_a, device,
                  gamma_val, no_residual, max_frames,
                  frame_counter, metadata, context_list,
                  s_list, a_list, v_list, rng_state):
    """Process a single game (batch of size 1) and accumulate realizations."""
    s_seq = game_batch["s_t"].to(device)
    f_seq = game_batch["f_t"].to(device)
    l_seq = game_batch["legal_t"].to(device)
    mask = game_batch["mask"].to(device)
    # labels are already on CPU from collate_games or moved; keep on device for logic
    labels = game_batch["label"].to(device) if game_batch["label"].device != device else game_batch["label"]

    B, T_max = s_seq.shape[0], s_seq.shape[1]
    model.reset_context()

    J = probe_x.shape[0]
    R = model.config.R

    for t in range(T_max):
        if max_frames is not None and frame_counter[0] >= max_frames:
            return  # early stop

        valid = mask[:, t].bool()
        if valid.sum() == 0:
            continue

        # Forward pass for this timestep
        out = model(s_seq[:, t], f_seq[:, t], l_seq[:, t],
                    p_t=game_batch["p_t"][:, t].to(device)
                    if "p_t" in game_batch else None)

        # Take the first (and only) sample in batch
        h_t = out["h_t"][:1]       # (1, H)
        m_t = out["m_t"][:1]       # (1, M)

        # ---- Semantic realizations: evaluate all probes under current context ----
        with torch.no_grad():
            h_t_exp = h_t.expand(J, -1)   # (J, H)
            m_t_exp = m_t.expand(J, -1)   # (J, M)
            pred_out = model.predicates(probe_x, h_t=h_t_exp, m_t=m_t_exp,
                                        gamma=gamma_val, no_residual=no_residual)
            mu_all = pred_out["mu"]       # (J, K, A)

        # Select mu at each probe's action
        K_val = mu_all.shape[1]
        s_row = mu_all[torch.arange(J, device=device), :, probe_a]  # (J, K)
        s_flat = s_row.reshape(-1)                                   # (J * K,)

        # ---- Availability realization (logit of alpha) ----
        fast_logits = (h_t @ model.selector.w_alpha.T
                       + model.selector.b_alpha)                     # (1, R)
        mode_logits = m_t @ model.mode_prior.P                       # (1, R)
        logit_alpha = (fast_logits + mode_logits).squeeze(0)         # (R,)

        # ---- Joint realization ----
        v_row = torch.cat([s_flat, logit_alpha], dim=0)              # (J*K + R,)

        # ---- Store ----
        s_list.append(s_flat.cpu().numpy())
        a_list.append(logit_alpha.cpu().numpy())
        v_list.append(v_row.cpu().numpy())

        # Context state z_t = concat(h_t, m_t)
        z_t = torch.cat([h_t.squeeze(0), m_t.squeeze(0)], dim=0)    # (H + M,)
        context_list.append(z_t.cpu().numpy())

        # Metadata
        metadata.append({
            "frame_idx": int(frame_counter[0]),
            "game_id": int(rng_state[0]),   # batch index counter
            "split": "val",
        })
        frame_counter[0] += 1

    # Detach after each game
    model.detach_context()
    rng_state[0] += 1


def main():
    parser = argparse.ArgumentParser(
        description="Extract contextual realizations (semantic, availability, joint) "
                    "from a trained CM-FRIM checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.pt)")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Directory containing train.npz and val.npz")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device for computation (cuda or cpu)")
    parser.add_argument("--probe-size", type=int, default=128,
                        help="Number of probe (x_j, a_j) pairs (J)")
    parser.add_argument("--output-dir", type=str, default="outputs/experiments/exp_manifold",
                        help="Output directory for realizations")
    parser.add_argument("--max-frames", type=int, default=2000,
                        help="Maximum number of validation frames to process")
    args = parser.parse_args()

    device = torch.device(args.device)

    # ------------------------------------------------------------------
    # 1. Load model
    # ------------------------------------------------------------------
    if not os.path.isfile(args.checkpoint):
        print(f"[ERROR] Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    print(f"Loading checkpoint: {args.checkpoint}")
    model, config = load_model_and_config(args.checkpoint, args.device)
    model.to(device)
    model.eval()
    gamma_val = model._gamma if model._override_gamma is None else model._override_gamma
    no_residual = model._override_no_residual
    print(f"  gamma={gamma_val:.4f}, no_residual={no_residual}")
    print(f"  K={config.K}, R={config.R}, H={config.H}, M={config.M}")

    # ------------------------------------------------------------------
    # 2. Data
    # ------------------------------------------------------------------
    train_npz = os.path.join(args.data_dir, "train.npz")
    val_npz = os.path.join(args.data_dir, "val.npz")
    if not os.path.isfile(train_npz):
        print(f"[ERROR] Training data not found: {train_npz}")
        sys.exit(1)
    if not os.path.isfile(val_npz):
        print(f"[ERROR] Validation data not found: {val_npz}")
        sys.exit(1)

    train_ds = SequenceDataset(train_npz)
    val_ds = SequenceDataset(val_npz)

    # ------------------------------------------------------------------
    # 3. Build probe set
    # ------------------------------------------------------------------
    rng = np.random.RandomState(42)
    print(f"Building probe set: J={args.probe_size} ...")
    probe_x, probe_a, probe_indices = _build_probe_set(
        model, train_ds, args.probe_size, rng)
    print(f"  Probe x shape: {tuple(probe_x.shape)}, probe_a shape: {tuple(probe_a.shape)}")

    # ------------------------------------------------------------------
    # 4. Process validation frames
    # ------------------------------------------------------------------
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            collate_fn=collate_games)
    print(f"Validation set: {len(val_ds)} games, max_frames={args.max_frames}")

    s_list, a_list, v_list, context_list = [], [], [], []
    metadata = []
    frame_counter = [0]
    batch_counter = [0]

    model.eval()
    with torch.no_grad():
        for batch_data in tqdm(val_loader, desc="Extracting realizations"):
            _process_game(model, batch_data, probe_x, probe_a, device,
                          gamma_val, no_residual, args.max_frames,
                          frame_counter, metadata, context_list,
                          s_list, a_list, v_list, batch_counter)
            if args.max_frames is not None and frame_counter[0] >= args.max_frames:
                break

    n_frames = len(s_list)
    print(f"  Extracted realizations for {n_frames} frames")

    if n_frames == 0:
        print("[ERROR] No frames processed. Exiting.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 5. Stack and save
    # ------------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)

    s_arr = np.stack(s_list, axis=0)     # (T, J*K)
    a_arr = np.stack(a_list, axis=0)     # (T, R)
    v_arr = np.stack(v_list, axis=0)     # (T, J*K + R)
    z_arr = np.stack(context_list, axis=0)  # (T, H + M)

    np.save(os.path.join(args.output_dir, "semantic_realizations.npy"), s_arr)
    np.save(os.path.join(args.output_dir, "availability_realizations.npy"), a_arr)
    np.save(os.path.join(args.output_dir, "joint_realizations.npy"), v_arr)
    np.save(os.path.join(args.output_dir, "context_realizations.npy"), z_arr)

    # Probe indices
    with open(os.path.join(args.output_dir, "probe_indices.json"), "w") as f:
        json.dump(probe_indices, f, indent=2, default=float)

    # Metadata
    with open(os.path.join(args.output_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2, default=float)

    print(f"  Saved to {args.output_dir}")
    print(f"    semantic_realizations.npy   {s_arr.shape}")
    print(f"    availability_realizations.npy {a_arr.shape}")
    print(f"    joint_realizations.npy      {v_arr.shape}")
    print(f"    context_realizations.npy    {z_arr.shape}")
    print(f"    probe_indices.json          ({len(probe_indices)} probes)")
    print(f"    metadata.json               ({len(metadata)} entries)")


if __name__ == "__main__":
    main()
