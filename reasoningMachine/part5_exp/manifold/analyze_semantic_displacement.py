"""
Analyze semantic displacement under context modulation.

Compares modulated (full model) semantics against fixed (gamma=0, no_residual=True)
semantics.  Computes:
  - D_sem(z_t) = mean_{j,k} |mu_k(x_j,a_j; z_t) - mu_k^{fixed}(x_j,a_j)|
  - Per-predicate threshold displacement D^c_{t,k}

Usage:
    python -m part5_exp.manifold.analyze_semantic_displacement \
        --checkpoint outputs/models/monkey/best.pt \
        --realizations-dir outputs/experiments/exp_manifold/monkey \
        --data-dir outputs/preprocessed/monkey \
        --output-dir outputs/experiments/exp_manifold/semantic_displacement/monkey
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

from part3_model.train import SequenceDataset, collate_games
from part5_exp.utils import load_model_and_config
from torch.utils.data import DataLoader


def _load_probes(model, train_ds, probe_indices, device):
    """Reconstruct probe_x tensors from probe_indices.

    Args:
        model: CMFRIM model (used for _build_x_t).
        train_ds: SequenceDataset for training data.
        probe_indices: list of (game_idx, frame_idx).
        device: torch device.

    Returns:
        probe_x: (J, A, d_x) tensor.
        probe_a: (J,) tensor of action labels.
    """
    probe_x_list, probe_a_list = [], []
    for g, f in probe_indices:
        game = train_ds[g]
        s_t = game["s_t"][f:f + 1]           # (1, d_s)
        f_t = game["f_t"][f:f + 1]           # (1, A, d_f)
        legal_t = game["legal_t"][f:f + 1]    # (1, A)
        x_t = model._build_x_t(s_t, f_t, legal_t)  # (1, A, d_x)
        probe_x_list.append(x_t)
        probe_a_list.append(int(game["label"][f].item()))

    probe_x = torch.cat(probe_x_list, dim=0).to(device)  # (J, A, d_x)
    probe_a = torch.tensor(probe_a_list, dtype=torch.long, device=device)
    return probe_x, probe_a


def _compute_feature_sigmas(train_ds, model, device):
    """Compute std of each predicate's input feature across the training set.

    For each predicate k, collects x_t[:, :, feature_map[k]] values across all
    frames and actions in the training set, then computes std.

    Returns:
        feature_sigmas: (K,) numpy array of std values.
    """
    all_vals = [[] for _ in range(model.config.K)]
    feature_indices = [p.feature_index for p in model.predicates.predicates]

    for game in train_ds:
        T = game["s_t"].shape[0]
        for t in range(T):
            s_t = game["s_t"][t:t + 1]          # (1, d_s)
            f_t = game["f_t"][t:t + 1]          # (1, A, d_f)
            legal_t = game["legal_t"][t:t + 1]   # (1, A)
            x_t = model._build_x_t(s_t, f_t, legal_t)  # (1, A, d_x)
            x_np = x_t.cpu().numpy()[0]           # (A, d_x)
            for k in range(model.config.K):
                idx = feature_indices[k]
                all_vals[k].extend(x_np[:, idx].tolist())

    sigmas = np.zeros(model.config.K, dtype=np.float64)
    for k in range(model.config.K):
        vals = np.array(all_vals[k])
        sigmas[k] = vals.std() if len(vals) > 1 else 1.0
    return sigmas


def main():
    parser = argparse.ArgumentParser(
        description="Analyze semantic displacement under context modulation.")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.pt)")
    parser.add_argument("--realizations-dir", type=str, required=True,
                        help="Directory with probe_indices.json and semantic realizations")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Directory containing train.npz and val.npz")
    parser.add_argument("--output-dir", type=str,
                        default="outputs/experiments/exp_manifold/semantic_displacement",
                        help="Output directory for displacement results")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device for computation (cuda or cpu)")
    parser.add_argument("--max-frames", type=int, default=2000,
                        help="Maximum number of validation frames to process")
    parser.add_argument("--eps", type=float, default=1e-8,
                        help="Epsilon for displacement normalisation")
    args = parser.parse_args()

    device = torch.device(args.device)

    # ------------------------------------------------------------------
    # 1. Validate inputs
    # ------------------------------------------------------------------
    if not os.path.isfile(args.checkpoint):
        print(f"[ERROR] Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    probe_idx_path = os.path.join(args.realizations_dir, "probe_indices.json")
    sem_path = os.path.join(args.realizations_dir, "semantic_realizations.npy")
    for p in [probe_idx_path, sem_path]:
        if not os.path.isfile(p):
            print(f"[ERROR] Required file not found: {p}")
            sys.exit(1)

    train_npz = os.path.join(args.data_dir, "train.npz")
    val_npz = os.path.join(args.data_dir, "val.npz")
    for p in [train_npz, val_npz]:
        if not os.path.isfile(p):
            print(f"[ERROR] Data file not found: {p}")
            sys.exit(1)

    # ------------------------------------------------------------------
    # 2. Load model (modulated)
    # ------------------------------------------------------------------
    print(f"Loading checkpoint: {args.checkpoint}")
    model, config = load_model_and_config(args.checkpoint, args.device)
    model.to(device)
    model.eval()
    # Get the modulated gamma value; checkpoint may have _gamma < 1.0 during annealing
    modulated_gamma = model._gamma if model._override_gamma is None else model._override_gamma
    print(f"  K={config.K}, R={config.R}, modulated gamma={modulated_gamma:.4f}")

    # ------------------------------------------------------------------
    # 3. Load data and build probes
    # ------------------------------------------------------------------
    train_ds = SequenceDataset(train_npz)
    val_ds = SequenceDataset(val_npz)

    with open(probe_idx_path, "r") as f:
        probe_indices = json.load(f)

    print(f"Building probe set ({len(probe_indices)} probes) ...")
    probe_x, probe_a = _load_probes(model, train_ds, probe_indices, device)
    J = probe_x.shape[0]
    K = config.K
    print(f"  probe_x: {tuple(probe_x.shape)}, probe_a: {tuple(probe_a.shape)}")

    # Precompute feature std for threshold displacement
    print("Computing feature sigmas for threshold displacement ...")
    feature_sigmas = _compute_feature_sigmas(train_ds, model, device)

    # Storage for base thresholds c_k^0
    c0_vals = np.array([p.c0.item() for p in model.predicates.predicates])  # (K,)

    # ------------------------------------------------------------------
    # 4. Compute fixed-semantics realizations (gamma=0, no_residual=True)
    # ------------------------------------------------------------------
    print("Computing fixed-semantics realizations ...")
    with torch.no_grad():
        pred_out_fixed = model.predicates(
            probe_x, h_t=None, m_t=None, gamma=0.0, no_residual=True)
        mu_fixed = pred_out_fixed["mu"]  # (J, K, A)
    mu_fixed_jk = mu_fixed[torch.arange(J, device=device), :, probe_a]  # (J, K)
    mu_fixed_flat = mu_fixed_jk.cpu().numpy()  # (J, K)

    # ------------------------------------------------------------------
    # 5. Iterate validation frames and compute displacement
    # ------------------------------------------------------------------
    print("Processing validation frames ...")
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            collate_fn=collate_games)

    displacement_rows = []        # for semantic_displacement_distribution.csv

    # Per-predicate accumulators for D^c
    # D^c_{t,k} = (c_{t,k} - c_k^0) / (sigma_{feature_k} + eps)
    Dc_per_predicate = {k: [] for k in range(K)}

    model.eval()
    frame_counter = 0
    batch_game_idx = 0

    with torch.no_grad():
        for batch_data in tqdm(val_loader, desc="Frames", leave=False):
            if args.max_frames is not None and frame_counter >= args.max_frames:
                break

            s_seq = batch_data["s_t"].to(device)
            f_seq = batch_data["f_t"].to(device)
            l_seq = batch_data["legal_t"].to(device)
            mask = batch_data["mask"].to(device)
            labels = batch_data["label"].to(device)

            B, T_max = s_seq.shape[0], s_seq.shape[1]
            model.reset_context()

            for t in range(T_max):
                if args.max_frames is not None and frame_counter >= args.max_frames:
                    break

                valid = mask[:, t].bool()
                if valid.sum() == 0:
                    continue

                # Forward pass (modulated)
                out = model(s_seq[:, t], f_seq[:, t], l_seq[:, t],
                            p_t=batch_data["p_t"][:, t].to(device)
                            if "p_t" in batch_data else None)

                h_t = out["h_t"][:1]       # (1, H)
                m_t = out["m_t"][:1]       # (1, M)

                # ---- Modulated mu for all probes under this context ----
                h_t_exp = h_t.expand(J, -1)
                m_t_exp = m_t.expand(J, -1)
                pred_out_mod = model.predicates(
                    probe_x, h_t=h_t_exp, m_t=m_t_exp,
                    gamma=modulated_gamma, no_residual=model._override_no_residual)
                mu_mod = pred_out_mod["mu"]  # (J, K, A)
                mu_mod_jk = mu_mod[torch.arange(J, device=device), :, probe_a]  # (J, K)
                mu_mod_np = mu_mod_jk.cpu().numpy()  # (J, K)

                # ---- D_sem: mean absolute difference ----
                diff = np.abs(mu_mod_np - mu_fixed_flat)  # (J, K)
                D_sem = float(diff.mean())

                # Per-predicate D_sem
                D_sem_per_pred = diff.mean(axis=0)  # (K,)

                # ---- Threshold displacement D^c ----
                # c_{t,k} from the mod_mlp output (already computed in pred_out_mod)
                # pred_out_mod also contains c_k and tau_k
                c_tk = pred_out_mod["c_k"].cpu().numpy()[0]  # (K,) modulated thresholds
                Dc_tk = (c_tk - c0_vals) / (feature_sigmas + args.eps)  # (K,)

                # Predicate displacement (tau-based)
                # D^tau_{t,k} = (tau_{t,k} - tau_k^0) / (tau_k^0 + eps)
                tau_tk = pred_out_mod["tau_k"].cpu().numpy()[0]  # (K,)
                # Base tau (unmodulated)
                tau0 = np.array([
                    (model.predicates.tau_min
                     + (model.predicates.tau_max - model.predicates.tau_min)
                     * torch.sigmoid(p.tau_raw).item())
                    for p in model.predicates.predicates
                ])  # (K,)
                Dtau_tk = (tau_tk - tau0) / (tau0 + args.eps)  # (K,)

                # ---- Store ----
                displacement_rows.append({
                    "frame_idx": frame_counter,
                    "D_sem": round(D_sem, 6),
                    "game_id": batch_game_idx,
                })

                for k in range(K):
                    Dc_per_predicate[k].append(Dc_tk[k])

                frame_counter += 1

            model.detach_context()
            batch_game_idx += 1

    n_frames = len(displacement_rows)
    if n_frames == 0:
        print("[ERROR] No frames processed. Exiting.")
        sys.exit(1)

    print(f"  Processed {n_frames} frames")

    # ------------------------------------------------------------------
    # 6. Compute per-predicate summary
    # ------------------------------------------------------------------
    # Re-run validation frames to collect per-predicate tau displacement D^tau
    print("  Re-processing for tau displacement ...")
    val_loader2 = DataLoader(val_ds, batch_size=1, shuffle=False,
                             collate_fn=collate_games)
    tau_accum = {k: [] for k in range(K)}
    frame_counter2 = 0

    with torch.no_grad():
        for batch_data in tqdm(val_loader2, desc="Tau displacement", leave=False):
            if args.max_frames is not None and frame_counter2 >= args.max_frames:
                break
            s_seq = batch_data["s_t"].to(device)
            f_seq = batch_data["f_t"].to(device)
            l_seq = batch_data["legal_t"].to(device)
            mask = batch_data["mask"].to(device)
            B, T_max = s_seq.shape[0], s_seq.shape[1]
            model.reset_context()

            for t in range(T_max):
                if args.max_frames is not None and frame_counter2 >= args.max_frames:
                    break
                valid = mask[:, t].bool()
                if valid.sum() == 0:
                    continue
                out = model(s_seq[:, t], f_seq[:, t], l_seq[:, t])
                tau_tk = out["tau_k"].cpu().numpy()[0]
                for k in range(K):
                    tau_accum[k].append(tau_tk[k])
                frame_counter2 += 1
            model.detach_context()

    tau0 = np.array([
        (model.predicates.tau_min
         + (model.predicates.tau_max - model.predicates.tau_min)
         * torch.sigmoid(p.tau_raw).item())
        for p in model.predicates.predicates
    ])

    pred_summary_rows = []
    for k in range(K):
        Dc_vals = np.array(Dc_per_predicate[k])
        Dc_median = float(np.median(Dc_vals)) if len(Dc_vals) > 0 else 0.0
        Dc_q25 = float(np.percentile(Dc_vals, 25)) if len(Dc_vals) > 0 else 0.0
        Dc_q75 = float(np.percentile(Dc_vals, 75)) if len(Dc_vals) > 0 else 0.0
        Dc_iqr = Dc_q75 - Dc_q25

        Dtau_arr = (np.array(tau_accum[k]) - tau0[k]) / (tau0[k] + args.eps)
        Dtau_median = float(np.median(Dtau_arr)) if len(Dtau_arr) > 0 else 0.0
        Dtau_iqr = float(np.percentile(Dtau_arr, 75) - np.percentile(Dtau_arr, 25)) if len(Dtau_arr) > 0 else 0.0

        pred_summary_rows.append({
            "predicate": k,
            "median_Dc": round(Dc_median, 6),
            "iqr_Dc": round(Dc_iqr, 6),
            "median_Dtau": round(Dtau_median, 6),
            "iqr_Dtau": round(Dtau_iqr, 6),
        })

    # ------------------------------------------------------------------
    # 7. Save results
    # ------------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)

    # Displacement by predicate CSV
    pred_csv = os.path.join(args.output_dir, "displacement_by_predicate.csv")
    with open(pred_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "predicate", "median_Dc", "iqr_Dc", "median_Dtau", "iqr_Dtau"])
        writer.writeheader()
        writer.writerows(pred_summary_rows)
    print(f"  Saved {pred_csv}")

    # Semantic displacement distribution CSV
    dist_csv = os.path.join(args.output_dir, "semantic_displacement_distribution.csv")
    with open(dist_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_idx", "D_sem", "game_id"])
        writer.writeheader()
        writer.writerows(displacement_rows)
    print(f"  Saved {dist_csv}")

    # Summary statistics
    D_sem_vals = np.array([r["D_sem"] for r in displacement_rows])
    summary = {
        "n_frames": n_frames,
        "D_sem_mean": float(D_sem_vals.mean()),
        "D_sem_median": float(np.median(D_sem_vals)),
        "D_sem_std": float(D_sem_vals.std()),
        "D_sem_q25": float(np.percentile(D_sem_vals, 25)),
        "D_sem_q75": float(np.percentile(D_sem_vals, 75)),
    }

    summary_path = os.path.join(args.output_dir, "displacement_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"  Saved {summary_path}")

    print(f"\n  D_sem: mean={summary['D_sem_mean']:.6f}, "
          f"median={summary['D_sem_median']:.6f}, std={summary['D_sem_std']:.6f}")
    print("Done.")


if __name__ == "__main__":
    main()
