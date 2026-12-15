"""
Evaluate CM-FRIM at decreasing rule counts by ranking rules via existing pruning stats,
with both fixed-lapse and recalibrated-lapse evaluation.

Usage:
    python -m part5_exp.pruning.evaluate_pruning \
        --checkpoint outputs/models/monkey/best.pt \
        --data-dir outputs/preprocessed/monkey \
        --device cuda \
        --output-dir outputs/experiments/exp_pruning/noisy_or/monkey
"""

import os, sys, json, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader


def load_pruning_stats(stats_path: str):
    """Load existing pruning stats JSON for rule contribution ranking.

    Expected format (from pruning pipeline):
      {
        "rule_contributions": [
          {"rule_id": 0, "composite_score": 1.23, ...},
          ...
        ]
      }
    """
    if not os.path.exists(stats_path):
        raise FileNotFoundError(f"Pruning stats not found: {stats_path}")
    with open(stats_path) as f:
        data = json.load(f)
    ranking = data.get("rule_contributions", data.get("pruned_rules", None))
    if ranking is None:
        # Try top-level keys if the above don't exist
        raise ValueError(
            f"Unrecognised pruning stats format in {stats_path}. "
            f"Expected keys: 'rule_contributions' or 'pruned_rules'."
        )
    # Sort by composite score descending (highest contribution first)
    if isinstance(ranking, dict):
        # dict of rule_id -> stats
        items = [(int(rid), stats.get("composite_score", stats.get("delta_nll", 0.0)))
                 for rid, stats in ranking.items()]
    else:
        # list of dicts
        items = [(r.get("rule_id"), r.get("composite_score",
                  r.get("delta_nll", 0.0))) for r in ranking]
    items.sort(key=lambda x: -x[1])
    return [idx for idx, _ in items]


def evaluate_model(model, dataloader, device, lapse_override=None):
    """Evaluate NLL and accuracy on a dataloader.

    Args:
        model: CMFRIM instance in eval mode.
        dataloader: DataLoader yielding batches with "s_t", "f_t", "legal_t",
                    "label", "mask".
        device: torch device.
        lapse_override: If set, temporarily override model.lambda_lapse.

    Returns:
        (nll, accuracy) as floats.
    """
    import torch.nn.functional as F
    from part3_model.model import CMFRIM

    old_lapse = model.lambda_lapse
    if lapse_override is not None:
        model.lambda_lapse = lapse_override

    model.eval()
    total_nll, total_acc, total_frames = 0.0, 0.0, 0

    with torch.no_grad():
        for batch in dataloader:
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
                pi_c = out["pi"][valid].clamp_min(1e-8)
                total_nll += -pi_c[torch.arange(valid.sum(), device=device),
                                   labels[valid, t]].log().sum().item()
                total_acc += (out["pi"][valid].argmax(-1) == labels[valid, t]
                             ).float().sum().item()
                total_frames += valid.sum().item()

            model.detach_context()

    if lapse_override is not None:
        model.lambda_lapse = old_lapse

    nll = total_nll / max(total_frames, 1)
    acc = total_acc / max(total_frames, 1)
    return nll, acc


def grid_search_lapse(model, val_loader, device, n_vals=50):
    """Grid-search lapse rate on validation set to minimize NLL.

    Sweeps lambda_lapse in [0.0, 0.5] linearly with n_vals steps.

    Returns:
        (best_lapse, best_nll) as floats.
    """
    lapse_candidates = np.linspace(0.0, 0.5, n_vals)
    best_lapse, best_nll = 0.0, float("inf")
    for lapse in lapse_candidates:
        nll, _ = evaluate_model(model, val_loader, device, lapse_override=lapse)
        if nll < best_nll:
            best_nll = nll
            best_lapse = float(lapse)
    return best_lapse, best_nll


def count_struct_penalty(model):
    """Count the structural complexity C_struct = number of active predicates across rules."""
    _, z_hard = model.rules.get_all_hard_gates()
    return int(z_hard.sum().item())


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate CM-FRIM at decreasing rule counts using existing pruning stats ranking.")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="CM-FRIM checkpoint path (e.g. outputs/models/monkey/best.pt)")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Preprocessed data directory containing train/val/test.npz")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Torch device (cuda / cpu)")
    parser.add_argument("--output-dir", type=str, default="outputs/experiments/exp_pruning/noisy_or/monkey",
                        help="Output directory for results")
    parser.add_argument("--R-values", type=str, default="128,64,32,16,8,0",
                        help="Comma-separated list of R values to evaluate")
    parser.add_argument("--lapse-grid-n", type=int, default=50,
                        help="Number of lapse candidates for grid search")
    parser.add_argument("--seq-length", type=int, default=64,
                        help="TBPTT sequence length")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Evaluation batch size")
    args = parser.parse_args()

    R_values = [int(x) for x in args.R_values.split(",")]
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    # ---- Load model ----
    print("Loading CM-FRIM checkpoint ...")
    from part5_exp.utils import load_model_and_config
    model, config = load_model_and_config(args.checkpoint, args.device)
    full_R = config.R
    print(f"  Full R={full_R}")

    # ---- Load pruning stats for rule ranking ----
    species = os.path.basename(os.path.dirname(args.checkpoint))
    stats_path = os.path.join(args.data_dir.replace("preprocessed", "models"),
                              f"{species}/pruned/pruning_stats.json")
    # Also try relative to output models directory
    if not os.path.exists(stats_path):
        alt_path = os.path.join(
            os.path.dirname(os.path.dirname(args.checkpoint)),
            "pruned", "pruning_stats.json")
        if os.path.exists(alt_path):
            stats_path = alt_path
        else:
            print(f"WARNING: pruning stats not found at {stats_path} or {alt_path}")
            print("  Falling back to rule order (using first N rules).")
            contribution_ranking = list(range(full_R))
    else:
        contribution_ranking = load_pruning_stats(stats_path)
        print(f"  Loaded pruning stats: {len(contribution_ranking)} rules ranked")

    # Ensure ranking covers all rules
    if len(contribution_ranking) < full_R:
        missing = [i for i in range(full_R) if i not in contribution_ranking]
        contribution_ranking.extend(missing)
    contribution_ranking = contribution_ranking[:full_R]

    # ---- Load data ----
    from part3_model.train import SequenceDataset, collate_games

    test_path = os.path.join(args.data_dir, "test.npz")
    if not os.path.exists(test_path):
        print(f"ERROR: test.npz not found: {test_path}")
        sys.exit(1)
    val_path = os.path.join(args.data_dir, "val.npz")
    if not os.path.exists(val_path):
        print(f"ERROR: val.npz not found: {val_path}")
        sys.exit(1)

    test_ds = SequenceDataset(test_path, seq_length=args.seq_length)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, collate_fn=collate_games)

    val_ds = SequenceDataset(val_path, seq_length=args.seq_length)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, collate_fn=collate_games)

    # ---- Full model reference ----
    print("\n=== Full model (test) ===")
    nll_full, acc_full = evaluate_model(model, test_loader, device)
    print(f"  NLL={nll_full:.4f}  Acc={acc_full:.4f}")

    # ---- Per-R evaluation ----
    per_r_metrics = []
    test_curve_fixed = []
    test_curve_recalibrated = []

    for R_target in R_values:
        print(f"\n=== R={R_target} ===")
        if R_target == full_R:
            # Full model already evaluated
            active = list(range(full_R))
        elif R_target == 0:
            active = []
        else:
            active = contribution_ranking[:R_target]

        model.set_active_rules(active)
        R_active = len(active)

        # Fixed lapse evaluation
        nll_test, acc_test = evaluate_model(model, test_loader, device)
        delta_nll = nll_test - nll_full
        C_struct = count_struct_penalty(model) if R_target > 0 else 0

        print(f"  Fixed lapse:     NLL={nll_test:.4f}  delta={delta_nll:+.4f}  "
              f"Acc={acc_test:.4f}  C_struct={C_struct}  R_active={R_active}")

        test_curve_fixed.append({
            "R": R_target, "R_active": R_active,
            "nll": round(nll_test, 6), "delta_nll": round(delta_nll, 6),
            "accuracy": round(acc_test, 4), "C_struct": C_struct,
            "lapse": round(model.lambda_lapse, 6),
        })

        # Recalibrated lapse evaluation
        if R_target > 0:
            best_lapse, val_nll = grid_search_lapse(model, val_loader, device,
                                                    n_vals=args.lapse_grid_n)
        else:
            best_lapse, val_nll = model.lambda_lapse, nll_test

        nll_test_r, acc_test_r = evaluate_model(model, test_loader, device,
                                                 lapse_override=best_lapse)
        delta_nll_r = nll_test_r - nll_full

        print(f"  Recalibrated:    NLL={nll_test_r:.4f}  delta={delta_nll_r:+.4f}  "
              f"Acc={acc_test_r:.4f}  lapse={best_lapse:.4f}")

        test_curve_recalibrated.append({
            "R": R_target, "R_active": R_active,
            "nll": round(nll_test_r, 6), "delta_nll": round(delta_nll_r, 6),
            "accuracy": round(acc_test_r, 4), "C_struct": C_struct,
            "lapse": round(best_lapse, 6),
        })

        per_r_metrics.append({
            "R": R_target,
            "nll": round(nll_test_r, 6),
            "delta_nll": round(delta_nll_r, 6),
            "accuracy": round(acc_test_r, 4),
            "C_struct": C_struct,
            "R_active": R_active,
            "lapse": round(best_lapse, 6),
        })

    # ---- Restore full mask ----
    model.set_active_rules(list(range(full_R)))

    # ---- Save results ----
    from part5_exp.utils import save_json, save_csv
    import pandas as pd

    save_json({"per_R_metrics": per_r_metrics}, args.output_dir, "per_R_metrics.json")
    save_csv(pd.DataFrame(test_curve_fixed), args.output_dir, "test_curve_fixed_lapse.csv")
    save_csv(pd.DataFrame(test_curve_recalibrated), args.output_dir,
             "test_curve_recalibrated.csv")

    print(f"\nResults saved to {args.output_dir}")
    print("  per_R_metrics.json")
    print("  test_curve_fixed_lapse.csv")
    print("  test_curve_recalibrated.csv")


if __name__ == "__main__":
    main()
