"""
Random pruning baseline: evaluate CM-FRIM with randomly selected active rules.

For each R in [128, 64, 32, 16, 8], randomly select R active rules (n_random times),
evaluate on the test set with fixed lapse, and record NLL values.

Usage:
    python -m part5_exp.pruning.evaluate_random_pruning \
        --checkpoint outputs/models/monkey/best.pt \
        --data-dir outputs/preprocessed/monkey \
        --device cuda \
        --n-random 100 \
        --output-dir outputs/experiments/exp_pruning/noisy_or/monkey
"""

import os, sys, json, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader


def evaluate_model(model, dataloader, device):
    """Evaluate NLL on a dataloader. Returns NLL (float)."""
    import torch.nn.functional as F
    from part3_model.model import CMFRIM

    model.eval()
    total_nll, total_frames = 0.0, 0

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
                total_frames += valid.sum().item()

            model.detach_context()

    return total_nll / max(total_frames, 1)


def main():
    parser = argparse.ArgumentParser(
        description="Random pruning baseline for CM-FRIM: evaluate with randomly "
                    "selected active rules.")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="CM-FRIM checkpoint path")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Preprocessed data directory containing test.npz")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Torch device (cuda / cpu)")
    parser.add_argument("--n-random", type=int, default=100,
                        help="Number of random subsamples per R level")
    parser.add_argument("--output-dir", type=str,
                        default="outputs/experiments/exp_pruning/noisy_or/monkey",
                        help="Output directory")
    parser.add_argument("--R-values", type=str, default="128,64,32,16,8",
                        help="Comma-separated list of R values to evaluate")
    parser.add_argument("--seq-length", type=int, default=64,
                        help="TBPTT sequence length")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Evaluation batch size")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    args = parser.parse_args()

    R_values = [int(x) for x in args.R_values.split(",")]
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- Load model ----
    print("Loading CM-FRIM checkpoint ...")
    from part5_exp.utils import load_model_and_config
    model, config = load_model_and_config(args.checkpoint, args.device)
    full_R = model.rules.R
    print(f"  Full R={full_R}")

    # ---- Load data ----
    from part3_model.train import SequenceDataset, collate_games
    test_path = os.path.join(args.data_dir, "test.npz")
    if not os.path.exists(test_path):
        print(f"ERROR: test.npz not found: {test_path}")
        sys.exit(1)

    test_ds = SequenceDataset(test_path, seq_length=args.seq_length)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, collate_fn=collate_games)

    # ---- Evaluate full model once as reference ----
    print("\nFull model evaluation ...")
    model.set_active_rules(list(range(full_R)))
    nll_full = evaluate_model(model, test_loader, device)
    print(f"  Full model NLL={nll_full:.4f}")

    # ---- Random pruning ----
    # Results array: (n_R_levels, n_random)
    R_vals_filtered = [r for r in R_values if 0 < r < full_R]
    n_levels = len(R_vals_filtered)
    all_nll = np.full((n_levels, args.n_random), np.nan)

    print(f"\nRandom pruning evaluation ({args.n_random} iterations per R level):")
    for ri, R_target in enumerate(R_vals_filtered):
        print(f"  R={R_target} ...")
        for it in range(args.n_random):
            # Randomly select R_target indices without replacement
            active = list(np.random.choice(full_R, size=R_target, replace=False))
            model.set_active_rules(active)
            nll = evaluate_model(model, test_loader, device)
            all_nll[ri, it] = nll

        median_nll = np.nanmedian(all_nll[ri])
        delta_median = median_nll - nll_full
        print(f"    median NLL={median_nll:.4f}  delta={delta_median:+.4f}")

    # ---- Restore full mask ----
    model.set_active_rules(list(range(full_R)))

    # ---- Save results ----
    np.save(os.path.join(args.output_dir, "random_pruning_results.npy"), all_nll)

    # Summary JSON
    summary = {}
    for ri, R_target in enumerate(R_vals_filtered):
        vals = all_nll[ri][~np.isnan(all_nll[ri])]
        if len(vals) > 0:
            summary[str(R_target)] = {
                "R": R_target,
                "n_iter": int(len(vals)),
                "median_nll": round(float(np.median(vals)), 6),
                "mean_nll": round(float(np.mean(vals)), 6),
                "std_nll": round(float(np.std(vals)), 6),
                "p5_nll": round(float(np.percentile(vals, 5)), 6),
                "p95_nll": round(float(np.percentile(vals, 95)), 6),
                "min_nll": round(float(np.min(vals)), 6),
                "max_nll": round(float(np.max(vals)), 6),
                "delta_median": round(float(np.median(vals) - nll_full), 6),
            }
    summary["full_model_nll"] = round(nll_full, 6)
    summary["n_random"] = args.n_random

    from part5_exp.utils import save_json
    save_json(summary, args.output_dir, "random_pruning_summary.json")

    print(f"\nResults saved to {args.output_dir}")
    print("  random_pruning_results.npy")
    print("  random_pruning_summary.json")


if __name__ == "__main__":
    main()
