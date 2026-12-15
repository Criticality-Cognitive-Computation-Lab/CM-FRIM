"""
Analyze rule recruitment dynamics from availability realizations.

Computes the effective number of rules R_eff(t) per frame and reports
distributional statistics (median, IQR, 5th/95th percentiles) overall
and per game.

Usage:
    python -m part5_exp.manifold.analyze_rule_recruitment \
        --realizations-dir outputs/experiments/exp_manifold/monkey \
        --output-dir outputs/experiments/exp_manifold/recruitment/monkey
"""

import argparse
import json
import os
import sys

import numpy as np


def effective_rules(alpha_t):
    """Compute effective number of rules from availability logits.

    R_eff = (sum_r sigmoid(alpha_{t,r}))^2 / sum_r sigmoid(alpha_{t,r})^2

    Using sigmoid(alpha) to get availability probabilities, then compute
    participation ratio.

    Args:
        alpha_t: 1-D array of logit(alpha) values (R,).

    Returns:
        R_eff: scalar effective number of rules.
    """
    a = 1.0 / (1.0 + np.exp(-alpha_t))   # sigmoid
    total = a.sum()
    if total <= 0.0:
        return 0.0
    return total ** 2 / (a ** 2).sum()


def main():
    parser = argparse.ArgumentParser(
        description="Analyze rule recruitment dynamics from availability realizations.")
    parser.add_argument("--realizations-dir", type=str, required=True,
                        help="Directory with availability_realizations.npy and metadata.json")
    parser.add_argument("--output-dir", type=str, default="outputs/experiments/exp_manifold/recruitment",
                        help="Output directory for recruitment results")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. Load availability realizations and metadata
    # ------------------------------------------------------------------
    avail_path = os.path.join(args.realizations_dir, "availability_realizations.npy")
    meta_path = os.path.join(args.realizations_dir, "metadata.json")

    for path in [avail_path, meta_path]:
        if not os.path.isfile(path):
            print(f"[ERROR] Required file not found: {path}")
            sys.exit(1)

    print(f"Loading realizations from {args.realizations_dir} ...")
    A = np.load(avail_path)              # (T, R)
    with open(meta_path, "r") as f:
        metadata = json.load(f)

    T, R = A.shape
    print(f"  Frames: {T}, Rules: {R}")

    if T < 2:
        print("[ERROR] Need at least 2 frames for analysis")
        sys.exit(1)

    # Extract game IDs from metadata
    game_ids = np.array([m["game_id"] for m in metadata], dtype=int)
    unique_games = sorted(np.unique(game_ids))

    # ------------------------------------------------------------------
    # 2. Compute R_eff per frame
    # ------------------------------------------------------------------
    print("Computing effective number of rules per frame ...")
    R_eff_per_frame = np.array([effective_rules(A[t]) for t in range(T)])

    # Overall distribution
    median_r = float(np.median(R_eff_per_frame))
    q25 = float(np.percentile(R_eff_per_frame, 25))
    q75 = float(np.percentile(R_eff_per_frame, 75))
    p5 = float(np.percentile(R_eff_per_frame, 5))
    p95 = float(np.percentile(R_eff_per_frame, 95))
    mean_r = float(R_eff_per_frame.mean())
    std_r = float(R_eff_per_frame.std())

    print(f"\n  Overall R_eff distribution:")
    print(f"    Mean:   {mean_r:.4f}")
    print(f"    Median: {median_r:.4f}")
    print(f"    IQR:    [{q25:.4f}, {q75:.4f}]")
    print(f"    5%–95%: [{p5:.4f}, {p95:.4f}]")
    print(f"    Std:    {std_r:.4f}")

    # ------------------------------------------------------------------
    # 3. Per-game distribution
    # ------------------------------------------------------------------
    print("\n  Per-game R_eff:")
    per_game_stats = {}
    for gid in unique_games:
        mask = game_ids == gid
        vals = R_eff_per_frame[mask]
        if len(vals) == 0:
            continue
        per_game_stats[int(gid)] = {
            "n_frames": int(len(vals)),
            "median": round(float(np.median(vals)), 4),
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std()), 4),
            "q25": round(float(np.percentile(vals, 25)), 4),
            "q75": round(float(np.percentile(vals, 75)), 4),
        }
        print(f"    Game {gid}: median={per_game_stats[int(gid)]['median']:.4f}  "
              f"n_frames={len(vals)}")

    # ------------------------------------------------------------------
    # 4. Save results
    # ------------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)

    # Per-frame CSV
    csv_path = os.path.join(args.output_dir, "effective_rules.csv")
    with open(csv_path, "w") as f:
        f.write("frame_idx,R_eff,game_id\n")
        for t in range(T):
            f.write(f"{t},{R_eff_per_frame[t]:.6f},{game_ids[t]}\n")
    print(f"\n  Saved per-frame R_eff to {csv_path}")

    # Summary JSON
    summary = {
        "n_frames": T,
        "n_rules": int(R),
        "overall": {
            "mean": round(mean_r, 4),
            "median": round(median_r, 4),
            "std": round(std_r, 4),
            "q25": round(q25, 4),
            "q75": round(q75, 4),
            "p5": round(p5, 4),
            "p95": round(p95, 4),
            "iqr": round(q75 - q25, 4),
        },
        "per_game": per_game_stats,
    }

    summary_path = os.path.join(args.output_dir, "recruitment_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"  Saved summary to {summary_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
