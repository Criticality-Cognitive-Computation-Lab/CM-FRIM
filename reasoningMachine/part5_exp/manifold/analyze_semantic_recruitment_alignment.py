"""
Analyze semantic-recruitment alignment via linear CKA (Centered Kernel Alignment).

Computes linear CKA between the semantic realization matrix S (T, J*K) and the
availability realization matrix A (T, R). Reports point estimate with game-level
bootstrap confidence intervals.

Usage:
    python -m part5_exp.manifold.analyze_semantic_recruitment_alignment \
        --realizations-dir outputs/experiments/exp_manifold/monkey \
        --output-dir outputs/experiments/exp_manifold/cka/monkey
"""

import argparse
import json
import os
import sys

import numpy as np
from tqdm import tqdm


def linear_cka(S, A):
    """Compute linear Centered Kernel Alignment between two matrices.

    Linear CKA = ||S^T A||_F^2 / (||S^T S||_F * ||A^T A||_F)

    where S (T, d1) and A (T, d2) are centered column-wise.

    Args:
        S: (T, d1) matrix, already centered.
        A: (T, d2) matrix, already centered.

    Returns:
        cka: scalar in [0, 1].
    """
    # HSIC(S, S) = ||S^T S||_F^2
    # HSIC(A, A) = ||A^T A||_F^2
    # HSIC(S, A) = ||S^T A||_F^2

    STS = S.T @ S                         # (d1, d1)
    ATA = A.T @ A                         # (d2, d2)
    STA = S.T @ A                         # (d1, d2)

    hsic_ss = np.sum(STS ** 2)            # Frobenius norm squared
    hsic_aa = np.sum(ATA ** 2)
    hsic_sa = np.sum(STA ** 2)

    denom = np.sqrt(hsic_ss * hsic_aa)
    if denom <= 0.0:
        return 0.0
    return hsic_sa / denom


def bootstrap_cka(S, A, game_ids, n_iter=5000, rng=None):
    """Bootstrap CKA at game level.

    Resamples games with replacement, computes CKA on the sampled game frames.

    Args:
        S: (T, d1) semantic matrix.
        A: (T, d2) availability matrix.
        game_ids: (T,) array of game IDs for each frame.
        n_iter: number of bootstrap iterations.
        rng: numpy RandomState.

    Returns:
        point_estimate: CKA on original data.
        ci_lower: 2.5th percentile of bootstrap distribution.
        ci_upper: 97.5th percentile of bootstrap distribution.
        bootstrap_samples: list of n_iter CKA values.
    """
    if rng is None:
        rng = np.random.RandomState(42)

    unique_games = np.unique(game_ids)
    n_games = len(unique_games)

    # Centre the full matrices once
    S_cen = S - S.mean(axis=0, keepdims=True)
    A_cen = A - A.mean(axis=0, keepdims=True)

    # Point estimate
    point_estimate = linear_cka(S_cen, A_cen)

    # Bootstrap resample at game level
    bootstrap_samples = []
    for _ in tqdm(range(n_iter), desc="Bootstrap"):
        sampled_games = rng.choice(unique_games, size=n_games, replace=True)
        # Collect all frames from sampled games
        indices = np.isin(game_ids, sampled_games)
        if indices.sum() < 2:
            bootstrap_samples.append(0.0)
            continue
        S_boot = S_cen[indices]
        A_boot = A_cen[indices]
        cka_val = linear_cka(S_boot, A_boot)
        bootstrap_samples.append(cka_val)

    bootstrap_samples = np.array(bootstrap_samples)
    ci_lower = float(np.percentile(bootstrap_samples, 2.5))
    ci_upper = float(np.percentile(bootstrap_samples, 97.5))

    return point_estimate, ci_lower, ci_upper, bootstrap_samples


def main():
    parser = argparse.ArgumentParser(
        description="Analyze semantic-recruitment alignment via linear CKA.")
    parser.add_argument("--realizations-dir", type=str, required=True,
                        help="Directory with semantic and availability .npy files")
    parser.add_argument("--output-dir", type=str, default="outputs/experiments/exp_manifold/cka",
                        help="Output directory for CKA results")
    parser.add_argument("--n-iter", type=int, default=5000,
                        help="Number of bootstrap iterations")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. Load semantic and availability realizations
    # ------------------------------------------------------------------
    sem_path = os.path.join(args.realizations_dir, "semantic_realizations.npy")
    avail_path = os.path.join(args.realizations_dir, "availability_realizations.npy")
    meta_path = os.path.join(args.realizations_dir, "metadata.json")

    for path in [sem_path, avail_path, meta_path]:
        if not os.path.isfile(path):
            print(f"[ERROR] Required file not found: {path}")
            sys.exit(1)

    print(f"Loading realizations from {args.realizations_dir} ...")
    S = np.load(sem_path)     # (T, J*K)
    A = np.load(avail_path)   # (T, R)

    with open(meta_path, "r") as f:
        metadata = json.load(f)

    T = S.shape[0]
    if T != A.shape[0]:
        print(f"[ERROR] Mismatched frame count: S={T}, A={A.shape[0]}")
        sys.exit(1)
    if T < 2:
        print("[ERROR] Need at least 2 frames for analysis")
        sys.exit(1)

    # Extract game IDs from metadata
    game_ids = np.array([m["game_id"] for m in metadata], dtype=int)

    print(f"  Frames: {T}")
    print(f"  Semantic realisation:    {S.shape}")
    print(f"  Availability realisation: {A.shape}")
    print(f"  Unique games: {len(np.unique(game_ids))}")

    # ------------------------------------------------------------------
    # 2. Compute linear CKA with game-level bootstrap
    # ------------------------------------------------------------------
    print(f"\nComputing linear CKA (n_iter={args.n_iter}) ...")
    rng = np.random.RandomState(42)
    point_est, ci_low, ci_high, boot_samples = bootstrap_cka(
        S, A, game_ids, n_iter=args.n_iter, rng=rng)

    print(f"  CKA point estimate: {point_est:.6f}")
    print(f"  95% CI: [{ci_low:.6f}, {ci_high:.6f}]")

    # ------------------------------------------------------------------
    # 3. Save results
    # ------------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)

    result = {
        "cka_point_estimate": round(point_est, 6),
        "ci_lower_95": round(ci_low, 6),
        "ci_upper_95": round(ci_high, 6),
        "n_iter": args.n_iter,
        "n_frames": T,
        "n_games": int(len(np.unique(game_ids))),
        "semantic_dim": int(S.shape[1]),
        "availability_dim": int(A.shape[1]),
        "bootstrap_samples": [round(v, 6) for v in boot_samples.tolist()],
    }

    out_path = os.path.join(args.output_dir, "cka_results.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=float)
    print(f"\n  Saved CKA results to {out_path}")

    # Also save a compact summary
    summary = {
        "cka": round(point_est, 6),
        "ci_95": [round(ci_low, 6), round(ci_high, 6)],
    }
    summary_path = os.path.join(args.output_dir, "cka_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"  Saved summary to {summary_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
