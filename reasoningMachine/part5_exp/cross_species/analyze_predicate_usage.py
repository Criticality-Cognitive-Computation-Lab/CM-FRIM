"""
Cross-species predicate usage correlation analysis.

Computes Pearson r between monkey and human predicate usage vectors,
with game-level bootstrap CI and label-permutation test.

Usage:
    python -m part5_exp.cross_species.analyze_predicate_usage \
        --monkey-checkpoint outputs/models/monkey/best.pt \
        --human-checkpoint outputs/models/human/best.pt \
        --data-dir outputs/preprocessed \
        --output-dir outputs/experiments/exp_cross_species/predicate_permutation
"""

import os, sys, json, argparse
import numpy as np
import torch
from scipy.stats import pearsonr
from scipy.special import erfc


def load_rule_structure_csv(csv_path: str):
    """Load a rule_structure CSV produced by cross_species.compare_rules().

    The CSV has shape (R, K) with values in {-1, 0, +1}.

    Returns:
        B: (R, K) int numpy array.
        col_names: list of column (predicate) names.
    """
    import pandas as pd
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Rule structure CSV not found: {csv_path}")
    df = pd.read_csv(csv_path, index_col=0)
    col_names = list(df.columns)
    B = df.to_numpy(dtype=np.int8)
    return B, col_names


def compute_predicate_usage_vector(B: np.ndarray):
    """Compute predicate usage frequency vector from B matrix.

    For each predicate k, usage = fraction of rules using it (B[:, k] != 0).

    Returns:
        usage: (K,) float array.
    """
    return (B != 0).mean(axis=0).astype(float)


def bootstrap_pearson_r(usage_m, usage_h, n_iter=5000):
    """Game-level bootstrap of Pearson r confidence interval.

    Bootstraps over predicates (K dimensions) to estimate sampling
    distribution of the Pearson correlation between usage vectors.

    Returns:
        dict with point_estimate, ci_lower, ci_upper.
    """
    K = len(usage_m)
    rng = np.random.RandomState(42)
    sample_rs = np.zeros(n_iter)

    for i in range(n_iter):
        # Bootstrap resample predicate indices
        idx = rng.choice(K, size=K, replace=True)
        r, _ = pearsonr(usage_m[idx], usage_h[idx])
        sample_rs[i] = r

    ci_lower = float(np.percentile(sample_rs, 2.5))
    ci_upper = float(np.percentile(sample_rs, 97.5))
    point_estimate = float(np.mean(sample_rs))

    return {
        "point_estimate": round(point_estimate, 4),
        "ci_lower": round(ci_lower, 4),
        "ci_upper": round(ci_upper, 4),
        "n_iter": n_iter,
        "sample_rs": sample_rs.tolist(),
    }


def permutation_test(usage_m, usage_h, n_perm=100000):
    """Permutation test for Pearson r.

    Shuffles human predicate labels to compute null distribution of r.

    Returns:
        dict with null_mean, null_std, p_value, null_distribution.
    """
    K = len(usage_m)
    r_obs, _ = pearsonr(usage_m, usage_h)
    rng = np.random.RandomState(42)

    null_rs = np.zeros(n_perm)
    for i in range(n_perm):
        # Permute human usage vector (shuffle predicate labels)
        perm = rng.permutation(K)
        r_perm, _ = pearsonr(usage_m, usage_h[perm])
        null_rs[i] = r_perm

    # Two-tailed p-value
    p_value = (np.sum(np.abs(null_rs) >= np.abs(r_obs)) + 1) / (n_perm + 1)

    return {
        "observed_r": round(float(r_obs), 6),
        "null_mean": round(float(np.mean(null_rs)), 6),
        "null_std": round(float(np.std(null_rs)), 6),
        "p_value": round(float(p_value), 6),
        "n_perm": n_perm,
        "null_distribution": null_rs.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Cross-species predicate usage correlation analysis with "
                    "bootstrap CI and permutation test.")
    parser.add_argument("--monkey-checkpoint", type=str, required=True,
                        help="Monkey CM-FRIM checkpoint path")
    parser.add_argument("--human-checkpoint", type=str, required=True,
                        help="Human CM-FRIM checkpoint path")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Preprocessed data directory (parent of monkey/human subdirs)")
    parser.add_argument("--output-dir", type=str,
                        default="outputs/experiments/exp_cross_species/predicate_permutation",
                        help="Output directory")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Torch device (cuda / cpu)")
    parser.add_argument("--n-bootstrap", type=int, default=5000,
                        help="Number of bootstrap iterations")
    parser.add_argument("--n-perm", type=int, default=100000,
                        help="Number of permutation iterations")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    # ---- Locate rule structure CSV files ----
    # The cross_species experiment saves CSV files in outputs/experiments/exp_cross_species/
    exp_dir = "outputs/experiments/exp_cross_species"
    monkey_csv = os.path.join(exp_dir, "rule_structure_monkey.csv")
    human_csv = os.path.join(exp_dir, "rule_structure_human.csv")

    # Also try alternative locations
    if not os.path.exists(monkey_csv):
        alt = os.path.join(args.data_dir, "..", "experiments", "exp_cross_species",
                           "rule_structure_monkey.csv")
        if os.path.exists(alt):
            monkey_csv = os.path.normpath(alt)
        else:
            print(f"ERROR: rule_structure_monkey.csv not found.")
            print(f"  Tried: {monkey_csv}")
            print(f"  Tried: {alt}")
            print("  Run cross_species.run first to generate rule structure CSV files.")
            sys.exit(1)
    if not os.path.exists(human_csv):
        alt = os.path.join(args.data_dir, "..", "experiments", "exp_cross_species",
                           "rule_structure_human.csv")
        if os.path.exists(alt):
            human_csv = os.path.normpath(alt)
        else:
            print(f"ERROR: rule_structure_human.csv not found.")
            print(f"  Tried: {human_csv}")
            print(f"  Tried: {alt}")
            sys.exit(1)

    print(f"Loading monkey rule structure: {monkey_csv}")
    B_m, names_m = load_rule_structure_csv(monkey_csv)
    print(f"Loading human rule structure: {human_csv}")
    B_h, names_h = load_rule_structure_csv(human_csv)

    # Align predicate names if needed
    if names_m != names_h:
        print(f"WARNING: Predicate names differ between species.")
        print(f"  Monkey: {names_m}")
        print(f"  Human:  {names_h}")
        # Use common subset
        common = [n for n in names_m if n in names_h]
        if not common:
            print("ERROR: No common predicate names between species.")
            sys.exit(1)
        m_idx = [names_m.index(n) for n in common]
        h_idx = [names_h.index(n) for n in common]
        B_m = B_m[:, m_idx]
        B_h = B_h[:, h_idx]
        print(f"  Using {len(common)} common predicates.")
    else:
        common = names_m

    print(f"Monkey: {B_m.shape[0]} rules, {B_m.shape[1]} predicates")
    print(f"Human:  {B_h.shape[0]} rules, {B_h.shape[1]} predicates")

    # ---- Compute usage vectors ----
    usage_m = compute_predicate_usage_vector(B_m)
    usage_h = compute_predicate_usage_vector(B_h)

    # Print per-predicate usage
    print("\nPer-predicate usage comparison:")
    print(f"  {'Predicate':<25s} {'Monkey usage':<15s} {'Human usage':<15s}")
    print("  " + "-" * 55)
    for k, name in enumerate(common):
        print(f"  {name:<25s} {usage_m[k]:<15.4f} {usage_h[k]:<15.4f}")

    # ---- Bootstrap CI ----
    print(f"\nBootstrap CI ({args.n_bootstrap} iterations) ...")
    bootstrap_results = bootstrap_pearson_r(usage_m, usage_h, n_iter=args.n_bootstrap)
    print(f"  Point estimate: {bootstrap_results['point_estimate']:.4f}")
    print(f"  95% CI: [{bootstrap_results['ci_lower']:.4f}, {bootstrap_results['ci_upper']:.4f}]")

    # ---- Permutation test ----
    print(f"\nPermutation test ({args.n_perm} iterations) ...")
    perm_results = permutation_test(usage_m, usage_h, n_perm=args.n_perm)
    print(f"  Observed r: {perm_results['observed_r']:.6f}")
    print(f"  Null mean: {perm_results['null_mean']:.6f} +/- {perm_results['null_std']:.6f}")
    print(f"  p-value: {perm_results['p_value']:.6f}")

    # ---- Save results ----
    from part5_exp.utils import save_json

    # Save null distribution separately (large array)
    null_dist_path = os.path.join(args.output_dir, "null_distribution.json")
    with open(null_dist_path, "w") as f:
        json.dump({
            "null_distribution": perm_results["null_distribution"],
            "observed_r": perm_results["observed_r"],
            "n_perm": perm_results["n_perm"],
        }, f, indent=2)
    print(f"\n  [SAVED] {null_dist_path}")

    # Save bootstrap CI
    ci_path = os.path.join(args.output_dir, "bootstrap_ci.json")
    with open(ci_path, "w") as f:
        json.dump({
            "point_estimate": bootstrap_results["point_estimate"],
            "ci_lower": bootstrap_results["ci_lower"],
            "ci_upper": bootstrap_results["ci_upper"],
            "p_value": perm_results["p_value"],
            "n_bootstrap": args.n_bootstrap,
            "n_perm": args.n_perm,
            "observed_r": perm_results["observed_r"],
        }, f, indent=2)
    print(f"  [SAVED] {ci_path}")

    # Also save per-predicate usage data
    usage_data = {
        "predicates": common,
        "monkey_usage": [round(float(u), 6) for u in usage_m],
        "human_usage": [round(float(u), 6) for u in usage_h],
    }
    usage_path = os.path.join(args.output_dir, "predicate_usage.json")
    with open(usage_path, "w") as f:
        json.dump(usage_data, f, indent=2, default=float)
    print(f"  [SAVED] {usage_path}")

    print(f"\nDone. Results in {args.output_dir}")


if __name__ == "__main__":
    main()
