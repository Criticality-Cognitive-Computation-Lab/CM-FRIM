"""
Cross-species rule similarity analysis.

Computes within-monkey, within-human, and cross-dataset pairwise cosine
similarity distributions, and nearest-neighbour similarity for each rule.

Usage:
    python -m part5_exp.cross_species.analyze_rule_similarity \
        --monkey-checkpoint outputs/models/monkey/best.pt \
        --human-checkpoint outputs/models/human/best.pt \
        --output-dir outputs/experiments/exp_cross_species/rule_similarity
"""

import os, sys, json, argparse
import numpy as np
import torch
import pandas as pd


def load_rule_structure_csv(csv_path: str):
    """Load a rule_structure CSV of shape (R, K) with values in {-1, 0, +1}.

    Returns:
        B: (R, K) int numpy array.
        col_names: list of column (predicate) names.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Rule structure CSV not found: {csv_path}")
    df = pd.read_csv(csv_path, index_col=0)
    col_names = list(df.columns)
    B = df.to_numpy(dtype=np.int8)
    return B, col_names


def compute_pairwise_cosine(B: np.ndarray):
    """Compute pairwise cosine similarity matrix for rule vectors.

    B: (R, K) array with values in {-1, 0, +1}.

    Returns:
        sim: (R, R) upper-triangular array of cosine similarities
             (diagonal and lower triangle are zero).
        nonzero_pairs: 1D array of sim values for i != j.
    """
    R = B.shape[0]
    # Normalise each row to unit length
    norms = np.linalg.norm(B, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)  # avoid div-by-zero
    B_norm = B.astype(float) / norms
    sim = B_norm @ B_norm.T  # (R, R)

    # Extract upper triangle (exclude diagonal)
    iu = np.triu_indices(R, k=1)
    nonzero_pairs = sim[iu]
    return sim, nonzero_pairs


def compute_cross_cosine(B_m: np.ndarray, B_h: np.ndarray):
    """Compute cross-species pairwise cosine similarity matrix.

    B_m: (R_m, K) monkey rule vectors.
    B_h: (R_h, K) human rule vectors.

    Returns:
        sim: (R_m, R_h) array of cosine similarities.
        all_pairs: 1D array of all R_m * R_h similarity values.
    """
    norms_m = np.linalg.norm(B_m, axis=1, keepdims=True)
    norms_m = np.where(norms_m > 0, norms_m, 1.0)
    norms_h = np.linalg.norm(B_h, axis=1, keepdims=True)
    norms_h = np.where(norms_h > 0, norms_h, 1.0)

    B_m_norm = B_m.astype(float) / norms_m
    B_h_norm = B_h.astype(float) / norms_h
    sim = B_m_norm @ B_h_norm.T  # (R_m, R_h)
    return sim, sim.flatten()


def compute_nearest_neighbour(sim_matrix: np.ndarray, axis: int = 1):
    """For each row in sim_matrix, find the maximum similarity (nearest neighbour).

    Args:
        sim_matrix: (R_a, R_b) similarity matrix.
        axis: 1 = nearest neighbour in columns for each row (default).
              0 = nearest neighbour in rows for each column.

    Returns:
        max_sim: (R_a,) array of maximum similarity values.
        max_idx: (R_a,) array of indices achieving max similarity.
    """
    max_sim = np.max(sim_matrix, axis=axis)
    max_idx = np.argmax(sim_matrix, axis=axis)
    return max_sim, max_idx


def main():
    parser = argparse.ArgumentParser(
        description="Cross-species rule similarity analysis: within- and cross-dataset "
                    "pairwise cosine similarity distributions.")
    parser.add_argument("--monkey-checkpoint", type=str, required=True,
                        help="Monkey CM-FRIM checkpoint path")
    parser.add_argument("--human-checkpoint", type=str, required=True,
                        help="Human CM-FRIM checkpoint path")
    parser.add_argument("--output-dir", type=str,
                        default="outputs/experiments/exp_cross_species/rule_similarity",
                        help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Locate rule structure CSV files ----
    exp_dir = "outputs/experiments/exp_cross_species"
    monkey_csv = os.path.join(exp_dir, "rule_structure_monkey.csv")
    human_csv = os.path.join(exp_dir, "rule_structure_human.csv")

    # Also try relative to parent
    for path in [monkey_csv, human_csv]:
        if not os.path.exists(path):
            # Check if we can find it relative to script location
            alt = os.path.join(
                os.path.dirname(__file__), "..", "..", "..",
                "outputs", "experiments", "exp_cross_species",
                os.path.basename(path))
            alt = os.path.normpath(alt)
            if os.path.exists(alt):
                if "monkey" in path:
                    monkey_csv = alt
                else:
                    human_csv = alt

    if not os.path.exists(monkey_csv):
        print(f"ERROR: {monkey_csv} not found.")
        print("  Run cross_species.run first to generate rule structure CSV files.")
        sys.exit(1)
    if not os.path.exists(human_csv):
        print(f"ERROR: {human_csv} not found.")
        sys.exit(1)

    print(f"Loading monkey: {monkey_csv}")
    B_m, names_m = load_rule_structure_csv(monkey_csv)
    print(f"Loading human:  {human_csv}")
    B_h, names_h = load_rule_structure_csv(human_csv)

    # Align predicate dimensions
    if len(names_m) != len(names_h):
        K = min(len(names_m), len(names_h))
        print(f"WARNING: Different K values. Truncating to {K}.")
        B_m = B_m[:, :K]
        B_h = B_h[:, :K]
    elif names_m != names_h:
        print(f"WARNING: Predicate names differ between species. "
              f"Proceeding with column index alignment.")
        K = len(names_m)
    else:
        K = len(names_m)

    print(f"Monkey: {B_m.shape[0]} rules x {K} predicates")
    print(f"Human:  {B_h.shape[0]} rules x {K} predicates")

    # ---- Within-monkey pairwise similarity ----
    print("\nComputing within-monkey pairwise cosine similarity ...")
    sim_mm, pairs_mm = compute_pairwise_cosine(B_m)
    print(f"  {len(pairs_mm)} pairs, mean={pairs_mm.mean():.4f} "
          f"std={pairs_mm.std():.4f}")

    # ---- Within-human pairwise similarity ----
    print("Computing within-human pairwise cosine similarity ...")
    sim_hh, pairs_hh = compute_pairwise_cosine(B_h)
    print(f"  {len(pairs_hh)} pairs, mean={pairs_hh.mean():.4f} "
          f"std={pairs_hh.std():.4f}")

    # ---- Cross-dataset similarity ----
    print("Computing cross-dataset pairwise cosine similarity ...")
    sim_mh, pairs_mh = compute_cross_cosine(B_m, B_h)
    print(f"  {len(pairs_mh)} pairs, mean={pairs_mh.mean():.4f} "
          f"std={pairs_mh.std():.4f}")

    # ---- Nearest-neighbour ----
    print("\nComputing nearest-neighbour similarity ...")
    # For each monkey rule, its nearest neighbour among human rules
    nn_m_to_h, nn_m_idx = compute_nearest_neighbour(sim_mh, axis=1)
    # For each human rule, its nearest neighbour among monkey rules
    nn_h_to_m, nn_h_idx = compute_nearest_neighbour(sim_mh, axis=0)

    print(f"  Monkey->Human NN: mean={nn_m_to_h.mean():.4f} "
          f"median={np.median(nn_m_to_h):.4f}")
    print(f"  Human->Monkey NN: mean={nn_h_to_m.mean():.4f} "
          f"median={np.median(nn_h_to_m):.4f}")

    # ---- Save pairwise distribution CSV ----
    # Create a DataFrame with one row per pair
    n_mm = len(pairs_mm)
    n_hh = len(pairs_hh)
    n_mh = len(pairs_mh)
    max_len = max(n_mm, n_hh, n_mh)

    def pad(arr, length):
        return np.pad(arr, (0, length - len(arr)),
                      constant_values=np.nan).tolist()

    dist_df = pd.DataFrame({
        "within_monkey": pad(pairs_mm, max_len),
        "within_human": pad(pairs_hh, max_len),
        "cross_dataset": pad(pairs_mh, max_len),
    })
    dist_csv = os.path.join(args.output_dir, "pairwise_cosine_distributions.csv")
    dist_df.to_csv(dist_csv, index=False)
    print(f"\n  [SAVED] {dist_csv}")

    # ---- Save matching summary JSON ----
    matching_summary = {
        "within_monkey": {
            "n_pairs": n_mm,
            "mean": round(float(pairs_mm.mean()), 6),
            "std": round(float(pairs_mm.std()), 6),
            "median": round(float(np.median(pairs_mm)), 6),
            "p5": round(float(np.percentile(pairs_mm, 5)), 6),
            "p95": round(float(np.percentile(pairs_mm, 95)), 6),
        },
        "within_human": {
            "n_pairs": n_hh,
            "mean": round(float(pairs_hh.mean()), 6),
            "std": round(float(pairs_hh.std()), 6),
            "median": round(float(np.median(pairs_hh)), 6),
            "p5": round(float(np.percentile(pairs_hh, 5)), 6),
            "p95": round(float(np.percentile(pairs_hh, 95)), 6),
        },
        "cross_dataset": {
            "n_pairs": n_mh,
            "mean": round(float(pairs_mh.mean()), 6),
            "std": round(float(pairs_mh.std()), 6),
            "median": round(float(np.median(pairs_mh)), 6),
            "p5": round(float(np.percentile(pairs_mh, 5)), 6),
            "p95": round(float(np.percentile(pairs_mh, 95)), 6),
        },
        "nearest_neighbour": {
            "monkey_to_human_mean": round(float(nn_m_to_h.mean()), 6),
            "monkey_to_human_median": round(float(np.median(nn_m_to_h)), 6),
            "monkey_to_human_std": round(float(nn_m_to_h.std()), 6),
            "human_to_monkey_mean": round(float(nn_h_to_m.mean()), 6),
            "human_to_monkey_median": round(float(np.median(nn_h_to_m)), 6),
            "human_to_monkey_std": round(float(nn_h_to_m.std()), 6),
        },
    }

    summary_path = os.path.join(args.output_dir, "matching_summary.json")
    with open(summary_path, "w") as f:
        json.dump(matching_summary, f, indent=2, default=float)
    print(f"  [SAVED] {summary_path}")

    # ---- Summary print ----
    print("\n" + "=" * 60)
    print("  Summary (Cosine Similarity)")
    print("=" * 60)
    for label, data in [("Within-monkey", matching_summary["within_monkey"]),
                        ("Within-human", matching_summary["within_human"]),
                        ("Cross-dataset", matching_summary["cross_dataset"])]:
        print(f"  {label:20s}: mean={data['mean']:.4f}  median={data['median']:.4f}  "
              f"p5={data['p5']:.4f}  p95={data['p95']:.4f}")
    nn = matching_summary["nearest_neighbour"]
    print(f"  NN (M->H)        : mean={nn['monkey_to_human_mean']:.4f}  "
          f"median={nn['monkey_to_human_median']:.4f}")
    print(f"  NN (H->M)        : mean={nn['human_to_monkey_mean']:.4f}  "
          f"median={nn['human_to_monkey_median']:.4f}")
    print(f"\n  Output: {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
