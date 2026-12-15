"""
Analyze manifold dimensionality (participation ratio, PCA spectra, local PR)
from extracted contextual realizations.

Computes:
  - Global participation ratio for z_t, s_t, a_t, v_t representations
  - PCA explained variance thresholds (80%, 90%, 95%)
  - Local participation ratio in neighborhoods of context space

Usage:
    python -m part5_exp.manifold.analyze_manifold_dimension \
        --realizations-dir outputs/experiments/exp_manifold/monkey \
        --output-dir outputs/experiments/exp_manifold/dimensions/monkey
"""

import argparse
import json
import os
import sys

import numpy as np


def participation_ratio(cov_eigenvalues):
    """Compute participation ratio: d_PR = (sum lambda_i)^2 / sum lambda_i^2.

    Args:
        cov_eigenvalues: 1-D array of sorted eigenvalues (descending).

    Returns:
        d_PR: scalar participation ratio.
    """
    total = cov_eigenvalues.sum()
    if total <= 0.0:
        return 0.0
    return total ** 2 / (cov_eigenvalues ** 2).sum()


def explained_variance_components(eigenvalues, fractions):
    """Number of components needed to explain each fraction of variance.

    Args:
        eigenvalues: 1-D array of eigenvalues (descending).
        fractions: list of cumulative variance thresholds.

    Returns:
        dict mapping fraction -> n_components.
    """
    total_var = eigenvalues.sum()
    if total_var <= 0.0:
        return {f: 0 for f in fractions}
    cumsum = np.cumsum(eigenvalues) / total_var
    result = {}
    for f in fractions:
        result[f] = int(np.searchsorted(cumsum, f) + 1)
    return result


def local_participation_ratios(X_context, X_sem, X_avail, X_joint,
                               n_anchors=150, k=30):
    """Local PR in neighborhoods of context space.

    For each of n_anchors random context states, find k nearest neighbours in
    context space and compute PR of semantic, availability, and joint realisations
    within that neighbourhood.

    Args:
        X_context: (T, D_z) context state matrix.
        X_sem:     (T, J*K)   semantic realisation matrix.
        X_avail:   (T, R)     availability realisation matrix.
        X_joint:   (T, J*K+R) joint realisation matrix.
        n_anchors: number of anchor points.
        k:         number of nearest neighbours.

    Returns:
        dict with keys anchor_idx (list), s_pr, a_pr, v_pr (each list of floats).
    """
    T = X_context.shape[0]
    if T < k:
        k = max(1, T // 2)
    n_anchors = min(n_anchors, T)

    rng = np.random.RandomState(42)
    anchor_indices = rng.choice(T, size=n_anchors, replace=False)

    # L2 distances in context space
    # Use chunked computation to avoid O(T^2) memory for large T
    chunk_size = 500
    results = {"anchor_idx": [], "s_pr": [], "a_pr": [], "v_pr": []}

    for aidx in anchor_indices:
        z_ref = X_context[aidx:aidx + 1]     # (1, D_z)

        all_dists = []
        for c_start in range(0, T, chunk_size):
            c_end = min(c_start + chunk_size, T)
            chunk = X_context[c_start:c_end]   # (chunk, D_z)
            dists = np.linalg.norm(chunk - z_ref, axis=1)  # (chunk,)
            all_dists.append(dists)
        all_dists = np.concatenate(all_dists, axis=0)       # (T,)

        # Exclude the anchor itself
        all_dists[aidx] = np.inf
        neigh_idx = np.argpartition(all_dists, k)[:k]       # (k,)

        # Compute PR for each representation within the neighbourhood
        for name, mat in [("s_pr", X_sem), ("a_pr", X_avail), ("v_pr", X_joint)]:
            sub = mat[neigh_idx]     # (k, D)
            sub_centered = sub - sub.mean(axis=0, keepdims=True)
            if sub_centered.shape[0] < 2:
                results[name].append(0.0)
                continue
            _, eigvals, _ = np.linalg.svd(sub_centered, full_matrices=False)
            eigvals = eigvals ** 2    # singular values -> eigenvalues
            results[name].append(participation_ratio(eigvals))

        results["anchor_idx"].append(int(aidx))

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Analyze manifold dimensionality from contextual realizations.")
    parser.add_argument("--realizations-dir", type=str, required=True,
                        help="Directory with .npy realization files")
    parser.add_argument("--output-dir", type=str, default="outputs/experiments/exp_manifold/dimensions",
                        help="Output directory for dimension analysis results")
    parser.add_argument("--n-anchors", type=int, default=150,
                        help="Number of anchor points for local PR")
    parser.add_argument("--k-neighbors", type=int, default=30,
                        help="Number of nearest neighbors for local PR")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. Load realizations
    # ------------------------------------------------------------------
    required_files = [
        "semantic_realizations.npy",
        "availability_realizations.npy",
        "joint_realizations.npy",
        "context_realizations.npy",
    ]
    for fname in required_files:
        path = os.path.join(args.realizations_dir, fname)
        if not os.path.isfile(path):
            print(f"[ERROR] Required file not found: {path}")
            sys.exit(1)

    print(f"Loading realizations from {args.realizations_dir} ...")
    X_sem = np.load(os.path.join(args.realizations_dir, "semantic_realizations.npy"))      # (T, J*K)
    X_avail = np.load(os.path.join(args.realizations_dir, "availability_realizations.npy"))  # (T, R)
    X_joint = np.load(os.path.join(args.realizations_dir, "joint_realizations.npy"))         # (T, J*K+R)
    X_ctx = np.load(os.path.join(args.realizations_dir, "context_realizations.npy"))          # (T, H+M)

    T = X_sem.shape[0]
    print(f"  Loaded {T} frames")
    print(f"  semantic_realizations:    {X_sem.shape}")
    print(f"  availability_realizations: {X_avail.shape}")
    print(f"  joint_realizations:       {X_joint.shape}")
    print(f"  context_realizations:     {X_ctx.shape}")

    if T < 2:
        print("[ERROR] Need at least 2 frames for analysis")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 2. Global participation ratios
    # ------------------------------------------------------------------
    print("\nComputing global participation ratios ...")
    representations = {
        "z_t (context)": X_ctx,
        "s_t (semantic)": X_sem,
        "a_t (availability)": X_avail,
        "v_t (joint)": X_joint,
    }

    global_pr = []
    pca_fractions = [0.80, 0.90, 0.95]
    pca_spectra = {}

    for name, mat in representations.items():
        centered = mat - mat.mean(axis=0, keepdims=True)
        # SVD for numerical stability
        _, eigvals, _ = np.linalg.svd(centered, full_matrices=False)
        eigvals = eigvals ** 2   # singular values -> eigenvalues

        d_pr = participation_ratio(eigvals)
        comps = explained_variance_components(eigvals, pca_fractions)

        global_pr.append({
            "representation": name,
            "d_PR": round(d_pr, 4),
            "components_80": comps[0.80],
            "components_90": comps[0.90],
            "components_95": comps[0.95],
        })
        pca_spectra[name] = {
            "eigenvalues": eigvals[:min(100, len(eigvals))].tolist(),   # top 100
            "total_variance": float(eigvals.sum()),
            "explained_var_fractions": {
                str(frac): comps[frac] for frac in pca_fractions
            },
        }
        print(f"  {name:25s}  d_PR={d_pr:.4f}  "
              f"comp@80%={comps[0.80]:4d}  comp@90%={comps[0.90]:4d}  comp@95%={comps[0.95]:4d}")

    # ------------------------------------------------------------------
    # 3. Local participation ratios
    # ------------------------------------------------------------------
    print(f"\nComputing local PR (n_anchors={args.n_anchors}, k={args.k_neighbors}) ...")
    local = local_participation_ratios(X_ctx, X_sem, X_avail, X_joint,
                                       n_anchors=args.n_anchors,
                                       k=args.k_neighbors)

    local_rows = []
    for i in range(len(local["anchor_idx"])):
        local_rows.append({
            "anchor_idx": local["anchor_idx"][i],
            "s_pr": round(local["s_pr"][i], 4),
            "a_pr": round(local["a_pr"][i], 4),
            "v_pr": round(local["v_pr"][i], 4),
        })

    # Summary stats for local PR
    for key in ["s_pr", "a_pr", "v_pr"]:
        vals = local[key]
        print(f"  local {key}: median={np.median(vals):.4f}  "
              f"iqr={np.percentile(vals, 75) - np.percentile(vals, 25):.4f}")

    # ------------------------------------------------------------------
    # 4. Save results
    # ------------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)

    # Global PR as CSV
    csv_path = os.path.join(args.output_dir, "global_pr.csv")
    with open(csv_path, "w") as f:
        header = "representation,d_PR,components_80,components_90,components_95"
        f.write(header + "\n")
        for row in global_pr:
            f.write(f"{row['representation']},{row['d_PR']},{row['components_80']},"
                    f"{row['components_90']},{row['components_95']}\n")
    print(f"\n  Saved global PR to {csv_path}")

    # Local PR as CSV
    csv_local_path = os.path.join(args.output_dir, "local_pr.csv")
    with open(csv_local_path, "w") as f:
        header = "anchor_idx,s_pr,a_pr,v_pr"
        f.write(header + "\n")
        for row in local_rows:
            f.write(f"{row['anchor_idx']},{row['s_pr']},{row['a_pr']},{row['v_pr']}\n")
    print(f"  Saved local PR to {csv_local_path}")

    # PCA spectra as JSON
    spectra_path = os.path.join(args.output_dir, "pca_spectra.json")
    with open(spectra_path, "w") as f:
        json.dump(pca_spectra, f, indent=2, default=float)
    print(f"  Saved PCA spectra to {spectra_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
