"""
Compute conditional distributions of c_k and tau_k given game context labels,
plus statistical tests comparing distributions across contexts.
"""

import numpy as np
from scipy import stats


def compute_conditional_distributions(c_k, tau_k, context_ids, key_predicate_indices,
                                       context_labels):
    """
    Compute summary statistics (mean, std, median) of c_k and tau_k
    conditioned on each game context label.

    Returns:
        dict[pred_k][context_label] = {c_mean, c_std, c_median, tau_mean, ...}
    """
    n_contexts = len(context_labels)
    result = {}

    for k in key_predicate_indices:
        result[k] = {}
        for ctx_id in range(n_contexts):
            mask = (context_ids == ctx_id)
            n = mask.sum()
            if n < 5:
                continue
            ctx_name = context_labels[ctx_id]
            c_vals = c_k[mask, k]
            tau_vals = tau_k[mask, k]
            result[k][ctx_name] = {
                "c_mean": float(c_vals.mean()), "c_std": float(c_vals.std()),
                "c_median": float(np.median(c_vals)),
                "tau_mean": float(tau_vals.mean()), "tau_std": float(tau_vals.std()),
                "tau_median": float(np.median(tau_vals)),
                "n_frames": int(n),
            }

    return result


def run_statistical_tests(c_k, tau_k, context_ids, key_predicate_indices,
                           context_labels):
    """
    Run pairwise statistical tests (Mann-Whitney U + K-S) between contexts
    for each key predicate's c_k and tau_k distributions.

    Returns:
        list[dict]: predicate | context_A | context_B | c_U_stat | c_p_value |
                    tau_U_stat | tau_p_value | c_ks_stat | tau_ks_stat | significant
    """
    rows = []
    n_contexts = len(context_labels)

    for k in key_predicate_indices:
        for i in range(n_contexts):
            for j in range(i + 1, n_contexts):
                mask_i = (context_ids == i)
                mask_j = (context_ids == j)
                if mask_i.sum() < 10 or mask_j.sum() < 10:
                    continue

                c_i, c_j = c_k[mask_i, k], c_k[mask_j, k]
                tau_i, tau_j = tau_k[mask_i, k], tau_k[mask_j, k]

                c_u, c_p = stats.mannwhitneyu(c_i, c_j, alternative="two-sided")
                tau_u, tau_p = stats.mannwhitneyu(tau_i, tau_j, alternative="two-sided")
                c_ks, c_ks_p = stats.ks_2samp(c_i, c_j)
                tau_ks, tau_ks_p = stats.ks_2samp(tau_i, tau_j)

                significant = (c_p < 0.01) or (tau_p < 0.01)
                rows.append({
                    "predicate": int(k),
                    "context_A": context_labels[i],
                    "context_B": context_labels[j],
                    "c_U_stat": float(c_u), "c_p_value": float(c_p),
                    "tau_U_stat": float(tau_u), "tau_p_value": float(tau_p),
                    "c_ks_stat": float(c_ks), "tau_ks_stat": float(tau_ks),
                    "significant": bool(significant),
                    "n_A": int(mask_i.sum()), "n_B": int(mask_j.sum()),
                })

    return rows
