"""
Visualization: context-conditioned violin plots, semantic trajectories, and intervention effects.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_context_violins(c_k, tau_k, context_ids, key_predicate_indices,
                          context_labels, output_dir, prefix="violin"):
    """Plot c_k and tau_k violin plots per-context for key predicates."""
    n_preds = len(key_predicate_indices)
    n_ctx = len(context_labels)
    ctx_mask = context_ids >= 0

    fig, axes = plt.subplots(n_preds, 2, figsize=(3 * n_ctx, 3 * n_preds), squeeze=False)
    for pi, k in enumerate(key_predicate_indices):
        for ci in (0, 1):  # 0=c_k (left col), 1=tau_k (right col)
            data_per_ctx = []
            labels_per_ctx = []
            for ctx_id in range(n_ctx):
                mask = (context_ids == ctx_id)
                if mask.sum() < 5:
                    continue
                if ci == 0:
                    data_per_ctx.append(c_k[mask, k])
                else:
                    data_per_ctx.append(tau_k[mask, k])
                labels_per_ctx.append(context_labels[ctx_id][:8])
            if data_per_ctx:
                ax = axes[pi, ci]
                parts = ax.violinplot(data_per_ctx, showmeans=True, showmedians=True)
                ax.set_xticks(range(1, len(labels_per_ctx) + 1))
                ax.set_xticklabels(labels_per_ctx, rotation=45, ha="right", fontsize=7)
                ax.set_title(f"P{k} {'c' if ci==0 else 'tau'}")
                ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, f"{prefix}_c_tau.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  violin plots saved: {path}")


def plot_semantic_trajectory(c_k, tau_k, m_t, context_ids, pred_idx, output_dir):
    """Plot (c, tau) scatter colored by m_t, plus per-frame time series."""
    n_frames = min(len(c_k), 2000)
    colors = m_t[:n_frames, 0] if m_t.shape[1] > 0 else np.arange(n_frames)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # (c, tau) scatter plot
    sc = axes[0].scatter(c_k[:n_frames, pred_idx], tau_k[:n_frames, pred_idx],
                          c=colors, cmap="viridis", s=3, alpha=0.6)
    axes[0].set_xlabel(f"c (predicate {pred_idx})")
    axes[0].set_ylabel(f"tau (predicate {pred_idx})")
    axes[0].set_title(f"Semantic trajectory P{pred_idx}")
    plt.colorbar(sc, ax=axes[0], label="m_t[0]")

    # Time series of c and tau
    axes[1].plot(c_k[:n_frames, pred_idx], label="c", alpha=0.7, linewidth=0.5)
    axes[1].plot(tau_k[:n_frames, pred_idx], label="tau", alpha=0.7, linewidth=0.5)
    axes[1].set_xlabel("Frame")
    axes[1].legend()
    axes[1].set_title(f"c, tau over time P{pred_idx}")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, f"semantic_trajectory_P{pred_idx}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  trajectory saved: {path}")


def plot_intervention_effects(intervention_results, output_dir):
    """Plot bar chart comparing pi, c, tau changes for same-context vs cross-context."""
    summary_data = {}
    for key in ["same_context", "cross_context"]:
        data = intervention_results.get(key, {})
        summary_data[key] = {
            "pi": np.mean(data.get("delta_pi", [0])),
            "c": np.mean(data.get("delta_c", [0])),
            "tau": np.mean(data.get("delta_tau", [0])),
        }

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(3)
    width = 0.35
    same_vals = [summary_data["same_context"]["pi"],
                  summary_data["same_context"]["c"],
                  summary_data["same_context"]["tau"]]
    cross_vals = [summary_data["cross_context"]["pi"],
                   summary_data["cross_context"]["c"],
                   summary_data["cross_context"]["tau"]]

    ax.bar(x - width/2, same_vals, width, label="Same context", color="steelblue")
    ax.bar(x + width/2, cross_vals, width, label="Cross context", color="coral")
    ax.set_xticks(x)
    ax.set_xticklabels(["pi", "c", "tau"])
    ax.set_ylabel("Mean absolute change")
    ax.set_title("Context intervention effects")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = os.path.join(output_dir, "intervention_effects.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  intervention plot saved: {path}")
