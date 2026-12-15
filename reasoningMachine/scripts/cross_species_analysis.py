#!/usr/bin/env python3
"""
Cross-species rule analysis: spectral clustering, predicate usage comparison,
rule similarity histogram, and similarity metrics.
Pure numpy + scipy (no sklearn).
"""

import json
import os
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform, cdist
from scipy.linalg import eigh
from scipy.stats import pearsonr

warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / 'outputs' / 'results'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = PROJECT_ROOT / 'outputs' / 'experiments' / 'exp_cross_species'

# ---------------------------------------------------------------------------
# Load CSV data
# ---------------------------------------------------------------------------
def load_rules_csv(filepath):
    """Load rule CSV; returns (rule_names, data_matrix) with shape (N, 16)."""
    with open(filepath) as f:
        lines = [line.strip() for line in f if line.strip()]
    header = lines[0].split(',')
    predicates = header[1:]  # 16 names (may contain duplicates)
    data = []
    names = []
    for line in lines[1:]:
        parts = line.split(',')
        names.append(parts[0])
        vals = np.array([float(x) for x in parts[1:]], dtype=np.float64)
        data.append(vals)
    return names, np.array(data), predicates

print("=" * 60)
print("Loading rule CSV files...")
print("=" * 60)

monkey_names, monkey_data, raw_predicates = load_rules_csv(
    os.path.join(DATA_DIR, 'rule_structure_monkey.csv'))
human_names, human_data, _ = load_rules_csv(
    os.path.join(DATA_DIR, 'rule_structure_human.csv'))

print(f"Monkey rules: {monkey_data.shape}")
print(f"Human rules: {human_data.shape}")

# De-duplicate predicate names for display
pred_count = {}
pred_names_clean = []
for p in raw_predicates:
    if p not in pred_count:
        pred_count[p] = 0
    pred_count[p] += 1
    if pred_count[p] > 1:
        pred_names_clean.append(f"{p}_{pred_count[p]}")
    else:
        pred_names_clean.append(p)

# Also keep a mapping of unique display names to group original duplicates
pred_groups = {}
for i, p in enumerate(raw_predicates):
    if p not in pred_groups:
        pred_groups[p] = []
    pred_groups[p].append(i)

print(f"\n16 predicates (display names): {pred_names_clean}")
print(f"Duplicate groups: {{k: v for k, v in pred_groups.items() if len(v) > 1}}")

# Stack all 256 rules
all_data = np.vstack([monkey_data, human_data])  # (256, 16)
species_labels = np.array(['monkey'] * 128 + ['human'] * 128)

# Unique predicate names for plotting (use original names, handle duplicates)
pred_unique_names = []
for p in raw_predicates:
    if p not in pred_unique_names:
        pred_unique_names.append(p)
    else:
        pred_unique_names.append(f"{p}.2")
pred_unique_names = [p.replace('_', ' ') for p in pred_unique_names]

print(f"\nAll data shape: {all_data.shape}")

# ===========================================================================
# A1: Spectral Clustering
# ===========================================================================
print("\n" + "=" * 60)
print("A1: Spectral Clustering of Rules")
print("=" * 60)

# Compute affinity matrix: RBF kernel on Euclidean distances
# First compute pairwise Euclidean distances
pairwise_dists = squareform(pdist(all_data, metric='euclidean'))
# RBF kernel: exp(-gamma * dist^2), gamma = 1/(2*sigma^2)
# Use sigma = mean distance / 2 as heuristic
sigma = np.mean(pairwise_dists) / 2.0
gamma = 1.0 / (2 * sigma * sigma)
affinity = np.exp(-gamma * pairwise_dists * pairwise_dists)

# Also try cosine-based affinity as alternative
# cosine_sim = 1 - squareform(pdist(all_data, metric='cosine'))
# cosine_aff = np.clip(cosine_sim, 0, None)

print(f"Using RBF kernel with sigma={sigma:.4f}, gamma={gamma:.4f}")
print(f"Affinity matrix shape: {affinity.shape}")

def spectral_cluster(aff, n_clusters):
    """Spectral clustering using normalized Laplacian."""
    # Degree matrix
    d = np.sum(aff, axis=1)
    # Normalized Laplacian: L_sym = I - D^{-1/2} A D^{-1/2}
    d_sqrt_inv = np.where(d > 1e-10, 1.0 / np.sqrt(d), 0.0)
    Dinv = np.diag(d_sqrt_inv)
    L_sym = np.eye(aff.shape[0]) - Dinv @ aff @ Dinv
    # Eigen decomposition
    eigenvalues, eigenvectors = eigh(L_sym)
    # Use smallest k eigenvectors (skip the first one which is ~0)
    k = n_clusters
    eigenvecs = eigenvectors[:, :k]
    # Normalize rows
    norms = np.linalg.norm(eigenvecs, axis=1, keepdims=True)
    norms = np.where(norms > 1e-10, norms, 1.0)
    U = eigenvecs / norms
    # K-means on U via scipy's kmeans2-like approach (no sklearn)
    # Simple k-means with random initialization + multiple restarts
    n_points = U.shape[0]
    best_inertia = np.inf
    best_labels = None

    for seed in range(20):
        rng = np.random.RandomState(seed)
        # Random initialization: pick k points as centroids
        idx = rng.choice(n_points, k, replace=False)
        centroids = U[idx].copy()

        for _ in range(100):
            # Assign each point to nearest centroid
            dists = cdist(U, centroids, metric='euclidean')
            labels = np.argmin(dists, axis=1)
            # Update centroids
            new_centroids = np.zeros_like(centroids)
            for c in range(k):
                mask = labels == c
                if mask.sum() > 0:
                    new_centroids[c] = U[mask].mean(axis=0)
                else:
                    new_centroids[c] = centroids[c]  # keep old
            if np.allclose(centroids, new_centroids, atol=1e-6):
                break
            centroids = new_centroids

        # Compute inertia
        dists = cdist(U, centroids, metric='euclidean')
        labels = np.argmin(dists, axis=1)
        inertia = sum(np.min(cdist(U, centroids, metric='euclidean'), axis=1) ** 2)
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels

    return best_labels

# Try k=3 to k=6
for k in [3, 4, 5, 6]:
    print(f"\n--- Spectral clustering k={k} ---")
    labels = spectral_cluster(affinity, k)

    # Monkey vs human per cluster
    print(f"\nCluster sizes: {[np.sum(labels == i) for i in range(k)]}")
    for i in range(k):
        mask = labels == i
        n_monkey = np.sum((species_labels == 'monkey') & mask)
        n_human = np.sum((species_labels == 'human') & mask)
        print(f"  Cluster {i+1}: {mask.sum():3d} rules  ({n_monkey} monkey, {n_human} human)")
        centroid = all_data[mask].mean(axis=0)
        # Top predicates by absolute mean value
        top_idx = np.argsort(np.abs(centroid))[::-1][:5]
        top_str = ', '.join([f"{raw_predicates[j]}({centroid[j]:+.3f})" for j in top_idx])
        print(f"    Top predicates: {top_str}")

# Pick k=4 as default for A4
best_k = 4
final_labels = spectral_cluster(affinity, best_k)

cluster_sizes = [int(np.sum(final_labels == i)) for i in range(best_k)]
cluster_overlap = []
cluster_interpretations = []
for i in range(best_k):
    mask = final_labels == i
    n_monkey = int(np.sum((species_labels == 'monkey') & mask))
    n_human = int(np.sum((species_labels == 'human') & mask))
    cluster_overlap.append(int(n_monkey - n_human))  # diff
    centroid = all_data[mask].mean(axis=0)
    top_abs = np.argsort(np.abs(centroid))[::-1][:3]
    top_preds = [raw_predicates[j] for j in top_abs]
    # Determine themes
    pos_preds = [raw_predicates[j] for j in range(16) if centroid[j] > 0.3]
    neg_preds = [raw_predicates[j] for j in range(16) if centroid[j] < -0.3]
    theme_parts = []
    if pos_preds:
        theme_parts.append(f"positive: {', '.join(pos_preds)}")
    if neg_preds:
        theme_parts.append(f"negative: {', '.join(neg_preds)}")
    theme = "; ".join(theme_parts) if theme_parts else "mixed/low-magnitude"
    cluster_interpretations.append(f"Cluster {i+1}: {theme}")

print(f"\nFinal clustering (k={best_k}):")
print(f"  Cluster sizes: {cluster_sizes}")
print(f"  Monkey-Human overlap (diff): {cluster_overlap}")
for ci in cluster_interpretations:
    print(f"  {ci}")

# ===========================================================================
# A2: Predicate Usage Comparison Bar Chart
# ===========================================================================
print("\n" + "=" * 60)
print("A2: Predicate Usage Comparison")
print("=" * 60)

# Usage frequency: proportion of rules where predicate value != 0
# Since we have duplicate column names, compute per-column
monkey_usage = np.sum(monkey_data != 0, axis=0) / 128.0  # (16,)
human_usage = np.sum(human_data != 0, axis=0) / 128.0    # (16,)

# For display, combine duplicates by averaging
# Map each column to its group
monkey_usage_grouped = {}
human_usage_grouped = {}
for i, p in enumerate(raw_predicates):
    if p not in monkey_usage_grouped:
        monkey_usage_grouped[p] = []
        human_usage_grouped[p] = []
    monkey_usage_grouped[p].append(monkey_usage[i])
    human_usage_grouped[p].append(human_usage[i])

# Average usage for duplicate predicate names
monkey_usage_display = np.array([np.mean(v) for v in monkey_usage_grouped.values()])
human_usage_display = np.array([np.mean(v) for v in human_usage_grouped.values()])

# Also compute correlation between monkey and human usage patterns
# Use per-column data (not grouped) for correlation
usage_corr, usage_corr_p = pearsonr(monkey_usage, human_usage)
print(f"Predicate usage correlation (per-column): r={usage_corr:.4f}, p={usage_corr_p:.6f}")

# Use grouped names for display
unique_pred_names = list(monkey_usage_grouped.keys())
display_pred_labels = [p.replace('_', ' ') for p in unique_pred_names]

fig, ax = plt.subplots(figsize=(10, 7))
y_pos = np.arange(len(unique_pred_names))
bar_height = 0.35

bars1 = ax.barh(y_pos - bar_height/2, monkey_usage_display, bar_height,
                label='Monkey', color='#4169E1', alpha=0.85, edgecolor='black', linewidth=0.5)
bars2 = ax.barh(y_pos + bar_height/2, human_usage_display, bar_height,
                label='Human', color='#DC143C', alpha=0.85, edgecolor='black', linewidth=0.5)

ax.set_yticks(y_pos)
ax.set_yticklabels(display_pred_labels, fontsize=10)
ax.set_xlabel('Usage Frequency (proportion of rules)', fontsize=12)
ax.set_title('Predicate Usage: Monkey vs Human', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.set_xlim(0, 0.55)
ax.axvline(0, color='gray', linewidth=0.5)

# Add value annotations
for bar in bars1:
    w = bar.get_width()
    if w > 0.01:
        ax.text(w + 0.005, bar.get_y() + bar.get_height()/2, f'{w:.2f}',
                va='center', fontsize=7, color='#4169E1')
for bar in bars2:
    w = bar.get_width()
    if w > 0.01:
        ax.text(w + 0.005, bar.get_y() + bar.get_height()/2, f'{w:.2f}',
                va='center', fontsize=7, color='#DC143C')

plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'predicate_usage_comparison.png'), dpi=150)
plt.close()
print("Saved: predicate_usage_comparison.png")

# ===========================================================================
# A3: Rule Similarity Histogram
# ===========================================================================
print("\n" + "=" * 60)
print("A3: Rule Similarity Histogram")
print("=" * 60)

# Load gate_similarity.json
with open(os.path.join(DATA_DIR, 'gate_similarity.json')) as f:
    sim_data = json.load(f)

# usage_similarity_matrix: 128x128 cross-species (monkey vs human)
cross_sim_matrix = np.array(sim_data['usage_similarity_matrix'])  # (128, 128)
cross_sim_values = cross_sim_matrix.flatten()  # 16384 values

# Compute within-species similarities from rule data
# Monkey-monkey: cosine similarity
def cosine_sim_matrix(X):
    """Compute cosine similarity matrix for rows of X."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms > 1e-10, norms, 1.0)
    X_norm = X / norms
    sim = X_norm @ X_norm.T
    # Clip to [-1, 1] for numerical stability
    return np.clip(sim, -1, 1)

monkey_monkey_sim = cosine_sim_matrix(monkey_data)  # (128, 128)
human_human_sim = cosine_sim_matrix(human_data)      # (128, 128)

# Flatten upper triangles (excluding diagonal)
mm_triu = monkey_monkey_sim[np.triu_indices(128, k=1)]
hh_triu = human_human_sim[np.triu_indices(128, k=1)]
cross_flat = cross_sim_values

# Mean similarities
within_monkey_mean = np.mean(mm_triu)
within_human_mean = np.mean(hh_triu)
cross_mean = np.mean(cross_flat)
print(f"Within-monkey mean similarity: {within_monkey_mean:.4f}")
print(f"Within-human mean similarity: {within_human_mean:.4f}")
print(f"Cross-species mean similarity: {cross_mean:.4f}")

# Count pairs with cosine similarity > 0.8
cosine_gt_08 = int(np.sum(cross_flat > 0.8))
print(f"Cross-species pairs with sim > 0.8: {cosine_gt_08}")
cosine_mm_gt_08 = int(np.sum(mm_triu > 0.8))
cosine_hh_gt_08 = int(np.sum(hh_triu > 0.8))
print(f"Monkey-monkey pairs with sim > 0.8: {cosine_mm_gt_08}")
print(f"Human-human pairs with sim > 0.8: {cosine_hh_gt_08}")

# Plot histogram
fig, ax = plt.subplots(figsize=(10, 7))

bins = np.linspace(-0.2, 1.0, 61)  # 60 bins from -0.2 to 1.0

ax.hist(mm_triu, bins=bins, alpha=0.5, label=f'Monkey-Monkey (mean={within_monkey_mean:.2f})',
        color='#4169E1', density=True, edgecolor='black', linewidth=0.5)
ax.hist(hh_triu, bins=bins, alpha=0.5, label=f'Human-Human (mean={within_human_mean:.2f})',
        color='#DC143C', density=True, edgecolor='black', linewidth=0.5)
ax.hist(cross_flat, bins=bins, alpha=0.5, label=f'Cross-Species (mean={cross_mean:.2f})',
        color='#2E8B57', density=True, edgecolor='black', linewidth=0.5)

ax.set_xlabel('Cosine Similarity', fontsize=12)
ax.set_ylabel('Density', fontsize=12)
ax.set_title('Rule Similarity Distribution: Within vs Cross Species', fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.axvline(x=0.8, color='gray', linestyle='--', alpha=0.7, linewidth=1)
ax.text(0.81, ax.get_ylim()[1]*0.95, 'sim=0.8', fontsize=9, color='gray')

plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'rule_similarity_histogram.png'), dpi=150)
plt.close()
print("Saved: rule_similarity_histogram.png")

# ===========================================================================
# A4: New similarity metrics JSON
# ===========================================================================
print("\n" + "=" * 60)
print("A4: Similarity Metrics JSON")
print("=" * 60)

# Pearson correlation between monkey and human predicate usage (per-column)
# Already computed above as usage_corr
# But also compute on the grouped display version
usage_corr_grouped, _ = pearsonr(monkey_usage_display, human_usage_display)

# Build interpretation string for clusters
# Refine interpretation based on actual centroid patterns from spectral clustering output
cluster_interpretations_final = []
for i in range(best_k):
    mask = final_labels == i
    centroid = all_data[mask].mean(axis=0)
    n_monkey = int(np.sum((species_labels == 'monkey') & mask))
    n_human = int(np.sum((species_labels == 'human') & mask))

    # Find top positive and negative predicates
    top_pos = sorted([(centroid[j], raw_predicates[j]) for j in range(16) if centroid[j] > 0.2],
                     reverse=True)
    top_neg = sorted([(abs(centroid[j]), raw_predicates[j]) for j in range(16) if centroid[j] < -0.2],
                     reverse=True)

    # Theme detection
    theme_parts = []
    for val, pname in top_pos[:3]:
        theme_parts.append(f"+{pname}({centroid[raw_predicates.index(pname)]:+.2f})")
    for val, pname in top_neg[:3]:
        theme_parts.append(f"{pname}({centroid[raw_predicates.index(pname)]:+.2f})")

    if not theme_parts:
        # Weak signals: show what varies most
        top_abs = sorted([(abs(centroid[j]), raw_predicates[j]) for j in range(16)], reverse=True)[:3]
        theme_parts = [f"{p}({centroid[raw_predicates.index(p)]:+.2f})" for _, p in top_abs]

    theme = ", ".join(theme_parts)
    cluster_interpretations_final.append(
        f"Cluster {i+1} ({n_monkey}M/{n_human}H): {theme}"
    )

# Compute overall within-species mean
within_species_mean = float(np.mean([within_monkey_mean, within_human_mean]))

# Count cross-species similarities > 0.8
cosine_gt_08_count = int(np.sum(cross_flat > 0.8))

metrics = {
    "clustering": {
        "n_clusters": best_k,
        "cluster_sizes": cluster_sizes,
        "monkey_human_per_cluster": [
            f"{int(np.sum((final_labels == i) & (species_labels == 'monkey')))}M/{int(np.sum((final_labels == i) & (species_labels == 'human')))}H"
            for i in range(best_k)
        ],
        "interpretation": "; ".join(cluster_interpretations_final)
    },
    "predicate_usage_correlation": round(float(usage_corr), 4),
    "within_species_mean_sim": round(within_species_mean, 4),
    "cross_species_mean_sim": round(float(cross_mean), 4),
    "within_monkey_mean_sim": round(float(within_monkey_mean), 4),
    "within_human_mean_sim": round(float(within_human_mean), 4),
    "cosine_sim_gt_08_count": cosine_gt_08_count
}

with open(os.path.join(OUTPUT_DIR, 'new_rule_similarity.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

print("\nMetrics saved:")
print(json.dumps(metrics, indent=2))

# ===========================================================================
# Verify outputs
# ===========================================================================
print("\n" + "=" * 60)
print("VERIFICATION")
print("=" * 60)
expected_files = [
    'predicate_usage_comparison.png',
    'rule_similarity_histogram.png',
    'new_rule_similarity.json',
]
print(f"Output directory: {OUTPUT_DIR}")
for fname in expected_files:
    fpath = os.path.join(OUTPUT_DIR, fname)
    exists = os.path.exists(fpath)
    size = os.path.getsize(fpath) if exists else 0
    print(f"  {fname}: {'FOUND' if exists else 'MISSING'} ({size} bytes)")

print("\nDone!")
