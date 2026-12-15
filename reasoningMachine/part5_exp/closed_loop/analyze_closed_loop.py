"""
Analyze per-episode closed-loop results with paired bootstrap.

Usage:
    python -m part5_exp.closed_loop.analyze_closed_loop \\
        --episodes-dir outputs/experiments/exp_closed_loop_monkey/500ep_1300step \\
        --output-dir outputs/experiments/exp_closed_loop_monkey/500ep_1300step
"""

import os, sys, json, argparse, glob
import numpy as np
import pandas as pd


def paired_bootstrap(df, metric, n_iter=5000, seed=42):
    """Episode-level paired bootstrap on matched environment seeds."""
    rng = np.random.RandomState(seed)
    policies = df["policy"].unique()
    n_episodes = len(df["env_seed"].unique())
    estimates = {p: [] for p in policies}

    for _ in range(n_iter):
        idx = rng.randint(0, n_episodes, size=n_episodes)
        for policy in policies:
            pdf = df[df["policy"] == policy]
            val = pdf.iloc[idx][metric].values
            estimates[policy].append(np.mean(val))

    result = {}
    for policy in policies:
        vals = np.array(estimates[policy])
        result[policy] = {
            "point_estimate": float(np.median(vals)),
            "ci_lower": float(np.percentile(vals, 2.5)),
            "ci_upper": float(np.percentile(vals, 97.5)),
        }
    return result


def analyze_episodes(episodes_dir, output_dir):
    """Load episode CSVs, compute summary statistics per policy."""
    os.makedirs(output_dir, exist_ok=True)
    csv_files = glob.glob(os.path.join(episodes_dir, "episodes__*.csv"))
    if not csv_files:
        print(f"No episode CSV files found in {episodes_dir}")
        return

    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            dfs.append(df)
        except Exception as e:
            print(f"Error reading {f}: {e}")

    if not dfs:
        return
    all_df = pd.concat(dfs, ignore_index=True)

    summaries = {}
    for policy in all_df["policy"].unique():
        pdf = all_df[all_df["policy"] == policy]
        summaries[policy] = {
            "n_episodes": len(pdf),
            "mean_score": float(pdf["score"].mean()),
            "median_score": float(pdf["score"].median()),
            "iqr_score": float(pdf["score"].quantile(0.75) - pdf["score"].quantile(0.25)),
            "mean_survival": float(pdf["steps"].mean()),
            "median_survival": float(pdf["steps"].median()),
            "iqr_survival": float(pdf["steps"].quantile(0.75) - pdf["steps"].quantile(0.25)),
            "death_rate": float(pdf["death"].mean()),
            "cap_rate": float(pdf["reached_cap"].mean()),
        }

    # Bootstrap CIs
    score_ci = paired_bootstrap(all_df, "score")
    surv_ci = paired_bootstrap(all_df, "steps")
    for policy in summaries:
        summaries[policy]["score_ci"] = score_ci.get(policy, {})
        summaries[policy]["survival_ci"] = surv_ci.get(policy, {})

    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summaries, f, indent=2)

    with open(os.path.join(output_dir, "paired_bootstrap_results.json"), "w") as f:
        json.dump({"score": score_ci, "survival": surv_ci}, f, indent=2)

    print(f"Analyzed {len(summaries)} policies. Summary saved.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes-dir", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    args = p.parse_args()
    analyze_episodes(args.episodes_dir, args.output_dir)
