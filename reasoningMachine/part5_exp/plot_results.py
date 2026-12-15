"""
                                                              ,                      .

      :
    python -m part5_exp.plot_results \
        --exp exp2 --data-dir outputs/experiments/exp2_monkey \
        --output-dir outputs/experiments/exp2_monkey/plots

    python -m part5_exp.plot_results \
        --exp exp1 --data-dir outputs/experiments/exp1_monkey \
        --output-dir outputs/experiments/exp1_monkey/plots
"""

import os, json, argparse
import numpy as np
import pandas as pd
from typing import Dict, List
from .utils import plot_bar, plot_scatter  # (plot_grouped_bar available for external callers)


# ======================================================================
# Exp1:                   
# ======================================================================

def plot_exp1_offline(data_dir: str, output_dir: str):
    """    offline_results.json                            ."""
    path = os.path.join(data_dir, "offline_results.json")
    if not os.path.exists(path):
        print(f"                       : {path}")
        return
    with open(path) as f:
        data = json.load(f)

    # NLL       
    nll_data = {}
    acc_data = {}
    for key, val in data.items():
        if isinstance(val, dict) and "nll" in val and "accuracy" in val:
            nll_data[key] = val["nll"]
            acc_data[key] = val["accuracy"]

    if nll_data:
        plot_bar(list(nll_data.keys()), list(nll_data.values()), output_dir,
                 filename="exp1_nll.png", title="Offline NLL by Model",
                 xlabel="Model", ylabel="NLL (lower is better)")
    if acc_data:
        plot_bar(list(acc_data.keys()), list(acc_data.values()), output_dir,
                 filename="exp1_accuracy.png", title="Offline Accuracy by Model",
                 xlabel="Model", ylabel="Accuracy", color="coral")


# ======================================================================
# Exp2:             
# ======================================================================

def plot_exp2_closed_loop(data_dir: str, output_dir: str):
    """    summary.json                      ."""
    path = os.path.join(data_dir, "summary.json")
    if not os.path.exists(path):
        print(f"                       : {path}")
        return
    with open(path) as f:
        data = json.load(f)

    strategies = [(n, s) for n, s in data.items()
                  if isinstance(s, dict) and "mean_score" in s]
    if not strategies:
        print("                       ")
        return

    labels = [n for n, _ in strategies]
    scores = [s["mean_score"] for _, s in strategies]
    survivals = [s.get("mean_survival", 0) for _, s in strategies]

    # Score          
    plot_bar(labels, scores, output_dir, filename="exp2_score.png",
             title="Closed-loop Mean Score", xlabel="Strategy", ylabel="Score")
    # Survival          
    plot_bar(labels, survivals, output_dir, filename="exp2_survival.png",
             title="Closed-loop Mean Survival", xlabel="Strategy",
             ylabel="Survival Steps", color="darkgreen")
    # Score vs Survival          
    plot_scatter(survivals, scores, labels, output_dir,
                 filename="exp2_scatter.png",
                 title="Closed-loop Performance",
                 xlabel="Mean Survival Steps", ylabel="Mean Score")


# ======================================================================
# Exp3: Residual + Mode
# ======================================================================

def plot_exp3_residual(data_dir: str, output_dir: str):
    """    results.json        residual                ."""
    path = os.path.join(data_dir, "results.json")
    if not os.path.exists(path):
        print(f"                       : {path}")
        return
    with open(path) as f:
        data = json.load(f)

    residual = data.get("residual", {})
    mode = data.get("mode", {})

    # Residual          
    ac = residual.get("ac_lag1_5", [])
    if ac:
        plot_bar([f"lag{i+1}" for i in range(len(ac))], ac, output_dir,
                 filename="exp3_autocorr.png",
                 title="Residual Autocorrelation", xlabel="Lag", ylabel="C(  )")

    # Mode          
    usage = mode.get("mode_usage", {})
    if usage:
        plot_bar(list(usage.keys()), list(usage.values()), output_dir,
                 filename="exp3_mode_usage.png",
                 title="Strategy Mode Usage", xlabel="Mode", ylabel="Usage",
                 color="mediumpurple")


# ======================================================================
# Exp5:       
# ======================================================================

def plot_exp5_ablation(data_dir: str, output_dir: str):
    """    ablation_results.json                      ."""
    path = os.path.join(data_dir, "ablation_results.json")
    if not os.path.exists(path):
        print(f"                       : {path}")
        return
    with open(path) as f:
        data = json.load(f)

    names = list(data.keys())
    nll_vals = [data[n]["nll"] for n in names if "nll" in data[n]]
    acc_vals = [data[n]["accuracy"] for n in names if "accuracy" in data[n]]
    valid_names = [n for n in names if "nll" in data[n]]

    if nll_vals:
        plot_bar(valid_names, nll_vals, output_dir,
                 filename="exp5_ablation_nll.png",
                 title="Ablation NLL", xlabel="Configuration", ylabel="NLL")
    if acc_vals:
        plot_bar(valid_names, acc_vals, output_dir,
                 filename="exp5_ablation_acc.png",
                 title="Ablation Accuracy", xlabel="Configuration",
                 ylabel="Accuracy", color="coral")


# ======================================================================
# CLI
# ======================================================================

PLOT_FUNCTIONS = {
    "exp1": plot_exp1_offline,
    "exp2": plot_exp2_closed_loop,
    "exp3": plot_exp3_residual,
    "exp5": plot_exp5_ablation,
    "all": None,
}


def main():
    parser = argparse.ArgumentParser(description="             (                        ,                   )")
    parser.add_argument("--exp", type=str, required=True,
                        choices=list(PLOT_FUNCTIONS.keys()),
                        help="             (all =       )")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="                  ")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="                   (       = data-dir/plots)")
    args = parser.parse_args()

    output_dir = args.output_dir or os.path.join(args.data_dir, "plots")
    os.makedirs(output_dir, exist_ok=True)

    if args.exp == "all":
        for name, fn in PLOT_FUNCTIONS.items():
            if fn and os.path.exists(os.path.join(args.data_dir, f"{name}_data")):
                print(f"\n=== {name} ===")
                fn(args.data_dir, output_dir)
    else:
        fn = PLOT_FUNCTIONS[args.exp]
        if fn:
            fn(args.data_dir, output_dir)

    print(f"\n               : {output_dir}")


if __name__ == "__main__":
    main()
