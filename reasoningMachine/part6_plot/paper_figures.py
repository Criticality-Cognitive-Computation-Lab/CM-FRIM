"""Generate the single-column evidence figures used in the AAAI paper.

Every plotted number is read from an experiment output or from the audited
rule-semantics export.  The script intentionally does not rerun any model.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
import csv


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "figures"
HUMAN = "#0072B2"
MACAQUE = "#D55E00"
GRAY = "#6B7280"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "axes.titleweight": "bold",
            "axes.labelweight": "bold",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def ablation() -> None:
    data = {
        species: read_json(
            ROOT
            / "outputs"
            / "experiments"
            / f"exp_ablation_{species}"
            / "ablation_results.json"
        )
        for species in ("human", "monkey")
    }
    keys = ["fixed_predicate_semantics", "mean_availability", "no_fast", "fully_static"]
    labels = [
        "Constant meaning",
        "Mean influence",
        "Remove fast path",
        "No context",
    ]
    x = np.arange(len(keys))
    width = 0.36
    fig, ax = plt.subplots(figsize=(3.25, 2.65))
    ax.bar(
        x - width / 2,
        [data["human"][key]["delta_nll"] for key in keys],
        width,
        color=HUMAN,
        label="Human-data fit",
    )
    ax.bar(
        x + width / 2,
        [data["monkey"][key]["delta_nll"] for key in keys],
        width,
        color=MACAQUE,
        label="Macaque-data fit",
    )
    ax.axhline(0, color=GRAY, linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", rotation_mode="anchor", fontsize=9)
    ax.set_ylabel(r"Increase in validation NLL")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "context_interventions")


def manifold() -> None:
    cka = {
        species: read_json(
            ROOT
            / "outputs"
            / "experiments"
            / "exp_manifold"
            / species
            / "seed42"
            / "result.json"
        )
        for species in ("human", "monkey")
    }
    pr = {species: [cka[species]["global"][key]["participation_ratio"]
                    for key in ("context", "semantic", "availability", "joint")]
          for species in ("human", "monkey")}
    labels = ["Context", "Meaning", "Influence", "Joint"]
    x = np.arange(4)
    width = 0.36
    fig, axes = plt.subplots(2, 1, figsize=(3.25, 3.85), gridspec_kw={"height_ratios": [2, 1]})
    axes[0].bar(x - width / 2, pr["human"], width, color=HUMAN, label="Human-data fit")
    axes[0].bar(x + width / 2, pr["monkey"], width, color=MACAQUE, label="Macaque-data fit")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Participation ratio")
    axes[0].set_title("A  Context varies along more fitted directions", loc="left")
    axes[0].legend(frameon=False, loc="upper right")

    vals = [cka[species]["semantic_availability_linear_cka"] for species in ("human", "monkey")]
    axes[1].barh([0, 1], vals, color=[HUMAN, MACAQUE])
    axes[1].set_yticks([0, 1], ["Human-data fit", "Macaque-data fit"])
    axes[1].set_xlim(0, 1.05)
    axes[1].set_xlabel("Meaning--influence alignment (CKA)")
    axes[1].set_title("B  Meaning and influence are less aligned", loc="left")
    fig.subplots_adjust(hspace=0.62)
    save(fig, "context_manifold")


def pruning() -> None:
    fig, ax = plt.subplots(figsize=(3.25, 2.9))
    aggregators = (
        ("pruned", "Noisy-OR", "-", "o"),
        ("weighted_mixture/pruned", "Weighted mixture", "--", "s"),
    )
    for dataset, species, color in (
        ("human", "Human", HUMAN),
        ("monkey", "Macaque", MACAQUE),
    ):
        for subdir, label, linestyle, marker in aggregators:
            stats = read_json(ROOT / "outputs" / "models" / dataset / subdir / "pruning_stats.json")
            rows = stats["deletion_curve"]
            rules = np.array([row["R"] for row in rows], dtype=float)
            nll = np.array([row["tune_nll"] for row in rows], dtype=float)
            order = np.argsort(rules)
            rules_sorted = rules[order]
            nll_sorted = nll[order]
            if rules_sorted[0] > 0:
                rules_sorted = np.insert(rules_sorted, 0, 0)
                nll_sorted = np.insert(nll_sorted, 0, np.log(4))
            dense_rules = np.linspace(rules_sorted.min(), rules_sorted.max(), 500)
            dense_nll = PchipInterpolator(rules_sorted, nll_sorted)(dense_rules)
            ax.plot(
                dense_rules,
                dense_nll,
                color=color,
                linestyle=linestyle,
                linewidth=1.8,
                label=f"{species} {label}",
            )
            ax.plot(rules, nll, marker, color=color, markersize=3.5, linestyle="none")
            final_rules = int(stats["R_final"])
            final_nll = float(PchipInterpolator(rules_sorted, nll_sorted)(final_rules))
            ax.plot(
                final_rules,
                final_nll,
                marker="D",
                color=color,
                markerfacecolor="white" if label == "Weighted mixture" else color,
                markersize=5.5,
                markeredgewidth=1.2,
                zorder=4,
            )
            label_positions = {
                ("human", "Noisy-OR"): (45, 1.055),
                ("human", "Weighted mixture"): (18, 1.285),
                ("monkey", "Noisy-OR"): (45, 0.665),
                ("monkey", "Weighted mixture"): (15, 0.895),
            }
            ax.annotate(
                f"{final_rules} rules",
                (final_rules, final_nll),
                xytext=label_positions[(dataset, label)],
                textcoords="data",
                fontsize=9,
                fontweight="bold",
                color=color,
                arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.7},
            )
    ax.axhline(np.log(4), color=GRAY, linewidth=0.7, linestyle=":")
    ax.set_ylabel("Tuning NLL")
    ax.set_xlabel("Rules retained")
    ax.set_xticks([0, 32, 64, 96, 128])
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=9,
        columnspacing=1.2,
        handlelength=2.5,
    )
    save(fig, "rule_pruning")


def closed_loop() -> None:
    policies = (
        ("random", "R", "#9E9E9E"),
        ("cmfrim_noisy_or_fully_static", "S-N", "#7F8C8D"),
        ("cmfrim_weighted_mixture_fully_static", "S-W", "#B0BEC5"),
        ("cmfrim_weighted_mixture", "W", "#56B4E9"),
        ("cmfrim_noisy_or", "N", "#0072B2"),
        ("blackbox_lstm", "L", "#D55E00"),
        ("blackbox_transformer", "T", "#009E73"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(3.35, 2.9))
    for row, dataset in enumerate(("monkey", "human")):
        output_dir = (
            ROOT / "outputs" / "experiments" / f"exp_closed_loop_{dataset}" / "500ep_1300step"
        )
        values = {"score": [], "steps": []}
        labels = []
        colors = []
        for stem, label, color in policies:
            path = output_dir / f"episodes__{dataset}_{stem}.csv"
            if not path.exists():
                continue
            with path.open(encoding="utf-8", newline="") as handle:
                rows = [item for item in csv.DictReader(handle) if item.get("score", "").strip()]
            values["score"].append([float(item["score"]) for item in rows])
            values["steps"].append([min(1300, int(item["steps"])) for item in rows])
            labels.append(label)
            colors.append(color)
        for col, (metric, ylabel) in enumerate((("steps", "Survival"), ("score", "Score"))):
            ax = axes[row, col]
            violin = ax.violinplot(
                values[metric],
                positions=np.arange(len(labels)),
                showmeans=True,
                showmedians=True,
                showextrema=False,
                widths=0.72,
            )
            for body, color in zip(violin["bodies"], colors):
                body.set_facecolor(color)
                body.set_edgecolor(color)
                body.set_alpha(0.62)
            violin["cmeans"].set_color("black")
            violin["cmeans"].set_linewidth(0.8)
            violin["cmedians"].set_color("white")
            violin["cmedians"].set_linewidth(1.1)
            # A dark outline keeps the white median visible in pale/narrow violins.
            import matplotlib.patheffects as path_effects
            violin["cmedians"].set_path_effects([
                path_effects.Stroke(linewidth=1.8, foreground="#555555"),
                path_effects.Normal(),
            ])
            violin["cmedians"].set_zorder(5)
            ax.set_xticks(np.arange(len(labels)), [str(i) for i in range(1, len(labels) + 1)])
            ax.tick_params(axis="both", labelsize=9)
            ax.locator_params(axis="y", nbins=4)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.set_xlabel("Policy", fontsize=9)
            panel = chr(ord("A") + row * 2 + col)
            species = "Macaque" if dataset == "monkey" else "Human"
            ax.set_title(f"{panel}  {species} {ylabel.lower()}", loc="left", fontsize=9)
    fig.subplots_adjust(hspace=0.85, wspace=0.46)
    save(fig, "closed_loop_violin")


def main() -> None:
    style()
    ablation()
    manifold()
    pruning()
    closed_loop()


if __name__ == "__main__":
    main()
