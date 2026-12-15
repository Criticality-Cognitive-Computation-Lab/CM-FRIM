"""Plot a single-column appendix figure from aggregated results."""

from __future__ import annotations

import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import HERE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", default=str(HERE / "outputs" / "aggregate" / "convergence_results.csv")
    )
    args = parser.parse_args()
    with open(args.input, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError("No aggregated rows")
    nested = [row for row in rows if row["source"] == "nested_35_epoch"]
    reference = [row for row in rows if row["source"] == "existing_full_reference"]
    x = [int(row["actual_games"]) for row in nested]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8,
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
        }
    )
    colors = ["#0072B2", "#D55E00"]
    fig, axes = plt.subplots(2, 1, figsize=(3.3, 4.15), sharex=True)
    panels = [
        [
            ("fixed_predicate_semantics_delta_nll", "Concept meaning held constant"),
            ("no_fast_delta_nll", "Fast path removed"),
        ],
        [
            ("mean_availability_delta_nll", "Rule influence held at mean"),
            ("fully_static_delta_nll", "Fully context-independent"),
        ],
    ]
    for ax, specs in zip(axes, panels):
        for color, (column, label) in zip(colors, specs):
            ax.plot(x, [float(row[column]) for row in nested], "o-", color=color, label=label)
            if reference:
                ax.plot(
                    int(reference[0]["actual_games"]),
                    float(reference[0][column]),
                    marker="D",
                    markersize=5,
                    linestyle="none",
                    color=color,
                )
        ax.axhline(0, color="0.4", linewidth=0.8)
        ax.set_ylabel(r"$\Delta$ validation NLL")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, fontsize=7)
    axes[-1].set_xlabel("Macaque training games")
    fig.tight_layout(pad=0.5)
    output_dir = HERE / "outputs" / "aggregate"
    fig.savefig(output_dir / "convergence.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "convergence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
