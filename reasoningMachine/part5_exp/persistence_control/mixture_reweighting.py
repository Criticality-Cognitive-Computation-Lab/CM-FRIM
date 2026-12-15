"""E4 sensitivity check: let each intervention choose its own validation weight.

This checks whether the full CM-FRIM mixture's advantage persists when the
held-constant-meaning and no-fast mixtures are each reweighted fairly on the
validation split. Test data are never used to choose a mixture weight.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from part5_exp.control_utils.paths import OUTPUTS, REASONING, save_json
from part5_exp.persistence_control.mixture_evaluation import (
    choose_weight,
    collect_games,
    file_sha256,
    nll_and_accuracy,
)
from part5_exp.persistence_control.baseline import offline


def summarize(
    games: list[dict[str, np.ndarray]],
    weights: dict[str, float],
    bootstrap_reps: int,
    seed: int,
) -> tuple[dict, list[dict]]:
    if bootstrap_reps < 1:
        raise ValueError("bootstrap_reps must be positive")
    per_game = []
    for game_index, game in enumerate(games):
        labels = game["labels"]
        row = {"game_index": game_index, "n_frames": len(labels)}
        for source, weight in weights.items():
            probabilities = weight * game[source] + (1 - weight) * game["persistence"]
            loss_sum, hits = nll_and_accuracy(probabilities, labels)
            row[f"{source}_mixture_loss_sum"] = loss_sum
            row[f"{source}_mixture_hit_count"] = int(hits)
        per_game.append(row)

    n_frames = sum(row["n_frames"] for row in per_game)
    metrics = {
        name: {
            "nll": sum(row[f"{name}_mixture_loss_sum"] for row in per_game) / n_frames,
            "top1_accuracy": sum(row[f"{name}_mixture_hit_count"] for row in per_game) / n_frames,
        }
        for name in weights
    }
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(per_game), size=(bootstrap_reps, len(per_game)))
    frame_counts = np.asarray([row["n_frames"] for row in per_game], dtype=np.float64)
    denominators = frame_counts[draws].sum(axis=1)
    comparisons = {}
    for intervention in ("meaning_held_constant", "no_fast"):
        differences = np.asarray(
            [
                row[f"{intervention}_mixture_loss_sum"] - row["cmfrim_mixture_loss_sum"]
                for row in per_game
            ],
            dtype=np.float64,
        )
        intervals = np.quantile(differences[draws].sum(axis=1) / denominators, [0.025, 0.975])
        comparisons[f"full_improvement_over_reweighted_{intervention}"] = {
            "delta_nll": float(differences.sum() / n_frames),
            "bootstrap_95_ci": [float(x) for x in intervals],
        }
    return {"n_games": len(games), "n_frames": n_frames, "metrics": metrics, "comparisons": comparisons}, per_game


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("human", "monkey"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--grid-size", type=int, default=101)
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=OUTPUTS)
    args = parser.parse_args()

    from part5_exp.ablation.run import make_fixed_predicate_semantics, make_no_fast
    from part5_exp.utils import load_model_and_config

    output_dir = args.output_root / "persistence_mixture" / args.dataset
    result_path = output_dir / "reweighted_ablations.json"
    per_game_path = output_dir / "reweighted_per_game.csv"
    if result_path.exists() or per_game_path.exists():
        raise FileExistsError(f"Reweighted E4 output already exists in {output_dir}")

    checkpoint = REASONING / "outputs/models" / args.dataset / "best.pt"
    paths = {
        split: REASONING / "outputs/preprocessed" / args.dataset / f"{split}.npz"
        for split in ("train", "val", "test")
    }
    model, config = load_model_and_config(str(checkpoint), args.device)
    device = torch.device(args.device)
    _, lapse = offline(args.dataset, None)
    models = {
        "cmfrim": model.to(device).eval(),
        "meaning_held_constant": make_fixed_predicate_semantics(model).to(device).eval(),
        "no_fast": make_no_fast(model).to(device).eval(),
    }
    validation_games = collect_games(
        models, paths["val"], config.seq_length, config.batch_size, lapse, device
    )
    weights = {
        name: choose_weight(validation_games, args.grid_size, source=name)[0]
        for name in models
    }
    test_games = collect_games(
        models, paths["test"], config.seq_length, config.batch_size, lapse, device
    )
    test_summary, per_game = summarize(test_games, weights, args.bootstrap_reps, args.seed)
    result = {
        "experiment": "E4 reweighted-ablation sensitivity check",
        "dataset": args.dataset,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "data_sha256": {split: file_sha256(path) for split, path in paths.items()},
        "selection": "Non-first game frames with a defined previous recorded action",
        "persistence_lapse_train_only": lapse,
        "weight_selection": {
            "split": "validation",
            "grid_size": args.grid_size,
            "model_weights": weights,
            "n_games": len(validation_games),
            "n_frames": sum(len(game["labels"]) for game in validation_games),
        },
        "test": test_summary,
        "bootstrap": {
            "unit": "complete held-out game",
            "paired": True,
            "repetitions": args.bootstrap_reps,
            "seed": args.seed,
            "interval": "percentile 95%",
            "interpretation": "Positive delta_nll means the full mixture has lower NLL",
        },
        "protocol": "Each model condition chooses its own mixture weight on validation; test weights are frozen",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with per_game_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_game[0]))
        writer.writeheader()
        writer.writerows(per_game)
    save_json(result_path, result)
    print(result_path)
    print({name: round(values["nll"], 4) for name, values in test_summary["metrics"].items()})


if __name__ == "__main__":
    main()
