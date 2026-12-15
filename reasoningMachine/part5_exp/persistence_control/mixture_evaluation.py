"""E4: test whether CM-FRIM adds predictive information beyond action persistence.

The persistence distribution uses the previous recorded action. Its lapse is
calibrated on training data. A single probability-mixture weight is selected on
validation data, then frozen for every held-out test comparison. Complete games
are the resampling units for paired bootstrap intervals.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from part5_exp.control_utils.paths import OUTPUTS, REASONING, save_json
from part5_exp.persistence_control.baseline import choose, offline


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_games(
    models: dict[str, torch.nn.Module],
    data_path: Path,
    seq_length: int,
    batch_size: int,
    lapse: float,
    device: torch.device,
) -> list[dict[str, np.ndarray]]:
    """Collect aligned action probabilities for the same eligible frames."""
    from part3_model.model import CMFRIM
    from part3_model.train import SequenceDataset, collate_games

    dataset = SequenceDataset(str(data_path), seq_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_games)
    for model in models.values():
        model.eval()

    games: list[dict[str, np.ndarray]] = []
    with torch.no_grad():
        for batch in loader:
            state = batch["s_t"].to(device)
            action = batch["f_t"].to(device)
            legal = batch["legal_t"].to(device)
            labels = batch["label"]
            previous = batch["p_t"]
            mask = batch["mask"]
            features = CMFRIM.build_x_t_batch(state, action, legal).to(device)
            game_rows: list[dict[str, list]] = [
                {"labels": [], "persistence": [], **{name: [] for name in models}}
                for _ in range(state.shape[0])
            ]
            for model in models.values():
                model.reset_context()

            for t in range(state.shape[1]):
                if not mask[:, t].bool().any():
                    continue
                # First-frame predictions still update each model's context.
                predictions = {
                    name: model(state[:, t], action[:, t], legal[:, t], x_t=features[:, t])["pi"]
                    for name, model in models.items()
                }
                if t == 0:
                    continue
                eligible = mask[:, t].bool() & previous[:, t].bool().any(dim=1)
                for game_index in torch.where(eligible)[0].tolist():
                    target = int(labels[game_index, t])
                    prior_action = int(previous[game_index, t].argmax())
                    legal_mask = legal[game_index, t].cpu().numpy()
                    persistence_action = choose(prior_action, legal_mask)
                    persistence_prob = np.full(4, lapse / 4, dtype=np.float64)
                    persistence_prob[persistence_action] = 1 - 3 * lapse / 4
                    row = game_rows[game_index]
                    row["labels"].append(target)
                    row["persistence"].append(persistence_prob)
                    for name, prediction in predictions.items():
                        row[name].append(prediction[game_index].cpu().numpy().astype(np.float64))

            for model in models.values():
                model.detach_context()
            for rows in game_rows:
                if not rows["labels"]:
                    raise ValueError("A test game has no eligible non-first frames")
                games.append({
                    key: np.asarray(values, dtype=np.int64 if key == "labels" else np.float64)
                    for key, values in rows.items()
                })
    if len(games) != len(dataset):
        raise AssertionError("Game alignment changed during evaluation")
    return games


def nll_and_accuracy(probabilities: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    target_prob = probabilities[np.arange(len(labels)), labels]
    if np.any(target_prob <= 0):
        raise ValueError("Non-positive probability for a recorded action")
    return float(-np.log(target_prob).sum()), float((probabilities.argmax(axis=1) == labels).sum())


def choose_weight(
    validation_games: list[dict[str, np.ndarray]], grid_size: int, source: str = "cmfrim"
) -> tuple[float, list[dict]]:
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2")
    all_labels = np.concatenate([game["labels"] for game in validation_games])
    baseline = np.concatenate([game["persistence"] for game in validation_games])
    model_probabilities = np.concatenate([game[source] for game in validation_games])
    curve = []
    for weight in np.linspace(0.0, 1.0, grid_size):
        mixed = weight * model_probabilities + (1 - weight) * baseline
        loss_sum, _ = nll_and_accuracy(mixed, all_labels)
        curve.append({"cmfrim_weight": float(weight), "nll": loss_sum / len(all_labels)})
    selected = min(curve, key=lambda row: row["nll"])
    return selected["cmfrim_weight"], curve


def summarize_test(
    games: list[dict[str, np.ndarray]], weight: float, bootstrap_reps: int, seed: int
) -> tuple[dict, list[dict]]:
    if bootstrap_reps < 1:
        raise ValueError("bootstrap_reps must be positive")
    per_game = []
    for index, game in enumerate(games):
        labels = game["labels"]
        distributions = {
            "persistence": game["persistence"],
            "cmfrim": game["cmfrim"],
            "mixture": weight * game["cmfrim"] + (1 - weight) * game["persistence"],
        }
        for intervention in ("meaning_held_constant", "no_fast"):
            if intervention in game:
                distributions[f"{intervention}_mixture"] = (
                    weight * game[intervention] + (1 - weight) * game["persistence"]
                )
        row = {"game_index": index, "n_frames": len(labels)}
        for name, probabilities in distributions.items():
            loss_sum, hit_count = nll_and_accuracy(probabilities, labels)
            row[f"{name}_loss_sum"] = loss_sum
            row[f"{name}_hit_count"] = int(hit_count)
        per_game.append(row)

    n_frames = sum(row["n_frames"] for row in per_game)
    sources = [name.removesuffix("_loss_sum") for name in per_game[0] if name.endswith("_loss_sum")]
    metrics = {
        name: {
            "nll": sum(row[f"{name}_loss_sum"] for row in per_game) / n_frames,
            "top1_accuracy": sum(row[f"{name}_hit_count"] for row in per_game) / n_frames,
        }
        for name in sources
    }

    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(per_game), size=(bootstrap_reps, len(per_game)))
    counts = np.asarray([row["n_frames"] for row in per_game], dtype=np.float64)
    denominators = counts[sampled].sum(axis=1)
    comparisons = {}
    for source in sources:
        if source == "mixture":
            continue
        differences = np.asarray(
            [row[f"{source}_loss_sum"] - row["mixture_loss_sum"] for row in per_game],
            dtype=np.float64,
        )
        draws = differences[sampled].sum(axis=1) / denominators
        estimate = float(differences.sum() / n_frames)
        comparisons[f"mixture_improvement_over_{source}"] = {
            "delta_nll": estimate,
            "bootstrap_95_ci": [float(x) for x in np.quantile(draws, [0.025, 0.975])],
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
    result_path = output_dir / "result.json"
    per_game_path = output_dir / "per_game.csv"
    if result_path.exists() or per_game_path.exists():
        raise FileExistsError(f"E4 output already exists in {output_dir}; refusing to overwrite")

    checkpoint = REASONING / "outputs/models" / args.dataset / "best.pt"
    paths = {
        split: REASONING / "outputs/preprocessed" / args.dataset / f"{split}.npz"
        for split in ("train", "val", "test")
    }
    model, config = load_model_and_config(str(checkpoint), args.device)
    model.eval()
    device = torch.device(args.device)
    _, lapse = offline(args.dataset, None)

    validation_games = collect_games(
        {"cmfrim": model}, paths["val"], config.seq_length, config.batch_size, lapse, device
    )
    weight, curve = choose_weight(validation_games, args.grid_size)
    models = {
        "cmfrim": model,
        "meaning_held_constant": make_fixed_predicate_semantics(model).to(device).eval(),
        "no_fast": make_no_fast(model).to(device).eval(),
    }
    test_games = collect_games(
        models, paths["test"], config.seq_length, config.batch_size, lapse, device
    )
    test_summary, per_game = summarize_test(test_games, weight, args.bootstrap_reps, args.seed)
    result = {
        "experiment": "E4",
        "dataset": args.dataset,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "data_sha256": {split: file_sha256(path) for split, path in paths.items()},
        "selection": "Non-first game frames with a defined previous recorded action",
        "persistence_input": "Previous recorded action; first legal action if blocked",
        "persistence_lapse_train_only": lapse,
        "probability_formula": "mixture = w * CM-FRIM + (1 - w) * persistence",
        "weight_selection": {
            "split": "validation",
            "grid_size": args.grid_size,
            "cmfrim_weight": weight,
            "n_games": len(validation_games),
            "n_frames": sum(len(game["labels"]) for game in validation_games),
            "curve": curve,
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
        "intervention_protocol": "Use the full model's validation-selected weight for all test-only interventions",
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
