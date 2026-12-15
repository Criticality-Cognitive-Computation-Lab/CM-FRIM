"""Matched-frame CM-FRIM versus LSTM comparisons by pre-defined situation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from part5_exp.control_utils.paths import OUTPUTS, REASONING, save_json
from part5_exp.control_utils.provenance import fit_paths, new_output, sha256


def _predict_game(model, game: dict, device: torch.device) -> np.ndarray:
    """Keep the original within-game recurrence and offline inference convention."""
    model.eval()
    model.reset_context()
    probabilities = []
    with torch.no_grad():
        for t in range(game["s_t"].shape[0]):
            state = game["s_t"][t:t + 1].to(device)
            action = game["f_t"][t:t + 1].to(device)
            legal = game["legal_t"][t:t + 1].to(device)
            output = model(state, action, legal)
            probabilities.append(output["pi"][0].detach().cpu().numpy())
    return np.asarray(probabilities, dtype=np.float64)


def _summarize(rows: list[dict], group: str, rng: np.random.Generator,
               bootstrap_repetitions: int) -> dict:
    selected = [row for row in rows if row["scenario"] == group]
    if not selected:
        return {"frames": 0, "games": 0}
    by_game: dict[int, list[dict]] = {}
    for row in selected:
        by_game.setdefault(row["game_id"], []).append(row)
    # Resampling whole games preserves within-game dependence and multiplicity.
    totals = np.asarray([
        [len(items),
         sum(item["cmfrim_nll"] for item in items),
         sum(item["lstm_nll"] for item in items),
         sum(item["cmfrim_hit"] for item in items),
         sum(item["lstm_hit"] for item in items)]
        for items in by_game.values()
    ], dtype=np.float64)
    combined = totals.sum(axis=0)
    nll_advantage = (combined[2] - combined[1]) / combined[0]
    acc_advantage = (combined[3] - combined[4]) / combined[0]
    picks = rng.integers(0, len(totals), size=(bootstrap_repetitions, len(totals)))
    sampled = totals[picks].sum(axis=1)
    valid = sampled[:, 0] > 0
    nll_draws = (sampled[valid, 2] - sampled[valid, 1]) / sampled[valid, 0]
    acc_draws = (sampled[valid, 3] - sampled[valid, 4]) / sampled[valid, 0]
    return {
        "frames": int(combined[0]), "games": len(totals),
        "cmfrim_nll": float(combined[1] / combined[0]),
        "lstm_nll": float(combined[2] / combined[0]),
        "cmfrim_accuracy": float(combined[3] / combined[0]),
        "lstm_accuracy": float(combined[4] / combined[0]),
        "cmfrim_nll_advantage": float(nll_advantage),
        "cmfrim_nll_advantage_ci95": np.quantile(nll_draws, [0.025, 0.975]).tolist(),
        "cmfrim_accuracy_advantage": float(acc_advantage),
        "cmfrim_accuracy_advantage_ci95": np.quantile(acc_draws, [0.025, 0.975]).tolist(),
    }


def run(dataset: str, device_name: str = "cuda", bootstrap_repetitions: int = 5000,
        max_games: int | None = None, output_root: Path = OUTPUTS,
        refresh_result: bool = False) -> Path:
    """Evaluate both submitted checkpoints on identical held-out frames."""
    from part3_model.train import SequenceDataset
    from part5_exp.baselines.blackbox_lstm import BlackBoxLSTM
    from part5_exp.utils import load_model_and_config

    checkpoint, data_dir = fit_paths(dataset, 42, output_root)
    baseline_checkpoint = REASONING / "outputs/baselines" / dataset / "blackbox_lstm.pt"
    if not baseline_checkpoint.exists():
        raise FileNotFoundError(baseline_checkpoint)
    output_dir = output_root / "scenario_analysis" / dataset
    name = "smoke" if max_games else "result"
    output_json = output_dir / f"{name}.json"
    output_csv = output_dir / f"{name}_per_frame.csv"
    if refresh_result:
        if not output_json.exists() or not output_csv.exists():
            raise FileNotFoundError("Both prior scenario outputs are required for a refresh")
        previous_result = json.loads(output_json.read_text(encoding="utf-8"))
        if (previous_result.get("dataset") != dataset
                or previous_result["sha256"]["cmfrim"] != sha256(checkpoint)
                or previous_result["sha256"]["lstm"] != sha256(baseline_checkpoint)
                or previous_result["sha256"]["test_npz"] != sha256(data_dir / "test.npz")):
            raise ValueError("Existing scenario result provenance does not match")
    else:
        new_output(output_json)
        new_output(output_csv)
    device = torch.device(device_name)
    cmfrim, config = load_model_and_config(str(checkpoint), device_name)
    cmfrim.to(device).eval()
    lstm = BlackBoxLSTM().to(device)
    lstm.load_state_dict(torch.load(baseline_checkpoint, map_location=device, weights_only=True))
    lstm.eval()
    games = SequenceDataset(str(data_dir / "test.npz"), config.seq_length)
    meta = json.loads((REASONING / "outputs/preprocessed" / dataset / "meta.json").read_text())
    d_max = int(meta["d_max"])
    rows: list[dict] = []
    for game_id, game in enumerate(games.games):
        if max_games and game_id >= max_games:
            break
        cm_prob = _predict_game(cmfrim, game, device)
        lstm_prob = _predict_game(lstm, game, device)
        labels = game["label"].numpy()
        legal = game["legal_t"].numpy()
        state = game["s_t"].numpy()
        previous = game["p_t"].numpy()
        if len(cm_prob) != len(labels) or len(lstm_prob) != len(labels):
            raise AssertionError("Model predictions and labels have different lengths")
        for t, label in enumerate(labels):
            base = {
                "game_id": game_id, "frame": t, "label": int(label),
                "cmfrim_nll": float(-np.log(max(cm_prob[t, label], 1e-300))),
                "lstm_nll": float(-np.log(max(lstm_prob[t, label], 1e-300))),
                "cmfrim_hit": int(np.argmax(cm_prob[t]) == label),
                "lstm_hit": int(np.argmax(lstm_prob[t]) == label),
            }
            scenarios = ["all", "junction" if state[t, 16] >= 0.5 else "non_junction"]
            scenarios.append("normal_ghost_within_3_cells" if state[t, 2] > 0 and state[t, 0] <= 3 / d_max + 1e-6
                             else "no_close_normal_ghost")
            scenarios.append("buffered_request" if legal[t, label] < 0.5 else "immediately_executable_request")
            if t > 0 and previous[t].sum() > 0:
                scenarios.append("repeat_previous_recorded_action" if int(np.argmax(previous[t])) == label
                                 else "change_previous_recorded_action")
            for scenario in scenarios:
                rows.append({**base, "scenario": scenario})
        if (game_id + 1) % 25 == 0 or game_id + 1 == min(len(games), max_games or len(games)):
            print(f"[{dataset}] evaluated game {game_id + 1}/{min(len(games), max_games or len(games))}", flush=True)
    if not rows:
        raise RuntimeError("No test frames were evaluated")
    rng = np.random.default_rng(42)
    groups = sorted({row["scenario"] for row in rows})
    summary = {group: _summarize(rows, group, rng, bootstrap_repetitions) for group in groups}
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(output_json, {
        "dataset": dataset, "split": "test", "max_games": max_games,
        "checkpoints": {"cmfrim": str(checkpoint), "lstm": str(baseline_checkpoint)},
        "sha256": {"cmfrim": sha256(checkpoint), "lstm": sha256(baseline_checkpoint),
                   "test_npz": sha256(data_dir / "test.npz")},
        "bootstrap": {"unit": "complete test game", "seed": 42,
                      "repetitions": bootstrap_repetitions},
        "scenario_definitions": {
            "junction": "state_features[16] >= 0.5",
            "normal_ghost_within_3_cells": "normal ghost present and normalized BFS distance <= 3/d_max",
            "buffered_request": "legal_mask[observed_action] < 0.5; this can be a valid cached request",
            "repeat_previous_recorded_action": "observed action matches the recorded previous action, not observed movement",
        },
        "results": summary,
    })
    return output_json


import argparse

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("human", "monkey"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS)
    parser.add_argument('--bootstrap', type=int, default=5000)
    parser.add_argument('--max-games', type=int)
    parser.add_argument('--refresh-result', action='store_true')
    args = parser.parse_args()
    print(run(args.dataset, args.device, args.bootstrap, args.max_games, args.output_root, args.refresh_result), flush=True)

if __name__ == "__main__":
    main()
