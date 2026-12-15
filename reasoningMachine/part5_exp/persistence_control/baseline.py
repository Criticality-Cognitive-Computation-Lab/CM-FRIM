"""E1: previous-direction persistence in held-out data and matched rollouts."""

from __future__ import annotations

import argparse
import csv
import math
import numpy as np
from pathlib import Path

from part5_exp.control_utils.paths import OUTPUTS, REASONING, save_json


def choose(direction: int, legal: np.ndarray) -> int:
    """Continue if possible; otherwise choose the first immediately legal direction."""
    if 0 <= direction < 4 and legal[direction] >= 0.5:
        return direction
    choices = np.flatnonzero(legal >= 0.5)
    return int(choices[0]) if len(choices) else (direction if direction >= 0 else 0)


def offline(dataset: str, lapse: float | None) -> tuple[dict, float]:
    """Evaluate the previous recorded direction, which is the available offline proxy."""
    if lapse is not None and not 0 < lapse < 1:
        raise ValueError("lapse must lie strictly between 0 and 1")
    observations = {}
    for split in ("train", "test"):
        path = REASONING / "outputs/preprocessed" / dataset / f"{split}.npz"
        with np.load(path, allow_pickle=True) as data:
            labels = data["labels"]
            legal = data["legal_mask"]
            prev = data["prev_move"]
            first = data["is_first_frame"]
            selected = []
            targets = []
            n_buffered = 0
            for i in range(len(labels)):
                # A first-frame previous action has no behavioral meaning.
                if first[i] or not np.any(prev[i]):
                    continue
                direction = int(np.argmax(prev[i]))
                selected.append(choose(direction, legal[i]))
                targets.append(int(labels[i]))
                n_buffered += int(legal[i, direction] < 0.5)
        hits = np.asarray(selected) == np.asarray(targets)
        observations[split] = (hits, n_buffered)
    if lapse is None:
        train_accuracy = float(observations["train"][0].mean())
        lapse = float(np.clip(4 * (1 - train_accuracy) / 3, 1e-6, 1 - 1e-6))
    p_hit = 1 - 3 * lapse / 4
    p_miss = lapse / 4
    results = {}
    for split, (hits, n_buffered) in observations.items():
        results[split] = {
            "n_frames": int(len(hits)), "n_buffered_previous_direction": n_buffered,
            "accuracy": float(hits.mean()),
            "nll": float(-(hits.sum() * math.log(p_hit) + (~hits).sum() * math.log(p_miss)) / len(hits)),
        }
    return results, lapse


def map_string(dataset: str, map_csv: str | None = None) -> str:
    import pandas as pd
    raw = REASONING / "project_data" / ("data" if dataset == "monkey" else "data_human") / "train"
    files = [Path(map_csv)] if map_csv else sorted(raw.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No raw map CSV in {raw}")
    frame = pd.read_csv(files[0], nrows=1)
    if "map" not in frame or frame.empty:
        raise ValueError(f"Missing map in {files[0]}")
    return str(frame.iloc[0]["map"])


def closed_loop(dataset: str, episodes: int, max_steps: int, output_dir, map_csv: str | None = None) -> dict:
    from part4_env.pacman_sim import PacManSim
    rng = np.random.RandomState(42)
    env_seeds = rng.randint(0, 2**31 - 1, size=episodes)
    n_ghosts = 2 if dataset == "monkey" else 4
    board = map_string(dataset, map_csv)
    probe = PacManSim(board, n_ghosts=n_ghosts, seed=0, max_steps=max_steps)
    if not probe._initial_beans:
        raise ValueError(
            f"{dataset} raw map has no embedded bean markers. "
            "This simulator would declare a trivial win; use --offline-only "
            "until a validated item-initialization map is available."
        )
    path = output_dir / f"episodes__{dataset}_persistence.csv"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    rows = []
    for i, seed in enumerate(env_seeds):
        simulator = PacManSim(board, n_ghosts=n_ghosts, seed=int(seed), max_steps=max_steps)
        state = simulator.reset()
        illegal_count = 0
        while not state.is_terminal:
            legal = np.array([
                simulator.maze.next_pos(*state.pacman_pos, direction) is not None
                for direction in range(4)
            ])
            action = choose(state.pacman_cached_dir, legal)
            state, _, _, info = simulator.step(action)
            illegal_count += int(info.get("illegal_action", False))
        rows.append({
            "dataset": dataset, "policy": "persistence", "env_seed": int(seed),
            "score": int(state.score), "steps": int(state.steps),
            "death": int(state.terminal_reason == "death"),
            "reached_cap": int(state.terminal_reason == "timeout"),
            "illegal_action_count": illegal_count,
            "termination_reason": state.terminal_reason,
        })
        if (i + 1) % 25 == 0 or i + 1 == episodes:
            print(f"{dataset}: {i + 1}/{episodes} episodes", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {
        "n_episodes": episodes, "max_steps": max_steps, "csv": str(path),
        "mean_score": float(np.mean([r["score"] for r in rows])),
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
        "death_rate": float(np.mean([r["death"] for r in rows])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["human", "monkey"], required=True)
    parser.add_argument("--device", default="cpu", help="Kept for command consistency; E1 is CPU-only")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=1300)
    parser.add_argument("--lapse", type=float, help="Optional fixed lapse; default is train-only calibration")
    parser.add_argument("--offline-only", action="store_true")
    parser.add_argument("--output-root", help="Override output root for isolated smoke tests")
    parser.add_argument("--map-csv", help="Explicit raw CSV supplying the initial map")
    args = parser.parse_args()
    output_root = Path(args.output_root) if args.output_root else OUTPUTS
    out = output_root / "persistence_control" / args.dataset
    report = out / "summary.json"
    if report.exists():
        raise FileExistsError(f"Refusing to overwrite {report}")
    offline_results, chosen_lapse = offline(args.dataset, args.lapse)
    result = {
        "dataset": args.dataset, "lapse": chosen_lapse,
        "lapse_selection": "train-only maximum likelihood" if args.lapse is None else "pre-specified CLI value",
        "offline_definition": "previous recorded action; first frames excluded",
        "closed_loop_definition": "current cached direction if immediately passable",
        "map_csv": args.map_csv,
        "offline": offline_results,
    }
    if not args.offline_only:
        result["closed_loop"] = closed_loop(args.dataset, args.episodes, args.max_steps, out, args.map_csv)
    save_json(report, result)
    print(report)


if __name__ == "__main__":
    main()
