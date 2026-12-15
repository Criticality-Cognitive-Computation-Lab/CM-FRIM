"""Rerun the selected CM-FRIM checkpoint under the current E1 simulator."""

from __future__ import annotations

import argparse
import csv
import numpy as np
import torch
from pathlib import Path

from part5_exp.control_utils.paths import OUTPUTS, REASONING, save_json
from part5_exp.persistence_control.baseline import map_string


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["human", "monkey"], default="monkey")
    parser.add_argument("--checkpoint")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=1300)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", help="Optional output CSV path, useful for a smoke run")
    parser.add_argument("--map-csv", help="Explicit raw CSV supplying the initial map")
    args = parser.parse_args()
    from part4_env.pacman_sim import PacManSim
    from part4_env.runner import ClosedLoopRunner
    from part5_exp.utils import load_model_and_config
    dataset = args.dataset
    checkpoint = args.checkpoint or str(REASONING / "outputs/models" / dataset / "best.pt")
    board = map_string(dataset, args.map_csv)
    n_ghosts = 2 if dataset == "monkey" else 4
    probe = PacManSim(board, n_ghosts=n_ghosts, seed=0, max_steps=args.max_steps)
    if not probe._initial_beans:
        raise ValueError(f"{dataset} map has no embedded beans; current-simulator comparison is invalid")
    model, _ = load_model_and_config(checkpoint, args.device)
    model.eval()
    rng = np.random.RandomState(42)
    env_seeds = rng.randint(0, 2**31 - 1, size=args.episodes)
    policy_seeds = rng.randint(0, 2**31 - 1, size=args.episodes)
    output = Path(args.output) if args.output else (
        OUTPUTS / "persistence_control" / dataset / f"episodes__{dataset}_cmfrim_current.csv"
    )
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "policy", "env_seed", "policy_seed", "score", "steps",
              "death", "reached_cap", "illegal_action_count", "termination_reason"]
    rows = []
    for i, (seed, policy_seed) in enumerate(zip(env_seeds, policy_seeds)):
        # This makes model sampling reproducible without changing the environment seed.
        torch.manual_seed(int(policy_seed))
        simulator = PacManSim(board, n_ghosts=n_ghosts, seed=int(seed), max_steps=args.max_steps)
        result = ClosedLoopRunner(model, simulator, deterministic=False, device=args.device).run_episode()
        rows.append({
            "dataset": dataset, "policy": "cmfrim_current", "env_seed": int(seed),
            "policy_seed": int(policy_seed), "score": result["total_score"],
            "steps": result["survival_steps"], "death": int(result["deaths"]),
            "reached_cap": int(result["terminal_reason"] == "timeout"),
            "illegal_action_count": result["illegal_actions"],
            "termination_reason": result["terminal_reason"],
        })
        if (i + 1) % 25 == 0 or i + 1 == args.episodes:
            print(f"{dataset}: {i + 1}/{args.episodes} model episodes", flush=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    save_json(output.with_suffix(".json"), {
        "checkpoint": checkpoint, "simulator_source": "reasoningMachine/part4_env/pacman_sim.py",
        "map_csv": args.map_csv,
        "n_episodes": args.episodes, "max_steps": args.max_steps,
        "mean_score": float(np.mean([r["score"] for r in rows])),
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
        "death_rate": float(np.mean([r["death"] for r in rows])),
    })
    print(output)


if __name__ == "__main__":
    main()
