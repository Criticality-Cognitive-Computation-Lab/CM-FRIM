"""Prepare isolated run directories and print or execute study commands."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .common import DEFAULT_CONFIG, HERE, level_name, load_config, resolve_from_reasoning_root


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        return
    try:
        target.symlink_to(source.resolve())
    except OSError:
        shutil.copy2(source, target)


def command(module: str, config_path: str, games: int, extra: list[str] | None = None) -> list[str]:
    return [
        sys.executable,
        "-m",
        module,
        "--config",
        config_path,
        "--games",
        str(games),
        *(extra or []),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--games", type=int, nargs="*")
    parser.add_argument("--stage", choices=["fit", "evaluate", "both"], default="both")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    study = load_config(args.config)
    levels = args.games or study["requested_training_games"]
    source_dir = resolve_from_reasoning_root(study["source_data_dir"])

    for games in levels:
        if games not in study["requested_training_games"]:
            raise ValueError(f"Unknown level {games}")
        level = level_name(games)
        generated = HERE / "generated_data" / f"train_{games:04d}.npz"
        if not generated.exists():
            raise FileNotFoundError(f"Run prepare_subsets first: {generated}")
        run_data = HERE / "run_data" / level
        link_or_copy(generated, run_data / "train.npz")
        link_or_copy(source_dir / study["validation_file"], run_data / "val.npz")
        link_or_copy(source_dir / study["test_file"], run_data / "test.npz")

        commands: list[list[str]] = []
        if args.stage in {"fit", "both"}:
            extra = []
            if args.epochs:
                extra += ["--epochs", str(args.epochs)]
            if args.device:
                extra += ["--device", args.device]
            if args.no_amp:
                extra.append("--no-amp")
            commands.append(command("part5_exp.convergence.run_fit", args.config, games, extra))
        if args.stage in {"evaluate", "both"}:
            extra = ["--device", args.device] if args.device else []
            commands.append(
                command("part5_exp.convergence.evaluate_interventions", args.config, games, extra)
            )
        for cmd in commands:
            print(" ".join(cmd), flush=True)
            if args.execute:
                env = os.environ.copy()
                env["PYTHONHASHSEED"] = str(study["seed"])
                subprocess.run(cmd, check=True, cwd=HERE.parents[1], env=env)


if __name__ == "__main__":
    main()
