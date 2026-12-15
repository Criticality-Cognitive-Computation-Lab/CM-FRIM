"""Seeded wrapper around the unchanged part3_model.train entry point."""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

from .common import DEFAULT_CONFIG, HERE, level_name, load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.games not in config["requested_training_games"]:
        raise ValueError(f"Unknown level {args.games}")

    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))

    level = level_name(args.games)
    data_dir = HERE / "run_data" / level
    output_dir = HERE / "outputs" / level / "checkpoints"
    if not (data_dir / "train.npz").exists():
        raise FileNotFoundError(f"Run prepare/run_convergence.py first: {data_dir}")

    from part3_model.train import main as train_main

    sys.argv = [
        "part3_model.train",
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(output_dir),
        "--device",
        args.device or config["device"],
        "--epochs",
        str(args.epochs or config["epochs"]),
        "--batch-size",
        str(config["batch_size"]),
        "--seq-length",
        str(config["sequence_length"]),
    ]
    if args.no_amp:
        sys.argv.append("--no-amp")
    train_main()


if __name__ == "__main__":
    main()
