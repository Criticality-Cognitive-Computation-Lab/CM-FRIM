"""Run an independent CM-FRIM fit without modifying the original trainer."""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

from part5_exp.control_utils.paths import OUTPUTS, REASONING, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=["independent", "matched_games"], required=True)
    parser.add_argument("--dataset", choices=["human", "monkey"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-root", help="Override output root for isolated smoke tests")
    parser.add_argument("--subset-seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    if args.condition == "matched_games" and args.epochs != 35:
        raise ValueError("E3 uses a common 35-epoch budget for both datasets; pass --epochs 35")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; pass --device cpu")
    output_root = Path(args.output_root) if args.output_root else OUTPUTS
    output = output_root / ("independent_fits" if args.condition == "independent" else "matched_games") / args.dataset / f"seed{args.seed}"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing run: {output}")
    source = REASONING / "outputs/preprocessed" / args.dataset
    if args.condition == "matched_games" and args.dataset == "monkey":
        subset = output_root / "matched_games" / f"macaque_62_subset_seed{args.subset_seed}.npz"
        if not subset.exists():
            raise FileNotFoundError(f"Prepare the complete-game subset first: {subset}")
    else:
        subset = source / "train.npz"
    for name in ("val.npz", "test.npz"):
        if not (source / name).exists():
            raise FileNotFoundError(source / name)
    data_dir = output / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "train.npz").symlink_to(subset.resolve())
    for name in ("val.npz", "test.npz"):
        (data_dir / name).symlink_to((source / name).resolve())

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    os.environ["PYTHONHASHSEED"] = str(args.seed)

    from part3_model import train as trainer
    original = trainer.production_config

    def seeded_config():
        config = original()
        config.seed = args.seed
        return config

    trainer.production_config = seeded_config
    save_json(output / "run.json", {
        "condition": args.condition, "dataset": args.dataset, "seed": args.seed,
        "epochs": args.epochs, "device": args.device, "train": str(subset),
        "validation": str(source / "val.npz"), "test": str(source / "test.npz"),
        "batch_size": 64, "sequence_length": 64,
    })
    sys.argv = ["part3_model.train", "--data-dir", str(data_dir),
                "--output-dir", str(output / "checkpoints"), "--device", args.device,
                "--epochs", str(args.epochs), "--batch-size", "64", "--seq-length", "64"]
    if args.no_amp:
        sys.argv.append("--no-amp")
    trainer.main()


if __name__ == "__main__":
    main()
