"""Shared paths and provenance checks for the E5 analyses."""

from __future__ import annotations

import hashlib
from pathlib import Path

from part5_exp.control_utils.paths import OUTPUTS, REASONING


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fit_paths(dataset: str, seed: int, output_root: Path = OUTPUTS) -> tuple[Path, Path]:
    if dataset not in {"human", "monkey"}:
        raise ValueError(f"Unknown dataset: {dataset}")
    if seed == 42:
        checkpoint = REASONING / "outputs/models" / dataset / "best.pt"
        data_dir = REASONING / "outputs/preprocessed" / dataset
    else:
        run = output_root / "independent_fits" / dataset / f"seed{seed}"
        checkpoint = run / "checkpoints/best.pt"
        data_dir = run / "data"
    for path in (checkpoint, data_dir / "train.npz", data_dir / "val.npz", data_dir / "test.npz"):
        if not path.exists():
            raise FileNotFoundError(path)
    return checkpoint, data_dir


def new_output(path: Path) -> Path:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing result: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
