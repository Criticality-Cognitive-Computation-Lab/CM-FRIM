"""Create deterministic nested macaque training subsets and provenance manifests."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np

from .common import (
    DEFAULT_CONFIG,
    HERE,
    level_name,
    load_config,
    record_path,
    resolve_from_reasoning_root,
    sha256_file,
    write_json,
)


def game_slices(
    is_first_frame: np.ndarray, min_frames: int = 4
) -> tuple[list[slice], list[slice], int]:
    starts = np.flatnonzero(is_first_frame)
    if len(starts) == 0:
        raise ValueError("is_first_frame contains no game boundary")
    # Match SequenceDataset exactly: frames before the first marked boundary
    # are not assigned to a game and are excluded.
    leading_unassigned_frames = int(starts[0])
    ends = np.r_[starts[1:], len(is_first_frame)]
    accepted, filtered = [], []
    for start, end in zip(starts, ends):
        target = slice(int(start), int(end))
        (accepted if end - start >= min_frames else filtered).append(target)
    return accepted, filtered, leading_unassigned_frames


def concatenate_games(source: np.lib.npyio.NpzFile, selected: list[slice]) -> dict[str, np.ndarray]:
    indices = np.concatenate([np.arange(item.start, item.stop) for item in selected])
    result = {key: source[key][indices] for key in source.files}
    result["is_first_frame"] = np.zeros(len(indices), dtype=bool)
    cursor = 0
    for item in selected:
        result["is_first_frame"][cursor] = True
        cursor += item.stop - item.start
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--force", action="store_true", help="replace generated subset files")
    args = parser.parse_args()

    config = load_config(args.config)
    source_dir = resolve_from_reasoning_root(config["source_data_dir"])
    train_path = source_dir / "train.npz"
    val_path = source_dir / config["validation_file"]
    test_path = source_dir / config["test_file"]
    for path in (train_path, val_path, test_path):
        if not path.exists():
            raise FileNotFoundError(path)

    with np.load(train_path, allow_pickle=True) as source:
        games, filtered, leading_unassigned = game_slices(source["is_first_frame"])
        rng = np.random.default_rng(config["seed"])
        permutation = rng.permutation(len(games)).tolist()
        requested_levels = config["requested_training_games"]

        manifest = {
            "study_id": config["study_id"],
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "sampling_seed": config["seed"],
            "sampling_unit": "complete game",
            "nested_subsets": True,
            "minimum_game_frames": 4,
            "source": {
                "train": record_path(train_path),
                "validation": record_path(val_path),
                "test": record_path(test_path),
                "train_sha256": sha256_file(train_path),
                "validation_sha256": sha256_file(val_path),
                "test_sha256": sha256_file(test_path),
                "raw_game_boundaries": len(games) + len(filtered),
                "eligible_training_games": len(games),
                "filtered_short_games": len(filtered),
                "leading_unassigned_frames": leading_unassigned,
            },
            "levels": [],
        }

        generated_dir = HERE / "generated_data"
        generated_dir.mkdir(exist_ok=True)
        for requested in requested_levels:
            actual = min(int(requested), len(games))
            selected_ids = permutation[:actual]
            selected = [games[index] for index in selected_ids]
            output_path = generated_dir / f"train_{requested:04d}.npz"
            if output_path.exists() and not args.force:
                raise FileExistsError(f"{output_path} exists; pass --force to regenerate")
            arrays = concatenate_games(source, selected)
            np.savez_compressed(output_path, **arrays)
            manifest["levels"].append(
                {
                    "label": level_name(requested),
                    "requested_games": int(requested),
                    "actual_games": actual,
                    "n_frames": int(len(arrays["labels"])),
                    "selected_game_indices": selected_ids,
                    "output": record_path(output_path),
                    "output_sha256": sha256_file(output_path),
                    "label_distribution": {
                        str(label): int((arrays["labels"] == label).sum())
                        for label in np.unique(arrays["labels"])
                    },
                }
            )

    manifest_path = HERE / "manifests" / "nested_subsets_seed42.json"
    write_json(manifest_path, manifest)
    print(f"Wrote {manifest_path}")
    for level in manifest["levels"]:
        print(
            f"{level['label']}: requested={level['requested_games']} "
            f"actual={level['actual_games']} frames={level['n_frames']}"
        )


if __name__ == "__main__":
    main()
