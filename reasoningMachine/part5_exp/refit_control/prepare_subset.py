"""Create one reproducible 62-game macaque subset from complete games."""

from __future__ import annotations

import argparse
import hashlib
import numpy as np

from part5_exp.control_utils.paths import OUTPUTS, REASONING, save_json


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--games", type=int, default=62)
    parser.add_argument("--output-root", type=__import__('pathlib').Path, default=OUTPUTS)
    args = parser.parse_args()
    source = REASONING / "outputs/preprocessed/monkey/train.npz"
    target = args.output_root / "matched_games" / f"macaque_{args.games}_subset_seed{args.seed}.npz"
    manifest = target.with_suffix(".json")
    if target.exists() or manifest.exists():
        raise FileExistsError(f"Subset already exists: {target}. Existing data are never overwritten.")
    with np.load(source, allow_pickle=True) as data:
        starts = np.flatnonzero(data["is_first_frame"])
        ends = np.r_[starts[1:], len(data["labels"])]
        games = [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= 4]
        if len(games) < args.games:
            raise ValueError(f"Only {len(games)} eligible games; requested {args.games}")
        selected = np.random.default_rng(args.seed).permutation(len(games))[:args.games]
        indices = np.concatenate([np.arange(*games[int(i)]) for i in selected])
        arrays = {name: data[name][indices] for name in data.files}
    arrays["is_first_frame"] = np.zeros(len(indices), dtype=bool)
    cursor = 0
    for i in selected:
        arrays["is_first_frame"][cursor] = True
        a, b = games[int(i)]
        cursor += b - a
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **arrays)
    save_json(manifest, {
        "source": str(source), "source_sha256": sha256(source),
        "subset": str(target), "subset_sha256": sha256(target),
        "seed": args.seed, "n_games": args.games, "n_frames": len(indices),
        "source_game_indices": [int(i) for i in selected],
    })
    print(target)
    print(manifest)


if __name__ == "__main__":
    main()
