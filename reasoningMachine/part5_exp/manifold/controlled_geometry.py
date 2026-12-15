"""Equal-probe manifold extraction for submitted and newly trained E2 fits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from part5_exp.control_utils.paths import OUTPUTS, save_json
from part5_exp.control_utils.provenance import fit_paths, new_output, sha256


def _exact_probes(model, train_ds, n_probes: int, seed: int):
    """Select exactly J game/frame probes, balancing games where possible."""
    rng = np.random.default_rng(seed)
    n_games = len(train_ds)
    if n_games <= 0 or n_probes <= 0:
        raise ValueError("Probe and game counts must be positive")
    if n_probes <= n_games:
        game_ids = rng.choice(n_games, size=n_probes, replace=False)
    else:
        repetitions, remainder = divmod(n_probes, n_games)
        game_ids = np.concatenate([
            np.repeat(np.arange(n_games), repetitions),
            rng.choice(n_games, size=remainder, replace=False),
        ])
        rng.shuffle(game_ids)
    indices = []
    x_list = []
    labels = []
    used_frames: dict[int, set[int]] = {}
    device = next(model.parameters()).device
    for game_id in game_ids:
        game = train_ds[int(game_id)]
        available = np.setdiff1d(np.arange(len(game["label"])),
                                 np.asarray(sorted(used_frames.get(int(game_id), set())), dtype=int))
        if len(available) == 0:
            raise ValueError("Requested more distinct probes from a game than it has frames")
        frame = int(rng.choice(available))
        used_frames.setdefault(int(game_id), set()).add(frame)
        x = model._build_x_t(game["s_t"][frame:frame + 1].to(device),
                             game["f_t"][frame:frame + 1].to(device),
                             game["legal_t"][frame:frame + 1].to(device))
        x_list.append(x)
        labels.append(int(game["label"][frame]))
        indices.append([int(game_id), frame])
    if len(indices) != n_probes:
        raise AssertionError("The probe count differs from the request")
    return torch.cat(x_list, dim=0), torch.tensor(labels, device=device), indices


def _pr(x: np.ndarray, device: torch.device) -> tuple[float, dict]:
    centered = torch.as_tensor(x, dtype=torch.float64, device=device)
    centered -= centered.mean(dim=0, keepdim=True)
    gram = centered @ centered.T
    eigvals = torch.linalg.eigvalsh(gram).clamp_min(0).cpu().numpy()[::-1]
    total = float(eigvals.sum())
    if total <= 0:
        return 0.0, {"80": 0, "90": 0, "95": 0}
    pr = total * total / float(np.square(eigvals).sum())
    cumulative = np.cumsum(eigvals) / total
    components = {str(level): int(np.searchsorted(cumulative, level / 100) + 1)
                  for level in (80, 90, 95)}
    return pr, components


def _cka(x: np.ndarray, y: np.ndarray, device: torch.device) -> float:
    x_t = torch.as_tensor(x, dtype=torch.float64, device=device)
    y_t = torch.as_tensor(y, dtype=torch.float64, device=device)
    x_t = x_t - x_t.mean(0, keepdim=True)
    y_t = y_t - y_t.mean(0, keepdim=True)
    gx, gy = x_t @ x_t.T, y_t @ y_t.T
    numerator = torch.sum(gx * gy)
    denominator = torch.linalg.vector_norm(gx) * torch.linalg.vector_norm(gy)
    return float((numerator / denominator.clamp_min(1e-15)).cpu())


def _local_pr(context: np.ndarray, semantic: np.ndarray,
              availability: np.ndarray, joint: np.ndarray,
              anchors: int, neighbors: int, device: torch.device) -> dict:
    rng = np.random.default_rng(42)
    n = len(context)
    if n <= neighbors:
        raise ValueError("The frame count must exceed the neighborhood size")
    indices = rng.choice(n, min(anchors, n), replace=False)
    result = {"semantic": [], "availability": [], "joint": []}
    for anchor in indices:
        distance = np.linalg.norm(context - context[anchor], axis=1)
        distance[anchor] = np.inf
        selected = np.argpartition(distance, neighbors)[:neighbors]
        for key, matrix in (("semantic", semantic), ("availability", availability),
                            ("joint", joint)):
            result[key].append(_pr(matrix[selected], device)[0])
    return {key: {"median": float(np.median(values)),
                  "q25": float(np.quantile(values, 0.25)),
                  "q75": float(np.quantile(values, 0.75))}
            for key, values in result.items()}


def run(dataset: str, seed: int, device_name: str = "cuda", n_probes: int = 128,
        max_frames: int = 2000, anchors: int = 50, neighbors: int = 30,
        output_root: Path = OUTPUTS, refresh_result: bool = False,
        balanced_games: int = 0, frames_per_game: int = 0) -> Path:
    from part3_model.train import SequenceDataset, collate_games
    from part5_exp.manifold.extract_contextual_realizations import _process_game
    from part5_exp.utils import load_model_and_config

    checkpoint, data_dir = fit_paths(dataset, seed, output_root)
    output_dir = output_root / "exp_manifold" / dataset / f"seed{seed}"
    if balanced_games < 0 or frames_per_game < 0:
        raise ValueError("Balanced game and frame counts cannot be negative")
    if bool(balanced_games) != bool(frames_per_game):
        raise ValueError("Balanced analysis requires both game and frame counts")
    balanced = balanced_games > 0
    filename = (f"balanced_{balanced_games}x{frames_per_game}.json"
                if balanced else "result.json")
    result_path = output_dir / filename
    if refresh_result:
        if not result_path.exists():
            raise FileNotFoundError(f"Cannot refresh a missing result: {result_path}")
        previous = json.loads(result_path.read_text(encoding="utf-8"))
        if (previous.get("dataset") != dataset or previous.get("fit_seed") != seed
                or previous.get("checkpoint_sha256") != sha256(checkpoint)):
            raise ValueError("Existing result provenance does not match the requested fit")
    else:
        new_output(result_path)
    device = torch.device(device_name)
    model, config = load_model_and_config(str(checkpoint), device_name)
    model.to(device).eval()
    train = SequenceDataset(str(data_dir / "train.npz"), config.seq_length)
    val = SequenceDataset(str(data_dir / "val.npz"), config.seq_length)
    probe_x, probe_a, indices = _exact_probes(model, train, n_probes, 42)
    if len(set(map(tuple, indices))) != n_probes:
        raise AssertionError("Probe frame indices are not unique")
    metadata, contexts, semantic, availability, joint = [], [], [], [], []
    frame_counter, batch_counter = [0], [0]
    gamma = model._gamma if model._override_gamma is None else model._override_gamma
    validation_selection = None
    with torch.no_grad():
        if balanced:
            rng = np.random.default_rng(43)
            eligible = [game_id for game_id, game in enumerate(val.games)
                        if len(game["label"]) >= frames_per_game]
            if len(eligible) < balanced_games:
                raise ValueError("Not enough validation games meet frames-per-game requirement")
            game_ids = sorted(int(value) for value in
                              rng.choice(eligible, balanced_games, replace=False))
            selected_rows = []
            frame_pairs = []
            for game_id in game_ids:
                start = frame_counter[0]
                batch = collate_games([val[game_id]])
                _process_game(model, batch, probe_x, probe_a, device,
                              gamma, model._override_no_residual, None,
                              frame_counter, metadata, contexts, semantic,
                              availability, joint, batch_counter)
                chosen = np.sort(rng.choice(frame_counter[0] - start,
                                            frames_per_game, replace=False))
                selected_rows.extend((start + chosen).tolist())
                frame_pairs.extend([[game_id, int(frame)] for frame in chosen])
            validation_selection = {"game_ids": game_ids, "frames_per_game": frames_per_game,
                                    "frame_indices": frame_pairs, "sampling_seed": 43}
            selected_rows = np.asarray(selected_rows, dtype=int)
        else:
            loader = DataLoader(val, batch_size=1, shuffle=False, collate_fn=collate_games)
            for batch in loader:
                _process_game(model, batch, probe_x, probe_a, device,
                              gamma, model._override_no_residual, max_frames,
                              frame_counter, metadata, contexts, semantic,
                              availability, joint, batch_counter)
                if frame_counter[0] >= max_frames:
                    break
    matrices = {
        "context": np.stack(contexts), "semantic": np.stack(semantic),
        "availability": np.stack(availability), "joint": np.stack(joint),
    }
    if balanced:
        matrices = {name: matrix[selected_rows] for name, matrix in matrices.items()}
    if matrices["semantic"].shape[1] != n_probes * config.K:
        raise AssertionError("Semantic width differs from J x K")
    global_results = {}
    for name, matrix in matrices.items():
        pr, components = _pr(matrix, device)
        global_results[name] = {"participation_ratio": pr,
                                "pca_components": components, "shape": list(matrix.shape)}
    local = _local_pr(matrices["context"], matrices["semantic"],
                      matrices["availability"], matrices["joint"],
                      anchors, neighbors, device)
    cka = _cka(matrices["semantic"], matrices["availability"], device)
    save_json(result_path, {
        "dataset": dataset, "fit_seed": seed, "split": "validation",
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "training_data_sha256": sha256(data_dir / "train.npz"),
        "validation_data_sha256": sha256(data_dir / "val.npz"),
        "probe_sampling_seed": 42, "probe_count": n_probes,
        "probe_indices": indices, "frames": len(matrices["context"]),
        "validation_selection": validation_selection,
        "local_neighborhood": {"anchors": anchors, "neighbors": neighbors},
        "global": global_results, "local": local,
        "semantic_availability_linear_cka": cka,
        "note": "The same exact J is enforced across datasets; the earlier extractor could exceed J when games > J.",
    })
    return result_path


import argparse

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("human", "monkey"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--probes', type=int, default=128)
    parser.add_argument('--max-frames', type=int, default=2000)
    parser.add_argument('--anchors', type=int, default=50)
    parser.add_argument('--neighbors', type=int, default=30)
    parser.add_argument('--balanced-games', type=int, default=0)
    parser.add_argument('--frames-per-game', type=int, default=0)
    parser.add_argument('--refresh-result', action='store_true')
    args = parser.parse_args()
    print(run(args.dataset, args.seed, args.device, args.probes, args.max_frames, args.anchors, args.neighbors, args.output_root, args.refresh_result, args.balanced_games, args.frames_per_game), flush=True)

if __name__ == "__main__":
    main()
