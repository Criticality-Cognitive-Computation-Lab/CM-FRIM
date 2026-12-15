"""Compare the submitted CM-FRIM checkpoint on E1's exact offline frame set."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from part5_exp.control_utils.paths import OUTPUTS, REASONING, save_json
from part5_exp.persistence_control.baseline import choose


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("human", "monkey"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-root", default=str(OUTPUTS))
    args = parser.parse_args()

    from part3_model.model import CMFRIM
    from part3_model.train import SequenceDataset, collate_games
    from part5_exp.utils import load_model_and_config

    checkpoint = REASONING / "outputs/models" / args.dataset / "best.pt"
    test_path = REASONING / "outputs/preprocessed" / args.dataset / "test.npz"
    model, config = load_model_and_config(str(checkpoint), args.device)
    model.eval()
    loader = DataLoader(
        SequenceDataset(str(test_path), config.seq_length),
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_games,
    )
    device = torch.device(args.device)
    total = hits = persistence_hits = 0
    nll_sum = 0.0
    groups = {
        "junction_3plus": {"n": 0, "model_hits": 0, "persistence_hits": 0, "model_nll": 0.0},
        "other": {"n": 0, "model_hits": 0, "persistence_hits": 0, "model_nll": 0.0},
    }

    with torch.no_grad():
        for batch in loader:
            state = batch["s_t"].to(device)
            action = batch["f_t"].to(device)
            legal = batch["legal_t"].to(device)
            prev = batch["p_t"].to(device)
            labels = batch["label"].to(device)
            mask = batch["mask"].to(device)
            features = CMFRIM.build_x_t_batch(state, action, legal).to(device)
            model.reset_context()
            for t in range(state.shape[1]):
                if not mask[:, t].bool().any():
                    continue
                output = model(state[:, t], action[:, t], legal[:, t], x_t=features[:, t])
                if t == 0:
                    continue
                valid = mask[:, t].bool() & prev[:, t].bool().any(dim=1)
                if not valid.any():
                    continue
                probs = output["pi"][valid].clamp_min(1e-8)
                targets = labels[valid, t]
                nll_sum += float(-probs[torch.arange(len(targets), device=device), targets].log().sum())
                hits += int((probs.argmax(dim=1) == targets).sum())
                directions = prev[valid, t].argmax(dim=1).cpu().numpy()
                legals = legal[valid, t].cpu().numpy()
                reference = np.array([choose(int(d), m) for d, m in zip(directions, legals)])
                persistence_hits += int((reference == targets.cpu().numpy()).sum())
                total += len(targets)
                junction = (legal[valid, t] >= 0.5).sum(dim=1).cpu().numpy() >= 3
                hit_model = (probs.argmax(dim=1) == targets).cpu().numpy()
                hit_persistence = reference == targets.cpu().numpy()
                losses = (-probs[torch.arange(len(targets), device=device), targets].log()).cpu().numpy()
                for name, selection in (("junction_3plus", junction), ("other", ~junction)):
                    group = groups[name]
                    group["n"] += int(selection.sum())
                    group["model_hits"] += int(hit_model[selection].sum())
                    group["persistence_hits"] += int(hit_persistence[selection].sum())
                    group["model_nll"] += float(losses[selection].sum())
            model.detach_context()

    output_path = Path(args.output_root) / "persistence_control" / args.dataset / "matched_offline.json"
    if output_path.exists():
        raise FileExistsError(output_path)
    group_results = {
        name: {
            "n_frames": group["n"],
            "cmfrim_accuracy": group["model_hits"] / group["n"] if group["n"] else None,
            "cmfrim_nll": group["model_nll"] / group["n"] if group["n"] else None,
            "persistence_accuracy": group["persistence_hits"] / group["n"] if group["n"] else None,
        }
        for name, group in groups.items()
    }
    save_json(output_path, {
        "dataset": args.dataset,
        "checkpoint": str(checkpoint),
        "test_path": str(test_path),
        "selection": "non-first frames with a defined previous recorded action",
        "n_frames": total,
        "cmfrim_accuracy": hits / total,
        "cmfrim_nll": nll_sum / total,
        "persistence_accuracy": persistence_hits / total,
        "groups_by_immediate_legal_count": group_results,
    })
    print(output_path)


if __name__ == "__main__":
    main()
