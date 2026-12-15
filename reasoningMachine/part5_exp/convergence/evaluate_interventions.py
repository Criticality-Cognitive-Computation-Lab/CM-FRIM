"""Evaluate convergence checkpoints using the existing ablation implementation."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from part3_model.train import SequenceDataset, collate_games
from part5_exp.ablation.run import (
    compute_mean_alpha,
    evaluate_nll_acc,
    make_fixed_predicate_semantics,
    make_fully_static,
    make_mean_availability,
    make_no_fast,
    make_no_slow,
)
from part5_exp.utils import load_model_and_config

from .common import DEFAULT_CONFIG, HERE, level_name, load_config, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--device")
    parser.add_argument(
        "--smoke-games",
        type=int,
        help="evaluate only the first N train/validation games and write a smoke result",
    )
    args = parser.parse_args()
    study = load_config(args.config)
    level = level_name(args.games)
    device_name = args.device or study["device"]
    device = torch.device(device_name)
    checkpoint = Path(args.checkpoint) if args.checkpoint else (
        HERE / "outputs" / level / "checkpoints" / "final_calibrated.pt"
    )
    data_dir = HERE / "run_data" / level
    model, model_config = load_model_and_config(str(checkpoint), device_name)

    train_ds = SequenceDataset(str(data_dir / "train.npz"), model_config.seq_length)
    val_ds = SequenceDataset(str(data_dir / "val.npz"), model_config.seq_length)
    if args.smoke_games:
        n_games = max(1, args.smoke_games)
        train_ds = Subset(train_ds, range(min(n_games, len(train_ds))))
        val_ds = Subset(val_ds, range(min(n_games, len(val_ds))))
    train_loader = DataLoader(
        train_ds, batch_size=model_config.batch_size, shuffle=False, collate_fn=collate_games
    )
    val_loader = DataLoader(
        val_ds, batch_size=model_config.batch_size, shuffle=False, collate_fn=collate_games
    )
    base_nll, base_acc = evaluate_nll_acc(model, val_loader, device)
    mean_alpha = compute_mean_alpha(model, train_loader, device)
    makers = {
        "fixed_predicate_semantics": lambda: make_fixed_predicate_semantics(model),
        "no_fast": lambda: make_no_fast(model),
        "mean_availability": lambda: make_mean_availability(model, mean_alpha),
        "fully_static": lambda: make_fully_static(model, mean_alpha),
        "no_slow": lambda: make_no_slow(model),
    }
    results = {
        "level": level,
        "requested_games": args.games,
        "checkpoint": str(checkpoint),
        "base": {"nll": base_nll, "acc": base_acc},
        "interventions": {},
    }
    for name in study["primary_interventions"] + study["secondary_interventions"]:
        intervention_model = makers[name]()
        nll, acc = evaluate_nll_acc(intervention_model, val_loader, device)
        results["interventions"][name] = {
            "nll": nll,
            "acc": acc,
            "delta_nll": nll - base_nll,
        }
        print(f"{level} {name}: delta_nll={nll - base_nll:+.6f}")
        del intervention_model
        gc.collect()
    output_name = "interventions_smoke.json" if args.smoke_games else "interventions.json"
    results["smoke_games"] = args.smoke_games
    write_json(HERE / "outputs" / level / output_name, results)


if __name__ == "__main__":
    main()
