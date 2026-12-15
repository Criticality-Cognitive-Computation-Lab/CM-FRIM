"""Evaluate new E2/E3 checkpoints with the unchanged intervention functions."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from part5_exp.control_utils.paths import OUTPUTS, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=["independent", "matched_games"], required=True)
    parser.add_argument("--dataset", choices=["human", "monkey"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-root", help="Override output root for isolated smoke tests")
    parser.add_argument("--smoke-games", type=int, default=0)
    args = parser.parse_args()
    output_root = Path(args.output_root) if args.output_root else OUTPUTS
    run = output_root / ("independent_fits" if args.condition == "independent" else "matched_games") / args.dataset / f"seed{args.seed}"
    checkpoint = run / "checkpoints/best.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    from part3_model.train import SequenceDataset, collate_games
    from part5_exp.utils import load_model_and_config
    from part5_exp.ablation.run import (
        compute_mean_alpha, evaluate_nll_acc, make_fixed_predicate_semantics,
        make_fully_static, make_mean_availability, make_no_fast,
    )
    device = torch.device(args.device)
    model, config = load_model_and_config(str(checkpoint), args.device)
    train = SequenceDataset(str(run / "data/train.npz"), config.seq_length)
    val = SequenceDataset(str(run / "data/val.npz"), config.seq_length)
    test = SequenceDataset(str(run / "data/test.npz"), config.seq_length)
    if args.smoke_games:
        train = torch.utils.data.Subset(train, range(min(len(train), args.smoke_games)))
        val = torch.utils.data.Subset(val, range(min(len(val), args.smoke_games)))
        test = torch.utils.data.Subset(test, range(min(len(test), args.smoke_games)))
    def loader(ds):
        return DataLoader(ds, batch_size=config.batch_size, shuffle=False, collate_fn=collate_games)
    train_loader, val_loader, test_loader = map(loader, (train, val, test))
    mean_alpha = compute_mean_alpha(model, train_loader, device)
    makers = {
        "meaning_held_constant": lambda: make_fixed_predicate_semantics(model),
        "no_fast": lambda: make_no_fast(model),
        "mean_influence": lambda: make_mean_availability(model, mean_alpha),
        "fully_context_independent": lambda: make_fully_static(model, mean_alpha),
    }
    result = {
        "condition": args.condition, "dataset": args.dataset, "seed": args.seed,
        "checkpoint": str(checkpoint), "smoke_games": args.smoke_games or None,
        "validation": {}, "test": {},
    }
    for name, loader_ in (("validation", val_loader), ("test", test_loader)):
        base_nll, base_acc = evaluate_nll_acc(model, loader_, device)
        result[name] = {
            "base": {"nll": base_nll, "accuracy": base_acc},
            "interventions": {},
        }
        for label, factory in makers.items():
            intervention = factory()
            nll, accuracy = evaluate_nll_acc(intervention, loader_, device)
            result[name]["interventions"][label] = {
                "nll": nll, "accuracy": accuracy, "delta_nll": nll - base_nll,
            }
            del intervention
    output = run / ("evaluation_smoke.json" if args.smoke_games else "evaluation.json")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    save_json(output, result)
    print(output)


if __name__ == "__main__":
    main()
