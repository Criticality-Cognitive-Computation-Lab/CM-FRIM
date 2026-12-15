"""
Semantic modulation analysis (exp_semantic).

Analyzes how context modulation affects predicate thresholds (c_{t,k}, tau_{t,k})
across different game contexts (ghost proximity, bean proximity, etc.).

Usage:
    python -m part5_exp.semantic.run \
        --checkpoint outputs/models/monkey/best.pt \
        --data-dir outputs/preprocessed/monkey \
        --device cuda --max-frames 10000 \
        --output-dir outputs/experiments/exp_semantic_monkey
"""

import os, json, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from part5_exp.semantic.collect import collect_extended_states
from part5_exp.semantic.label import label_contexts, CONTEXT_LABELS
from part5_exp.semantic.distribution import (
    compute_conditional_distributions, run_statistical_tests)
from part5_exp.semantic.intervention import (
    run_context_intervention, intervention_summary)
from part5_exp.semantic import visualize


def main():
    parser = argparse.ArgumentParser(description="Semantic modulation analysis")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/experiments/exp_semantic")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max-frames", type=int, default=10000)
    parser.add_argument("--ghost-threshold", type=int, default=2,
                        help="ghost proximity threshold in cells (default 2)")
    parser.add_argument("--item-threshold", type=int, default=1,
                        help="item proximity threshold in cells (default 1)")
    parser.add_argument("--skip-intervention", action="store_true",
                        help="skip context intervention analysis")
    parser.add_argument("--key-predicates", type=str, default=None,
                        help="comma-separated predicate indices to analyze")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    # ---- 1. Load model ----
    from part5_exp.utils import load_model_and_config
    model, config = load_model_and_config(args.checkpoint, args.device)

    from part3_model.train import SequenceDataset, collate_games
    val_path = os.path.join(args.data_dir, "val.npz")
    ds = SequenceDataset(val_path, seq_length=config.seq_length)
    loader = DataLoader(ds, batch_size=config.batch_size, shuffle=False,
                         collate_fn=collate_games)

    # ---- 2. Collect extended states ----
    print("Collecting extended states...")
    data = collect_extended_states(model, loader, device, max_frames=args.max_frames)
    print(f"  collected {len(data['labels'])} frames")
    for k, v in data.items():
        print(f"  {k}: shape={v.shape}")

    # ---- 3. Label contexts ----
    print("Labeling contexts...")
    game_boundaries = []
    offset = 0
    for game in ds.games:
        n = len(game["label"])
        game_boundaries.append((offset, offset + n))
        offset += n
    context_ids, context_names = label_contexts(
        data["s_t"], data["f_t"],
        data["legal_t"], data["labels"], game_boundaries,
        ghost_threshold=args.ghost_threshold,
        item_threshold=args.item_threshold,
    )
    print(f"  context distribution: {dict(zip(*np.unique(context_names, return_counts=True)))}")

    # ---- 4. Key predicates ----
    if args.key_predicates:
        key_preds = [int(x) for x in args.key_predicates.split(",")]
    else:
        key_preds = list(range(min(config.K, 8)))
    print(f"  key predicates: {key_preds}")

    # ---- 5. Conditional distributions ----
    print("Computing conditional distributions...")
    cond_dist = compute_conditional_distributions(
        data["c_k"], data["tau_k"], context_ids, key_preds, CONTEXT_LABELS)
    stats_tests = run_statistical_tests(
        data["c_k"], data["tau_k"], context_ids, key_preds, CONTEXT_LABELS)
    n_significant = sum(1 for r in stats_tests if r["significant"])
    print(f"  significant context pairs: {n_significant}/{len(stats_tests)}")

    # ---- 6. Visualizations ----
    visualize.plot_context_violins(
        data["c_k"], data["tau_k"], context_ids, key_preds,
        CONTEXT_LABELS, args.output_dir)

    for pred_idx in key_preds[:2]:
        visualize.plot_semantic_trajectory(
            data["c_k"], data["tau_k"], data["m_t"], context_ids,
            pred_idx, args.output_dir)

    # ---- 7. Context intervention ----
    intervention_results = None
    if not args.skip_intervention:
        print("Running context intervention...")
        intervention_results = run_context_intervention(
            model, loader, device, context_ids, n_pairs=200)
        interv_summary = intervention_summary(intervention_results)
        print(f"  same_context     ={interv_summary['same_context']['delta_pi_mean']:.4f}, "
              f"cross_context     ={interv_summary['cross_context']['delta_pi_mean']:.4f}")
        visualize.plot_intervention_effects(intervention_results, args.output_dir)

    # ---- 8. Save results ----
    results = {
        "n_frames": int(len(data["labels"])),
        "context_distribution": {k: int(v) for k, v in
                                  zip(*np.unique(context_names, return_counts=True))},
        "conditional_distributions": cond_dist,
        "statistical_tests": stats_tests,
        "n_significant_pairs": n_significant,
    }
    if intervention_results:
        results["intervention_summary"] = intervention_summary(intervention_results)

    def _serialize(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {str(k): _serialize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_serialize(v) for v in obj]
        return obj

    with open(os.path.join(args.output_dir, "semantic_modulation_results.json"), "w") as f:
        json.dump(_serialize(results), f, indent=2, default=str)
    print(f"Results saved: {args.output_dir}")


if __name__ == "__main__":
    main()
