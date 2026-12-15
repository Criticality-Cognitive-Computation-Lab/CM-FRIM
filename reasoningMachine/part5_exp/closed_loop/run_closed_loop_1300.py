"""
Closed-loop evaluation with 500 matched seeds and 1300-step fixed horizon.

Usage:
    python -m part5_exp.closed_loop.run_closed_loop_1300 \\
        --checkpoint outputs/models/monkey/best.pt \\
        --data-dir outputs/preprocessed/monkey \\
        --baselines-dir outputs/baselines/monkey \\
        --device cuda --n-episodes 500 --max-steps 1300 \\
        --output-dir outputs/experiments/exp_closed_loop_monkey/500ep_1300step
"""

import os, sys, json, copy, argparse, time
import numpy as np
import torch
from tqdm import tqdm

from part5_exp.utils import load_model_and_config
from part4_env.runner import ClosedLoopRunner


def _get_map_string(data_type):
    """Load a map string from the raw data directory."""
    import pandas as pd
    raw = os.path.join("project_data", "data" if data_type == "monkey" else "data_human", "train")
    if not os.path.exists(raw):
        return None
    files = os.listdir(raw)
    if not files:
        return None
    df = pd.read_csv(os.path.join(raw, files[0]), nrows=1)
    return str(df.iloc[0]["map"]) if "map" in df.columns else None


def run_all_strategies(checkpoint_path, data_type, baselines_dir, device,
                       n_episodes=500, max_steps=1300,
                       output_dir=None, weighted_mixture_dir=None):
    """Run all strategies with matched seeds over a 1300-step horizon."""
    os.makedirs(output_dir, exist_ok=True)
    device_obj = torch.device(device)

    # Load Noisy-OR model
    model, config = load_model_and_config(checkpoint_path, device)
    model.eval()

    # Compute mean_alpha on training set for fully_static variant
    try:
        from part3_model.train import SequenceDataset, collate_games
        from part5_exp.ablation.run import compute_mean_alpha
        train_path = os.path.join(os.path.dirname(checkpoint_path), "..",
                                  "..", "..", "preprocessed", data_type, "train.npz")
        train_path = os.path.normpath(train_path)
        if os.path.exists(train_path):
            train_ds = SequenceDataset(train_path, seq_length=config.seq_length)
            from torch.utils.data import DataLoader
            train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                                      shuffle=False, collate_fn=collate_games)
            mean_alpha = compute_mean_alpha(model, train_loader, device_obj)
        else:
            mean_alpha = torch.full((config.R,), 0.5)
    except Exception:
        mean_alpha = torch.full((config.R,), 0.5)

    # Build strategy list
    strategies = []

    # 1. Random
    # Random: use RandomPolicy stub for interface compatibility
    from part5_exp.closed_loop.run import RandomPolicy
    strategies.append(("random", RandomPolicy(), "random"))

    # 2. CM-FRIM Noisy-OR full
    m_full = copy.deepcopy(model)
    strategies.append(("cmfrim_noisy_or", m_full, "noisy_or"))

    # 3. CM-FRIM Noisy-OR fully_static
    m_static = copy.deepcopy(model)
    m_static._override_gamma = 0.0
    m_static._override_no_residual = True
    m_static._ablation_mode = "mean_alpha"
    m_static._mean_alpha = mean_alpha.clone().detach().to(device_obj)
    strategies.append(("cmfrim_noisy_or_fully_static", m_static, "noisy_or"))

    # 4-6. Baselines (LSTM, Transformer, TF-RuleBank, MLP-Predicate)
    for baseline_name, baseline_file in [
        ("blackbox_lstm", "blackbox_lstm.pt"),
        ("blackbox_transformer", "blackbox_transformer.pt"),
        ("tf_rulebank", "tf_rulebank.pt"),
        ("mlp_predicate", "mlp_predicate.pt"),
    ]:
        bb_path = os.path.join(baselines_dir, baseline_file)
        if os.path.exists(bb_path):
            if "lstm" in baseline_name:
                from part5_exp.baselines.blackbox_lstm import BlackBoxLSTM as BB
            elif "transformer" in baseline_name:
                from part5_exp.baselines.blackbox_transformer import BlackBoxTransformer as BB
            elif "rulebank" in baseline_name:
                from part5_exp.baselines.tf_rulebank import TFRuleBankModel as BB
            elif "mlp" in baseline_name:
                from part5_exp.baselines.mlp_predicate import MLPPredicateCMFRIM as BB
                # MLP-Predicate needs special loading
                try:
                    bb = BB(config, feature_map=[], directions=[], d_x=37,
                            is_action_mask=model.is_action_mask,
                            is_state_mask=model.is_state_mask,
                            seed_anchor_mask=torch.zeros(config.R, config.K, dtype=torch.bool))
                    bb.load_state_dict(torch.load(bb_path, map_location=device_obj))
                    bb.to(device_obj)
                    bb.eval()
                    strategies.append((baseline_name, bb, baseline_name))
                    continue
                except Exception:
                    continue
            try:
                bb = BB().to(device_obj)
                bb.load_state_dict(torch.load(bb_path, map_location=device_obj))
                bb.eval()
                strategies.append((baseline_name, bb, baseline_name))
            except Exception:
                continue

    # 7. Weighted Mixture (if trained)
    if weighted_mixture_dir and os.path.exists(weighted_mixture_dir):
        wm_path = os.path.join(weighted_mixture_dir, "best.pt")
        if os.path.exists(wm_path):
            try:
                from part5_exp.weighted_mixture.weighted_mixture_model import WeightedMixtureCMFRIM
                wm = WeightedMixtureCMFRIM(
                    config, feature_map=model._feature_map,
                    directions=model._directions, d_x=model._d_x,
                    is_action_mask=model.is_action_mask,
                    is_state_mask=model.is_state_mask,
                    seed_anchor_mask=torch.zeros(config.R, config.K, dtype=torch.bool),
                ).to(device_obj)
                wm.load_state_dict(torch.load(wm_path, map_location=device_obj, weights_only=False)["model_state_dict"])
                wm.eval()
                strategies.append(("cmfrim_weighted_mixture", wm, "weighted_mixture"))

                wm_static = copy.deepcopy(wm)
                wm_static._override_gamma = 0.0
                wm_static._override_no_residual = True
                wm_static._ablation_mode = "mean_alpha"
                wm_static._mean_alpha = mean_alpha.clone().detach().to(device_obj)
                strategies.append(("cmfrim_weighted_mixture_fully_static", wm_static, "weighted_mixture"))
            except Exception as e:
                print(f"SKIP weighted_mixture: {e}")

    print(f"Running {len(strategies)} strategies: {[s[0] for s in strategies]}")
    print(f"Protocol: {n_episodes} episodes, {max_steps} max steps, matched seeds")

    # Map string and ghost count
    n_ghosts = 2 if data_type == "monkey" else 4
    map_str = _get_map_string(data_type)

    # Generate matched seeds
    rng = np.random.RandomState(42)
    env_seeds = rng.randint(0, 2**31 - 1, size=n_episodes)
    policy_seeds = rng.randint(0, 2**31 - 1, size=n_episodes)

    for strat_name, strat_model, aggregation in strategies:
        output_path = os.path.join(output_dir, f"episodes__{data_type}_{strat_name}.csv")
        if os.path.exists(output_path):
            print(f"SKIP {strat_name}: output exists")
            continue

        episodes = []
        for ep_idx in tqdm(range(n_episodes), desc=strat_name):
            from part4_env.pacman_sim import PacManSim
            env_seed = int(env_seeds[ep_idx])
            sim = PacManSim(map_str, n_ghosts=n_ghosts, seed=env_seed, max_steps=max_steps)
            runner = ClosedLoopRunner(strat_model, sim, deterministic=False,
                                      device=str(device_obj))
            result = runner.run_episode()
            result["dataset"] = data_type
            result["policy"] = strat_name
            result["aggregation"] = aggregation
            result["env_seed"] = env_seed
            result["policy_seed"] = int(policy_seeds[ep_idx])
            episodes.append(result)

        # Save per-episode CSV
        keys = ["dataset", "policy", "aggregation", "env_seed", "policy_seed",
                "score", "steps", "death", "reached_cap", "illegal_action_count",
                "termination_reason"]
        with open(output_path, "w") as f:
            f.write(",".join(keys) + "\n")
            for ep in episodes:
                row = {
                    "dataset": ep.get("dataset", ""),
                    "policy": ep.get("policy", ""),
                    "aggregation": ep.get("aggregation", ""),
                    "env_seed": ep.get("env_seed", ""),
                    "policy_seed": ep.get("policy_seed", ""),
                    "score": ep.get("total_score", 0),
                    "steps": ep.get("survival_steps", 0),
                    "death": bool(ep.get("deaths", 0)),
                    "reached_cap": ep.get("terminal_reason", "") == "timeout",
                    "illegal_action_count": ep.get("illegal_actions", 0),
                    "termination_reason": ep.get("terminal_reason", ""),
                }
                f.write(",".join(str(row.get(k, "")) for k in keys) + "\n")
        print(f"  Saved {len(episodes)} episodes to {output_path}")

    print("All strategies complete.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--baselines-dir", type=str, required=True)
    p.add_argument("--weighted-mixture-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--n-episodes", type=int, default=500)
    p.add_argument("--max-steps", type=int, default=1300)
    p.add_argument("--output-dir", type=str, required=True)
    args = p.parse_args()

    # Extract data_type from data-dir (e.g., outputs/preprocessed/monkey -> monkey)
    data_type = os.path.basename(os.path.normpath(args.data_dir))

    run_all_strategies(
        checkpoint_path=args.checkpoint,
        data_type=data_type,
        baselines_dir=args.baselines_dir,
        device=args.device,
        n_episodes=args.n_episodes,
        max_steps=args.max_steps,
        output_dir=args.output_dir,
        weighted_mixture_dir=args.weighted_mixture_dir,
    )
