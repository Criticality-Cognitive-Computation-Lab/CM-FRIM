"""
Closed-loop game execution (exp_closed_loop).

Runs CM-FRIM and baseline strategies in the Pac-Man simulator.

Usage:
    python -m part5_exp.closed_loop.run \
        --checkpoint outputs/models/monkey/best.pt \
        --device cuda --data-type monkey --n-episodes 50 \
        --output-dir outputs/experiments/exp_closed_loop_monkey
"""

import os, json, argparse, copy
import numpy as np
import torch
from tqdm import tqdm


class RandomPolicy:
    """Uniform random policy: π(a)=0.25 for all actions."""

    def eval(self): pass
    def reset_context(self): pass
    def detach_context(self): pass
    def to(self, device): return self

    def forward(self, s_t, f_t, legal_t, **kwargs):
        B, dev = s_t.shape[0], s_t.device
        pi = torch.full((B, 4), 0.25, device=dev)
        return {"pi": pi, "Q": torch.zeros(B, 4, device=dev)}


def get_map_string(data_type):
    """Load a map string from the raw data directory."""
    raw = os.path.join("project_data", "data" if data_type == "monkey" else "data_human", "train")
    if not os.path.exists(raw):
        return None
    files = os.listdir(raw)
    if not files:
        return None
    import pandas as pd
    df = pd.read_csv(os.path.join(raw, files[0]), nrows=1)
    return str(df.iloc[0]["map"]) if "map" in df.columns else None


def run_episodes(model, sim_class, map_str, n_ghosts, n_ep, seeds, device,
                  max_steps=3000, desc="episodes"):
    """Run episodes using ClosedLoopRunner."""
    from part4_env.runner import ClosedLoopRunner
    episodes = []
    for ep in tqdm(range(n_ep), desc=f"  {desc}", leave=False):
        sim = sim_class(map_str, n_ghosts=n_ghosts, seed=seeds[ep],
                        max_steps=max_steps)
        runner = ClosedLoopRunner(model, sim, deterministic=False, device=str(device))
        result = runner.run_episode()
        episodes.append({
            "score": result["total_score"],
            "survival": result["survival_steps"],
            "death": "death" in str(result.get("terminal_reason", "")),
            "win": result.get("win", False),
            "illegal_rate": result.get("illegal_rate", 0.0),
        })
    return episodes


def summarize(episodes, name, output_dir=None):
    scores = [e["score"] for e in episodes]
    surv = [e["survival"] for e in episodes]
    d = sum(1 for e in episodes if e["death"])
    w = sum(1 for e in episodes if e["win"])
    il = np.mean([e["illegal_rate"] for e in episodes])
    # Save per-episode data for distribution analysis
    if output_dir:
        safe_name = name.replace(" ", "_").replace("-", "_")
        per_episode_path = os.path.join(output_dir, f"per_episode_{safe_name}.json")
        with open(per_episode_path, "w") as f:
            json.dump(episodes, f, indent=2, default=str)
    return {"strategy": name, "n": len(episodes),
            "score_mean": float(np.mean(scores)), "score_std": float(np.std(scores)),
            "survival_mean": float(np.mean(surv)), "death_rate": d/len(episodes),
            "win_rate": w/len(episodes), "illegal_rate": float(il)}


def _safe_name(name):
    return name.replace(" ", "_").replace("-", "_")


def _try_resume(name, output_dir, n_expected):
    """Return (episodes, summary) if cached, or (None, None) if need to run."""
    cache_path = os.path.join(output_dir, f"per_episode_{_safe_name(name)}.json")
    if os.path.exists(cache_path):
        try:
            with open(cache_path) as f:
                episodes = json.load(f)
            if len(episodes) == n_expected:
                s = summarize(episodes, name, output_dir=None)  # already saved
                print(f"  (resumed from {cache_path})")
                return episodes, s
        except (json.JSONDecodeError, KeyError):
            pass
    return None, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--baselines-dir", type=str, required=True,
                   help="directory containing pre-trained baseline .pt files")
    p.add_argument("--n-episodes", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--data-type", type=str, default="monkey", choices=["monkey","human"])
    p.add_argument("--output-dir", type=str, default="outputs/experiments/exp_closed_loop")
    p.add_argument("--strategies", type=str, default="all",
                   help="Comma-separated list of strategies to run: "
                        "random,cmfrim_static,cmfrim,bb_lstm,bb_tf,"
                        "tf_rulebank,tf_context,tf_both,mlp_predicate. Default: all")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    # Determine which strategies to run
    all_strategies = {"random", "cmfrim_static", "cmfrim", "bb_lstm", "bb_tf",
                      "tf_rulebank", "tf_context", "tf_both", "mlp_predicate"}
    if args.strategies == "all":
        strategies = all_strategies
    else:
        strategies = set(s.strip() for s in args.strategies.split(","))
        invalid = strategies - all_strategies
        if invalid:
            raise ValueError(f"Unknown strategies: {invalid}. Valid: {all_strategies}")

    from part5_exp.utils import load_model_and_config
    model, config = load_model_and_config(args.checkpoint, args.device)
    from part4_env.pacman_sim import PacManSim

    n_ghosts = 2 if args.data_type == "monkey" else 4
    map_str = get_map_string(args.data_type)
    seeds = list(range(args.n_episodes))
    summaries = []

    # 1. Random (baseline)
    if "random" in strategies:
        print("Random strategy")
        _, s = _try_resume("Random", args.output_dir, args.n_episodes)
        if s is None:
            rp = RandomPolicy()
            s = summarize(run_episodes(rp, PacManSim, map_str, n_ghosts, args.n_episodes,
                                       seeds, device, max_steps=args.max_steps, desc="Random"),
                          "Random", output_dir=args.output_dir)
        summaries.append(s)

    # 2. CM-FRIM static (gamma=0)
    if "cmfrim_static" in strategies:
        print("CM-FRIM static")
        _, s = _try_resume("CM-FRIM static", args.output_dir, args.n_episodes)
        if s is None:
            ms = copy.deepcopy(model); ms._gamma = 0.0; ms.lstm.lstm.flatten_parameters()
            s = summarize(run_episodes(ms, PacManSim, map_str, n_ghosts, args.n_episodes, seeds, device, max_steps=args.max_steps, desc="CM-FRIM static"), "CM-FRIM static", output_dir=args.output_dir)
        summaries.append(s)

    # 3. CM-FRIM full
    if "cmfrim" in strategies:
        print("CM-FRIM full")
        _, s = _try_resume("CM-FRIM", args.output_dir, args.n_episodes)
        if s is None:
            s = summarize(run_episodes(model, PacManSim, map_str, n_ghosts, args.n_episodes, seeds, device, max_steps=args.max_steps, desc="CM-FRIM"), "CM-FRIM", output_dir=args.output_dir)
        summaries.append(s)

    # 4. BlackBox LSTM
    if "bb_lstm" in strategies:
        _, s = _try_resume("BlackBox LSTM", args.output_dir, args.n_episodes)
        if s is not None:
            summaries.append(s)
        else:
            bb_path = os.path.join(args.baselines_dir, "blackbox_lstm.pt")
            if os.path.exists(bb_path):
                print("BlackBox LSTM")
                from part5_exp.baselines.blackbox_lstm import BlackBoxLSTM
                bm = BlackBoxLSTM().to(device); bm.load_state_dict(torch.load(bb_path, map_location=device))
                bm.eval(); bm.lstm.flatten_parameters()
                s = summarize(run_episodes(bm, PacManSim, map_str, n_ghosts, args.n_episodes, seeds, device, max_steps=args.max_steps, desc="BlackBox LSTM"), "BlackBox LSTM", output_dir=args.output_dir)
                summaries.append(s)
            else:
                print(f"  SKIP ({bb_path} not found)")

    # 5. BlackBox Transformer
    if "bb_tf" in strategies:
        _, s = _try_resume("BlackBox Transformer", args.output_dir, args.n_episodes)
        if s is not None:
            summaries.append(s)
        else:
            tf_path = os.path.join(args.baselines_dir, "blackbox_transformer.pt")
            if os.path.exists(tf_path):
                print("BlackBox Transformer")
                from part5_exp.baselines.blackbox_transformer import BlackBoxTransformer
                bt = BlackBoxTransformer().to(device); bt.load_state_dict(torch.load(tf_path, map_location=device))
                bt.eval()
                s = summarize(run_episodes(bt, PacManSim, map_str, n_ghosts, args.n_episodes, seeds, device, max_steps=args.max_steps, desc="BlackBox TF"), "BlackBox Transformer", output_dir=args.output_dir)
                summaries.append(s)
            else:
                print(f"  SKIP ({tf_path} not found)")

    # 6. TF-RuleBank (Variant A: Transformer rules, LSTM context)
    if "tf_rulebank" in strategies:
        _, s = _try_resume("TF-RuleBank", args.output_dir, args.n_episodes)
        if s is not None:
            summaries.append(s)
        else:
            tf_rb_path = os.path.join(args.baselines_dir, "tf_rulebank.pt")
            if os.path.exists(tf_rb_path):
                print("TF-RuleBank (Variant A)")
                from part5_exp.baselines.tf_rulebank import TFRuleBankModel
                tr = TFRuleBankModel(model.config, feature_map=model._feature_map,
                                     directions=model._directions,
                                     d_x=model._d_x,
                                     is_action_mask=model.is_action_mask,
                                     is_state_mask=model.is_state_mask).to(device)
                tr.load_state_dict(torch.load(tf_rb_path, map_location=device))
                tr.eval()
                s = summarize(run_episodes(tr, PacManSim, map_str, n_ghosts, args.n_episodes, seeds, device, max_steps=args.max_steps, desc="TF-RuleBank"), "TF-RuleBank", output_dir=args.output_dir)
                summaries.append(s)
            else:
                print(f"  SKIP ({tf_rb_path} not found)")

    # 7. TF-Context (Variant B: Transformer context, keeps RuleBank + fuzzy-OR)
    if "tf_context" in strategies:
        _, s = _try_resume("TF-Context", args.output_dir, args.n_episodes)
        if s is not None:
            summaries.append(s)
        else:
            tf_ctx_path = os.path.join(args.baselines_dir, "tf_context.pt")
            if os.path.exists(tf_ctx_path):
                print("TF-Context (Variant B)")
                from part5_exp.baselines.tf_context import TFContextCMFRIM
                tc = TFContextCMFRIM(model.config, feature_map=model._feature_map,
                                     directions=model._directions,
                                     d_x=model._d_x,
                                     is_action_mask=model.is_action_mask,
                                     is_state_mask=model.is_state_mask).to(device)
                tc.load_state_dict(torch.load(tf_ctx_path, map_location=device))
                tc.eval()
                s = summarize(run_episodes(tc, PacManSim, map_str, n_ghosts, args.n_episodes, seeds, device, max_steps=args.max_steps, desc="TF-Context"), "TF-Context", output_dir=args.output_dir)
                summaries.append(s)
            else:
                print(f"  SKIP ({tf_ctx_path} not found)")

    # 8. TF-Both (Variant A+B: Transformer rules + Transformer context)
    if "tf_both" in strategies:
        _, s = _try_resume("TF-Both", args.output_dir, args.n_episodes)
        if s is not None:
            summaries.append(s)
        else:
            tf_both_path = os.path.join(args.baselines_dir, "tf_both.pt")
            if os.path.exists(tf_both_path):
                print("TF-Both (Variant A+B)")
                from part5_exp.baselines.tf_both import TFBothModel
                tb = TFBothModel(model.config, feature_map=model._feature_map,
                                 directions=model._directions,
                                 d_x=model._d_x,
                                 is_action_mask=model.is_action_mask,
                                 is_state_mask=model.is_state_mask).to(device)
                tb.load_state_dict(torch.load(tf_both_path, map_location=device))
                tb.eval()
                s = summarize(run_episodes(tb, PacManSim, map_str, n_ghosts, args.n_episodes, seeds, device, max_steps=args.max_steps, desc="TF-Both"), "TF-Both", output_dir=args.output_dir)
                summaries.append(s)
            else:
                print(f"  SKIP ({tf_both_path} not found)")

    # 9. MLP-Predicate
    if "mlp_predicate" in strategies:
        _, s = _try_resume("MLP-Predicate", args.output_dir, args.n_episodes)
        if s is not None:
            summaries.append(s)
        else:
            mlp_path = os.path.join(args.baselines_dir, "mlp_predicate.pt")
            if os.path.exists(mlp_path):
                print("MLP-Predicate")
                from part5_exp.baselines.mlp_predicate import MLPPredicateCMFRIM
                mp = MLPPredicateCMFRIM(model.config, feature_map=model._feature_map,
                                        directions=model._directions,
                                        d_x=model._d_x,
                                        is_action_mask=model.is_action_mask,
                                        is_state_mask=model.is_state_mask,
                                        seed_anchor_mask=torch.zeros(model.config.R, model.config.K, dtype=torch.bool)).to(device)
                mp.load_state_dict(torch.load(mlp_path, map_location=device))
                mp.eval()
                s = summarize(run_episodes(mp, PacManSim, map_str, n_ghosts, args.n_episodes, seeds, device, max_steps=args.max_steps, desc="MLP-Predicate"), "MLP-Predicate", output_dir=args.output_dir)
                summaries.append(s)
            else:
                print(f"  SKIP ({mlp_path} not found)")

    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nResults: {args.output_dir}/summary.json")
    for s in summaries:
        print(f"  {s['strategy']:25s} score={s.get('score_mean',0):7.1f}  surv={s.get('survival_mean',0):5.0f}  death={s.get('death_rate',0):.2f}")


if __name__ == "__main__":
    main()
