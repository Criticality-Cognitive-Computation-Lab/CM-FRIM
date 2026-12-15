"""
Offline behaviour-fitting experiment (exp_offline).

Evaluates all 7 trained models (CM-FRIM + BlackBox LSTM + BlackBox Transformer +
TF-RuleBank + TF-Context + TF-Both + MLP-Predicate) on the test set,
and reports Uniform and Marginal analytical baselines.

Usage:
    python -m part5_exp.offline.run \
        --checkpoint outputs/models/monkey/best.pt \
        --data-dir outputs/preprocessed/monkey \
        --baselines-dir outputs/baselines/monkey \
        --device cuda --output-dir outputs/experiments/exp_offline_monkey
"""

import os, json, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


# ======================================================================
# Generic evaluation function (works with any model returning {"pi": ...})
# ======================================================================

def evaluate_model_generic(model, loader, device):
    """Generic offline evaluation for any model with forward() returning {"pi": ...}.

    Iterates batches, resets model context per batch, calls model with keyword
    arguments (s_t, f_t, legal_t), and computes NLL, accuracy, and illegal-
    likelihood from the pi output.

    Works with all baseline models (BlackBox LSTM/Transformer, TF-RuleBank,
    TF-Context, TF-Both, MLP-Predicate) as well as CM-FRIM and its subclasses.
    """
    model.eval()
    all_pi, all_labels, all_legal = [], [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="  eval", leave=False):
            s_seq = batch["s_t"].to(device)
            f_seq = batch["f_t"].to(device)
            l_seq = batch["legal_t"].to(device)
            labels = batch["label"].to(device)
            mask = batch["mask"].to(device)

            B, T_max = s_seq.shape[0], s_seq.shape[1]
            model.reset_context()

            for t in range(T_max):
                valid = mask[:, t].bool()
                if valid.sum() == 0:
                    continue

                out = model(s_t=s_seq[:, t], f_t=f_seq[:, t], legal_t=l_seq[:, t])
                all_pi.append(out["pi"][valid].cpu())
                all_labels.append(labels[valid, t].cpu())
                all_legal.append(l_seq[valid, t].cpu())

            if hasattr(model, 'detach_context'):
                model.detach_context()

    pi = torch.cat(all_pi, dim=0)
    labels = torch.cat(all_labels, dim=0).long()
    legal = torch.cat(all_legal, dim=0)

    nll = -pi[range(len(labels)), labels].log().mean().item()
    acc = (pi.argmax(-1) == labels).float().mean().item()

    illegal_mask = ~legal.bool()
    illegal_prob = pi[illegal_mask].mean().item() if illegal_mask.any() else 0.0

    return {
        "nll": round(nll, 6),
        "accuracy": round(acc, 4),
        "illegal_likelihood": round(illegal_prob, 6),
    }


# ======================================================================
# CM-FRIM evaluation (also computes per-mode accuracy)
# ======================================================================

def evaluate_cmfrim(model, dataloader, device):
    """CM-FRIM offline evaluation: NLL, acc, illegal prob, per-mode acc."""
    import torch.nn.functional as F
    from part3_model.model import CMFRIM

    model.eval()
    all_pi, all_labels, all_legal, all_m = [], [], [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="  cmfrim eval", leave=False):
            s_seq = batch["s_t"].to(device)
            f_seq = batch["f_t"].to(device)
            l_seq = batch["legal_t"].to(device)
            labels = batch["label"].to(device)
            mask = batch["mask"].to(device)

            B, T_max = s_seq.shape[0], s_seq.shape[1]
            model.reset_context()
            x_seq = CMFRIM.build_x_t_batch(s_seq, f_seq, l_seq).to(device)

            for t in range(T_max):
                valid = mask[:, t].bool()
                if valid.sum() == 0:
                    continue
                out = model(s_seq[:, t], f_seq[:, t], l_seq[:, t],
                           x_t=x_seq[:, t])
                all_pi.append(out["pi"][valid].cpu())
                all_labels.append(labels[valid, t].cpu())
                all_legal.append(l_seq[valid, t].cpu())
                all_m.append(out["m_t"][valid].cpu())

            model.detach_context()

    pi = torch.cat(all_pi, dim=0)
    labels = torch.cat(all_labels, dim=0).long()
    legal = torch.cat(all_legal, dim=0)
    m_t = torch.cat(all_m, dim=0)

    nll = -pi[range(len(labels)), labels].log().mean().item()
    acc = (pi.argmax(-1) == labels).float().mean().item()
    illegal_mask = ~legal.bool()
    illegal_prob = pi[illegal_mask].mean().item() if illegal_mask.any() else 0.0

    # per-mode accuracy
    mode_hard = m_t.argmax(dim=-1)
    correct = (pi.argmax(-1) == labels)
    per_mode_acc = {}
    for j in range(m_t.shape[1]):
        mode_mask = (mode_hard == j)
        if mode_mask.sum() > 10:
            per_mode_acc[f"mode_{j}"] = round(correct[mode_mask].float().mean().item(), 4)

    return {
        "nll": round(nll, 6),
        "accuracy": round(acc, 4),
        "illegal_likelihood": round(illegal_prob, 6),
        "per_mode_accuracy": per_mode_acc,
    }


# ======================================================================
# Baseline model loading helpers
# ======================================================================

def _load_baseline_or_die(cls, baselines_dir, filename, device):
    """Load a pre-trained baseline checkpoint with no constructor args needed.

    Raises FileNotFoundError if the checkpoint is missing.
    """
    path = os.path.join(baselines_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Baseline checkpoint not found: {path}\n"
            f"  Run Stage C (baseline training) first, then pass --baselines-dir")
    model = cls().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    print(f"  Loaded {filename} from {baselines_dir}")
    return model


def _create_and_load_model(model_cls, baselines_dir, filename, device,
                           config, d_x, feature_map, directions,
                           is_action_mask, is_state_mask, **kwargs):
    """Create a baseline model requiring data-derived constructor args and load weights.

    Handles models whose architecture depends on config and data dimensions
    (TFRuleBankModel, TFBothModel, TFContextCMFRIM, MLPPredicateCMFRIM).
    """
    path = os.path.join(baselines_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Baseline checkpoint not found: {path}\n"
            f"  Run Stage C (baseline training) first, then pass --baselines-dir")
    model = model_cls(config, feature_map=feature_map, directions=directions,
                      d_x=d_x, is_action_mask=is_action_mask,
                      is_state_mask=is_state_mask, **kwargs).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    print(f"  Loaded {filename} from {baselines_dir}")
    return model


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(description="Offline behaviour fitting (exp_offline)")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="CM-FRIM checkpoint path (e.g. outputs/models/monkey/best.pt)")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="preprocessed data directory")
    parser.add_argument("--output-dir", type=str, default="outputs/experiments/exp1")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--baselines-dir", type=str, required=True,
                        help="directory containing pre-trained baseline .pt files "
                             "(e.g. outputs/baselines/monkey/)")
    parser.add_argument("--models", type=str, default=None,
                        help="Comma-separated list of models to evaluate. "
                             "Values: cmfrim, bb_lstm, bb_tf, tf_rulebank, "
                             "tf_context, tf_both, mlp_predicate, uniform, "
                             "marginal. Default: all.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    # ---- Model selection ----
    ALL_MODELS = [
        "cmfrim", "bb_lstm", "bb_tf",
        "tf_rulebank", "tf_context", "tf_both", "mlp_predicate",
        "uniform", "marginal",
    ]
    if args.models:
        requested = [m.strip() for m in args.models.split(",")]
        models_to_run = set()
        for m in requested:
            if m == "":
                continue
            if m in ALL_MODELS:
                models_to_run.add(m)
            else:
                print(f"WARNING: unknown model '{m}', skipping")
    else:
        models_to_run = set(ALL_MODELS)

    print(f"Models to evaluate: {', '.join(sorted(models_to_run))}")

    # ---- Load CM-FRIM model and config ----
    from part5_exp.utils import load_model_and_config
    model, config = load_model_and_config(args.checkpoint, args.device)

    from part3_model.train import SequenceDataset, collate_games
    results = {}

    # ---- CM-FRIM evaluation on train/val/test ----
    if "cmfrim" in models_to_run:
        for split in ["train", "val", "test"]:
            path = os.path.join(args.data_dir, f"{split}.npz")
            if not os.path.exists(path):
                print(f"\n  [skip] {split}.npz not found")
                continue
            ds = SequenceDataset(path, seq_length=config.seq_length)
            loader = DataLoader(ds, batch_size=config.batch_size, shuffle=False,
                                collate_fn=collate_games)
            print(f"\n=== CM-FRIM ({split}, {len(ds)} segments) ===")
            r = evaluate_cmfrim(model, loader, device)
            print(f"  CM-FRIM:     acc={r['accuracy']:.4f}  nll={r['nll']:.4f}"
                  f"  per_mode={r['per_mode_accuracy']}")
            results[f"cmfrim_{split}"] = r

    # ---- Baseline / analytical evaluations on test split ----
    test_path = os.path.join(args.data_dir, "test.npz")
    if not os.path.exists(test_path):
        print(f"\n  [skip] test.npz not found -- skipping baseline evaluations")
    else:
        test_ds = SequenceDataset(test_path, seq_length=config.seq_length)
        test_ldr = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False,
                              collate_fn=collate_games)

        # Uniform & Marginal (analytical baselines, no model needed)
        if "uniform" in models_to_run:
            from part5_exp.offline.baselines import compute_uniform_baseline
            u = compute_uniform_baseline(test_ldr)
            print(f"\n  Uniform:     acc={u['accuracy']:.4f}  nll={u['nll']:.4f}")
            results["uniform"] = u

        if "marginal" in models_to_run:
            from part5_exp.offline.baselines import compute_marginal_baseline
            m = compute_marginal_baseline(test_ldr)
            print(f"  Marginal:    acc={m['accuracy']:.4f}  nll={m['nll']:.4f}"
                  f"  probs={m['marginal_probs']}")
            results["marginal"] = m

        # BlackBox LSTM (simple default constructor)
        if "bb_lstm" in models_to_run:
            print("\n=== BlackBox LSTM (test) ===")
            from part5_exp.baselines.blackbox_lstm import BlackBoxLSTM
            bb_model = _load_baseline_or_die(BlackBoxLSTM, args.baselines_dir,
                                             "blackbox_lstm.pt", device)
            r = evaluate_model_generic(bb_model, test_ldr, device)
            print(f"  BlackBox LSTM: acc={r['accuracy']:.4f}  nll={r['nll']:.4f}")
            results["blackbox_lstm"] = r

        # BlackBox Transformer (simple default constructor)
        if "bb_tf" in models_to_run:
            print("\n=== BlackBox Transformer (test) ===")
            from part5_exp.baselines.blackbox_transformer import BlackBoxTransformer
            bb_tf_model = _load_baseline_or_die(BlackBoxTransformer, args.baselines_dir,
                                                "blackbox_transformer.pt", device)
            r = evaluate_model_generic(bb_tf_model, test_ldr, device)
            print(f"  BlackBox Transformer: acc={r['accuracy']:.4f}  nll={r['nll']:.4f}")
            results["blackbox_transformer"] = r

        # ---- Models requiring data-derived constructor arguments ----
        # Compute dimensions from a data sample (same logic as _train_utils.py)
        sample = test_ds[0]
        d_s = sample["s_t"].shape[-1]
        d_f = sample["f_t"].shape[-1]
        A = sample["f_t"].shape[1]
        d_x = d_s + d_f + A + 1

        # Hardcoded feature-map / directions (matches _train_utils.py)
        fm = [min(i, d_x - 1) for i in [20, 20, 21, 23, 24, 29, 31, d_x - 1,
                                         28, 0, 0, 3, 7, 10, 16, 15]]
        dr = [+1, +1, -1, -1, -1, +1, +1, +1, +1, +1, +1, +1, -1, -1, +1, +1]
        is_act = torch.tensor([True] * 9 + [False] * 7)
        is_state = torch.tensor([False] * 9 + [True] * 7)

        if "tf_rulebank" in models_to_run:
            print("\n=== TF-RuleBank (test) ===")
            from part5_exp.baselines.tf_rulebank import TFRuleBankModel
            m_rb = _create_and_load_model(
                TFRuleBankModel, args.baselines_dir, "tf_rulebank.pt", device,
                config, d_x, fm, dr, is_act, is_state)
            r = evaluate_model_generic(m_rb, test_ldr, device)
            print(f"  TF-RuleBank:  acc={r['accuracy']:.4f}  nll={r['nll']:.4f}")
            results["tf_rulebank"] = r

        if "tf_context" in models_to_run:
            print("\n=== TF-Context (test) ===")
            from part5_exp.baselines.tf_context import TFContextCMFRIM
            seed_mask = torch.zeros(config.R, config.K, dtype=torch.bool)
            m_tc = _create_and_load_model(
                TFContextCMFRIM, args.baselines_dir, "tf_context.pt", device,
                config, d_x, fm, dr, is_act, is_state,
                seed_anchor_mask=seed_mask)
            r = evaluate_model_generic(m_tc, test_ldr, device)
            print(f"  TF-Context:   acc={r['accuracy']:.4f}  nll={r['nll']:.4f}")
            results["tf_context"] = r

        if "tf_both" in models_to_run:
            print("\n=== TF-Both (test) ===")
            from part5_exp.baselines.tf_both import TFBothModel
            m_tb = _create_and_load_model(
                TFBothModel, args.baselines_dir, "tf_both.pt", device,
                config, d_x, fm, dr, is_act, is_state)
            r = evaluate_model_generic(m_tb, test_ldr, device)
            print(f"  TF-Both:      acc={r['accuracy']:.4f}  nll={r['nll']:.4f}")
            results["tf_both"] = r

        if "mlp_predicate" in models_to_run:
            print("\n=== MLP-Predicate (test) ===")
            from part5_exp.baselines.mlp_predicate import MLPPredicateCMFRIM
            seed_mask = torch.zeros(config.R, config.K, dtype=torch.bool)
            m_mp = _create_and_load_model(
                MLPPredicateCMFRIM, args.baselines_dir, "mlp_predicate.pt", device,
                config, d_x, fm, dr, is_act, is_state,
                seed_anchor_mask=seed_mask)
            r = evaluate_model_generic(m_mp, test_ldr, device)
            print(f"  MLP-Predicate: acc={r['accuracy']:.4f}  nll={r['nll']:.4f}")
            results["mlp_predicate"] = r

    # ---- Save results ----
    with open(os.path.join(args.output_dir, "offline_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved: {args.output_dir}")


if __name__ == "__main__":
    main()
