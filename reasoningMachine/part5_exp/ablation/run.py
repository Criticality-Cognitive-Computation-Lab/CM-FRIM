"""
Ablation and model comparison (exp_ablation).

Four ablation variants using model _ablation_mode + no_modulation (gamma=0).
Plus BlackBox LSTM/Transformer baselines.  Extended with semantics and
availability ablation conditions.
"""

import io


def _clone_model(model):
    """Deep-copy a PyTorch model via serialization (handles non-leaf tensors)."""
    buf = io.BytesIO()
    torch.save(model, buf)
    buf.seek(0)
    return torch.load(buf, weights_only=False)

import os, json, argparse, copy
import numpy as np
import torch
from torch.utils.data import DataLoader


def evaluate_nll_acc(model, dataloader, device):
    """CM-FRIM sequence evaluation: NLL and accuracy."""
    from part3_model.model import CMFRIM
    model.eval()
    total_nll, total_acc, total_frames = 0.0, 0.0, 0
    with torch.no_grad():
        for batch in dataloader:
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
                pi_c = out["pi"][valid].clamp_min(1e-8)
                total_nll += -pi_c[torch.arange(valid.sum(), device=device),
                                   labels[valid, t]].log().sum().item()
                total_acc += (out["pi"][valid].argmax(-1) == labels[valid, t]
                              ).float().sum().item()
                total_frames += valid.sum().item()

            model.detach_context()

    return total_nll / max(total_frames, 1), total_acc / max(total_frames, 1)


def make_no_modulation(model):
    """Remove context modulation: set gamma=0."""
    m = _clone_model(model)
    m._gamma = 0.0
    return m


def make_no_slow(model):
    """Remove slow pathway: zero out mode contribution to alpha in fuzzy-OR."""
    m = _clone_model(model)
    m._ablation_mode = "no_slow"
    return m


def make_no_fast(model):
    """Remove fast pathway: zero out h_t contribution to alpha in fuzzy-OR."""
    m = _clone_model(model)
    m._ablation_mode = "no_fast"
    return m


def make_no_both(model):
    """Remove both pathways: alpha fixed at 0.5 in fuzzy-OR."""
    m = _clone_model(model)
    m._ablation_mode = "no_both"
    return m


def make_no_residual(model):
    """Disable residual MLP: beta_res = 0, threshold/width remain dynamic."""
    m = _clone_model(model)
    m._override_no_residual = True
    return m


def make_fixed_predicate_semantics(model):
    """Freeze all context-dependent predicate semantics: gamma=0, beta_res=0."""
    m = _clone_model(model)
    m._override_gamma = 0.0
    m._override_no_residual = True
    return m


def make_mean_availability(model, mean_alpha):
    """Replace dynamic alpha with per-rule mean availability from training set."""
    m = _clone_model(model)
    m._ablation_mode = "mean_alpha"
    m._mean_alpha = mean_alpha.clone().detach()
    return m


def make_fully_static(model, mean_alpha):
    """Full static: fixed predicate semantics + mean rule availability."""
    m = _clone_model(model)
    m._override_gamma = 0.0
    m._override_no_residual = True
    m._ablation_mode = "mean_alpha"
    m._mean_alpha = mean_alpha.clone().detach()
    return m


def compute_mean_alpha(model, train_loader, device):
    """Compute per-rule mean availability on the training set.

    Returns:
        mean_alpha: (R,) tensor of per-rule average availability values.
    """
    model.eval()
    alpha_sum = None
    n_frames = 0
    with torch.no_grad():
        for batch in train_loader:
            s_seq = batch["s_t"].to(device)
            f_seq = batch["f_t"].to(device)
            l_seq = batch["legal_t"].to(device)
            B, T_max = s_seq.shape[0], s_seq.shape[1]
            model.reset_context()
            for t in range(T_max):
                out = model.forward(s_t=s_seq[:, t, :], f_t=f_seq[:, t, :, :],
                                    legal_t=l_seq[:, t, :])
                alpha = out["alpha"]  # (B, R)
                if alpha_sum is None:
                    alpha_sum = alpha.sum(dim=0)
                else:
                    alpha_sum += alpha.sum(dim=0)
                n_frames += alpha.shape[0]
            model.detach_context()
    model.train()
    return alpha_sum / max(n_frames, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--baselines-dir", type=str, required=True,
                   help="directory containing pre-trained baseline .pt files")
    p.add_argument("--output-dir", type=str, default="outputs/experiments/exp_ablation")
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    from part5_exp.utils import load_model_and_config
    model, config = load_model_and_config(args.checkpoint, args.device)

    from part3_model.train import SequenceDataset, collate_games
    val_path = os.path.join(args.data_dir, "val.npz")
    ds = SequenceDataset(val_path, seq_length=config.seq_length)
    loader = DataLoader(ds, batch_size=config.batch_size, shuffle=False, collate_fn=collate_games)

    results = {}

    # CM-FRIM full
    nll, acc = evaluate_nll_acc(model, loader, device)
    results["cmfrim_full"] = {"nll": nll, "acc": acc}
    print(f"CM-FRIM full:     nll={nll:.4f} acc={acc:.3f}")

    # Per-rule mean availability (computed on training set for mean_alpha ablations)
    train_path = os.path.join(args.data_dir, "train.npz")
    if os.path.exists(train_path):
        train_ds = SequenceDataset(train_path, seq_length=config.seq_length)
        train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=False,
                                   collate_fn=collate_games)
        mean_alpha = compute_mean_alpha(model, train_loader, device)
        print(f"Mean alpha computed: shape={mean_alpha.shape}, range=[{mean_alpha.min():.4f}, {mean_alpha.max():.4f}]")
    else:
        print("WARNING: train.npz not found, mean_alpha ablations will use 0.5 fallback")
        mean_alpha = torch.full((config.R,), 0.5, device=device)

    # Ablations (existing + new semantics/availability conditions)
    for name, make_fn in [("no_modulation", make_no_modulation),
                           ("no_slow", make_no_slow),
                           ("no_fast", make_no_fast),
                           ("no_both", make_no_both),
                           ("no_residual", make_no_residual),
                           ("fixed_predicate_semantics", make_fixed_predicate_semantics)]:
        m = make_fn(model) if "availability" not in name else make_fn(model, mean_alpha)
        nll, acc = evaluate_nll_acc(m, loader, device)
        results[name] = {"nll": nll, "acc": acc, "delta_nll": nll - results["cmfrim_full"]["nll"]}
        print(f"  {name:30s} nll={nll:.4f} acc={acc:.3f} delta_nll={results[name]['delta_nll']:+.4f}")

    # Mean-availability ablations (require mean_alpha)
    for name, make_fn in [("mean_availability", make_mean_availability),
                           ("fully_static", make_fully_static)]:
        m = make_fn(model, mean_alpha)
        nll, acc = evaluate_nll_acc(m, loader, device)
        results[name] = {"nll": nll, "acc": acc, "delta_nll": nll - results["cmfrim_full"]["nll"]}
        print(f"  {name:30s} nll={nll:.4f} acc={acc:.3f} delta_nll={results[name]['delta_nll']:+.4f}")

    # BlackBox LSTM (loaded from baselines-dir)
    bb_path = os.path.join(args.baselines_dir, "blackbox_lstm.pt")
    if os.path.exists(bb_path):
        from part5_exp.baselines.blackbox_lstm import BlackBoxLSTM, evaluate_blackbox
        bm = BlackBoxLSTM().to(device)
        bm.load_state_dict(torch.load(bb_path, map_location=device))
        bm.eval()
        bb_val = evaluate_blackbox(bm, loader, device)
        results["blackbox_lstm"] = bb_val
        print(f"BlackBox LSTM:    nll={bb_val['nll']:.4f} acc={bb_val['accuracy']:.4f}")
    else:
        print(f"BlackBox LSTM:    SKIP ({bb_path} not found)")

    # BlackBox Transformer (loaded from baselines-dir)
    tf_path = os.path.join(args.baselines_dir, "blackbox_transformer.pt")
    if os.path.exists(tf_path):
        from part5_exp.baselines.blackbox_transformer import BlackBoxTransformer, evaluate_blackbox_transformer
        bt = BlackBoxTransformer().to(device)
        bt.load_state_dict(torch.load(tf_path, map_location=device))
        bt.eval()
        bt_val = evaluate_blackbox_transformer(bt, loader, device)
        results["blackbox_transformer"] = bt_val
        print(f"BlackBox TF:      nll={bt_val['nll']:.4f} acc={bt_val['accuracy']:.4f}")
    else:
        print(f"BlackBox TF:      SKIP ({tf_path} not found)")

    with open(os.path.join(args.output_dir, "ablation_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults: {args.output_dir}/ablation_results.json")


if __name__ == "__main__":
    main()
