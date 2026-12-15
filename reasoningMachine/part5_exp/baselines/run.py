"""
Baseline model training (exp_baselines).

Parallel CLI entry for training BlackBox LSTM and Transformer baselines.
Saves trained models to the output directory for later evaluation.

Usage:
    python -m part5_exp.baselines.run \
        --data-dir outputs/preprocessed/monkey \
        --output-dir outputs/baselines/monkey \
        --device cuda --epochs 30

    # Train only LSTM or Transformer
    python -m part5_exp.baselines.run \
        --data-dir outputs/preprocessed/monkey \
        --output-dir outputs/baselines/monkey \
        --blackbox-only

    python -m part5_exp.baselines.run \
        --data-dir outputs/preprocessed/monkey \
        --output-dir outputs/baselines/monkey \
        --transformer-only
"""

import os, json, argparse, time
import torch
from torch.utils.data import DataLoader


def train_and_save_blackbox(data_dir, output_dir, device, epochs, seq_length):
    """Train BlackBox LSTM baseline and save to output_dir."""
    from part5_exp.baselines.blackbox_lstm import BlackBoxLSTM, train_blackbox, evaluate_blackbox
    from part3_model.train import SequenceDataset, collate_games

    train_path = os.path.join(data_dir, "train.npz")
    val_path = os.path.join(data_dir, "val.npz")

    train_ds = SequenceDataset(train_path, seq_length=seq_length)
    val_ds = SequenceDataset(val_path, seq_length=seq_length)
    train_ldr = DataLoader(train_ds, batch_size=64, shuffle=True,
                           drop_last=False, collate_fn=collate_games)
    val_ldr = DataLoader(val_ds, batch_size=64, shuffle=False,
                         collate_fn=collate_games)

    model = BlackBoxLSTM().to(device)
    model, stats = train_blackbox(train_ldr, val_ldr, device, epochs=epochs)
    torch.save(model.state_dict(), os.path.join(output_dir, "blackbox_lstm.pt"))

    # Evaluate on val
    model.eval()
    val_results = evaluate_blackbox(model, val_ldr, device)
    print(f"  BlackBox LSTM val: acc={val_results['accuracy']:.4f} nll={val_results['nll']:.4f}")
    return {"model_path": os.path.join(output_dir, "blackbox_lstm.pt"), "val": val_results}


def train_and_save_transformer(data_dir, output_dir, device, epochs, seq_length):
    """Train BlackBox Transformer baseline and save to output_dir."""
    from part5_exp.baselines.blackbox_transformer import BlackBoxTransformer, train_blackbox_transformer, evaluate_blackbox_transformer
    from part3_model.train import SequenceDataset, collate_games

    train_path = os.path.join(data_dir, "train.npz")
    val_path = os.path.join(data_dir, "val.npz")

    train_ds = SequenceDataset(train_path, seq_length=seq_length)
    val_ds = SequenceDataset(val_path, seq_length=seq_length)
    train_ldr = DataLoader(train_ds, batch_size=64, shuffle=True,
                           drop_last=False, collate_fn=collate_games)
    val_ldr = DataLoader(val_ds, batch_size=64, shuffle=False,
                         collate_fn=collate_games)

    model = BlackBoxTransformer().to(device)
    model, stats = train_blackbox_transformer(train_ldr, val_ldr, device, epochs=epochs)
    torch.save(model.state_dict(), os.path.join(output_dir, "blackbox_transformer.pt"))

    model.eval()
    val_results = evaluate_blackbox_transformer(model, val_ldr, device)
    print(f"  BlackBox Transformer val: acc={val_results['accuracy']:.4f} nll={val_results['nll']:.4f}")
    return {"model_path": os.path.join(output_dir, "blackbox_transformer.pt"), "val": val_results}


def main():
    parser = argparse.ArgumentParser(description="Training baseline models")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/baselines/default")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs", type=int, default=None,
                        help="override epochs (BB-30, TF-80 default)")
    parser.add_argument("--seq-length", type=int, default=64)
    parser.add_argument("--blackbox-only", action="store_true")
    parser.add_argument("--transformer-only", action="store_true")
    parser.add_argument("--tf-variants", action="store_true",
                        help="train all TF variants (rulebank+context+both)")
    parser.add_argument("--tf-rulebank-only", action="store_true")
    parser.add_argument("--tf-context-only", action="store_true")
    parser.add_argument("--tf-both-only", action="store_true")
    parser.add_argument("--mlp-predicate-only", action="store_true")
    parser.add_argument("--all", action="store_true",
                        help="train all 6 baselines")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    bb_epochs = args.epochs or 50    # documented: monkey 50, human 100
    tf_epochs = args.epochs or 35    # documented: monkey 35, human 80
    train_all = args.all
    results = {}

    # If any specific flag is given, do NOT auto-run the BlackBox defaults
    has_any_specific = (args.blackbox_only or args.transformer_only or
                        args.tf_variants or args.tf_rulebank_only or
                        args.tf_context_only or args.tf_both_only or
                        args.mlp_predicate_only)

    if train_all or not has_any_specific:
        print("=== Training BlackBox LSTM ===")
        t0 = time.time()
        results["blackbox_lstm"] = train_and_save_blackbox(
            args.data_dir, args.output_dir, device, bb_epochs, args.seq_length)
        print(f"  Elapsed: {time.time() - t0:.1f}s")

        print("=== Training BlackBox Transformer ===")
        t0 = time.time()
        results["blackbox_transformer"] = train_and_save_transformer(
            args.data_dir, args.output_dir, device, bb_epochs, args.seq_length)
        print(f"  Elapsed: {time.time() - t0:.1f}s")

    if args.blackbox_only:
        print("=== Training BlackBox LSTM ===")
        t0 = time.time()
        results["blackbox_lstm"] = train_and_save_blackbox(
            args.data_dir, args.output_dir, device, bb_epochs, args.seq_length)
        print(f"  Elapsed: {time.time() - t0:.1f}s")

    if args.transformer_only:
        print("=== Training BlackBox Transformer ===")
        t0 = time.time()
        results["blackbox_transformer"] = train_and_save_transformer(
            args.data_dir, args.output_dir, device, bb_epochs, args.seq_length)
        print(f"  Elapsed: {time.time() - t0:.1f}s")

    train_all_tf = train_all or args.tf_variants
    train_tf_rulebank = train_all_tf or args.tf_rulebank_only
    train_tf_context  = train_all_tf or args.tf_context_only
    train_tf_both     = train_all_tf or args.tf_both_only

    if train_tf_rulebank or train_tf_context or train_tf_both:
        from part5_exp.baselines.tf_rulebank import train_tf_rulebank as _train_rb
        from part5_exp.baselines.tf_context import train_tf_context as _train_ctx
        from part5_exp.baselines.tf_both import train_tf_both as _train_both

    if train_tf_rulebank:
        print("=== Training TF-RuleBank (Variant A) ===")
        t0 = time.time()
        _train_rb(args.data_dir, args.output_dir, device, tf_epochs, args.seq_length)
        results["tf_rulebank"] = "done"
        print(f"  Elapsed: {time.time() - t0:.1f}s")

    if train_tf_context:
        print("=== Training TF-Context (Variant B) ===")
        t0 = time.time()
        _train_ctx(args.data_dir, args.output_dir, device, tf_epochs, args.seq_length)
        results["tf_context"] = "done"
        print(f"  Elapsed: {time.time() - t0:.1f}s")

    if train_tf_both:
        print("=== Training TF-Both (Variant A+B) ===")
        t0 = time.time()
        _train_both(args.data_dir, args.output_dir, device, tf_epochs, args.seq_length)
        results["tf_both"] = "done"
        print(f"  Elapsed: {time.time() - t0:.1f}s")

    train_mlp = train_all or args.mlp_predicate_only
    if train_mlp:
        from part5_exp.baselines.mlp_predicate import train_mlp_predicate
        print("=== Training MLP-Predicate ===")
        t0 = time.time()
        train_mlp_predicate(args.data_dir, args.output_dir, device, tf_epochs, args.seq_length)
        results["mlp_predicate"] = "done"
        print(f"  Elapsed: {time.time() - t0:.1f}s")

    with open(os.path.join(args.output_dir, "training_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved: {args.output_dir}")


if __name__ == "__main__":
    main()
