"""
Temporal shift experiment: evaluate CM-FRIM with circularly shifted context.

For each game in the validation set, the full context trajectory (h_t, m_t) is
collected, then circularly shifted by fraction f of game length, and the model
is re-evaluated with the shifted context.

Usage:
    python -m part5_exp.temporal_shift.run_temporal_shift \
        --checkpoint outputs/models/monkey/best.pt \
        --data-dir outputs/preprocessed/monkey \
        --device cuda \
        --shifts 0.25,0.50,0.75 \
        --output-dir outputs/experiments/exp_temporal_shift/monkey
"""

import os, sys, json, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader


def collect_game_contexts(model, game, device):
    """Run forward pass on a single game and collect all context states.

    Args:
        model: CMFRIM instance in eval mode.
        game: dict with "s_t", "f_t", "legal_t", "label".
        device: torch device.

    Returns:
        h_seq: (T, H) tensor of LSTM hidden states.
        m_seq: (T, M) tensor of mode vectors.
        detailed_outputs: list of dicts, one per timestep.
    """
    from part3_model.model import CMFRIM

    T = game["s_t"].shape[0]
    s_seq = game["s_t"].to(device).unsqueeze(0)  # (1, T, d_s)
    f_seq = game["f_t"].to(device).unsqueeze(0)  # (1, T, A, d_f)
    l_seq = game["legal_t"].to(device).unsqueeze(0)  # (1, T, A)

    model.reset_context()
    h_list, m_list, outputs = [], [], []

    with torch.no_grad():
        x_seq = CMFRIM.build_x_t_batch(s_seq, f_seq, l_seq).to(device)
        for t in range(T):
            out = model(s_seq[:, t], f_seq[:, t], l_seq[:, t],
                       x_t=x_seq[:, t])
            h_list.append(out["h_t"].cpu())   # (1, H)
            m_list.append(out["m_t"].cpu())    # (1, M)
            outputs.append(out)

    h_seq = torch.cat(h_list, dim=0)  # (T, H)
    m_seq = torch.cat(m_list, dim=0)  # (T, M)
    return h_seq, m_seq, outputs


def evaluate_with_shifted_context(model, game, device, h_seq, m_seq,
                                   shift_fraction=0.0):
    """Re-evaluate a game with circularly shifted h_t and m_t sequences.

    For each timestep t, the model uses context from t' = (t + shift) mod T,
    where shift = int(shift_fraction * T). The forward pass of predicates
    and rules proceeds normally, but the LSTM and mode are overridden.

    Args:
        model: CMFRIM instance.
        game: dict with "s_t", "f_t", "legal_t", "label".
        device: torch device.
        h_seq: (T, H) collected hidden states.
        m_seq: (T, M) collected mode vectors.
        shift_fraction: fraction of game length to shift (0.0 = no shift).

    Returns:
        nll: float, average NLL over the game.
        accuracy: float, fraction of correct actions.
    """
    from part3_model.model import CMFRIM

    T = game["s_t"].shape[0]
    shift = int(shift_fraction * T) % T

    s_seq = game["s_t"].to(device).unsqueeze(0)
    f_seq = game["f_t"].to(device).unsqueeze(0)
    l_seq = game["legal_t"].to(device).unsqueeze(0)
    labels = game["label"].to(device).unsqueeze(0)

    model.eval()
    total_nll, total_acc, total_frames = 0.0, 0.0, 0

    with torch.no_grad():
        for t in range(T):
            # Shifted index
            shifted_t = (t + shift) % T

            # Build input
            s_t = s_seq[:, t]
            f_t = f_seq[:, t]
            l_t = l_seq[:, t]

            # Instead of running LSTM, inject cached h_t and m_t
            h_shifted = h_seq[shifted_t:shifted_t + 1].to(device)   # (1, H)
            m_shifted = m_seq[shifted_t:shifted_t + 1].to(device)   # (1, M)

            # Override LSTM cache
            model._h_cache = h_shifted
            if hasattr(model.lstm, 'lstm'):
                # We need a c_cache too; use zeros as approximation
                if model._c_cache is not None:
                    c_shifted = model._c_cache.new_zeros(1, model.config.H)
                else:
                    c_shifted = torch.zeros(1, model.config.H, device=device)
                model._c_cache = c_shifted

            # Override mode
            model.mode_updater._m_cache = m_shifted

            # Forward with injected context
            out = model.forward(s_t, f_t, l_t)

            pi_c = out["pi"].clamp_min(1e-8)
            frame_nll = -pi_c[0, labels[0, t]].log().item()
            total_nll += frame_nll
            total_acc += (out["pi"][0].argmax(-1).item() == labels[0, t].item())
            total_frames += 1

    return total_nll / max(total_frames, 1), total_acc / max(total_frames, 1)


def main():
    parser = argparse.ArgumentParser(
        description="Temporal shift experiment: evaluate CM-FRIM with circularly "
                    "shifted context sequences.")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="CM-FRIM checkpoint path")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Preprocessed data directory containing val.npz")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Torch device (cuda / cpu)")
    parser.add_argument("--shifts", type=str, default="0.25,0.50,0.75",
                        help="Comma-separated shift fractions to evaluate")
    parser.add_argument("--output-dir", type=str,
                        default="outputs/experiments/exp_temporal_shift/monkey",
                        help="Output directory")
    parser.add_argument("--max-games", type=int, default=None,
                        help="Maximum number of games to process (default: all)")
    parser.add_argument("--seq-length", type=int, default=512,
                        help="Maximum sequence length for full-game processing")
    args = parser.parse_args()

    shift_fractions = [float(x) for x in args.shifts.split(",")]
    # Always include 0.0 as baseline
    if 0.0 not in shift_fractions:
        shift_fractions = [0.0] + shift_fractions
    shift_fractions = sorted(shift_fractions)

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    # ---- Load model ----
    print("Loading CM-FRIM checkpoint ...")
    from part5_exp.utils import load_model_and_config
    model, config = load_model_and_config(args.checkpoint, args.device)
    print(f"  R={config.R}, H={config.H}, M={config.M}")

    # ---- Load data (full games, no truncation) ----
    from part3_model.train import SequenceDataset, collate_games
    val_path = os.path.join(args.data_dir, "val.npz")
    if not os.path.exists(val_path):
        print(f"ERROR: val.npz not found: {val_path}")
        sys.exit(1)

    # We need full games, so use a large seq_length
    val_ds = SequenceDataset(val_path, seq_length=args.seq_length)
    print(f"  {len(val_ds)} games in validation set")

    if args.max_games is not None:
        val_ds.games = val_ds.games[:args.max_games]
        print(f"  Using first {len(val_ds.games)} games")

    # ---- Process each game ----
    results = []
    print(f"\nProcessing {len(val_ds.games)} games with "
          f"{len(shift_fractions)} shift levels ...")

    for game_idx, game in enumerate(val_ds.games):
        T = game["s_t"].shape[0]
        if T < 4:
            continue  # skip very short games

        try:
            # Collect context from unshifted run
            h_seq, m_seq, _ = collect_game_contexts(model, game, device)

            # Evaluate at each shift level
            for frac in shift_fractions:
                nll, acc = evaluate_with_shifted_context(
                    model, game, device, h_seq, m_seq, shift_fraction=frac)

                # Delta relative to unshifted
                if frac == 0.0:
                    nll_ref = nll
                    delta_nll = 0.0
                else:
                    delta_nll = nll - nll_ref

                results.append({
                    "game_id": game_idx,
                    "T": T,
                    "shift": frac,
                    "nll": round(nll, 6),
                    "delta_nll": round(delta_nll, 6),
                    "accuracy": round(acc, 4),
                })

        except Exception as e:
            print(f"  ERROR processing game {game_idx}: {e}")
            continue

        if (game_idx + 1) % 10 == 0:
            print(f"  Processed {game_idx + 1}/{len(val_ds.games)} games ...")

    # ---- Aggregate and save ----
    print(f"\nAggregating results over {len(results)} rows ...")
    import pandas as pd
    df = pd.DataFrame(results)

    # Per-shift summary
    print("\nPer-shift summary:")
    print(f"  {'Shift':<10s} {'NLL':<12s} {'delta_NLL':<12s} {'Accuracy':<12s} {'n_games':<10s}")
    print("  " + "-" * 56)
    for frac in shift_fractions:
        subset = df[df["shift"] == frac]
        if len(subset) == 0:
            continue
        mean_nll = subset["nll"].mean()
        mean_delta = subset["delta_nll"].mean()
        mean_acc = subset["accuracy"].mean()
        print(f"  {frac:<10.2f} {mean_nll:<12.4f} {mean_delta:<+12.4f} {mean_acc:<12.4f} "
              f"{len(subset):<10d}")

    # Save
    csv_path = os.path.join(args.output_dir, "shift_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n  [SAVED] {csv_path}")

    # Also save summary JSON
    summary = {}
    for frac in shift_fractions:
        subset = df[df["shift"] == frac]
        if len(subset) > 0:
            summary[f"shift_{frac:.2f}"] = {
                "shift": frac,
                "n_games": int(len(subset)),
                "nll_mean": round(float(subset["nll"].mean()), 6),
                "nll_std": round(float(subset["nll"].std()), 6),
                "delta_nll_mean": round(float(subset["delta_nll"].mean()), 6),
                "delta_nll_std": round(float(subset["delta_nll"].std()), 6),
                "accuracy_mean": round(float(subset["accuracy"].mean()), 6),
                "accuracy_std": round(float(subset["accuracy"].std()), 6),
            }

    summary_path = os.path.join(args.output_dir, "shift_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"  [SAVED] {summary_path}")

    print(f"\nDone. Results in {args.output_dir}")


if __name__ == "__main__":
    main()
