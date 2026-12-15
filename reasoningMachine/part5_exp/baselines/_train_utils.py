"""
Shared TBPTT training loop for baselines.

Provides train_tbptt_baseline() to avoid duplicating the ~50-line
TBPTT epoch loop across four baseline scripts.
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def train_tbptt_baseline(
    model_factory,
    data_dir,
    output_dir,
    device,
    epochs,
    seq_length,
    model_name,
    model_filename,
    build_x_batch_fn,
    post_init_fn=None,
):
    """Train a baseline model with TBPTT.

    Parameters
    ----------
    model_factory : callable(config, feature_map, directions, is_action_mask, is_state_mask, d_x) -> nn.Module
        Creates a CPU model given data-driven configuration.
    data_dir : str
        Directory containing train.npz and val.npz.
    output_dir : str
        Where to save the best checkpoint.
    device : torch.device
        Training device.
    epochs : int
        Number of training epochs.
    seq_length : int
        TBPTT chunk length.
    model_name : str
        Display name for tqdm / print.
    model_filename : str
        Name of the .pt checkpoint file.
    build_x_batch_fn : callable
        Static method to build batched x_t from (s_seq, f_seq, l_seq).
    post_init_fn : callable(model, config) or None
        Optional post-initialization hook (e.g. seed rules).
    """
    from part3_model.config import production_config
    from part3_model.train import SequenceDataset, collate_games
    from tqdm import tqdm

    config = production_config()
    config.total_epochs = epochs
    config.seq_length = seq_length

    train_ds = SequenceDataset(os.path.join(data_dir, "train.npz"), seq_length=seq_length)
    val_ds = SequenceDataset(os.path.join(data_dir, "val.npz"), seq_length=seq_length)
    train_ldr = DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True,
        drop_last=False, collate_fn=collate_games,
    )
    val_ldr = DataLoader(
        val_ds, batch_size=config.batch_size, shuffle=False,
        collate_fn=collate_games,
    )

    base_ds = val_ds
    d_f = base_ds[0]["f_t"].shape[-1]
    d_s = base_ds[0]["s_t"].shape[-1]
    A = base_ds[0]["f_t"].shape[1]
    d_x = d_s + d_f + A + 1

    fm = [min(i, d_x - 1) for i in [20, 20, 21, 23, 24, 29, 31, d_x - 1, 28, 0, 0, 3, 7, 10, 16, 15]]
    dr = [+1, +1, -1, -1, -1, +1, +1, +1, +1, +1, +1, +1, -1, -1, +1, +1]
    is_act = torch.tensor([True] * 9 + [False] * 7)
    is_state = torch.tensor([False] * 9 + [True] * 7)

    model = model_factory(config, fm, dr, is_act, is_state, d_x).to(device)
    if post_init_fn is not None:
        post_init_fn(model, config)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    os.makedirs(output_dir, exist_ok=True)

    # Pre-flight: verify backward across chunks
    model.train()
    b0 = next(iter(train_ldr))
    s2 = b0["s_t"][:2].to(device)
    f2 = b0["f_t"][:2].to(device)
    l2 = b0["legal_t"][:2].to(device)
    model.reset_context()
    x2 = build_x_batch_fn(s2, f2, l2).to(device)
    for cs in range(0, min(s2.shape[1], seq_length * 2), seq_length):
        ce = min(cs + seq_length, s2.shape[1])
        opt.zero_grad()
        cn = torch.tensor(0.0, device=device)
        cf = 0
        for t in range(cs, ce):
            o = model(s2[:, t], f2[:, t], l2[:, t], x_t=x2[:, t])
            cn += -o["pi"].clamp_min(1e-8)[range(2), b0["label"][:2, t].to(device)].log().sum()
            cf += 2
        if cf > 0:
            (cn / cf).backward()
            opt.step()
            model.detach_context()
    print(f"  [{model_name} Pre-flight OK]")

    best_val = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        total_nll, total_acc, total_frames = 0.0, 0.0, 0
        pbar = tqdm(train_ldr, desc=f"  {model_name} {epoch:3d}/{epochs}", unit="game", leave=False)
        for batch in pbar:
            s_seq = batch["s_t"].to(device)
            f_seq = batch["f_t"].to(device)
            l_seq = batch["legal_t"].to(device)
            labels = batch["label"].to(device)
            mask = batch["mask"].to(device)
            T_max = s_seq.shape[1]
            model.reset_context()
            x_seq = build_x_batch_fn(s_seq, f_seq, l_seq).to(device)
            for cs in range(0, T_max, seq_length):
                ce = min(cs + seq_length, T_max)
                opt.zero_grad()
                chunk_nll, chunk_correct, chunk_frames = 0.0, 0.0, 0
                for t in range(cs, ce):
                    v = mask[:, t].bool()
                    if v.sum() == 0:
                        continue
                    o = model(s_seq[:, t], f_seq[:, t], l_seq[:, t], x_t=x_seq[:, t])
                    pc = o["pi"][v].clamp_min(1e-8)
                    chunk_nll += -pc[torch.arange(v.sum(), device=device), labels[v, t]].log().sum()
                    chunk_correct += (o["pi"][v].argmax(-1) == labels[v, t]).float().sum()
                    chunk_frames += v.sum().item()
                if chunk_frames == 0:
                    continue
                (chunk_nll / chunk_frames).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                model.detach_context()
                total_nll += chunk_nll.item()
                total_acc += chunk_correct.item()
                total_frames += chunk_frames
            pbar.set_postfix({
                "nll": f"{total_nll / max(total_frames, 1):.3f}",
                "acc": f"{total_acc / max(total_frames, 1):.3f}",
            })

        # Validation
        model.eval()
        val_nll, val_acc, val_frames = 0.0, 0.0, 0
        with torch.no_grad():
            for batch in val_ldr:
                s_seq = batch["s_t"].to(device)
                f_seq = batch["f_t"].to(device)
                l_seq = batch["legal_t"].to(device)
                labels = batch["label"].to(device)
                mask = batch["mask"].to(device)
                T_max = s_seq.shape[1]
                model.reset_context()
                x_seq = build_x_batch_fn(s_seq, f_seq, l_seq).to(device)
                for t in range(T_max):
                    v = mask[:, t].bool()
                    if v.sum() == 0:
                        continue
                    o = model(s_seq[:, t], f_seq[:, t], l_seq[:, t], x_t=x_seq[:, t])
                    pc = o["pi"][v].clamp_min(1e-8)
                    val_nll += -pc[torch.arange(v.sum(), device=device), labels[v, t]].log().sum().item()
                    val_acc += (o["pi"][v].argmax(-1) == labels[v, t]).float().sum().item()
                    val_frames += v.sum().item()
                model.detach_context()
        val_nll /= max(val_frames, 1)
        val_acc /= max(val_frames, 1)
        print(
            f"  {model_name} {epoch:3d}/{epochs} | "
            f"train_nll={total_nll / max(total_frames, 1):.4f} "
            f"acc={total_acc / max(total_frames, 1):.3f} | "
            f"val_nll={val_nll:.4f} val_acc={val_acc:.3f}"
        )
        if val_nll < best_val:
            best_val = val_nll
            torch.save(model.state_dict(), os.path.join(output_dir, model_filename))

    return model
