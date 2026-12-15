"""
Context intervention analysis: swaps (h_t, m_t) between frames, then measures
changes in c_k, tau_k, and policy output.
"""

import numpy as np
import torch
from tqdm import tqdm


def run_context_intervention(model, dataloader, device, context_ids, n_pairs=500):
    """
    Run context intervention by swapping latent states between frames.

    For each pair (t, t'):
      - same-context pair: t and t' share the same game context
      - cross-context pair: t and t' come from different contexts

    Intervention: inject frame t''s (h, m) into frame t's forward pass,
    then compare the resulting c_k, tau_k, and pi to frame t's original output.
    """
    rng = np.random.RandomState(42)
    n_frames = len(context_ids)
    valid_frames = np.where(context_ids >= 0)[0]

    # ---- Collect per-frame states ----
    frame_store = {}       # idx -> {h_t, m_t, s_t, x_t, pi, mu, c_k, tau_k}
    model.eval()

    with torch.no_grad():
        for batch_data in tqdm(dataloader, desc="  collecting frames", leave=False):
            model.reset_context()
            s_seq = batch_data["s_t"].to(device)
            f_seq = batch_data["f_t"].to(device)
            l_seq = batch_data["legal_t"].to(device)
            mask = batch_data["mask"].to(device)
            B, T_max = s_seq.shape[0], s_seq.shape[1]

            for t in range(T_max):
                valid = mask[:, t].bool()
                if not valid.any():
                    continue
                for b in range(B):
                    if not valid[b]:
                        continue
                    idx = len(frame_store)
                    if idx not in valid_frames:
                        continue

                    out = model.forward(
                        s_t=s_seq[b:b+1, t, :], f_t=f_seq[b:b+1, t, :, :],
                        legal_t=l_seq[b:b+1, t, :],
                    )
                    frame_store[idx] = {
                        "h_t": model._h_cache.clone(),
                        "c_t": model._c_cache.clone(),
                        "m_t": out["m_t"].clone(),
                        "s_t": s_seq[b:b+1, t, :].clone(),
                        "x_t": torch.cat([
                            s_seq[b:b+1, t, :].unsqueeze(1).expand(-1, 4, -1),
                            f_seq[b:b+1, t, :, :],
                            torch.eye(4, device=device).unsqueeze(0),
                            l_seq[b:b+1, t, :].unsqueeze(-1),
                        ], dim=-1).clone(),
                        "pi": out["pi"].squeeze(0).clone(),
                        "c_k": out["c_k"].squeeze(0).clone(),
                        "tau_k": out["tau_k"].squeeze(0).clone(),
                    }
                    if len(frame_store) >= n_pairs * 3:
                        break
                if len(frame_store) >= n_pairs * 3:
                    break
            if len(frame_store) >= n_pairs * 3:
                break

    if len(frame_store) < 2:
        return {"same_context": {"delta_pi": [], "delta_c": [], "delta_tau": []},
                "cross_context": {"delta_pi": [], "delta_c": [], "delta_tau": []}}

    # ---- Run context-swap comparisons ----
    stored_indices = list(frame_store.keys())
    n_sample = min(n_pairs, len(stored_indices) // 2)

    same_context = {"delta_pi": [], "delta_c": [], "delta_tau": []}
    cross_context = {"delta_pi": [], "delta_c": [], "delta_tau": []}

    for _ in range(n_sample):
        t_idx = int(rng.choice(stored_indices))
        ctx_t = context_ids[t_idx] if t_idx < n_frames else -1
        frame_t = frame_store[t_idx]

        # Same context: pick a frame with matching label
        same_pool = [i for i in stored_indices
                     if i != t_idx and context_ids[i] == ctx_t]
        # Cross context: pick a frame with a different label
        cross_pool = [i for i in stored_indices
                      if i != t_idx and context_ids[i] >= 0 and context_ids[i] != ctx_t]

        for pool, bucket in [(same_pool, same_context), (cross_pool, cross_context)]:
            if not pool:
                continue
            tp_idx = int(rng.choice(pool))
            frame_tp = frame_store[tp_idx]

            # Intervention: replace frame_t's latent state with frame_tp's (h, m)
            model.reset_context()
            model._h_cache = frame_tp["h_t"].to(device)
            model._c_cache = frame_tp["c_t"].to(device)
            orig_cache = model.mode_updater._cache
            model.mode_updater._cache = frame_tp["m_t"].to(device)

            with torch.no_grad():
                out_int = model.forward(
                    s_t=frame_t["s_t"].to(device),
                    f_t=frame_t["x_t"][:, :, 19:32].to(device),
                    legal_t=frame_t["x_t"][:, :, -1].squeeze(-1).to(device),
                )

            model.mode_updater._cache = orig_cache

            delta_pi = (out_int["pi"].squeeze(0) - frame_t["pi"]).abs().mean().item()
            delta_c = (out_int["c_k"] - frame_t["c_k"].to(device)).abs().mean().item()
            delta_tau = (out_int["tau_k"] - frame_t["tau_k"].to(device)).abs().mean().item()

            bucket["delta_pi"].append(delta_pi)
            bucket["delta_c"].append(delta_c)
            bucket["delta_tau"].append(delta_tau)

    return {"same_context": same_context, "cross_context": cross_context}


def intervention_summary(intervention_results):
    """Compute summary statistics (mean and std) of intervention deltas."""
    summary = {}
    for key in ["same_context", "cross_context"]:
        data = intervention_results[key]
        summary[key] = {
            "delta_pi_mean": float(np.mean(data["delta_pi"])) if data["delta_pi"] else 0.0,
            "delta_pi_std": float(np.std(data["delta_pi"])) if data["delta_pi"] else 0.0,
            "delta_c_mean": float(np.mean(data["delta_c"])) if data["delta_c"] else 0.0,
            "delta_tau_mean": float(np.mean(data["delta_tau"])) if data["delta_tau"] else 0.0,
            "n_pairs": len(data["delta_pi"]),
        }
    return summary
