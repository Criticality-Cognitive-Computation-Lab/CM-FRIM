"""
Residual analysis and strategy dynamics (exp_residual_mode).

Analyzes behavioral residuals, mode dynamics, attractors, and intrinsic dimension (PR).
No new training needed - inference from trained model only.
"""

import os, json, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


def collect_data(model, dataloader, device, max_frames=5000):
    """Collect per-frame pi, labels, m_t, kappa_t, h_t."""
    from part3_model.model import CMFRIM
    model.eval()
    all_pi, all_labels, all_m, all_kappa, all_h = [], [], [], [], []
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
                all_pi.append(out["pi"][valid].cpu())
                all_labels.append(labels[valid, t].cpu())
                all_m.append(out["m_t"][valid].cpu())
                all_kappa.append(out["kappa_t"][valid].cpu())
                all_h.append(out["h_t"][valid].cpu())

            model.detach_context()
            if max_frames and sum(len(p) for p in all_pi) >= max_frames:
                break

    return {
        "pi": torch.cat(all_pi, dim=0).numpy(),
        "labels": torch.cat(all_labels, dim=0).numpy(),
        "m_t": torch.cat(all_m, dim=0).numpy(),
        "kappa_t": torch.cat(all_kappa, dim=0).numpy(),
        "h_t": torch.cat(all_h, dim=0).numpy(),
    }


def analyze_residual(data):
    """Compute residual autocorrelation and conditional persistence."""
    pi = torch.from_numpy(data["pi"])
    labels = torch.from_numpy(data["labels"]).long()
    eps = -pi[range(len(labels)), labels].log().numpy()
    N = len(eps)
    if N < 30:
        return {"n_frames": N, "error": "too few frames"}
    ac = [float(np.corrcoef(eps[:-d], eps[d:])[0, 1]) for d in range(1, min(31, N-1))]
    q90 = np.quantile(eps, 0.9)
    high_eps = eps > q90
    cond_persist = float(np.mean(high_eps[1:][high_eps[:-1]])) if high_eps.sum() > 1 else 0.0
    return {"n_frames": N, "eps_mean": float(np.mean(eps)), "eps_std": float(np.std(eps)),
            "autocorr_lag1": ac[0] if ac else 0.0, "cond_persistence_q90": cond_persist}


def cluster_modes_kmeans(m_t, k=2, n_restarts=10):
    """K-means clustering on mode simplex to discover effective attractors."""
    from scipy.spatial.distance import cdist
    N = len(m_t)
    best_inertia = np.inf
    best = None
    for _ in range(n_restarts):
        centers = [m_t[np.random.randint(N)]]
        for _ in range(1, k):
            dists = np.min(cdist(m_t, np.array(centers)), axis=1)
            probs = dists / dists.sum()
            centers.append(m_t[np.random.choice(N, p=probs)])
        centers = np.array(centers)
        for _ in range(30):
            dists = cdist(m_t, centers)
            labels = dists.argmin(axis=1)
            new_centers = np.array([m_t[labels == i].mean(axis=0) for i in range(k)])
            if np.allclose(centers, new_centers, atol=1e-8):
                break
            centers = new_centers
        labels = cdist(m_t, centers).argmin(axis=1)
        inertia = np.sum((m_t - centers[labels]) ** 2)
        if inertia < best_inertia:
            best_inertia = inertia
            sizes = np.bincount(labels, minlength=k)
            best = (labels.copy(), centers.copy(), sizes, inertia)
    return best


def analyze_mode(data):
    """Compute mode usage, switching rate, kappa statistics, PR, and K-means attractors."""
    m_t = data["m_t"]
    kappa_t = data["kappa_t"]
    m_mean = m_t.mean(axis=0).tolist()
    switches = (m_t[1:].argmax(axis=1) != m_t[:-1].argmax(axis=1)).sum()
    switch_rate = float(switches / max(len(m_t) - 1, 1))
    kappa_mean = float(np.mean(kappa_t))
    # Intrinsic dimension via participation ratio
    m_cov = np.cov(m_t.T)
    eigenvals = np.linalg.eigvalsh(m_cov)[::-1]
    pr = float((eigenvals.sum() ** 2) / (eigenvals ** 2).sum())
    result = {"m_mean": m_mean, "switch_rate": switch_rate,
              "kappa_mean": kappa_mean, "kappa_high_frac": float(np.mean(kappa_t > 0.5)),
              "PR": pr, "eigenvalues": eigenvals.tolist(), "M": int(m_t.shape[1])}
    # K-means attractor discovery (k=2, 3)
    try:
        for k_val in [2, 3]:
            labels, centers, sizes, inertia = cluster_modes_kmeans(m_t, k=k_val)
            kappa_means = [float(kappa_t[labels == i].mean()) for i in range(k_val)]
            pr_clust = []
            for i in range(k_val):
                mask = labels == i
                mc = m_t[mask] - m_t[mask].mean(axis=0)
                cv = np.cov(mc.T) if mask.sum() > 5 else np.eye(m_t.shape[1])
                ev_c = np.linalg.eigvalsh(cv)[::-1]
                pr_clust.append(float((ev_c.sum() ** 2) / (ev_c ** 2).sum()))
            key = 'kmeans_k%d' % k_val
            result[key] = {
                'sizes': [int(x) for x in sizes],
                'centers': [[float(x) for x in c] for c in centers],
                'kappa_per_cluster': [round(x, 3) for x in kappa_means],
                'pr_per_cluster': [round(p, 3) for p in pr_clust],
                'inertia': float(inertia),
            }
    except Exception as e:
        result['kmeans_error'] = str(e)
    return result
    """Compute mode usage, switching rate, kappa statistics."""
    m_t = data["m_t"]
    kappa_t = data["kappa_t"]
    m_mean = m_t.mean(axis=0).tolist()
    switches = (m_t[1:].argmax(axis=1) != m_t[:-1].argmax(axis=1)).sum()
    switch_rate = float(switches / max(len(m_t) - 1, 1))
    kappa_mean = float(np.mean(kappa_t))
    kappa_high = float(np.mean(kappa_t > 0.5))
    # Intrinsic dimension via participation ratio
    m_cov = np.cov(m_t.T)
    eigenvals = np.linalg.eigvalsh(m_cov)[::-1]
    pr = float((eigenvals.sum() ** 2) / (eigenvals ** 2).sum())
    return {"m_mean": m_mean, "switch_rate": switch_rate,
            "kappa_mean": kappa_mean, "kappa_high_frac": kappa_high,
            "PR": pr, "eigenvalues": eigenvals.tolist(), "M": int(m_t.shape[1])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--output-dir", type=str, default="outputs/experiments/exp_residual")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max-frames", type=int, default=5000)
    p.add_argument("--skip-attractor", action="store_true")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    from part5_exp.utils import load_model_and_config
    model, config = load_model_and_config(args.checkpoint, args.device)

    from part3_model.train import SequenceDataset, collate_games
    val_path = os.path.join(args.data_dir, "val.npz")
    ds = SequenceDataset(val_path, seq_length=config.seq_length)
    loader = DataLoader(ds, batch_size=config.batch_size, shuffle=False, collate_fn=collate_games)

    print("Collecting per-frame data ...")
    data = collect_data(model, loader, device, max_frames=args.max_frames)
    print(f"  {len(data['labels'])} frames collected")

    print("\nResidual analysis ...")
    res = analyze_residual(data)
    print(f"  eps mean={res.get('eps_mean',0):.3f} autocorr_lag1={res.get('autocorr_lag1',0):.3f}")

    print("\nMode dynamics + intrinsic dimension ...")
    mode_res = analyze_mode(data)
    print(f"  PR={mode_res['PR']:.2f} / M={mode_res['M']}  switch_rate={mode_res['switch_rate']:.3f}  kappa_mean={mode_res['kappa_mean']:.3f}")
    print(f"  eigenvalues: {[f'{v:.3f}' for v in mode_res['eigenvalues']]}")

    if not args.skip_attractor:
        print("\nAttractor analysis ...")
        try:
            from part5_exp.residual.attractor import identify_attractors_simplex, compute_dwell_time, compute_transition_matrix
            labels, centers, coverage = identify_attractors_simplex(data["m_t"])
            dwell = compute_dwell_time(labels)
            trans = compute_transition_matrix(labels)
            attractor_res = {"n_attractors": int(labels.max() + 1), "coverage": float(coverage),
                             "dwell_time": dwell, "transition_matrix": trans.tolist()}
            print(f"  n_attractors={attractor_res['n_attractors']}")
        except Exception as e:
            attractor_res = {"error": str(e)}
            print(f"  attractor analysis failed: {e}")
    else:
        attractor_res = {}

    results = {"residual": res, "mode": mode_res, "attractor": attractor_res}
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults: {args.output_dir}/results.json")


if __name__ == "__main__":
    main()
