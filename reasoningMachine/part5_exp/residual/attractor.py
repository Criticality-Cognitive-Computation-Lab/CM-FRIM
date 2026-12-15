"""
Attractor analysis for the mode simplex m_t.

Identifies attractor states in the m_t simplex via KDE, computes dwell times,
transition probabilities, and local Jacobian approximations.
"""

import numpy as np
from scipy import stats


def identify_attractors_simplex(m_t, bandwidth=0.05, density_threshold=0.75):
    """
    Identify attractor states in m_t simplex using KDE over high-density regions.

    Args:
        m_t: (N, M) mode simplex states over time
        bandwidth: KDE bandwidth parameter
        density_threshold: quantile threshold for high-density regions (default q0.75)

    Returns:
        attractor_labels: (N,) integer IDs for each attractor (-1 = none)
        attractor_centers: list[(M,) float] centroid coordinates per attractor
        coverage: float fraction of frames lying in attractor regions
    """
    N, M = m_t.shape
    if N < 50 or M < 2:
        return np.full(N, -1, dtype=int), [], 0.0

    # Fit KDE on M-dimensional (M-1 simplex) state space
    from scipy.stats import gaussian_kde
    try:
        kde = gaussian_kde(m_t.T, bw_method=bandwidth)
        densities = kde(m_t.T)
    except Exception:
        return np.full(N, -1, dtype=int), [], 0.0

    threshold = np.quantile(densities, density_threshold)
    high_density = densities >= threshold

    # Label contiguous high-density regions as attractors
    attractor_labels = np.full(N, -1, dtype=int)
    current_id = 0
    in_region = False
    for t in range(N):
        if high_density[t]:
            if not in_region:
                current_id += 1
                in_region = True
            attractor_labels[t] = current_id - 1
        else:
            in_region = False

    # Compute attractor centroids
    n_attractors = current_id
    attractor_centers = []
    for aid in range(n_attractors):
        mask = attractor_labels == aid
        attractor_centers.append(m_t[mask].mean(axis=0).tolist())

    coverage = high_density.mean()
    return attractor_labels, attractor_centers, float(coverage)


def compute_dwell_time(attractor_labels):
    """Compute dwell time statistics per attractor.

    Measures how many consecutive frames the mode stays in each attractor.

    Returns:
        dict: {per_attractor: {aid: [mean, median, max]}, overall: [mean, median, max]}
    """
    n_attractors = max(attractor_labels) + 1 if len(attractor_labels) > 0 else 0
    per_attractor = {}
    all_dwells = []

    for aid in range(n_attractors):
        dwells = []
        count = 0
        for label in attractor_labels:
            if label == aid:
                count += 1
            else:
                if count > 0:
                    dwells.append(count)
                count = 0
        if count > 0:
            dwells.append(count)
        if dwells:
            per_attractor[str(aid)] = {
                "mean": float(np.mean(dwells)),
                "median": float(np.median(dwells)),
                "max": int(np.max(dwells)),
            }
            all_dwells.extend(dwells)

    overall = {
        "mean": float(np.mean(all_dwells)) if all_dwells else 0.0,
        "median": float(np.median(all_dwells)) if all_dwells else 0.0,
        "max": int(np.max(all_dwells)) if all_dwells else 0,
    }
    return {"per_attractor": per_attractor, "overall": overall}


def compute_transition_matrix(attractor_labels):
    """
    Compute transition probability matrix between attractors.
    T[i,j] = P(attr_{t+1}=j | attr_t=i).
    Ignores transitions that cross game boundaries (context label -1).

    Returns:
        T: (n_attractors x n_attractors) numpy array
    """
    n_attractors = max(attractor_labels) + 1 if len(attractor_labels) > 0 else 0
    if n_attractors < 2:
        return np.zeros((n_attractors, n_attractors))

    T = np.zeros((n_attractors, n_attractors))
    counts = np.zeros(n_attractors)

    for t in range(len(attractor_labels) - 1):
        i, j = attractor_labels[t], attractor_labels[t + 1]
        if i >= 0 and j >= 0 and i != j:  # skip non-attractor frames and self-transitions
            T[i, j] += 1
            counts[i] += 1

    # Normalize: each row sums to 1
    for i in range(n_attractors):
        if counts[i] > 0:
            T[i] /= counts[i]
        else:
            T[i, i] = 1.0  # self-loop for attractors with no outgoing transitions

    return T


def estimate_local_jacobian(m_t, region_mask):
    """
    Estimate local Jacobian of mode dynamics around a given attractor region.

    J minimizes sum_t ||(m_{t+1} - m*) - J(m_t - m*)||^2 over frames in the region.

    Returns:
        J: (M, M) numpy array
        spectral_radius: float
    """
    N, M = m_t.shape
    if region_mask.sum() < M * 3:
        return np.eye(M), 1.0

    center = m_t[region_mask].mean(axis=0)
    X = m_t[:-1][region_mask[:-1]] - center  # (n, M)
    Y = m_t[1:][region_mask[:-1]] - center   # (n, M)

    if len(X) < M * 2:
        return np.eye(M), 1.0

    # Least squares solution: J = (X^T X)^{-1} X^T Y
    try:
        J = np.linalg.lstsq(X, Y, rcond=None)[0].T  # (M, M)
        eigenvalues = np.linalg.eigvals(J)
        spectral_radius = float(np.max(np.abs(eigenvalues)))
    except np.linalg.LinAlgError:
        J = np.eye(M)
        spectral_radius = 1.0

    return J, spectral_radius


def compute_event_triggered_average(data_dict, event_frames, window=20):
    """
    Compute event-triggered average (with standard error of the mean).

    Args:
        data_dict: {key: (N,) or (N, D) array}
        event_frames: list[int] frame indices of events
        window: number of frames on each side of the event

    Returns:
        {key: {"mean": (2*window+1, ...), "sem": (2*window+1, ...)}}
    """
    half_w = window
    n_bins = 2 * window + 1
    result = {}

    for key, data in data_dict.items():
        data = np.asarray(data)
        traces = []
        for ev in event_frames:
            start = max(0, ev - half_w)
            end = min(len(data), ev + half_w + 1)
            trace = np.full(n_bins, np.nan)
            left_pad = half_w - (ev - start)
            seg = data[start:end]
            if seg.ndim == 1:
                trace[left_pad:left_pad + len(seg)] = seg
            else:
                trace = np.full((n_bins, seg.shape[1]), np.nan)
                trace[left_pad:left_pad + len(seg)] = seg
            traces.append(trace)

        traces = np.array(traces)  # (n_events, n_bins, ...)
        mean = np.nanmean(traces, axis=0)
        sem = np.nanstd(traces, axis=0) / np.sqrt(max(len(traces), 1))

        result[key] = {"mean": mean, "sem": sem}

    return result
