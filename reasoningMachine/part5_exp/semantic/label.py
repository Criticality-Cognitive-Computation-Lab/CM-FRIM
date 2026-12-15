"""
Labels per-frame Pac-Man game contexts for semantic modulation analysis.

Context types: ghost_normal, ghost_edible, near_energizer, near_bean,
at_junction, in_corridor, high_risk, post_death
"""

import numpy as np

CONTEXT_LABELS = [
    "ghost_normal",     # ghost in normal (non-edible) state
    "ghost_edible",     # ghost in edible/frightened state
    "near_energizer",   # Pac-Man is near a power pellet
    "near_bean",        # Pac-Man is near a regular pellet
    "at_junction",      # three or more legal moves available (intersection)
    "in_corridor",      # two or fewer legal moves available (corridor)
    "high_risk",        # ghost normal and very close
    "post_death",       # 30 frames following Pac-Man death
]


def label_contexts(s_t, f_t, legal_t, labels, game_boundaries,
                   ghost_threshold=2, item_threshold=1, post_death_window=30):
    """
    Label each frame with a game context based on spatial and entity proximity features.

    Contexts include ghost proximity (normal/edible), item proximity (bean/energizer),
    junction/corridor detection, high-risk zones, and post-death windows.

    Args:
        s_t: (N, 19) per-frame feature vector (Pac-Man position, ghost positions, etc.)
        f_t: (N, 4, 13) per-action feature tensor
        legal_t: (N, 4) binary mask of legal moves
        labels: (N,) action labels
        game_boundaries: list[(start, end)] start/end frame pairs for each game
        ghost_threshold: proximity threshold for "near ghost" in cells (default 2)
        item_threshold: proximity threshold for "near item" in cells (default 1)
        post_death_window: number of frames to label as post-death after a death event

    Returns:
        context_ids: (N,) integer IDs for each context label
        context_names: (N,) string names for each context label
    """
    N = len(s_t)
    context_ids = np.full(N, -1, dtype=int)
    d_max = 30  # maximum distance used in feature_action.py

    # Death detection: Pac-Man position (s_t[:,0], s_t[:,1]) jumps on respawn
    if N > 1:
        pos = s_t[:, :2]  # (N, 2) Pac-Man positions
        dist = np.sqrt(((pos[1:] - pos[:-1]) ** 2).sum(axis=1))  # (N-1,) per-frame distance
        death_frames = set()
        for t in range(1, N):
            if dist[t - 1] > 5.0:  # large position jump indicates Pac-Man death and respawn
                for dt in range(post_death_window):
                    if t + dt < N:
                        death_frames.add(t + dt)

    for start, end in game_boundaries:
        for t in range(start, min(end, N)):
            n_legal = int(legal_t[t].sum())

            # Extract delta features: index 1=delta_normal, 2=delta_scared, 4=delta_bean, 5=delta_energizer
            delta_normal = f_t[t, :, 1].max()
            delta_scared = f_t[t, :, 2].max()
            delta_bean = f_t[t, :, 4].min()
            delta_energizer = f_t[t, :, 5].min()

            # Proximity check: delta near 1.0 means very close (delta = 1 - actual_dist/d_max)
            near_ghost_normal = delta_normal > (1.0 - ghost_threshold / d_max)
            near_ghost_edible = delta_scared > (1.0 - ghost_threshold / d_max)
            # Item proximity: delta near 0 means very close
            near_bean = delta_bean < (item_threshold / d_max)
            near_energizer = delta_energizer < (item_threshold / d_max)
            at_junction = n_legal >= 3
            in_corridor = n_legal <= 2
            high_risk = delta_normal > 0.9 and delta_scared < 0.3

            # Assign context label based on detected state
            if near_ghost_edible:
                context_ids[t] = 1  # ghost_edible (edible ghost overrides high risk)
            elif near_ghost_normal and high_risk:
                context_ids[t] = 6  # high_risk
            elif near_ghost_normal:
                context_ids[t] = 0  # ghost_normal
            elif near_energizer:
                context_ids[t] = 2  # near_energizer
            elif near_bean:
                context_ids[t] = 3  # near_bean
            elif at_junction:
                context_ids[t] = 4  # at_junction
            elif in_corridor:
                context_ids[t] = 5  # in_corridor

            # post_death: no other context assigned but frame is within death window
            if context_ids[t] < 0 and t in death_frames:
                context_ids[t] = 7  # post_death

    context_names = np.array([CONTEXT_LABELS[i] if i >= 0 else "other"
                               for i in context_ids])
    return context_ids, context_names
