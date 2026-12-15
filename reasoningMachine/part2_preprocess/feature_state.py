"""
状态特征向量计算: (D_s=19,)

所有距离使用 BFS 距离, 归一化因子为 d_max = W + H。
"""

import numpy as np
from typing import Dict, List, Set, Tuple, Optional

from part1_inspection.core.bfs import MazeBFS
from part2_preprocess.schemas import (
    D_STATE, BEAN_NORM_MAX, BEAN_LOCAL_RADIUS, BEAN_LOCAL_NORM,
    ENERGIZER_NORM_MAX, FRUIT_VALUE_MAX, JUNCTION_NORM_MAX,
)


def _nearest_dist(obj_positions, dist_dict: Dict, d_max: int) -> float:
    """集合中距离最近的对象的归一化距离。集合为空返回 1.0。"""
    if not obj_positions:
        return 1.0
    min_d = d_max
    for p in obj_positions:
        d = dist_dict.get(p, d_max)
        if d < min_d:
            min_d = d
    return min(min_d, d_max) / d_max


def _second_nearest_dist(obj_positions, dist_dict: Dict, d_max: int) -> float:
    """集合中第二近对象的归一化距离。不足两个返回 1.0。"""
    if len(obj_positions) < 2:
        return 1.0
    dists = sorted(dist_dict.get(p, d_max) for p in obj_positions)
    return min(dists[1], d_max) / d_max


def _local_count(obj_positions, dist_dict: Dict, radius: int) -> int:
    """BFS 距离 <= radius 的对象数量。"""
    return sum(1 for p in obj_positions if dist_dict.get(p, 9999) <= radius)


def compute_state_features(
    pos: Tuple[int, int],
    normal_ghosts: List[Tuple[int, int]],
    scared_ghosts: List[Tuple[int, int]],
    flashing_ghosts: List[Tuple[int, int]],
    beans: Set[Tuple[int, int]],
    energizers: Set[Tuple[int, int]],
    fruit_pos: Optional[Tuple[int, int]],
    fruit_value: int,
    n_ghosts: int,
    prev_move: int,
    bfs_tool: MazeBFS,
    dist_dict: Dict[Tuple[int, int], int],
    d_max: int,
) -> np.ndarray:
    """
    计算 19 维状态特征向量。

    Args:
        pos: Pac-Man 当前位置
        dist_dict: 从 pos 出发的 BFS 距离字典
        d_max: 归一化因子 = W + H
    """
    psi = np.zeros(D_STATE, dtype=np.float32)

    # [0] normal_ghost_d1
    psi[0] = _nearest_dist(normal_ghosts, dist_dict, d_max)
    # [1] normal_ghost_d2
    psi[1] = _second_nearest_dist(normal_ghosts, dist_dict, d_max)
    # [2] normal_ghost_count
    psi[2] = len(normal_ghosts) / max(n_ghosts, 1)
    # [3] scared_ghost_d1
    psi[3] = _nearest_dist(scared_ghosts, dist_dict, d_max)
    # [4] scared_ghost_count
    psi[4] = len(scared_ghosts) / max(n_ghosts, 1)
    # [5] flashing_ghost_d1
    psi[5] = _nearest_dist(flashing_ghosts, dist_dict, d_max)
    # [6] flashing_ghost_count
    psi[6] = len(flashing_ghosts) / max(n_ghosts, 1)
    # [7] bean_d1
    psi[7] = _nearest_dist(beans, dist_dict, d_max)
    # [8] bean_count
    psi[8] = min(len(beans) / BEAN_NORM_MAX, 1.0)
    # [9] bean_local_density
    psi[9] = min(_local_count(beans, dist_dict, BEAN_LOCAL_RADIUS) / BEAN_LOCAL_NORM, 1.0)
    # [10] energizer_d1
    psi[10] = _nearest_dist(energizers, dist_dict, d_max)
    # [11] energizer_count
    psi[11] = min(len(energizers) / ENERGIZER_NORM_MAX, 1.0)
    # [12] fruit_d1
    if fruit_pos is not None:
        psi[12] = min(dist_dict.get(fruit_pos, d_max), d_max) / d_max
    else:
        psi[12] = 1.0
    # [13] fruit_present
    psi[13] = 1.0 if fruit_pos is not None else 0.0
    # [14] fruit_value_norm
    psi[14] = fruit_value / FRUIT_VALUE_MAX
    # [15] n_legal_norm
    n_leg = bfs_tool.n_legal(pos[0], pos[1])
    psi[15] = n_leg / 4.0
    # [16] at_junction
    psi[16] = 1.0 if bfs_tool.is_junction(pos[0], pos[1]) else 0.0
    # [17] dist_to_next_junction
    if prev_move >= 0:
        jd = bfs_tool.dist_to_next_junction(pos[0], pos[1], prev_move)
        psi[17] = min(jd, JUNCTION_NORM_MAX) / JUNCTION_NORM_MAX
    else:
        psi[17] = 0.0
    # [18] reward_risk_overlap
    normal_d1_raw = min((dist_dict.get(g, d_max) for g in normal_ghosts), default=d_max)
    reward_candidates = list(beans) + list(energizers) + list(scared_ghosts)
    reward_d1_raw = min((dist_dict.get(r, d_max) for r in reward_candidates), default=d_max)
    psi[18] = 1.0 if (normal_d1_raw <= 6 and reward_d1_raw <= 5) else 0.0

    return psi
