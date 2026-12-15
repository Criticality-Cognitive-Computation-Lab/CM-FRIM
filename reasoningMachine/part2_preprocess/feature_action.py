"""
动作特征矩阵计算: (4, D_a=13)
"""

import numpy as np
from typing import Dict, List, Set, Tuple, Optional

from part1_inspection.core.bfs import MazeBFS
from part2_preprocess.schemas import D_ACTION, REVERSE_ACTION


def _nearest_obj(obj_set, dist_dict: Dict, d_max: int) -> Tuple[Optional[Tuple[int, int]], float]:
    """返回最近对象位置和原始距离（非归一化）。"""
    if not obj_set:
        return None, float(d_max)
    best_pos = None
    best_d = d_max
    for p in obj_set:
        d = dist_dict.get(p, d_max)
        if d < best_d:
            best_d = d
            best_pos = p
    return best_pos, float(best_d)


def _delta_dist(
    nearest_pos: Optional[Tuple[int, int]],
    d_now: float,
    dist_after: Dict[Tuple[int, int], int],
    d_max: int,
) -> float:
    """
    计算执行动作后距离变化的归一化值。
    正值=远离, 负值=接近。
    """
    if nearest_pos is None:
        return 0.0
    d_aft = min(dist_after.get(nearest_pos, d_max), d_max)
    return (d_aft - d_now) / d_max


def compute_action_features(
    pos: Tuple[int, int],
    normal_ghosts: List[Tuple[int, int]],
    scared_ghosts: List[Tuple[int, int]],
    flashing_ghosts: List[Tuple[int, int]],
    beans: Set[Tuple[int, int]],
    energizers: Set[Tuple[int, int]],
    fruit_pos: Optional[Tuple[int, int]],
    n_ghosts: int,
    prev_move: int,
    bfs_tool: MazeBFS,
    dist_from_pos: Dict[Tuple[int, int], int],
    first_dirs_from_pos: Dict[Tuple[int, int], set],
    bfs_cache: dict,
    d_max: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算 4 个动作各自的 15 维特征。

    Args:
        dist_from_pos: BFS from pos (距离)
        first_dirs_from_pos: BFS from pos (第一步方向)
        bfs_cache: {position: (dist_dict, first_dirs_dict)} 缓存

    Returns:
        (action_features, legal_mask)
        action_features: (4, 15), float32
        legal_mask: (4,), float32
    """
    af = np.zeros((4, D_ACTION), dtype=np.float32)
    lm = bfs_tool.legal_mask(pos[0], pos[1])

    # 预计算当前位置到各类最近对象
    ng_pos, ng_d = _nearest_obj(normal_ghosts, dist_from_pos, d_max)
    sg_pos, sg_d = _nearest_obj(scared_ghosts, dist_from_pos, d_max)
    fg_pos, fg_d = _nearest_obj(flashing_ghosts, dist_from_pos, d_max)
    bn_pos, bn_d = _nearest_obj(beans, dist_from_pos, d_max)
    en_pos, en_d = _nearest_obj(energizers, dist_from_pos, d_max)
    fr_d = float(min(dist_from_pos.get(fruit_pos, d_max), d_max)) if fruit_pos else float(d_max)

    n_leg_now = bfs_tool.n_legal(pos[0], pos[1])

    for a in range(4):
        if lm[a] < 0.5:
            continue  # 非法动作: 全零

        nxt = bfs_tool.next_pos(pos[0], pos[1], a)
        if nxt is None:
            continue

        # BFS from next position (cached)
        if nxt not in bfs_cache:
            bfs_cache[nxt] = bfs_tool.bfs_from(nxt)
        dist_nxt, _ = bfs_cache[nxt]

        # [0] legal
        af[a, 0] = 1.0
        # [1] delta_normal_dist
        af[a, 1] = _delta_dist(ng_pos, ng_d, dist_nxt, d_max)
        # [2] delta_scared_dist
        af[a, 2] = _delta_dist(sg_pos, sg_d, dist_nxt, d_max)
        # [3] delta_flashing_dist
        af[a, 3] = _delta_dist(fg_pos, fg_d, dist_nxt, d_max)
        # [4] delta_bean_dist
        af[a, 4] = _delta_dist(bn_pos, bn_d, dist_nxt, d_max)
        # [5] delta_energizer_dist
        af[a, 5] = _delta_dist(en_pos, en_d, dist_nxt, d_max)
        # [6] delta_fruit_dist
        if fruit_pos is not None:
            d_aft = min(dist_nxt.get(fruit_pos, d_max), d_max)
            af[a, 6] = (d_aft - fr_d) / d_max
        else:
            af[a, 6] = 0.0
        # [7] next_n_legal_norm
        n_leg_nxt = bfs_tool.n_legal(nxt[0], nxt[1])
        af[a, 7] = n_leg_nxt / 4.0
        # [8] delta_n_legal
        af[a, 8] = (n_leg_nxt - n_leg_now) / 4.0
        # [9] next_is_junction
        af[a, 9] = 1.0 if bfs_tool.is_junction(nxt[0], nxt[1]) else 0.0
        # [10] bfs_toward_normal
        if ng_pos is not None:
            fd = first_dirs_from_pos.get(ng_pos, set())
            af[a, 10] = 1.0 if a in fd else 0.0
        # [11] bfs_toward_scared
        if sg_pos is not None:
            fd = first_dirs_from_pos.get(sg_pos, set())
            af[a, 11] = 1.0 if a in fd else 0.0
        # [12] bfs_toward_bean
        if bn_pos is not None:
            fd = first_dirs_from_pos.get(bn_pos, set())
            af[a, 12] = 1.0 if a in fd else 0.0

    return af, lm
