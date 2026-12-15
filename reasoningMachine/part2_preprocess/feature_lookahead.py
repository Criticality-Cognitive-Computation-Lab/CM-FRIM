"""
前瞻特征计算。

一步前瞻: 假想走 1 步, 在假想位置计算 state_features + action_features。
两步前瞻: 假想走 2 步, 同理。

Ghost 位置与模式冻结。Bean/energizer 在假想路径上被消耗。
"""

import numpy as np
from typing import Dict, List, Set, Tuple, Optional

from part1_inspection.core.bfs import MazeBFS
from part2_preprocess.schemas import D_STATE, D_ACTION
from part2_preprocess.feature_state import compute_state_features
from part2_preprocess.feature_action import compute_action_features


def _get_bfs(pos: Tuple[int, int], bfs_tool: MazeBFS, bfs_cache: dict):
    """从 bfs_cache 获取或计算 BFS 结果。"""
    if pos not in bfs_cache:
        bfs_cache[pos] = bfs_tool.bfs_from(pos)
    return bfs_cache[pos]


def compute_lookahead(
    pos: Tuple[int, int],
    normal_ghosts: List[Tuple[int, int]],
    scared_ghosts: List[Tuple[int, int]],
    flashing_ghosts: List[Tuple[int, int]],
    beans: Set[Tuple[int, int]],
    energizers: Set[Tuple[int, int]],
    fruit_pos: Optional[Tuple[int, int]],
    fruit_value: int,
    n_ghosts: int,
    legal_mask_current: np.ndarray,
    bfs_tool: MazeBFS,
    bfs_cache: dict,
    d_max: int,
) -> dict:
    """
    计算一步和两步前瞻的全部特征。

    Returns:
        {
            "la1_state":  (4, D_STATE),
            "la1_action": (4, 4, D_ACTION),
            "la1_legal":  (4, 4),
            "la2_state":  (4, 4, D_STATE),
            "la2_action": (4, 4, 4, D_ACTION),
            "la2_legal":  (4, 4, 4),
        }
    """
    la1_state = np.zeros((4, D_STATE), dtype=np.float32)
    la1_action = np.zeros((4, 4, D_ACTION), dtype=np.float32)
    la1_legal = np.zeros((4, 4), dtype=np.float32)
    la2_state = np.zeros((4, 4, D_STATE), dtype=np.float32)
    la2_action = np.zeros((4, 4, 4, D_ACTION), dtype=np.float32)
    la2_legal = np.zeros((4, 4, 4), dtype=np.float32)

    for a1 in range(4):
        if legal_mask_current[a1] < 0.5:
            continue

        p1 = bfs_tool.next_pos(pos[0], pos[1], a1)
        if p1 is None:
            continue

        # 假想状态: 在 p1 处消耗 bean/energizer
        beans1 = beans - {p1}
        eners1 = energizers - {p1}

        # BFS from p1
        dist1, fdirs1 = _get_bfs(p1, bfs_tool, bfs_cache)

        # 一步前瞻: 状态特征
        la1_state[a1] = compute_state_features(
            p1, normal_ghosts, scared_ghosts, flashing_ghosts,
            beans1, eners1, fruit_pos, fruit_value,
            n_ghosts, a1, bfs_tool, dist1, d_max,
        )

        # 一步前瞻: 动作特征 + 合法掩码
        la1_af, la1_lm = compute_action_features(
            p1, normal_ghosts, scared_ghosts, flashing_ghosts,
            beans1, eners1, fruit_pos, n_ghosts,
            a1, bfs_tool, dist1, fdirs1, bfs_cache, d_max,
        )
        la1_action[a1] = la1_af
        la1_legal[a1] = la1_lm

        # 两步前瞻: 对每个合法第二步
        for a2 in range(4):
            if la1_lm[a2] < 0.5:
                continue

            p2 = bfs_tool.next_pos(p1[0], p1[1], a2)
            if p2 is None:
                continue

            beans2 = beans1 - {p2}
            eners2 = eners1 - {p2}

            dist2, fdirs2 = _get_bfs(p2, bfs_tool, bfs_cache)

            la2_state[a1, a2] = compute_state_features(
                p2, normal_ghosts, scared_ghosts, flashing_ghosts,
                beans2, eners2, fruit_pos, fruit_value,
                n_ghosts, a2, bfs_tool, dist2, d_max,
            )

            la2_af, la2_lm = compute_action_features(
                p2, normal_ghosts, scared_ghosts, flashing_ghosts,
                beans2, eners2, fruit_pos, n_ghosts,
                a2, bfs_tool, dist2, fdirs2, bfs_cache, d_max,
            )
            la2_action[a1, a2] = la2_af
            la2_legal[a1, a2] = la2_lm

    return {
        "la1_state": la1_state,
        "la1_action": la1_action,
        "la1_legal": la1_legal,
        "la2_state": la2_state,
        "la2_action": la2_action,
        "la2_legal": la2_legal,
    }
