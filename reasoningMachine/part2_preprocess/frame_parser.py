"""
原始 CSV 行 → 解析后的帧数据字典。

调用 part1_inspection.core 中的坐标变换和 ghost 解析工具。
"""

import ast
from typing import Tuple, List, Set, Optional, Dict, Any
import pandas as pd
import numpy as np

from part1_inspection.core.coordinate import transform
from part1_inspection.core.ghost_parser import parse_ghost_state, is_active
from part1_inspection.core.score_calculator import fruit_value as get_fruit_value


def _parse_pos(s) -> Optional[Tuple[int, int]]:
    try:
        pos = ast.literal_eval(str(s))
        return (int(pos[0]), int(pos[1]))
    except Exception:
        return None


def _parse_pos_list(s) -> List[Tuple[int, int]]:
    try:
        lst = ast.literal_eval(str(s))
        return [(int(x), int(y)) for x, y in lst]
    except Exception:
        return []


def _parse_dir(s) -> int:
    """将方向字符串映射为动作索引 0-3。无效输入返回 -1。"""
    m = {"up": 0, "down": 1, "left": 2, "right": 3}
    if s is None:
        return -1
    return m.get(str(s).lower().strip(), -1)


def _parse_move_label(row: dict) -> Tuple[int, str]:
    """
    解析当前帧的动作标签。

    规则（与项目设定一致）：
        1. 优先使用 move_dir（实际运动方向）。
        2. 若 move_dir 为空/无效，回退到 pacman_dir（缓存方向，卡住时使用）。
        3. 若两者皆无效，返回 -1。

    Args:
        row: CSV 行字典，须包含 'move_dir' 和 'pacman_dir' 列。

    Returns:
        (label, source) 二元组:
            label: 0-3 为有效动作，-1 表示无法确定。
            source: 'move_dir' | 'pacman_dir' | 'none' 表示标签来源。
    """
    move_raw = row.get("move_dir", "")
    pacman_raw = row.get("pacman_dir", "")

    # 优先 move_dir
    label = _parse_dir(move_raw)
    if label >= 0:
        return label, "move_dir"

    # 回退 pacman_dir
    label = _parse_dir(pacman_raw)
    if label >= 0:
        return label, "pacman_dir"

    return -1, "none"


def parse_frame(row: dict, data_type: str, n_ghosts: int) -> Optional[Dict[str, Any]]:
    """
    解析单帧原始数据。

    对于 monkey / human 两组数据，CSV 列名一致：
        monkey: ghost1, ghost2
        human:  ghost1, ghost2, ghost3, ghost4

    Args:
        row: 原始 CSV 行字典。
        data_type: 'monkey' 或 'human'。
        n_ghosts: 该物种的鬼数量（monkey=2, human=4）。

    Returns:
        解析后的字典，包含位置、物品、鬼状态和动作标签。
        若 Pac-Man 位置不可解析则返回 None。
    """
    # Pac-Man 位置
    pac_raw = _parse_pos(row.get("pacmanPos", ""))
    if pac_raw is None:
        return None
    pac_pos = transform(pac_raw[0], pac_raw[1], data_type)

    # Ghost 位置与状态
    normal_ghosts: List[Tuple[int, int]] = []
    scared_ghosts: List[Tuple[int, int]] = []
    flashing_ghosts: List[Tuple[int, int]] = []

    for k in range(1, n_ghosts + 1):
        gpos_raw = _parse_pos(row.get(f"ghost{k}Pos", ""))
        if gpos_raw is None:
            continue
        gpos = transform(gpos_raw[0], gpos_raw[1], data_type)
        try:
            gs_val = int(float(row.get(f"ifscared{k}", 1)))
        except (ValueError, TypeError):
            gs_val = 1
        mode = parse_ghost_state(gs_val, k, data_type)
        if not is_active(mode):
            continue
        if mode == "normal":
            normal_ghosts.append(gpos)
        elif mode == "scared":
            scared_ghosts.append(gpos)
        elif mode == "flashing":
            flashing_ghosts.append(gpos)

    # 豆子
    beans_raw = _parse_pos_list(row.get("beans", "[]"))
    beans: Set[Tuple[int, int]] = {transform(x, y, data_type) for x, y in beans_raw}

    # Energizer
    eners_raw = _parse_pos_list(row.get("energizers", "[]"))
    energizers: Set[Tuple[int, int]] = {transform(x, y, data_type) for x, y in eners_raw}

    # Fruit
    fruit_pos_raw = _parse_pos(row.get("fruitPos", ""))
    fruit_pos: Optional[Tuple[int, int]] = None
    fv = 0
    if fruit_pos_raw is not None:
        fruit_pos = transform(fruit_pos_raw[0], fruit_pos_raw[1], data_type)
        fv = get_fruit_value(row.get("fruitType", 1))

    # 动作标签 — 优先 move_dir，回退 pacman_dir
    move_label, label_source = _parse_move_label(row)

    return {
        "day_trial": str(row.get("DayTrial", "")),
        "step": int(row.get("Step", 0)),
        "pacman_pos": pac_pos,
        "normal_ghosts": normal_ghosts,
        "scared_ghosts": scared_ghosts,
        "flashing_ghosts": flashing_ghosts,
        "beans": beans,
        "energizers": energizers,
        "fruit_pos": fruit_pos,
        "fruit_value": fv,
        "move_label": move_label,
        "label_source": label_source,  # 'move_dir' | 'pacman_dir' | 'none'
    }
