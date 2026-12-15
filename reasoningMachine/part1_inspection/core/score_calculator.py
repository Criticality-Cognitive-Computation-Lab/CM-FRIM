"""
得分计算。

积分规则:
  bean=2, energizer=4, cherry=3, strawberry=5, orange=8,
  apple=12, melon=17, eat_ghost=8, eaten_by_ghost=-8
"""

import ast
from typing import List, Tuple, Dict
import pandas as pd

# 原始 CSV 的 fruitType 编码为 3..7，对应五档果汁奖励。
FRUIT_VALUES = {3: 3, 4: 5, 5: 8, 6: 12, 7: 17}
SCORE_BEAN = 2
SCORE_ENERGIZER = 4
SCORE_EAT_GHOST = 8
SCORE_EATEN = -8


def fruit_value(fruit_type) -> int:
    try:
        ft = int(float(fruit_type))
    except (ValueError, TypeError):
        ft = -1
    return FRUIT_VALUES.get(ft, 8)


def _parse_pos(s) -> Tuple[int, int]:
    try:
        pos = ast.literal_eval(str(s))
        return (int(pos[0]), int(pos[1]))
    except Exception:
        return (0, 0)


def _parse_pos_list(s) -> List[Tuple[int, int]]:
    try:
        lst = ast.literal_eval(str(s))
        return [(int(x), int(y)) for x, y in lst]
    except Exception:
        return []


def _set_diff_count(prev_list: List[Tuple[int, int]], curr_list: List[Tuple[int, int]]) -> int:
    return len(set(prev_list) - set(curr_list))


def compute_game_score(frames: List[Dict], data_type: str = "monkey") -> Dict:
    """计算一局游戏的得分与明细。"""
    n_ghosts = 2 if data_type == "monkey" else 4
    breakdown = {
        "bean": 0,
        "energizer": 0,
        "fruit": 0,
        "eat_ghost": 0,
        "eaten_by_ghost": 0,
        "total": 0,
    }
    for i in range(1, len(frames)):
        prev = frames[i - 1]
        curr = frames[i]

        # bean
        prev_beans = _parse_pos_list(prev.get("beans", "[]"))
        curr_beans = _parse_pos_list(curr.get("beans", "[]"))
        eaten_beans = _set_diff_count(prev_beans, curr_beans)
        if eaten_beans > 0:
            breakdown["bean"] += eaten_beans
            breakdown["total"] += eaten_beans * SCORE_BEAN

        # energizer
        prev_eners = _parse_pos_list(prev.get("energizers", "[]"))
        curr_eners = _parse_pos_list(curr.get("energizers", "[]"))
        eaten_eners = _set_diff_count(prev_eners, curr_eners)
        if eaten_eners > 0:
            breakdown["energizer"] += eaten_eners
            breakdown["total"] += eaten_eners * SCORE_ENERGIZER

        # fruit
        prev_fruit = str(prev.get("fruitPos", ""))
        curr_fruit = str(curr.get("fruitPos", ""))
        prev_has = prev_fruit not in ("", "nan", "None")
        curr_has = curr_fruit not in ("", "nan", "None")
        if prev_has and not curr_has:
            fv = fruit_value(prev.get("fruitType", 1))
            breakdown["fruit"] += 1
            breakdown["total"] += fv

        # eat ghost
        for k in range(1, n_ghosts + 1):
            prev_st = prev.get(f"ifscared{k}", 1)
            curr_st = curr.get(f"ifscared{k}", 1)
            try:
                prev_st = int(float(prev_st))
                curr_st = int(float(curr_st))
            except (ValueError, TypeError):
                continue
            if prev_st in (4, 5) and curr_st == 3:
                breakdown["eat_ghost"] += 1
                breakdown["total"] += SCORE_EAT_GHOST

        # eaten by ghost (简化检测: 位置重合)
        try:
            pac_pos = _parse_pos(curr.get("pacmanPos", "(0,0)"))
            for k in range(1, n_ghosts + 1):
                g_pos = _parse_pos(curr.get(f"ghost{k}Pos", "(0,0)"))
                g_st = int(float(curr.get(f"ifscared{k}", 1)))
                if pac_pos == g_pos and g_st == 1:
                    breakdown["eaten_by_ghost"] += 1
                    breakdown["total"] += SCORE_EATEN
                    break
        except Exception:
            pass

    return breakdown
