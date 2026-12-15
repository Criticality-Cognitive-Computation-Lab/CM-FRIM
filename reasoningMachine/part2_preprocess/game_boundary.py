"""
游戏边界检测与 prev_move 跨帧传递。
"""

import pandas as pd


def is_new_game(cur_row: dict, prev_row: dict | None) -> bool:
    """判断当前帧是否是新一局游戏的第一帧。"""
    if prev_row is None:
        return True
    cur_dt = str(cur_row.get("DayTrial", "")).strip()
    prev_dt = str(prev_row.get("DayTrial", "")).strip()
    if cur_dt and prev_dt and cur_dt != prev_dt:
        return True
    try:
        cur_step = int(cur_row.get("Step", 0))
        prev_step = int(prev_row.get("Step", 0))
        if cur_step <= 2 and cur_step < prev_step:
            return True
    except (ValueError, TypeError):
        pass
    return False
