"""
坐标变换函数。

Monkey: (x, y) = (x0 - 1, y0 - 3)
Human:  (x, y) = (x0 - 1, y0 - 1)
地图访问: map_data[y][x]
眼动:    grid = (eye - 1) / 25
"""

from typing import Tuple


def transform_monkey(x0: int, y0: int) -> Tuple[int, int]:
    return x0 - 1, y0 - 3


def transform_human(x0: int, y0: int) -> Tuple[int, int]:
    return x0 - 1, y0 - 1


def transform(x0: int, y0: int, data_type: str) -> Tuple[int, int]:
    if data_type == "monkey":
        return transform_monkey(x0, y0)
    else:
        return transform_human(x0, y0)


def transform_eye(ex: float, ey: float) -> Tuple[float, float]:
    return (ex - 1.0) / 25.0, (ey - 1.0) / 25.0
