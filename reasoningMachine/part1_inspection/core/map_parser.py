"""
地图解析与拓扑检测。

- 0 = 墙
- 1 = 空通道
- 其他非零值 = 特殊对象所在格（均可通行）
- 隧道: 同一行 y 上 (0,y) 和 (W-1,y) 均为非墙时，左右互相连通
"""

from typing import Set, Tuple, List
import numpy as np
import ast
import hashlib


def parse_map_string(s: str) -> np.ndarray:
    """解析地图字符串为 numpy 二维数组。"""
    try:
        return np.array(ast.literal_eval(s), dtype=np.int32)
    except Exception:
        return np.zeros((1, 1), dtype=np.int32)


def get_wall_mask(map_data: np.ndarray) -> np.ndarray:
    """返回墙壁掩码, True=墙。"""
    return map_data == 0


def find_tunnel_rows(map_data: np.ndarray) -> Set[int]:
    """
    找到隧道行。

    判定:
        1. 该行最左 (x=0) 和最右 (x=W-1) 格均非墙。
        2. 从这两个边缘位置出发, 通过迷宫内部可以到达远离边缘的区域
           (x >= 5 且 x <= W-6), 即排除被围墙圈住的死胡同。
        3. 排除顶行/底行的装饰性全开走廊 (y < 5 或 y > H-5)。

    原始 Pac-Man 只有一条隧道——位于迷宫中部,
    Pac-Man 从一侧退出后从另一侧同一行重新进入。
    """
    from collections import deque

    H, W = map_data.shape

    def _can_reach_interior(sx: int, sy: int) -> bool:
        """从 (sx, sy) 出发, 能否到达远离左右边缘的迷宫内部?"""
        q = deque([(sx, sy)])
        visited = {(sx, sy)}
        while q:
            cx, cy = q.popleft()
            if 5 <= cx <= W - 6:
                return True
            for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
                nx, ny = cx + dx, cy + dy
                if nx < 0 or nx >= W or ny < 0 or ny >= H:
                    continue
                if (nx, ny) in visited:
                    continue
                if map_data[ny, nx] != 0:
                    visited.add((nx, ny))
                    q.append((nx, ny))
        return False

    tunnels = set()
    for y in range(H):
        # 排除顶行底行的装饰性边框
        if y < 5 or y > H - 5:
            continue
        # 两端非墙
        if map_data[y, 0] == 0 or map_data[y, W - 1] == 0:
            continue
        # 两端都能到达迷宫内部 (不是围墙死胡同)
        if not _can_reach_interior(0, y):
            continue
        if not _can_reach_interior(W - 1, y):
            continue
        tunnels.add(y)

    return tunnels


def get_passable_positions(map_data: np.ndarray) -> Set[Tuple[int, int]]:
    """返回所有可通行位置集合 {(x, y)}。"""
    H, W = map_data.shape
    return {(x, y) for y in range(H) for x in range(W) if map_data[y, x] != 0}


def compute_topology_id(map_data: np.ndarray) -> str:
    """计算墙壁拓扑 hash（只看 0/非0）。"""
    wall = (map_data == 0).astype(np.uint8)
    return hashlib.md5(wall.tobytes()).hexdigest()


def count_map_elements(map_data: np.ndarray) -> dict:
    """统计地图元素数量。"""
    H, W = map_data.shape
    wall_count = int(np.sum(map_data == 0))
    path_count = int(np.sum(map_data == 1))
    special_count = int(np.sum((map_data != 0) & (map_data != 1)))
    return {
        "width": W,
        "height": H,
        "wall_count": wall_count,
        "path_count": path_count,
        "special_count": special_count,
        "total_passable": path_count + special_count,
    }
