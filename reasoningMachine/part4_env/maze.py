"""
迷宫加载与拓扑查询。

复用 part1_inspection.core 的 MazeBFS 和 map_parser。
提供模拟器专用的高层接口。
"""

from typing import Tuple, Set, Optional, List
import numpy as np

from part1_inspection.core.map_parser import (
    parse_map_string, find_tunnel_rows,
)
from part1_inspection.core.bfs import MazeBFS

# 动作编码 (与 schemas.py 一致)
DELTAS = [(0, -1), (0, 1), (-1, 0), (1, 0)]  # UP, DOWN, LEFT, RIGHT
ACTION_NAMES = ["up", "down", "left", "right"]


class Maze:
    """Pac-Man 迷宫 (薄封装 MazeBFS, 提供模拟器接口)。"""

    def __init__(self, map_string: str):
        """
        Args:
            map_string: CSV 中的地图字符串。
        """
        self.map_data = parse_map_string(map_string)
        self.H, self.W = self.map_data.shape
        self.tunnel_rows = find_tunnel_rows(self.map_data)
        self.bfs = MazeBFS(self.map_data, self.tunnel_rows)
        self.ghost_gate_positions = self._find_ghost_gate_positions()
        ghost_map = self.map_data.copy()
        for x, y in self.ghost_gate_positions:
            ghost_map[y, x] = 1
        self.ghost_bfs = MazeBFS(ghost_map, self.tunnel_rows)

    def is_passable(self, x: int, y: int) -> bool:
        """检查 (x, y) 是否可通行。"""
        if y < 0 or y >= self.H:
            return False
        x_wrapped = x % self.W
        return self.map_data[y, x_wrapped] != 0

    def next_pos(self, x: int, y: int, action: int) -> Optional[Tuple[int, int]]:
        """
        执行动作, 返回新位置。

        Args:
            x, y: 当前位置。
            action: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT。

        Returns:
            新位置 (x, y) 或 None (不可通行)。
        """
        return self.bfs.next_pos(x, y, action)

    def legal_mask(self, x: int, y: int) -> np.ndarray:
        """返回 (4,) float32 合法性向量。"""
        return self.bfs.legal_mask(x, y)

    def bfs_distance(self, start: Tuple[int, int], target: Tuple[int, int]) -> int:
        """两点间的 BFS 最短距离。"""
        dist_dict, _ = self.bfs.bfs_from(start)
        return dist_dict.get(target, self.W + self.H)

    def bfs_first_dirs(self, start: Tuple[int, int], target: Tuple[int, int]) -> Set[int]:
        """从 start 到 target 的最短路径的第一步方向集合。"""
        _, first_dirs = self.bfs.bfs_from(start)
        return first_dirs.get(target, set())

    def get_bean_positions(self) -> Set[Tuple[int, int]]:
        """返回所有初始豆子位置 (LoPS map 标记 2)。"""
        beans = set()
        for y in range(self.H):
            for x in range(self.W):
                if self.map_data[y, x] == 2:
                    beans.add((x, y))
        return beans

    def get_energizer_positions(self) -> Set[Tuple[int, int]]:
        """返回所有初始能量豆位置 (LoPS map 标记 3)。"""
        return self.positions_with_value(3)

    def positions_with_value(self, value: int) -> Set[Tuple[int, int]]:
        """返回具有指定 LoPS 地图标记的坐标。"""
        ys, xs = np.where(self.map_data == value)
        return {(int(x), int(y)) for y, x in zip(ys, xs)}

    def ghost_next_pos(
        self, x: int, y: int, action: int
    ) -> Optional[Tuple[int, int]]:
        """鬼的移动允许穿过鬼房门；Pac-Man 仍使用普通通道。"""
        return self.ghost_bfs.next_pos(x, y, action)

    def ghost_bfs_distance(
        self, start: Tuple[int, int], target: Tuple[int, int]
    ) -> int:
        dist_dict, _ = self.ghost_bfs.bfs_from(start)
        return dist_dict.get(target, self.W + self.H)

    def ghost_bfs_first_dirs(
        self, start: Tuple[int, int], target: Tuple[int, int]
    ) -> Set[int]:
        _, first_dirs = self.ghost_bfs.bfs_from(start)
        return first_dirs.get(target, set())

    def _find_ghost_gate_positions(self) -> Set[Tuple[int, int]]:
        """
        找出连接鬼房与主迷宫的门格。

        LoPS 的 map 把鬼房门编码为 0，但原始鬼轨迹会穿过它。门格的
        两侧分别邻接含鬼标记 (9/13) 的小通道分量和含 Pac-Man 标记
        (17) 的主通道分量。
        """
        ghost_starts = self.positions_with_value(9) | self.positions_with_value(13)
        pacman_starts = self.positions_with_value(17)
        if not ghost_starts or not pacman_starts:
            return set()

        ghost_component = set(self.bfs.bfs_from(next(iter(ghost_starts)))[0])
        main_component = set(self.bfs.bfs_from(next(iter(pacman_starts)))[0])
        gates = set()
        for y in range(1, self.H - 1):
            for x in range(1, self.W - 1):
                if self.map_data[y, x] != 0:
                    continue
                neighbors = {
                    (x + dx, y + dy)
                    for dx, dy in DELTAS
                }
                if neighbors & ghost_component and neighbors & main_component:
                    gates.add((x, y))
        return gates
