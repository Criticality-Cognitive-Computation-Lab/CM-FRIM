"""
BFS 距离与第一步方向。支持隧道穿越。
"""

from typing import Dict, Set, Tuple, List, Optional
from collections import deque
import numpy as np

DELTAS: List[Tuple[int, int]] = [(0, -1), (0, 1), (-1, 0), (1, 0)]


class MazeBFS:
    """迷宫 BFS 工具。"""

    def __init__(self, map_data: np.ndarray, tunnel_rows: Set[int]):
        self.map_data = map_data
        self.H, self.W = map_data.shape
        self.tunnel_rows = tunnel_rows
        self._junction_cache: Optional[Set[Tuple[int, int]]] = None

    def is_passable(self, x: int, y: int) -> bool:
        if y < 0 or y >= self.H:
            return False
        xw = x % self.W
        return self.map_data[y, xw] != 0

    def next_pos(self, x: int, y: int, action: int) -> Optional[Tuple[int, int]]:
        dx, dy = DELTAS[action]
        nx, ny = x + dx, y + dy
        if nx < 0 and y in self.tunnel_rows:
            nx = self.W - 1
        elif nx >= self.W and y in self.tunnel_rows:
            nx = 0
        if 0 <= nx < self.W and 0 <= ny < self.H and self.map_data[ny, nx] != 0:
            return (nx, ny)
        return None

    def legal_mask(self, x: int, y: int) -> np.ndarray:
        mask = np.zeros(4, dtype=np.float32)
        for a in range(4):
            if self.next_pos(x, y, a) is not None:
                mask[a] = 1.0
        return mask

    def n_legal(self, x: int, y: int) -> int:
        return sum(1 for a in range(4) if self.next_pos(x, y, a) is not None)

    def is_junction(self, x: int, y: int) -> bool:
        return self.n_legal(x, y) >= 3

    @property
    def junctions(self) -> Set[Tuple[int, int]]:
        if self._junction_cache is None:
            self._junction_cache = set()
            for y in range(self.H):
                for x in range(self.W):
                    if self.map_data[y, x] != 0 and self.is_junction(x, y):
                        self._junction_cache.add((x, y))
        return self._junction_cache

    def bfs_from(self, start: Tuple[int, int]) -> Tuple[
        Dict[Tuple[int, int], int],
        Dict[Tuple[int, int], Set[int]],
    ]:
        sx, sy = start
        dist: Dict[Tuple[int, int], int] = {(sx, sy): 0}
        first_dirs: Dict[Tuple[int, int], Set[int]] = {(sx, sy): set()}
        queue: deque = deque()

        for a in range(4):
            npos = self.next_pos(sx, sy, a)
            if npos is not None:
                if npos not in dist:
                    dist[npos] = 1
                    first_dirs[npos] = {a}
                    queue.append(npos)
                elif dist[npos] == 1:
                    first_dirs[npos].add(a)

        while queue:
            cx, cy = queue.popleft()
            for a in range(4):
                npos = self.next_pos(cx, cy, a)
                if npos is not None:
                    nd = dist[(cx, cy)] + 1
                    if npos not in dist:
                        dist[npos] = nd
                        first_dirs[npos] = set(first_dirs[(cx, cy)])
                        queue.append(npos)
                    elif dist[npos] == nd:
                        first_dirs[npos] |= first_dirs[(cx, cy)]

        return dist, first_dirs

    def dist_to_next_junction(self, x: int, y: int, direction: int, max_steps: int = 50) -> int:
        if direction < 0 or direction > 3:
            return 0
        if self.is_junction(x, y):
            return 0
        cx, cy = x, y
        for step in range(1, max_steps + 1):
            npos = self.next_pos(cx, cy, direction)
            if npos is None:
                return step
            nx, ny = npos
            if self.is_junction(nx, ny):
                return step
            cx, cy = nx, ny
        return max_steps
