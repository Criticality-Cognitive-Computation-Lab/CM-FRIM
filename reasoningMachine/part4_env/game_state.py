"""
GameState — Pac-Man 游戏状态的不可变快照。

所有字段均为不可变类型，确保 step() 返回全新的 GameState。
"""

from dataclasses import dataclass, field
from typing import Tuple, FrozenSet, Optional


@dataclass(frozen=True)
class GameState:
    """Pac-Man 游戏单帧状态 (不可变)。"""

    # Pac-Man
    pacman_pos: Tuple[int, int]              # (x, y) 当前位置
    pacman_cached_dir: int = -1              # 缓存方向 (上次成功的移动方向)

    # Ghosts — 位置和 ifscared 值
    ghost_positions: Tuple[Tuple[int, int], ...] = ()
    ghost_states: Tuple[int, ...] = ()       # ifscared 值 (1=normal, 4=scared, 5=flashing, 3=beaten)
    ghost_scared_timers: Tuple[int, ...] = ()  # 每鬼 scared 剩余步数

    # Items
    bean_positions: FrozenSet[Tuple[int, int]] = field(default_factory=frozenset)
    energizer_positions: FrozenSet[Tuple[int, int]] = field(default_factory=frozenset)
    fruit_pos: Optional[Tuple[int, int]] = None
    fruit_type: int = 1
    fruit_timer: int = 0                     # 水果剩余存活步数

    # Game progress
    score: int = 0
    lives: int = 3
    steps: int = 0
    total_beans_initial: int = 0
    beans_eaten: int = 0                    # 用于判断水果出现

    # Termination
    is_terminal: bool = False
    terminal_reason: str = ""               # "death" | "win" | "timeout" | ""

    # Events (for info/debugging)
    events: Tuple[str, ...] = ()

    @property
    def n_ghosts(self) -> int:
        return len(self.ghost_positions)

    @property
    def active_ghost_count(self) -> int:
        """活跃 (非 beaten) 鬼数量。"""
        return sum(1 for s in self.ghost_states if s != 3)
