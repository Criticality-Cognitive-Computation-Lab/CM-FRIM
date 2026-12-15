"""
鬼状态机与移动 AI。

鬼状态: 1=normal, 2=normal(ghost2), 3=beaten, 4=scared, 5=flashing
鬼名称: Blinky, Clyde (monkey, 2 ghosts), +Ghost3, Ghost4 (human, 4 ghosts)

移动模型 (简化但 plausible):
    NORMAL:   以概率 chase_prob 朝向 Pac-Man, 其余随机
    SCARED:   以概率 flee_prob 远离 Pac-Man
    FLASHING: 同 SCARED 但 flee_prob 减半
    BEATEN:   直线朝鬼房移动
"""

import random
from typing import Tuple, List, Optional, Set

FLASHING_STEPS = 6


class Ghost:
    """单个鬼的实例。"""

    def __init__(
        self,
        name: str,
        start_pos: Tuple[int, int],
        ghost_house: Tuple[int, int],
        chase_prob: float = 0.75,
        flee_prob: float = 0.6,
    ):
        self.name = name
        self.pos = start_pos
        self.start_pos = start_pos
        self.ghost_house = ghost_house

        # 状态: 1=normal, 4=scared, 5=flashing, 3=beaten
        self.state: int = 1
        self.scared_timer: int = 0

        # 行为参数
        self.chase_prob = chase_prob
        self.flee_prob = flee_prob
        self.last_dir: Optional[int] = None

    @property
    def is_active(self) -> bool:
        """活跃 (可交互) 鬼。"""
        return self.state in (1, 2, 4, 5)

    @property
    def is_lethal(self) -> bool:
        """对 Pac-Man 致命的鬼。"""
        return self.state in (1, 2)

    @property
    def is_edible(self) -> bool:
        """可被 Pac-Man 吃的鬼。"""
        return self.state in (4, 5)

    def make_scared(self, duration: int = 200):
        """变为 SCARED 状态 (重置计时器)。"""
        self.state = 4
        self.scared_timer = duration

    def tick_timer(self):
        """更新 scared 计时器。"""
        if self.state == 4 and self.scared_timer > 0:
            self.scared_timer -= 1
            if self.scared_timer <= FLASHING_STEPS:
                self.state = 5
        elif self.state == 5 and self.scared_timer > 0:
            self.scared_timer -= 1
            if self.scared_timer <= 0:
                self.state = 1  # 恢复正常

    def become_beaten(self):
        """变为 BEATEN 状态并开始返回鬼房。"""
        self.state = 3
        self.scared_timer = 0

    def respawn(self):
        """在鬼房重生 (NORMAL 状态)。"""
        self.pos = self.start_pos
        self.state = 1
        self.scared_timer = 0
        self.last_dir = None

    def update_beaten(self, ghost_house: Tuple[int, int]) -> bool:
        """
        被吃后逐步返回鬼房。到达后自动复活。
        Returns: True 如果已复活 (应从 beaten 列表中移除)。
        """
        if self.state != 3:
            return False
        # 简单直线移动: 每步朝鬼房走一格 (BFS 已在外部计算)
        if self.pos == ghost_house:
            self.respawn()
            return True
        return False

    def choose_action(
        self,
        pacman_pos: Tuple[int, int],
        legal_dirs: List[int],
        bfs_first_dirs_toward: Set[int],
        bfs_first_dirs_away: Set[int],
        rng: random.Random,
    ) -> int:
        """
        根据当前状态选择移动方向。

        Args:
            pacman_pos: Pac-Man 当前位置。
            legal_dirs: 当前可用的合法方向列表。
            bfs_first_dirs_toward: 朝向目标的 BFS 第一步方向。
            bfs_first_dirs_away: 远离目标的 BFS 第一步方向。
            rng: 随机数生成器。

        Returns:
            0-3 的动作索引。
        """
        if not legal_dirs:
            return 0  # 不应该发生

        if self.state == 3:
            # BEATEN: 朝鬼房移动
            toward_house = bfs_first_dirs_toward & set(legal_dirs)
            if toward_house:
                return rng.choice(list(toward_house))
            return rng.choice(legal_dirs)

        elif self.state in (4, 5):
            # SCARED/FLASHING: 远离 Pac-Man
            flee = self.flee_prob if self.state == 4 else self.flee_prob * 0.5
            if rng.random() < flee:
                away = bfs_first_dirs_away & set(legal_dirs)
                if away:
                    return rng.choice(list(away))
            return rng.choice(legal_dirs)

        else:
            # NORMAL: 追逐 Pac-Man
            if rng.random() < self.chase_prob:
                toward = bfs_first_dirs_toward & set(legal_dirs)
                if toward:
                    return rng.choice(list(toward))
            # 随机 (排除反向)
            non_reverse = [
                d for d in legal_dirs
                if self.last_dir is None or d != _reverse_dir(self.last_dir)
            ] or legal_dirs
            return rng.choice(non_reverse)


def _reverse_dir(d: int) -> int:
    """返回反方向。"""
    return {0: 1, 1: 0, 2: 3, 3: 2}.get(d, -1)
