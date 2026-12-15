"""
PacManSim — 主游戏模拟器。

Pac-Man 游戏环境:
    - 单命模式 (death = game over)
    - 完整水果逻辑 (bean 计数阈值触发)
    - 鬼: 简化 plausible AI (非精确街机)
    - 计分: 匹配 LoPS readRewardAmount()
"""

import random
import numpy as np
from typing import Tuple, List, Optional, Dict, FrozenSet

from .game_state import GameState
from .maze import Maze, DELTAS, ACTION_NAMES
from .ghosts import Ghost, _reverse_dir

# 计分常量 (来自 LoPS Utils/FileUtils.py:readRewardAmount)
SCORE_BEAN = 2
SCORE_ENERGIZER = 4
SCORE_EAT_GHOST = 8
SCORE_EATEN = -8
FRUIT_VALUES = {3: 3, 4: 5, 5: 8, 6: 12, 7: 17}

# 鬼房位置 (地图中央)
GHOST_HOUSE_MONKEY = (14, 17)
GHOST_HOUSE_HUMAN = (14, 19)

# 旧版兜底坐标。正常情况下从 map 标记 17/9/13 直接读取。
SPAWN_POS = (13, 24)

# 原始 monkey CSV 的 1,359 个完整区间中位数为 34 个决策步
SCARED_DURATION = 34


class PacManSim:
    """
    Pac-Man 游戏模拟器。

    用法:
        sim = PacManSim(map_string, n_ghosts=2, seed=42)
        state = sim.reset()
        next_state, reward, done, info = sim.step(action)
    """

    def __init__(
        self,
        map_string: str,
        n_ghosts: int = 2,
        seed: int = 42,
        max_steps: int = 5000,
        ghost_chase_prob: float = 0.75,
        ghost_flee_prob: float = 0.6,
    ):
        self.maze = Maze(map_string)
        self.n_ghosts = n_ghosts
        self.max_steps = max_steps
        self.rng = random.Random(seed)

        # 鬼行为参数
        self.ghost_chase_prob = ghost_chase_prob
        self.ghost_flee_prob = ghost_flee_prob

        # 物品初始状态
        self._initial_beans = frozenset(self.maze.get_bean_positions())
        self._initial_energizers = frozenset(self.maze.get_energizer_positions())

        ghost_markers = sorted(
            self.maze.positions_with_value(9)
            | self.maze.positions_with_value(13)
        )
        self._map_ghost_starts = ghost_markers[:n_ghosts]
        self._ghost_house = (
            self._map_ghost_starts[0]
            if self._map_ghost_starts
            else (GHOST_HOUSE_MONKEY if n_ghosts == 2 else GHOST_HOUSE_HUMAN)
        )
        pacman_markers = sorted(self.maze.positions_with_value(17))
        if pacman_markers:
            reachable = set(self.maze.bfs.bfs_from(pacman_markers[0])[0])
            self._fruit_candidates = sorted(
                pos for pos in reachable
                if self.maze.map_data[pos[1], pos[0]] in (1, 4)
            )
        else:
            self._fruit_candidates = []
        self._fruit_spawn_pos = (
            self._fruit_candidates[0]
            if self._fruit_candidates
            else (self._ghost_house[0], self._ghost_house[1] + 3)
        )

    # ------------------------------------------------------------------
    # Episode 生命周期
    # ------------------------------------------------------------------

    def reset(self) -> GameState:
        """重置到新一局的初始状态。"""
        # Pac-Man
        pacman_markers = sorted(self.maze.positions_with_value(17))
        pacman_pos = pacman_markers[0] if pacman_markers else SPAWN_POS

        # 鬼初始位置 (鬼房附近)
        ghost_start_positions = self._ghost_start_positions()
        self._ghosts = [
            Ghost(
                name=f"ghost{i+1}",
                start_pos=pos,
                ghost_house=self._ghost_house,
                chase_prob=self.ghost_chase_prob,
                flee_prob=self.ghost_flee_prob,
            )
            for i, pos in enumerate(ghost_start_positions)
        ]

        # 改编任务每局开局随机放置一个水果。地图标记给出本局位置；
        # 类型在五类中近似均匀随机，并由 episode seed 保证可复现。
        initial_fruit_pos = (
            self.rng.choice(self._fruit_candidates)
            if self._fruit_candidates
            else None
        )
        if initial_fruit_pos is not None:
            self._fruit_spawn_pos = initial_fruit_pos
        initial_fruit_type = self.rng.choice(sorted(FRUIT_VALUES))

        self._current_state = GameState(
            pacman_pos=pacman_pos,
            pacman_cached_dir=-1,
            ghost_positions=tuple(g.pos for g in self._ghosts),
            ghost_states=tuple(g.state for g in self._ghosts),
            ghost_scared_timers=tuple(g.scared_timer for g in self._ghosts),
            bean_positions=self._initial_beans,
            energizer_positions=self._initial_energizers,
            fruit_pos=initial_fruit_pos,
            fruit_type=initial_fruit_type,
            fruit_timer=-1,
            score=0,
            lives=1,
            steps=0,
            total_beans_initial=len(self._initial_beans),
            beans_eaten=0,
        )
        return self._current_state

    def step(self, action: int) -> Tuple[GameState, float, bool, Dict]:
        """
        执行一步游戏。

        Args:
            action: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT。

        Returns:
            (next_state, reward, done, info)
        """
        if not (0 <= action <= 3):
            raise ValueError(f"非法动作: {action}")

        events = []
        reward = 0
        pacman_pos = self._current_state.pacman_pos
        cached_dir = self._current_state.pacman_cached_dir
        steps = self._current_state.steps + 1

        # ---- 1. Pac-Man 移动 ----
        new_pos, actual_action, new_cached_dir = self._move_pacman(
            pacman_pos, action, cached_dir
        )

        # 判断是否非法动作
        target_pos = (
            pacman_pos[0] + DELTAS[action][0],
            pacman_pos[1] + DELTAS[action][1],
        )
        is_illegal = not self.maze.is_passable(*target_pos)
        if is_illegal:
            events.append(f"illegal_{ACTION_NAMES[action]}")

        # ---- 2. 物品收集 ----
        beans = set(self._current_state.bean_positions)
        energizers = set(self._current_state.energizer_positions)
        beans_eaten = self._current_state.beans_eaten

        # 豆子
        if new_pos in beans:
            beans.remove(new_pos)
            reward += SCORE_BEAN
            beans_eaten += 1
            events.append("eat_bean")

        # 能量豆
        energizer_eaten = new_pos in energizers
        if energizer_eaten:
            energizers.remove(new_pos)
            reward += SCORE_ENERGIZER
            for g in self._ghosts:
                if g.is_lethal:
                    g.make_scared(SCARED_DURATION)
            events.append("eat_energizer")

        # 水果
        fruit_pos = self._current_state.fruit_pos
        fruit_type = self._current_state.fruit_type
        fruit_timer = self._current_state.fruit_timer

        # 改编任务的单个水果持续存在，直到被吃掉。
        if fruit_pos is not None:
            if new_pos == fruit_pos:
                reward += FRUIT_VALUES.get(fruit_type, 8)
                fruit_pos = None
                fruit_timer = 0
                events.append(f"eat_fruit_{fruit_type}")

        # ---- 3. 鬼状态转换 ----
        # 吃下 energizer 的当步计入 34 步有效期，不立即扣减。
        if not energizer_eaten:
            for g in self._ghosts:
                g.tick_timer()

        # ---- 4. 鬼移动 ----
        ghost_positions_before_move = tuple(g.pos for g in self._ghosts)
        # 被吃鬼 (state=3): 眼睛以 2x 速度返回鬼房, 到达后立即复活
        # 经典 Pac-Man: 眼睛速度显著快于正常鬼, 且不受迷宫限制
        for g in self._ghosts:
            if g.state == 3:
                if g.pos == self._ghost_house:
                    g.respawn()
                    continue
                # 2x 速度: 走两步
                for _ in range(2):
                    if g.pos == self._ghost_house:
                        g.respawn()
                        break
                    toward_house = self.maze.ghost_bfs_first_dirs(g.pos, self._ghost_house)
                    legal = self._legal_dirs_for_ghost(g.pos)
                    house_dirs = toward_house & set(legal)
                    if house_dirs:
                        g.last_dir = self.rng.choice(list(house_dirs))
                    elif legal:
                        g.last_dir = self.rng.choice(legal)
                    nxt = self.maze.ghost_next_pos(g.pos[0], g.pos[1], g.last_dir)
                    if nxt:
                        g.pos = nxt

        # 活跃鬼: 根据状态选择方向
        for g in self._ghosts:
            if g.is_active:
                legal = self._legal_dirs_for_ghost(g.pos)
                if legal:
                    toward = self.maze.ghost_bfs_first_dirs(g.pos, new_pos)
                    # 远离 = BFS 距离增加的方向 (不是简单的集合差)
                    away = set()
                    for d in legal:
                        nxt = self.maze.ghost_next_pos(g.pos[0], g.pos[1], d)
                        if nxt:
                            dist_to = self.maze.ghost_bfs_distance(nxt, new_pos)
                            dist_from = self.maze.ghost_bfs_distance(g.pos, new_pos)
                            if dist_to > dist_from:
                                away.add(d)
                    if not away:
                        away = set(legal) - toward if toward else set(legal)
                    g.last_dir = g.choose_action(
                        new_pos, legal, toward, away, self.rng
                    )
                    nxt = self.maze.ghost_next_pos(g.pos[0], g.pos[1], g.last_dir)
                    if nxt:
                        g.pos = nxt

        # ---- 5. 碰撞检测 ----
        done = False
        terminal_reason = ""
        for g, ghost_old_pos in zip(self._ghosts, ghost_positions_before_move):
            collided = self._actors_collide(
                pacman_pos, new_pos, ghost_old_pos, g.pos
            )
            if collided and g.is_active:
                if g.is_lethal:
                    # Pac-Man 被吃
                    reward += SCORE_EATEN
                    done = True
                    terminal_reason = "death"
                    events.append("eaten_by_ghost")
                    break
                elif g.is_edible:
                    # Pac-Man 吃鬼
                    reward += SCORE_EAT_GHOST
                    g.become_beaten()
                    events.append("eat_ghost")

        # ---- 6. 终止检查 ----
        if not done and not beans and not energizers:
            done = True
            terminal_reason = "win"
            events.append("all_beans_eaten")

        if not done and steps >= self.max_steps:
            done = True
            terminal_reason = "timeout"

        # ---- 组装新状态 ----
        score = self._current_state.score + reward
        state = GameState(
            pacman_pos=new_pos,
            pacman_cached_dir=new_cached_dir,
            ghost_positions=tuple(g.pos for g in self._ghosts),
            ghost_states=tuple(g.state for g in self._ghosts),
            ghost_scared_timers=tuple(g.scared_timer for g in self._ghosts),
            bean_positions=frozenset(beans),
            energizer_positions=frozenset(energizers),
            fruit_pos=fruit_pos,
            fruit_type=fruit_type,
            fruit_timer=fruit_timer,
            score=score,
            lives=1,
            steps=steps,
            total_beans_initial=self._current_state.total_beans_initial,
            beans_eaten=beans_eaten,
            is_terminal=done,
            terminal_reason=terminal_reason,
            events=tuple(events),
        )

        self._current_state = state
        info = {"illegal_action": is_illegal, "events": events}
        return state, float(reward), done, info

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    @staticmethod
    def _actors_collide(
        pacman_old: Tuple[int, int],
        pacman_new: Tuple[int, int],
        ghost_old: Tuple[int, int],
        ghost_new: Tuple[int, int],
    ) -> bool:
        """同格或同一步交换格子都视为碰撞。"""
        same_tile = pacman_new == ghost_new
        crossed_edge = pacman_old == ghost_new and pacman_new == ghost_old
        return same_tile or crossed_edge

    def _move_pacman(
        self, pos: Tuple[int, int], action: int, cached_dir: int
    ) -> Tuple[Tuple[int, int], int, int]:
        """Pac-Man 移动逻辑。"""
        target = self.maze.next_pos(pos[0], pos[1], action)
        if target is not None:
            return target, action, action

        # 非法方向: 尝试缓存方向
        if cached_dir >= 0:
            cache_target = self.maze.next_pos(pos[0], pos[1], cached_dir)
            if cache_target is not None:
                return cache_target, cached_dir, cached_dir

        return pos, action, cached_dir  # 卡住

    def _legal_dirs_for_ghost(self, pos: Tuple[int, int]) -> List[int]:
        """鬼的合法方向 (排除反向)。"""
        all_legal = [
            a for a in range(4)
            if self.maze.ghost_next_pos(pos[0], pos[1], a) is not None
        ]
        return all_legal

    def _ghost_start_positions(self) -> List[Tuple[int, int]]:
        """鬼初始位置 (鬼房附近)。"""
        if self._map_ghost_starts:
            return self._map_ghost_starts
        hx, hy = self._ghost_house
        positions = [
            (hx - 1, hy), (hx + 1, hy),
            (hx, hy - 1), (hx, hy + 1),
        ]
        return positions[:self.n_ghosts]
