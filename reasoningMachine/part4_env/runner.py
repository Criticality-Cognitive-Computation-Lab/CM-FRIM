"""
ClosedLoopRunner — 将 CM-FRIM 模型作为策略在模拟器中闭环运行。

收集每局游戏的指标: score, survival, beans, ghosts, illegal rate, rule usage 等。
"""

import time
import numpy as np
import torch
from typing import Dict, List, Optional

from .pacman_sim import PacManSim
from .game_state import GameState


class ClosedLoopRunner:
    """
    闭环游戏执行器。

    用法:
        sim = PacManSim(map_string, n_ghosts=2, seed=42)
        runner = ClosedLoopRunner(model, sim, deterministic=True)
        result = runner.run_episode()
        df = runner.run_n_episodes(100)
    """

    def __init__(
        self,
        model,
        simulator: PacManSim,
        deterministic: bool = True,
        device: str = "cpu",
    ):
        """
        Args:
            model: CMFRIM 模型。
            simulator: PacManSim 实例。
            deterministic: True=argmax, False=sample from π。
            device: 计算设备。
        """
        self.model = model
        self.sim = simulator
        self.deterministic = deterministic
        self.device = torch.device(device)
        self._bfs_cache = {}  # pos → (dist_dict, first_dirs) BFS 缓存
        # 推理时使用 entmax α=1.5, 确保 gate 接近离散决策
        # (fuzzy-OR 架构无 entmax，已移除 set_alpha 调用)
        if hasattr(self.model, 'lstm') and hasattr(self.model.lstm, 'lstm'):
            self.model.lstm.lstm.flatten_parameters()

    def run_episode(self, seed: Optional[int] = None) -> Dict:
        """
        运行一局游戏。

        Args:
            seed: 若给定, 重置模拟器的随机种子。

        Returns:
            指标字典:
                total_score, survival_steps, beans_eaten, ghosts_eaten,
                deaths, illegal_actions, illegal_rate, wall_stuck_steps,
                win, terminal_reason, rule_usage, Q_trajectory, events
        """
        if seed is not None:
            self.sim.rng.seed(seed)

        state = self.sim.reset()
        self.model.reset_context()
        self.model.eval()

        # 轨迹记录
        total_reward = 0.0
        actions_taken = []
        illegal_count = 0
        wall_stuck_count = 0
        rule_usage_list = []
        Q_list = []

        prev_pos = state.pacman_pos

        while not state.is_terminal:
            # 获取模型输入特征
            s_t, f_t, legal_t = self._extract_features(state)
            p_t = self._prev_action_onehot(actions_taken)

            with torch.no_grad():
                out = self.model.forward(
                    s_t=s_t.unsqueeze(0).to(self.device),
                    f_t=f_t.unsqueeze(0).to(self.device),
                    legal_t=legal_t.unsqueeze(0).to(self.device),
                    p_t=p_t.unsqueeze(0).to(self.device),
                )

            Q = out["Q"].squeeze(0)
            alpha = out.get("alpha", torch.zeros(Q.shape[0])).squeeze(0)

            if self.deterministic:
                action = int(torch.argmax(Q).item())
            else:
                pi = out["pi"].squeeze(0)
                action = int(torch.multinomial(pi, 1).item())

            # 执行动作
            next_state, reward, done, info = self.sim.step(action)

            # 统计
            total_reward += reward
            actions_taken.append(action)
            if info.get("illegal_action", False):
                illegal_count += 1
            if next_state.pacman_pos == prev_pos:
                wall_stuck_count += 1
            rule_usage_list.append(alpha.cpu().numpy())
            Q_list.append(Q.cpu().numpy())

            prev_pos = next_state.pacman_pos
            state = next_state

        # 汇总指标
        n_steps = len(actions_taken)
        events_flat = []
        # events are per-step; aggregate
        rule_usage = np.stack(rule_usage_list) if rule_usage_list else np.array([])

        return {
            "total_score": int(total_reward),
            "survival_steps": n_steps,
            "beans_eaten": state.beans_eaten,
            "ghosts_eaten": sum(
                1 for e in state.events if "eat_ghost" in e
            ),
            "deaths": 1 if state.terminal_reason == "death" else 0,
            "illegal_actions": illegal_count,
            "illegal_rate": illegal_count / max(n_steps, 1),
            "wall_stuck_steps": wall_stuck_count,
            "win": state.terminal_reason == "win",
            "terminal_reason": state.terminal_reason,
            "rule_usage_mean": rule_usage.mean(axis=0) if len(rule_usage) > 0 else None,
            "rule_usage_entropy": float(
                -np.sum(rule_usage.mean(axis=0) * np.log(rule_usage.mean(axis=0) + 1e-8))
            ) if len(rule_usage) > 0 else 0.0,
            "avg_Q_max": float(np.mean([q.max() for q in Q_list])) if Q_list else 0.0,
        }

    def run_n_episodes(self, n: int, seeds: Optional[List[int]] = None) -> List[Dict]:
        """
        串行运行 N 局游戏 (用于少量局数或调试)。
        """
        if seeds is None:
            seeds = list(range(n))
        from tqdm import tqdm
        results = []
        for i in tqdm(range(n), desc="  游戏进度", unit="局"):
            seed = seeds[i] if i < len(seeds) else i
            result = self.run_episode(seed=seed)
            result["episode"] = i
            results.append(result)
        return results

    def run_n_episodes_parallel(self, n: int, batch_size: int = 8,
                                 seeds: Optional[List[int]] = None,
                                 max_steps: int = 1000) -> List[Dict]:
        """
        批量并行运行 N 局游戏。B 局同时进行, 每步前向合并为一个 batch。
        max_steps 防止卡死 (逐局独立计数)。
        """
        if seeds is None:
            seeds = list(range(n))

        import copy

        device = self.device
        sims = []
        results = [None] * n
        active = []          # 当前活跃的 episode index
        ep_steps = []        # 每局已运行步数

        # 使用单个模型, LSTM batch 维度 = 并行局数 (真正的 batch forward)
        model = copy.deepcopy(self.model)
        model.reset_context(); model.eval()
        if hasattr(model, 'lstm') and hasattr(model.lstm, 'lstm'):
            model.lstm.lstm.flatten_parameters()

        for i in range(n):
            seed = seeds[i] if i < len(seeds) else i
            sim = copy.deepcopy(self.sim)
            sim.rng.seed(seed)
            state = sim.reset()
            if state.is_terminal:
                results[i] = {"episode": i, "total_score": state.score,
                              "survival_steps": 0, "terminal_reason": state.terminal_reason}
                continue
            sims.append(sim)
            active.append(i); ep_steps.append(0)
            sim._ep_state = state; sim._ep_actions = []
            sim._ep_reward = 0.0; sim._ep_illegal = 0
            sim._ep_prev_pos = state.pacman_pos
            sim._ep_rule_usage = []; sim._ep_Q_list = []

        from tqdm import tqdm
        pbar = tqdm(total=n, desc="  游戏进度(batch)", unit="局")

        while active:
            B = len(active)
            # 收集当前 batch 的特征
            s_batch = []
            f_batch = []
            l_batch = []
            p_batch = []
            for j in range(B):
                sim = sims[j]
                state = sim._ep_state
                s_t, f_t, legal_t = self._extract_features(state)
                p_t = self._prev_action_onehot(sim._ep_actions)
                s_batch.append(s_t)
                f_batch.append(f_t)
                l_batch.append(legal_t)
                p_batch.append(p_t)

            s_tensor = torch.stack(s_batch, dim=0).to(device)
            f_tensor = torch.stack(f_batch, dim=0).to(device)
            l_tensor = torch.stack(l_batch, dim=0).to(device)
            p_tensor = torch.stack(p_batch, dim=0).to(device)

            # 真正的 batch forward: B 局合并为一帧, LSTM 自动维护 B 个独立状态
            with torch.no_grad():
                out = model.forward(
                    s_t=s_tensor, f_t=f_tensor,
                    legal_t=l_tensor, p_t=p_tensor,
                )
            Q_all = out["Q"]            # (B, 4)
            alpha_all = out["alpha"]    # (B, R)

            actions = []
            for j in range(B):
                Q = Q_all[j]
                alpha = alpha_all[j]
                if self.deterministic:
                    a = int(torch.argmax(Q).item())
                else:
                    pi = out["pi"][j]
                    a = int(torch.multinomial(pi, 1).item())
                actions.append(a)
                sims[j]._ep_rule_usage.append(alpha.cpu().numpy())
                sims[j]._ep_Q_list.append(Q.cpu().numpy())

            # 执行动作, 移除已结束的局
            keep_indices = []  # 在 batch 中保留的索引
            for j in range(B):
                sim = sims[j]
                a = actions[j]
                next_state, reward, done, info = sim.step(a)
                sim._ep_reward += reward
                sim._ep_actions.append(a)
                if info.get("illegal_action", False):
                    sim._ep_illegal += 1
                sim._ep_state = next_state
                ep_steps[j] += 1

                # 强制终止 (防止卡死)
                if ep_steps[j] >= max_steps and not done:
                    done = True
                    next_state = GameState(
                        pacman_pos=next_state.pacman_pos,
                        score=next_state.score, lives=next_state.lives,
                        steps=next_state.steps, is_terminal=True,
                        terminal_reason="timeout",
                        beans_eaten=next_state.beans_eaten,
                        total_beans_initial=next_state.total_beans_initial,
                    )

                if done:
                    i = active[j]
                    n_steps = len(sim._ep_actions)
                    rule_usage = np.stack(sim._ep_rule_usage) if sim._ep_rule_usage else np.array([])
                    results[i] = {
                        "episode": i,
                        "total_score": int(sim._ep_reward),
                        "survival_steps": n_steps,
                        "beans_eaten": next_state.beans_eaten,
                        "ghosts_eaten": sum(1 for e in next_state.events if "eat_ghost" in e),
                        "deaths": 1 if next_state.terminal_reason == "death" else 0,
                        "illegal_actions": sim._ep_illegal,
                        "illegal_rate": sim._ep_illegal / max(n_steps, 1),
                        "win": next_state.terminal_reason == "win",
                        "terminal_reason": next_state.terminal_reason,
                        "rule_usage_entropy": float(
                            -np.sum(rule_usage.mean(axis=0) * np.log(rule_usage.mean(axis=0) + 1e-8))
                        ) if len(rule_usage) > 0 else 0.0,
                    }
                    pbar.update(1)
                else:
                    keep_indices.append(j)

            # 有局结束: 缩紧 batch, 重索引 LSTM 状态
            if len(keep_indices) < B:
                # 重排 sims 和 active — 把已结束的局移除
                sims = [sims[j] for j in keep_indices]
                active = [active[j] for j in keep_indices]
                ep_steps = [ep_steps[j] for j in keep_indices]

                # 重索引 LSTM hidden state: _h_cache 是 2-D (batch, H)
                if model._h_cache is not None and model._h_cache.shape[0] == B:
                    model._h_cache = model._h_cache[keep_indices, :]
                    model._c_cache = model._c_cache[keep_indices, :]
                # 重索引 mode state (mode_updater 用 _cache 存储 m_{t-1}, 2-D (batch, M))
                if hasattr(model, 'mode_updater') and model.mode_updater._cache is not None:
                    if model.mode_updater._cache.shape[0] == B:
                        model.mode_updater._cache = model.mode_updater._cache[keep_indices, :]

        pbar.close()
        return [r for r in results if r is not None]

    # ------------------------------------------------------------------
    # 特征桥接
    # ------------------------------------------------------------------

    def _extract_features(self, state: GameState):
        """
        从 GameState 提取模型输入特征。

        注意: 这使用简化的特征提取 (复用 part2_preprocess 的函数)。

        Returns:
            s_t: (19,) 状态特征
            f_t: (4, 15) 动作特征
            legal_t: (4,) 合法性
        """
        from part2_preprocess.feature_state import compute_state_features
        from part2_preprocess.feature_action import compute_action_features

        pos = state.pacman_pos
        bfs_tool = self.sim.maze.bfs

        # BFS from current position (缓存: 同一位置只算一次)
        if pos in self._bfs_cache:
            dist_cur, fdirs_cur = self._bfs_cache[pos]
        else:
            dist_cur, fdirs_cur = bfs_tool.bfs_from(pos)
            self._bfs_cache[pos] = (dist_cur, fdirs_cur)

        # 将 GameState 转换为预处理函数所需的格式
        normal_ghosts = [
            g_pos for g_pos, g_state in zip(state.ghost_positions, state.ghost_states)
            if g_state in (1, 2)
        ]
        scared_ghosts = [
            g_pos for g_pos, g_state in zip(state.ghost_positions, state.ghost_states)
            if g_state == 4
        ]
        flashing_ghosts = [
            g_pos for g_pos, g_state in zip(state.ghost_positions, state.ghost_states)
            if g_state == 5
        ]

        d_max = self.sim.maze.W + self.sim.maze.H

        # 状态特征
        s_t = compute_state_features(
            pos=pos,
            normal_ghosts=normal_ghosts,
            scared_ghosts=scared_ghosts,
            flashing_ghosts=flashing_ghosts,
            beans=set(state.bean_positions),
            energizers=set(state.energizer_positions),
            fruit_pos=state.fruit_pos,
            fruit_value=FRUIT_VALUES.get(state.fruit_type, 8),
            n_ghosts=self.sim.n_ghosts,
            prev_move=state.pacman_cached_dir,
            bfs_tool=bfs_tool,
            dist_dict=dist_cur,
            d_max=d_max,
        )

        # BFS cache (避免重复计算)
        bfs_cache = {pos: (dist_cur, fdirs_cur)}

        # 动作特征
        f_t, legal_t = compute_action_features(
            pos=pos,
            normal_ghosts=normal_ghosts,
            scared_ghosts=scared_ghosts,
            flashing_ghosts=flashing_ghosts,
            beans=set(state.bean_positions),
            energizers=set(state.energizer_positions),
            fruit_pos=state.fruit_pos,
            n_ghosts=self.sim.n_ghosts,
            prev_move=state.pacman_cached_dir,
            bfs_tool=bfs_tool,
            dist_from_pos=dist_cur,
            first_dirs_from_pos=fdirs_cur,
            bfs_cache=bfs_cache,
            d_max=d_max,
        )

        return (
            torch.from_numpy(s_t).float(),
            torch.from_numpy(f_t).float(),
            torch.from_numpy(legal_t).float(),
        )

    def _prev_action_onehot(self, actions: List[int]) -> torch.Tensor:
        """上一动作 one-hot。"""
        if not actions:
            return torch.zeros(4)
        v = torch.zeros(4)
        v[actions[-1]] = 1.0
        return v


# 从 pacman_sim 导入 FRUIT_VALUES
from .pacman_sim import FRUIT_VALUES
