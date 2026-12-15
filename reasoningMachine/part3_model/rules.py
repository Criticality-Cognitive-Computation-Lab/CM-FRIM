"""
CM-FRIM 可学习符号规则库。

每条规则 r 对每个谓词 k 有独立的 inclusion logit (ρ) 和 polarity logit (ν)。
门控使用 Hard-Forward/Soft-Backward STE。
证据计算使用基于 product t-norm 的长度归一化 log-conjunction。

对照文档:
    ArticleWriting/补充说明2-架构与训练方案.md §2.3
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List


class RuleTemplate(nn.Module):
    """单条规则的 inclusion + polarity 参数。"""

    def __init__(self, K: int):
        super().__init__()
        self.K = K
        # inclusion logit: 控制谓词是否被使用
        self.rho = nn.Parameter(torch.empty(K))
        # polarity logit: 控制被使用时为正 literal (+) 还是负 literal (-)
        self.nu = nn.Parameter(torch.empty(K))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self.rho, -1.5)
        nn.init.constant_(self.nu, 0.0)

    def random_init(self, n_act: int, n_state: int,
                    is_action_mask: torch.Tensor,
                    is_state_mask: torch.Tensor):
        """
        随机稀疏初始化：随机选择 1–3 个 action predicate + 0–2 个 state predicate，
        polarity 随机 ±1.5，总谓词数 2–5。

        Args:
            n_act:   action predicate 总数 (e.g. 9).
            n_state: state predicate 总数 (e.g. 7).
            is_action_mask: (K,) bool, action predicate mask.
            is_state_mask:  (K,) bool, state predicate mask.
        """
        with torch.no_grad():
            self.rho.data.fill_(-1.5)
            self.nu.data.fill_(0.0)

            # Action predicates: select 1–3 uniformly at random
            act_indices = torch.where(is_action_mask)[0]
            n_act_pick = min(max(1, int(torch.randint(1, min(4, n_act + 1), (1,)).item())), len(act_indices))
            act_picked = act_indices[torch.randperm(len(act_indices))[:n_act_pick]]

            # State predicates: select 0–2 uniformly at random
            state_indices = torch.where(is_state_mask)[0]
            n_state_pick = 0 if len(state_indices) == 0 else torch.randint(0, min(3, len(state_indices) + 1), (1,)).item()
            state_picked = state_indices[torch.randperm(len(state_indices))[:n_state_pick]] if n_state_pick > 0 else torch.tensor([], dtype=torch.long)

            for k in act_picked:
                self.rho.data[k] = +1.5
                self.nu.data[k] = +1.5 if torch.rand(1).item() > 0.5 else -1.5
            for k in state_picked:
                self.rho.data[k] = +1.5
                self.nu.data[k] = +1.5 if torch.rand(1).item() > 0.5 else -1.5

    def get_hard_gate(self, rho_gate_margin: float = 0.25
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
        """推理时使用: 硬门控, 无梯度."""
        z_hard = (self.rho > rho_gate_margin).float()       # (K,)
        p_hard = (self.nu > 0.0).float()                    # (K,)
        return z_hard, p_hard

    def get_ste_gate(self, tau_gate: float = 1.0,
                     tau_polarity: float = 1.0,
                     rho_gate_margin: float = 0.25
                     ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """训练时使用: STE 硬前向/软后向."""
        z_soft = torch.sigmoid(self.rho / tau_gate)               # (K,)
        z_hard = (self.rho > rho_gate_margin).float()             # dead-zone
        z = z_hard + z_soft - z_soft.detach()                     # STE

        p_soft = torch.sigmoid(self.nu / tau_polarity)            # (K,)
        p_hard = (p_soft >= 0.5).float()
        p_pos = p_hard + p_soft - p_soft.detach()                 # STE
        p_neg = 1.0 - p_pos

        return z, z_soft, z_hard, p_pos, p_neg


class RuleBank(nn.Module):
    """R 条符号规则集合。"""

    def __init__(self, K: int, R: int,
                 is_action_mask: torch.Tensor,
                 is_state_mask: torch.Tensor,
                 seed_anchor_mask: Optional[torch.Tensor] = None):
        """
        Args:
            K:                 谓词总数 (16).
            R:                 规则总数 (128).
            is_action_mask:    (K,) bool, True = action predicate.
            is_state_mask:     (K,) bool, True = state predicate.
            seed_anchor_mask:  (R, K) bool, True = L1 保护.
        """
        super().__init__()
        self.K = K
        self.R = R
        self.register_buffer('is_action_mask', is_action_mask)
        self.register_buffer('is_state_mask', is_state_mask)
        if seed_anchor_mask is None:
            seed_anchor_mask = torch.zeros(R, K, dtype=torch.bool)
        self.register_buffer('seed_anchor_mask', seed_anchor_mask)
        self.l1_mask = (~self.seed_anchor_mask).float()  # (R, K), 1 = penalized

        self.rules = nn.ModuleList([RuleTemplate(K) for _ in range(R)])

    # =========================================================================
    # 参数访问
    # =========================================================================

    def _stack_rho(self) -> torch.Tensor:
        return torch.stack([r.rho for r in self.rules], dim=0)  # (R, K)

    def _stack_nu(self) -> torch.Tensor:
        return torch.stack([r.nu for r in self.rules], dim=0)   # (R, K)

    # =========================================================================
    # 门控
    # =========================================================================

    def get_all_hard_gates(self, rho_gate_margin: float = 0.25
                           ) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回所有规则的硬门控 (eval/tri-state check 用)."""
        rho = self._stack_rho()
        nu = self._stack_nu()
        z_hard = (rho > rho_gate_margin).float()       # (R, K)
        p_hard = (nu > 0.0).float()                    # (R, K)
        return z_hard, p_hard

    def get_tri_state(self, rho_gate_margin: float = 0.25) -> torch.Tensor:
        """返回 tri-state: +1=positive, -1=negative, 0=unused. (R, K)."""
        z_hard, p_hard = self.get_all_hard_gates(rho_gate_margin)
        return torch.where(
            z_hard.bool(),
            torch.where(p_hard.bool(),
                        torch.ones_like(z_hard),
                        -torch.ones_like(z_hard)),
            torch.zeros_like(z_hard),
        )

    # =========================================================================
    # 前向传播
    # =========================================================================

    def forward(self, mu: torch.Tensor,
                tau_gate: float = 1.0,
                tau_polarity: float = 1.0,
                rho_gate_margin: float = 0.25,
                training: bool = True
                ) -> dict:
        """
        Args:
            mu:     (B, K, 4) 谓词隶属度.
        Returns:
            dict with:
                e_act:        (B, R, 4)  中心化动作证据.
                log_g_state:  (B, R)     rule-specific state gate (for routing).
                z_soft:       (R, K)     soft inclusion gates (for L1).
                z_hard:       (R, K)     hard inclusion gates (for diagnostics).
                e_raw:        (B, R, 4)  raw evidence (before centering, for diagnostics).
        """
        B = mu.shape[0]
        K_act = self.is_action_mask.sum().item()
        K_state = self.is_state_mask.sum().item()
        device = mu.device

        # --- 收集门控 ---
        rho = self._stack_rho()                                                # (R, K)
        nu = self._stack_nu()                                                  # (R, K)

        if training:
            z_soft = torch.sigmoid(rho / tau_gate)                             # (R, K)
            z_hard = (rho > rho_gate_margin).float()                           # dead-zone
            z = z_hard + z_soft - z_soft.detach()                              # STE

            p_soft = torch.sigmoid(nu / tau_polarity)
            p_hard = (p_soft >= 0.5).float()
            p_pos = p_hard + p_soft - p_soft.detach()                          # STE
            p_neg = 1.0 - p_pos
        else:
            z = z_hard = (rho > rho_gate_margin).float()
            p_pos = p_hard = (nu > 0.0).float()
            p_neg = 1.0 - p_pos
            z_soft = z  # eval 时不需要 soft

        # --- Literals ---
        # mu: (B, K, 4)
        # p_pos, p_neg: (R, K)
        mu_exp = mu.unsqueeze(1)             # (B, 1, K, 4)
        p_pos_exp = p_pos.unsqueeze(0).unsqueeze(-1)  # (1, R, K, 1)
        p_neg_exp = p_neg.unsqueeze(0).unsqueeze(-1)

        literal = p_pos_exp * mu_exp + p_neg_exp * (1.0 - mu_exp)  # (B, R, K, 4)

        # --- 动作证据 (log-conjunction) ---
        mask_act = self.is_action_mask.view(1, 1, self.K, 1).to(device)           # (1, 1, K, 1)
        z_exp = z.unsqueeze(0).unsqueeze(-1)                                  # (1, R, K, 1)
        z_hard_exp = z_hard.unsqueeze(0).unsqueeze(-1)

        literal_act = literal * mask_act.float()                              # zero non-action
        z_act = z_exp * mask_act.float()

        log_literal_act = torch.log(literal_act.clamp_min(1e-8))              # (B, R, K, 4)

        act_count = z_hard_exp[:, :, self.is_action_mask, :].sum(dim=2).clamp_min(1.0)  # detached hard count
        log_A_act = (z_act * log_literal_act).sum(dim=2) / torch.sqrt(act_count)         # (B, R, 4)

        # --- Has-action STE (fuzzy-OR: preserve gradient for empty rules) ---
        rho_act = rho[:, self.is_action_mask]                                          # (R, K_act)
        if training:
            z_soft_act = torch.sigmoid(rho_act / tau_gate)
            z_hard_act = (rho_act > rho_gate_margin).float()
            has_action_hard = (z_hard_act.sum(dim=-1) > 0).float()                    # (R,)
            has_action_soft = z_soft_act.max(dim=-1).values                           # (R,)
            has_action_ste = has_action_hard + has_action_soft - has_action_soft.detach()
        else:
            z_hard_act = (rho_act > rho_gate_margin).float()
            has_action_hard = (z_hard_act.sum(dim=-1) > 0).float()
            has_action_ste = has_action_hard

        A_raw = torch.exp(log_A_act)                                                  # (B, R, 4)
        A_act = A_raw * has_action_ste.view(1, -1, 1)                                 # (B, R, 4)

        # 中心化
        e_act = log_A_act - log_A_act.mean(dim=-1, keepdim=True)             # (B, R, 4)

        # 空动作规则 → 零 evidence
        empty_mask = (z_hard[:, self.is_action_mask].sum(dim=-1) == 0)       # (R,)
        e_act[:, empty_mask, :] = 0.0

        # --- 状态 gate (rule-specific, for routing) ---
        if K_state > 0:
            mask_state = self.is_state_mask.view(1, 1, self.K).to(device)
            z_state = z.unsqueeze(0) * mask_state.float()                     # (1, R, K)

            # state literals: mean over actions
            mu_state_mean = mu[:, self.is_state_mask, :].mean(dim=-1)         # (B, K_state)
            p_pos_state = p_pos[:, self.is_state_mask]                        # (R, K_state)
            p_neg_state = p_neg[:, self.is_state_mask]

            literal_state = (p_pos_state.unsqueeze(0) * mu_state_mean.unsqueeze(1) +
                             p_neg_state.unsqueeze(0) * (1.0 - mu_state_mean.unsqueeze(1)))  # (B, R, K_state)

            log_literal_state = torch.log(literal_state.clamp_min(1e-8))

            state_count = z_hard[:, self.is_state_mask].sum(dim=-1).clamp_min(1.0)  # (R,)
            log_g_state = (z[:, self.is_state_mask].unsqueeze(0) * log_literal_state).sum(dim=-1) / state_count.unsqueeze(0)  # (B, R)

            # 空状态规则 → 零
            empty_state_mask = (z_hard[:, self.is_state_mask].sum(dim=-1) == 0)
            log_g_state[:, empty_state_mask] = 0.0
        else:
            log_g_state = torch.zeros(B, self.R, device=device)

        return {
            'e_act': e_act,
            'log_g_state': log_g_state,
            'z_soft': z_soft if training else z.float(),
            'z_hard': z_hard,
            'e_raw': log_A_act,
            'A_act': A_act,
        }

    # =========================================================================
    # 修剪支持
    # =========================================================================

    def set_active_rules(self, active_indices: List[int]) -> None:
        """设置活跃规则掩码 (剪枝评估用). 不物理删除规则."""
        mask = torch.zeros(self.R, dtype=torch.bool)
        if active_indices:
            mask[active_indices] = True
        # 通过 model._active_rule_mask 控制 (在 model.py 中)

    def delete_rule(self, idx: int) -> None:
        """物理删除规则 idx."""
        if idx < 0 or idx >= len(self.rules):
            return
        del self.rules[idx]
        self.R = len(self.rules)
        # 同步更新 buffer
        keep = [i for i in range(self.seed_anchor_mask.shape[0]) if i != idx]
        self.seed_anchor_mask = self.seed_anchor_mask[keep]
        self.l1_mask = (~self.seed_anchor_mask).float()

    # =========================================================================
    # 规则导出 (tri-state 格式)
    # =========================================================================

    def export_rules(self, predicate_names: Optional[List[str]] = None,
                     rho_gate_margin: float = 0.25) -> List[str]:
        """导出所有规则为可读文本 (tri-state 格式)."""
        if predicate_names is None:
            predicate_names = [f"P{i}" for i in range(self.K)]

        tri = self.get_tri_state(rho_gate_margin)  # (R, K)
        lines = []
        for r in range(self.R):
            z_hard = (tri[r] != 0)
            active_count = z_hard.sum().item()
            parts = [f"Rule {r} [active_preds={active_count}]"]
            for k in range(self.K):
                if tri[r, k] == 1:
                    parts.append(f"  P{k}(+): {predicate_names[k]}")
                elif tri[r, k] == -1:
                    parts.append(f"  P{k}(-): {predicate_names[k]}")
                else:
                    parts.append(f"  P{k}(·): {predicate_names[k]} (unused)")
            lines.append('\n'.join(parts))
        return lines


# =========================================================================
# 种子规则初始化
# =========================================================================

def initialize_seed_rules(rule_bank: RuleBank,
                          seed_anchor_mask: torch.Tensor,
                          rng: torch.Generator) -> int:
    """
    初始化种子规则和随机规则。返回实际种子规则数量。

    分配: 16 条种子 + 56 条结构变体 + 56 条纯随机 = 128 条规则。
    seed_anchor_mask 就地填充 (种子规则和变体的 anchor 谓词为 True)。
    """
    R, K = rule_bank.R, rule_bank.K
    N_SEEDS = 16
    N_VARIANTS = 56
    # ~56 remaining rules are pure random

    # Debug guard: if K < 16, fallback to all-random sparse init
    if K < 16:
        for r in range(R):
            rule_bank.rules[r].random_init(
                n_act=rule_bank.is_action_mask.sum().item(),
                n_state=rule_bank.is_state_mask.sum().item(),
                is_action_mask=rule_bank.is_action_mask,
                is_state_mask=rule_bank.is_state_mask)
        return 0

    # =====================================================================
    # 16 Pac-Man 种子规则: [(state_preds, action_preds), ...]
    #   每个 pred = (k, polarity) where polarity = +1 or -1
    # =====================================================================
    seed_specs = [
        # 1: 逃离鬼 — 鬼近→不要朝鬼走
        ([(9, +1), (10, +1)], [(5, -1), (7, +1)]),
        # 2: 远鬼通行 — 无鬼→自由朝豆走
        ([(9, -1), (10, -1)], [(6, +1), (7, +1)]),
        # 3: 追杀可吃鬼 — 可吃鬼近→朝它走
        ([(11, +1)], [(2, +1), (5, +1)]),
        # 4: 逼近可吃鬼 — 可吃鬼近→缩短距离
        ([(11, +1)], [(2, +1), (6, +1)]),
        # 5: 追豆子 — 豆近→朝着走
        ([(12, +1)], [(3, +1), (6, +1)]),
        # 6: 收集豆子 — 豆近→缩短距离
        ([(12, +1)], [(3, +1), (7, +1)]),
        # 7: 追能量豆 — 能量豆近→朝着走
        ([(13, +1)], [(4, +1), (6, +1)]),
        # 8: 吃能量豆 — 能量豆近→收集
        ([(13, +1)], [(4, +1), (7, +1)]),
        # 9: 路口避险 — 路口+鬼近→不进路口
        ([(14, +1), (9, +1)], [(8, -1), (5, -1)]),
        # 10: 路口探索 — 路口+无鬼→进路口寻豆
        ([(14, +1), (9, -1)], [(8, +1), (6, +1)]),
        # 11: 走廊直行 — 不在路口+无鬼→合法动作
        ([(14, -1), (9, -1)], [(7, +1)]),
        # 12: 走廊谨慎 — 不在路口+有鬼→合法但远离鬼
        ([(14, -1), (9, +1)], [(7, +1), (5, -1)]),
        # 13: 探索状态 — 多选择→朝豆探索
        ([(15, +1)], [(6, +1)]),
        # 14: 能量豆后追击 — 能量豆近→准备追击
        ([(13, +1)], [(5, +1), (2, +1)]),
        # 15: 紧急避险 — 鬼很近→远离鬼退向豆
        ([(9, +1), (10, +1)], [(5, -1), (3, +1)]),
        # 16: 安全收集 — 无鬼+有豆→全力收集
        ([(9, -1), (12, +1)], [(3, +1), (6, +1), (7, +1)]),
    ]

    n_seeds = min(N_SEEDS, len(seed_specs))

    # Apply seed rules (use .data to avoid autograd tracking during init)
    for r, (state_preds, action_preds) in enumerate(seed_specs[:n_seeds]):
        all_preds = state_preds + action_preds
        for k, pol in all_preds:
            rule_bank.rules[r].rho.data[k] = +2.5
            rule_bank.rules[r].nu.data[k] = +2.5 if pol > 0 else -2.5
            seed_anchor_mask[r, k] = True

    # Collect tri-states of seeds for variant dedup
    existing_tri = set()
    tri_full = rule_bank.get_tri_state(0.25)
    for r in range(n_seeds):
        existing_tri.add(tuple(tri_full[r].int().tolist()))

    # =====================================================================
    # 56 结构变体 — 从种子派生，强制 ≥1 mutation
    # =====================================================================
    r = n_seeds
    n_variants = min(N_VARIANTS, R - n_seeds)
    max_attempts = 500

    for _ in range(n_variants):
        for _ in range(max_attempts):
            parent_idx = int((rng.random() * n_seeds).item()) if hasattr(rng, 'random') else r % n_seeds
            parent_idx = parent_idx % n_seeds
            # Clone parent
            rule_bank.rules[r].rho.data.copy_(rule_bank.rules[parent_idx].rho.data)
            rule_bank.rules[r].nu.data.copy_(rule_bank.rules[parent_idx].nu.data)

            # Apply 1-3 mutations
            n_mut = int(rng.random().item() * 3) + 1 if hasattr(rng, 'random') else torch.randint(1, 4, (1,)).item()
            for _ in range(n_mut):
                mut = int(rng.random().item() * 3) if hasattr(rng, 'random') else torch.randint(0, 3, (1,)).item()
                used_k = torch.where(tri_full[parent_idx] != 0)[0]
                unused_k = torch.where(tri_full[parent_idx] == 0)[0]

                if mut == 0 and len(unused_k) > 0:  # add_predicate
                    idx = int(rng.random().item() * len(unused_k)) if hasattr(rng, 'random') else torch.randint(0, len(unused_k), (1,)).item()
                    k = unused_k[idx].item()
                    rule_bank.rules[r].rho.data[k] = +1.5
                    rule_bank.rules[r].nu.data[k] = +1.5 if (rng.random().item() > 0.5 if hasattr(rng, 'random') else torch.rand(1).item() > 0.5) else -1.5
                elif mut == 1 and len(used_k) > 0:  # remove_predicate
                    idx = int(rng.random().item() * len(used_k)) if hasattr(rng, 'random') else torch.randint(0, len(used_k), (1,)).item()
                    k = used_k[idx].item()
                    rule_bank.rules[r].rho.data[k] = -1.5
                elif mut == 2 and len(used_k) > 0:  # flip_polarity
                    idx = int(rng.random().item() * len(used_k)) if hasattr(rng, 'random') else torch.randint(0, len(used_k), (1,)).item()
                    k = used_k[idx].item()
                    rule_bank.rules[r].nu.data[k] = -rule_bank.rules[r].nu.data[k]

            tri_r = rule_bank.get_tri_state(0.25)
            key = tuple(tri_r[r].int().tolist())
            if key not in existing_tri:
                existing_tri.add(key)
                # Seed anchor mask for variant: inherited anchor predicates are NOT protected
                break
        else:
            # Fallback: random init if variant generation fails
            rule_bank.rules[r].rho.data.fill_(-1.5)
            rule_bank.rules[r].nu.data.zero_()
        r += 1

    # =====================================================================
    # 剩余规则 (~56) — 随机稀疏初始化
    # =====================================================================
    for r_rem in range(r, R):
        rule_bank.rules[r_rem].random_init(
            n_act=rule_bank.is_action_mask.sum().item(),
            n_state=rule_bank.is_state_mask.sum().item(),
            is_action_mask=rule_bank.is_action_mask,
            is_state_mask=rule_bank.is_state_mask)

    return n_seeds
