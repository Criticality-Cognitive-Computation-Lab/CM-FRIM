"""
上下文与策略模式模块。

CM-FRIM 维护两条独立的动力学通路:
    快速通路 h_t = LSTM(h_{t-1}, s_t)        帧级动态 (~1 帧时间常数)
    慢速通路 m_t = gated_update(m_{t-1}, h_t) 跨帧漂移 (~8-100 帧时间常数)

快慢通路在证据感知路由器中汇聚——路由 logit 由四项叠加:
    fast context + slow mode + state gate + evidence relevance

对照文档:
    ArticleWriting/补充说明2-架构与训练方案.md §2.4-2.5
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


# ======================================================================
# ContextLSTM — 快速上下文
# ======================================================================

class ContextLSTM(nn.Module):
    """
    单层 LSTM 维护快速上下文 h_t ∈ R^H (H=128).

    输入仅含状态特征 s_t (19 维) —— 历史信息 (动作, 游戏事件) 由隐藏状态维护,
    不将上一动作作为显式输入. 这与 docs/model_forward.md 第二步一致.

    新游戏开始时 h_0 = 0, c_0 = 0 (reset_context).
    """

    def __init__(self, d_s: int, H: int, num_layers: int = 1):
        super().__init__()
        self.d_s = d_s
        self.H = H
        self.lstm = nn.LSTM(
            input_size=d_s,          # u_t = s_t
            hidden_size=H,
            num_layers=num_layers,
            batch_first=True,        # (batch, seq_len, features) 约定
        )

    def forward(self, s_t: torch.Tensor,
                h_prev: Optional[torch.Tensor] = None,
                c_prev: Optional[torch.Tensor] = None,
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        单步 LSTM 前向.

        Args:
            s_t:    (batch, d_s)  — 当前帧状态特征.
            h_prev: (batch, H) 或 (num_layers, batch, H) 或 None.
            c_prev: 同 h_prev.

        Returns:
            h_t: (batch, H)  新隐藏状态 (始终 2-D 输出).
            c_t: (batch, H)  新细胞状态.
        """
        # 包装为单步序列: (batch, 1, d_s)
        u_t = s_t.unsqueeze(1)

        # 标准化状态形状: 允许 2-D 输入, LSTM 内部期望 3-D
        if h_prev is not None and h_prev.dim() == 2:
            h_prev = h_prev.unsqueeze(0)  # → (num_layers, batch, H)
        if c_prev is not None and c_prev.dim() == 2:
            c_prev = c_prev.unsqueeze(0)

        if h_prev is None:
            _, (h_t, c_t) = self.lstm(u_t)               # 零初始化
        else:
            _, (h_t, c_t) = self.lstm(u_t, (h_prev, c_prev))

        return h_t.squeeze(0), c_t.squeeze(0)  # → (batch, H)

    def init_state(self, batch_size: int, device: torch.device
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回零初始化的 (h_0, c_0), 用于新游戏."""
        return (
            torch.zeros(self.lstm.num_layers, batch_size, self.H, device=device),
            torch.zeros(self.lstm.num_layers, batch_size, self.H, device=device),
        )


# ======================================================================
# GatedModeUpdater — 慢速策略模式 (带惯性)
# ======================================================================

class GatedModeUpdater(nn.Module):
    """
    慢速策略模式的门控更新 (带模式惯性).

    关键设计 (对照 docs/model_forward.md 第三步):
        1. m_{t-1} 参与候选模式计算 → 模式有惯性
           m̃_t = softmax(W_m·concat[h_t, m_{t-1}] + b_m)
           当 m_{t-1} 接近 one-hot 时, 即使 h_t 有扰动, m̃_t 也倾向维持原模式.

        2. b_κ 初始化为负值 → 门控率天然偏小
           κ_t = σ(w_κ·h_t + b_κ),  b_κ_init = -2.0
           → κ_t ≈ σ(-2.0) ≈ 0.12 (训练初期)
           → 模式时间常数 ≈ 1/0.12 ≈ 8 帧
           → 与 LSTM (~1 帧) 天然形成时间尺度分离.

    缓存 m_{t-1} 存储在 _cache 中, 跨 TBPTT chunk 传播数值但不传播梯度.
    """

    def __init__(self, H: int, M: int, b_kappa_init: float = -2.0):
        """
        Args:
            H:             LSTM 隐藏维度 (128).
            M:             策略模式数 (3).
            b_kappa_init:  门控率偏置初始值 (默认 -2.0 → σ(-2)≈0.12).
        """
        super().__init__()
        self.H = H
        self.M = M
        # W_m 输入维度为 H+M: concat[h_t, m_{t-1}]
        self.W_m = nn.Parameter(torch.randn(H + M, M) * 0.01)
        self.b_m = nn.Parameter(torch.zeros(M))
        # 门控率参数 (只依赖当前 h_t)
        self.w_kappa = nn.Parameter(torch.randn(H, 1) * 0.01)
        self.b_kappa = nn.Parameter(torch.tensor(b_kappa_init, dtype=torch.float32))
        self._cache: Optional[torch.Tensor] = None  # m_{t-1}

    def forward(self, h_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        门控模式更新.

        Args:
            h_t: (batch, H) 当前快速上下文.
        Returns:
            m_t:     (batch, M) 更新后的模式向量 ∈ Δ^{M-1}.
            kappa_t: (batch, 1) 门控率 ∈ (0, 1).
        """
        batch = h_t.shape[0]

        # 初始化: 首次调用或 batch 大小变化时, 用均匀分布初始化 m_0 = (1/M, ..., 1/M)
        if self._cache is None or self._cache.shape[0] != batch:
            self._cache = torch.full((batch, self.M), 1.0 / self.M,
                                     device=h_t.device)

        # 候选模式: concat[h_t, m_{t-1}] → softmax → m̃_t
        z = torch.cat([h_t, self._cache], dim=-1)          # (batch, H+M)
        m_candidate = F.softmax(z @ self.W_m + self.b_m, dim=-1)  # (batch, M)

        # 门控率
        kappa = torch.sigmoid(h_t @ self.w_kappa + self.b_kappa)  # (batch, 1)

        # 凸组合更新
        m_t = (1 - kappa) * self._cache + kappa * m_candidate

        # TBPTT: 梯度在 chunk 内 (64 帧) 连续传播, chunk 边界由 detach_cache() 截断
        self._cache = m_t
        return m_t, kappa

    def reset(self) -> None:
        """重置模式缓存 (新游戏/新 batch)."""
        self._cache = None

    def detach_cache(self) -> None:
        """
        TBPTT chunk 边界: 断开 m_{t-1} 的计算图.
        数值延续, 梯度截断 —— 模式动力学跨 chunk 传播, 但梯度不跨 chunk.
        """
        if self._cache is not None:
            self._cache = self._cache.detach()


# ======================================================================
# LinearRuleSelector — 快速规则选择 (softmax)
# ======================================================================

class LinearRuleSelector(nn.Module):
    """
    快速规则选择: α_t = softmax(W_α·h_t + b_α).

    score_t = W_α·h_t + b_α, α_t = softmax(score_t).
    所有规则获得非零权重，通过证据反馈和 state gate 创造差异化。

    对照补充说明2 §2.5.
    """

    def __init__(self, R: int, H: int):
        super().__init__()
        self.R = R
        self.w_alpha = nn.Parameter(torch.randn(R, H) * 0.01)
        self.b_alpha = nn.Parameter(torch.zeros(R))

    def forward(self, h_t: torch.Tensor) -> torch.Tensor:
        """返回 α_t: (batch, R) ∈ Δ^{R-1}."""
        scores = h_t @ self.w_alpha.T + self.b_alpha
        return F.softmax(scores, dim=-1)

    def delete_row(self, idx: int) -> None:
        """物理删除规则 idx 对应的选择器行 (剪枝用)."""
        keep = [i for i in range(self.w_alpha.shape[0]) if i != idx]
        self.w_alpha = nn.Parameter(self.w_alpha.data[keep])
        self.b_alpha = nn.Parameter(self.b_alpha.data[keep])
        self.R = len(keep)


# ======================================================================
# ModeRulePrior — 慢速模式-规则先验
# ======================================================================

class ModeRulePrior(nn.Module):
    """
    模式-规则亲和度矩阵: P ∈ R^{M×R}.

    p_t^mode = softmax(P^T·m_t): 每个策略模式对规则库有独立的偏好分布.
    提供缓慢漂移的自顶向下规则先验.

    对照 docs/model_forward.md 第六步.
    """

    def __init__(self, M: int, R: int):
        """
        Args:
            M: 策略模式数 (3).
            R: 规则数 (128).
        """
        super().__init__()
        self.M = M
        self.R = R
        self.P = nn.Parameter(torch.randn(M, R) * 0.01)

    def forward(self, m_t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            m_t: (batch, M) 当前慢速策略模式.
        Returns:
            p_t^mode: (batch, R) ∈ Δ^{R-1}, 模式先验.
        """
        logits = torch.matmul(m_t, self.P)  # (batch, R)
        return F.softmax(logits, dim=-1)

    def delete_column(self, idx: int) -> None:
        """
        物理删除规则 idx 对应的先验列.
        用于剪枝时同步缩减 P 维度.
        """
        keep = [i for i in range(self.P.shape[1]) if i != idx]
        self.P = nn.Parameter(self.P.data[:, keep])
        self.R = len(keep)
