"""
Fixed-feature atomic fuzzy predicates with residual MLP and bounded tau.

Each predicate P_k binds to a fixed input feature dimension. P0-P8 are action
predicates (see per-action input x_t(a)), P9-P15 are state predicates (only see
state s_t). A small residual MLP provides lightweight non-linear correction
while preserving interpretability.

Architecture:
    u = x_feature + alpha_res * tanh(MLP_res(concat[...]))
    [Delta_c, Delta_tau] = ContextMLP(h_t, m_t)        (shared MLP, LayerNorm)
    Delta_c  <- clamp(Delta_c,  +/-c_mod_max)
    Delta_tau <- clamp(Delta_tau, +/-tau_mod_max)
    c = c0 + gamma * Delta_c                             (modulated threshold)
    tau = tau_min + (tau_max - tau_min) * sigmoid(tau_raw + gamma * Delta_tau)
    mu(a) = sigmoid(s * (u - c) / tau)                   (sigmoid membership)

Residual MLPs (two separate, final layer zero-initialized):
    delta_action = MLP_res_action(concat[x_t(a), h_t, m_t])   -> P0-P8
    delta_state  = MLP_res_state(concat[s_t, h_t, m_t])       -> P9-P15

Reference:
    ArticleWriting/补充说明2-架构与训练方案.md Section 2.2
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# =============================================================================
# Residual MLP (final layer zero-initialized)
# =============================================================================

class ResidualMLP(nn.Module):
    """
    Small MLP for residual correction.

    Final layer weight and bias are zero-initialised so the initial residual
    is approximately zero: u ~= x_feature.  The residual is learned gradually
    during training.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        # Zero-init final layer -> initial delta ~= 0
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =============================================================================
# Shared context modulation MLP
# =============================================================================

class ContextModulationMLP(nn.Module):
    """
    Shared context modulation MLP: concat[h_t, m_t] -> [Delta_c, Delta_tau].

    All K predicates share the same MLP; different output positions encode
    different modulations.  Three-layer Linear + LayerNorm + ReLU structure
    ensures stable activation scales.
    """

    def __init__(self, H: int, M: int, K: int, hidden: int = 64):
        super().__init__()
        self.K = K
        self.net = nn.Sequential(
            nn.Linear(H + M, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2 * K),
        )

    def forward(self, h_t: torch.Tensor, m_t: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.cat([h_t, m_t], dim=-1)       # (batch, H + M)
        out = self.net(z)                        # (batch, 2K)
        delta_c = out[:, :self.K]                # (batch, K)
        delta_tau = out[:, self.K:]              # (batch, K)
        return delta_c, delta_tau


# =============================================================================
# Single atomic fuzzy predicate
# =============================================================================

class AtomicFuzzyPredicate(nn.Module):
    """
    Fixed-feature fuzzy threshold detector with bounded tau.

    Learnable parameters:
        c0:       raw threshold (unbounded, modulated by Delta_c)
        tau_raw:  raw logit -> sigmoid -> bounded tau in [tau_min, tau_max]

    Direction s_k in {+1, -1} is a fixed buffer (not learnable).
    """

    def __init__(self, feature_index: int, direction: int = 1,
                 tau_min: float = 0.05, tau_max: float = 5.0,
                 tau_init: float = 0.5):
        super().__init__()
        self.feature_index = feature_index
        self.register_buffer('s', torch.tensor(float(direction)))

        # Raw threshold (unbounded, flat-initialised)
        self.c0 = nn.Parameter(torch.zeros(1))

        # Bounded tau via sigmoid parameterisation
        # tau = tau_min + (tau_max - tau_min) * sigmoid(tau_raw)
        # Initialise so that tau ~= tau_init
        tau_ratio = (tau_init - tau_min) / (tau_max - tau_min)
        tau_ratio = max(tau_ratio, 1e-6)
        tau_ratio = min(tau_ratio, 1.0 - 1e-6)
        tau_raw_init = math.log(tau_ratio / (1.0 - tau_ratio))
        self.tau_raw = nn.Parameter(torch.tensor(tau_raw_init, dtype=torch.float32))

    def forward(self, f: torch.Tensor,
                delta_c: torch.Tensor, delta_tau: torch.Tensor,
                gamma: float = 1.0,
                tau_min: float = 0.05, tau_max: float = 5.0) -> torch.Tensor:
        """
        mu(a) = sigmoid(s * (f - c) / tau).

        Args:
            f:         (batch, 4) feature values for this predicate.
            delta_c:   (batch,)   threshold modulation from shared MLP.
            delta_tau: (batch,)   width modulation from shared MLP.
            gamma:     modulation annealing coefficient.
            tau_min:   lower bound for tau.
            tau_max:   upper bound for tau.
        Returns:
            mu: (batch, 4) membership in (0, 1).
        """
        s = self.s

        if gamma == 0.0:
            # No context modulation (ablation)
            c = self.c0
            tau = tau_min + (tau_max - tau_min) * torch.sigmoid(self.tau_raw)
        else:
            c = self.c0 + gamma * delta_c.unsqueeze(-1)
            tau_raw = self.tau_raw + gamma * delta_tau.unsqueeze(-1)
            tau = tau_min + (tau_max - tau_min) * torch.sigmoid(tau_raw)

        z = s * (f - c) / tau
        z = torch.clamp(z, -10.0, 10.0)
        return torch.sigmoid(z)

    def description_length(self, K: int, d_x: int, delta: float = 1e-4) -> float:
        bits = math.log2(max(K, 1)) + math.log2(max(d_x, 1)) + 1.0

        def _L(v): return math.log2(abs(v) / delta + 1.0) + 1.0 if abs(v) > 0 else 1.0
        bits += _L(self.c0.item()) + _L(self.tau_raw.item())
        return bits


# =============================================================================
# Predicate bank (K predicates + residual MLPs + shared modulation)
# =============================================================================

class PredicateBank(nn.Module):
    """
    K fixed-feature predicates + shared context modulation MLP + residual MLPs.

    Predicate types (by index range):
        P0 .. P_{K_action-1}  -- action predicates: see per-action input x_t(a).
        P_{K_action} .. P_{K-1}  -- state predicates: see only state s_t.
                                    Action-invariance is asserted at init-time.

    Two small residual MLPs provide lightweight non-linear correction:
        MLP_res_action(concat[x_t(a), h_t, m_t])  ->  K_action outputs
        MLP_res_state(concat[s_t, h_t, m_t])      ->  K_state  outputs

    Architecture doc: ArticleWriting/补充说明2-架构与训练方案.md Section 2.2
    """

    def __init__(self, K: int, d_x: int, H: int, M: int, d_s: int,
                 feature_map: list[int], directions: list[int],
                 predicate_groups: Optional[list[list[int]]] = None,
                 K_action: int = 9,
                 c_mod_max: float = 0.30, tau_mod_max: float = 0.80,
                 tau_min: float = 0.05, tau_max: float = 5.0,
                 alpha_res_max: float = 0.25, alpha_res_init: float = 0.10):
        super().__init__()
        self.K = K
        self.K_action = K_action
        self.K_state = K - K_action
        self.d_s = d_s
        self.c_mod_max = c_mod_max
        self.tau_mod_max = tau_mod_max
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.alpha_res_max = alpha_res_max
        self.predicate_groups = predicate_groups or []

        # ---- Fixed-feature predicates ----
        self.predicates = nn.ModuleList([
            AtomicFuzzyPredicate(feature_map[k], directions[k],
                                 tau_min=tau_min, tau_max=tau_max)
            for k in range(K)
        ])

        # ---- Shared context modulation MLP ----
        self.mod_mlp = ContextModulationMLP(H=H, M=M, K=K)

        # ---- Alpha_res (learnable, bounded sigmoid) ----
        # alpha_res = alpha_res_max * sigmoid(alpha_res_raw)
        # Initialise so alpha_res ~= alpha_res_init
        alpha_ratio = alpha_res_init / max(alpha_res_max, 1e-8)
        alpha_ratio = max(alpha_ratio, 1e-6)
        alpha_ratio = min(alpha_ratio, 1.0 - 1e-6)
        alpha_raw_init = math.log(alpha_ratio / (1.0 - alpha_ratio))
        self.alpha_res_raw = nn.Parameter(torch.tensor(alpha_raw_init,
                                                       dtype=torch.float32))

        # ---- Residual MLPs (final layer zero-initialised) ----
        res_hidden = 32
        if self.K_action > 0:
            self.mlp_res_action = ResidualMLP(d_x + H + M, res_hidden,
                                              self.K_action)
        if self.K_state > 0:
            self.mlp_res_state = ResidualMLP(d_s + H + M, res_hidden,
                                             self.K_state)

        # ---- Cache for latest modulation (used by compute_mod_loss) ----
        self._delta_c: Optional[torch.Tensor] = None
        self._delta_tau: Optional[torch.Tensor] = None

        # ---- State predicate action-invariance assertion ----
        # Verify that state predicates only bind to state features
        # (first d_s dimensions of x_t, which are action-invariant by
        # construction: x_t(a) = concat[s_t, f_t(a), e_a, l_t(a)]).
        if self.K_state > 0:
            for k in range(self.K_action, K):
                idx = feature_map[k]
                assert idx < d_s, (
                    f"State predicate P{k} has feature_index={idx}, expected "
                    f"< d_s={d_s}. State predicates must bind to state-only "
                    f"features (the first {d_s} dimensions of x_t)."
                )

    # =========================================================================
    # Forward
    # =========================================================================

    def forward(self, x_t: torch.Tensor,
                h_t: Optional[torch.Tensor] = None,
                m_t: Optional[torch.Tensor] = None,
                s_t: Optional[torch.Tensor] = None,
                gamma: float = 1.0,
                no_residual: bool = False) -> dict:
        """
        Vectorised predicate computation with residual MLP + context modulation.

        Args:
            x_t:   (batch, A, d_x)  per-action input features.
            h_t:   (batch, H)       fast context (LSTM hidden state, optional).
            m_t:   (batch, M)       slow policy mode (optional).
            s_t:   (batch, d_s)     state features (optional; extracted from
                                     x_t[:, 0, :d_s] if not provided).
            gamma:                  modulation annealing coefficient.
            no_residual:            if True, skip residual MLP entirely (ablation).

        Returns:
            dict:
                "mu":    (batch, K, A)  fuzzy membership scores.
                "c_k":   (batch, K)     modulated thresholds.
                "tau_k": (batch, K)     modulated widths.
        """
        B, A, _ = x_t.shape

        # ---- Stack predicate parameters ----
        all_c0 = torch.stack([p.c0 for p in self.predicates], dim=0).squeeze(-1)
        all_tau_raw = torch.stack([p.tau_raw for p in self.predicates],
                                  dim=0).squeeze(-1)
        all_s = torch.stack([p.s for p in self.predicates], dim=0)

        # ---- Extract bound features ----
        feature_indices = [p.feature_index for p in self.predicates]
        f = x_t[:, :, feature_indices]               # (B, A, K)

        # ---- Residual MLP ----
        if h_t is not None and m_t is not None and not no_residual:
            alpha_res = self.alpha_res_max * torch.sigmoid(self.alpha_res_raw)

            # Action residual: MLP_res_action(concat[x_t(a), h_t, m_t])
            #   ->  (B*A, K_action)  ->  (B, A, K_action)
            if self.K_action > 0 and hasattr(self, 'mlp_res_action'):
                x_flat = x_t.reshape(-1, x_t.shape[-1])
                h_exp = h_t.unsqueeze(1).expand(-1, A, -1).reshape(-1, h_t.shape[-1])
                m_exp = m_t.unsqueeze(1).expand(-1, A, -1).reshape(-1, m_t.shape[-1])
                res_in = torch.cat([x_flat, h_exp, m_exp], dim=-1)
                delta_action = self.mlp_res_action(res_in)
                delta_action = delta_action.reshape(B, A, self.K_action)
            else:
                delta_action = None

            # State residual: MLP_res_state(concat[s_t, h_t, m_t])
            #   ->  (B, K_state)  ->  (B, 1, K_state)  ->  (B, A, K_state)
            if self.K_state > 0 and hasattr(self, 'mlp_res_state'):
                if s_t is None:
                    s_state = x_t[:, 0, :self.d_s]      # (B, d_s)
                else:
                    s_state = s_t
                res_in = torch.cat([s_state, h_t, m_t], dim=-1)
                delta_state = self.mlp_res_state(res_in)
                delta_state = delta_state[:, None, :].expand(B, A, self.K_state)
            else:
                delta_state = None

            # Combine action and state residuals
            if delta_action is not None and delta_state is not None:
                delta_res = torch.cat([delta_action, delta_state], dim=-1)
            elif delta_action is not None:
                delta_res = delta_action
            elif delta_state is not None:
                delta_res = delta_state
            else:
                delta_res = None

            if delta_res is not None:
                u = f + alpha_res * torch.tanh(delta_res)   # (B, A, K)
            else:
                u = f
        else:
            u = f

        # ---- Context modulation ----
        if h_t is not None and m_t is not None and gamma > 0.0:
            delta_c, delta_tau = self.mod_mlp(h_t, m_t)     # each (B, K)
            delta_c = torch.clamp(delta_c, -self.c_mod_max, self.c_mod_max)
            delta_tau = torch.clamp(delta_tau, -self.tau_mod_max,
                                    self.tau_mod_max)

            self._delta_c = delta_c
            self._delta_tau = delta_tau

            c_k = all_c0 + gamma * delta_c                    # (B, K)
            tau_raw = all_tau_raw + gamma * delta_tau          # (B, K)
            tau_k = self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(tau_raw)
        else:
            self._delta_c = None
            self._delta_tau = None
            c_k = all_c0.unsqueeze(0).expand(B, -1)            # (B, K)
            tau_k = self.tau_min + (self.tau_max - self.tau_min) * \
                torch.sigmoid(all_tau_raw.unsqueeze(0).expand(B, -1))

        # ---- Membership ----
        s = all_s.reshape(1, 1, -1)            # (1, 1, K)
        z = s * (u - c_k.unsqueeze(1)) / tau_k.unsqueeze(1)
        z = torch.clamp(z, -10.0, 10.0)
        mu = torch.sigmoid(z)

        return {
            "mu": mu.permute(0, 2, 1),          # (B, K, A)
            "c_k": c_k,                          # (B, K)
            "tau_k": tau_k,                      # (B, K)
        }

    # =========================================================================
    # Regularisation losses
    # =========================================================================

    def compute_mod_loss(self) -> torch.Tensor:
        """Modulation magnitude loss (placeholder, returns 0)."""
        return torch.tensor(0.0)
