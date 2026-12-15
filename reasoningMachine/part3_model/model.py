"""
CM-FRIM: Context-Modulated Fuzzy Rule Inference Machine — 顶层模型.

Fuzzy-OR aggregation:
    x_t(a) = concat[s_t, f_t(a), e_a, legal_t(a)]    Step 1  每动作输入
         │
    LSTM: h_t = LSTM(h_{t-1}, s_t)                    Step 2  快速上下文
    Mode: m_t = (1-κ_t)m_{t-1}+κ_t·softmax(...)       Step 3  慢速策略
         │
    Predicates: μ_{t,k}(a)=σ(s_k·(f-c_k)/τ_k)        Step 4  固定特征谓词
    Rules: inclusion (ρ) + polarity (ν), STE gate     Step 5  符号规则库
         │  log-conjunction: A_act = exp(log_A)·has_action_STE
         │  state gate: g_state = exp(log_g)
         │
    α = σ(W_α·h + b_α + P^T·m)  (independent sigmoid) Step 6  规则可用性
    λ = σ(λ_raw)                                       全局规则可靠度
    p = c_support · λ · α · g · A_act                 模糊 support
         │
    S = 1 - Π(1-p)     (noisy-OR)                     Step 7  Fuzzy-OR 聚合
    Q = s_Q · centered_logit(S)                       动作评分
    π = (1-λ_lapse)·softmax(Q/T_π) + λ_lapse/4        策略与 Lapse
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .config import CMFRIMConfig
from .predicates import PredicateBank
from .rules import RuleBank
from .context import ContextLSTM, GatedModeUpdater, ModeRulePrior, LinearRuleSelector


class CMFRIM(nn.Module):
    """CM-FRIM 顶层模型."""

    def __init__(self, config: CMFRIMConfig,
                 feature_map: list[int],
                 directions: list[int],
                 d_x: int = 39,
                 predicate_groups: Optional[list[list[int]]] = None,
                 is_action_mask: Optional[torch.Tensor] = None,
                 is_state_mask: Optional[torch.Tensor] = None,
                 seed_anchor_mask: Optional[torch.Tensor] = None):
        super().__init__()
        self.config = config
        self._d_x = d_x
        self._feature_map = feature_map
        self._directions = directions

        # ---- Predicates ----
        K_action = is_action_mask.sum().item()
        self.predicates = PredicateBank(
            K=config.K, d_x=d_x, H=config.H, M=config.M, d_s=config.d_s,
            feature_map=feature_map, directions=directions,
            predicate_groups=predicate_groups,
            K_action=K_action,
            c_mod_max=config.c_mod_max, tau_mod_max=config.tau_mod_max,
            tau_min=config.tau_min, tau_max=config.tau_max,
            alpha_res_max=config.alpha_res_max, alpha_res_init=config.alpha_res_init,
        )

        # ---- Masks for action/state predicate separation ----
        if is_action_mask is None:
            is_action_mask = torch.ones(config.K, dtype=torch.bool)
        if is_state_mask is None:
            is_state_mask = torch.zeros(config.K, dtype=torch.bool)
        self.register_buffer('is_action_mask', is_action_mask)
        self.register_buffer('is_state_mask', is_state_mask)

        # ---- Rules ----
        self.rules = RuleBank(
            K=config.K, R=config.R,
            is_action_mask=is_action_mask,
            is_state_mask=is_state_mask,
            seed_anchor_mask=seed_anchor_mask,
        )

        # ---- Context ----
        self.lstm = ContextLSTM(d_s=config.d_s, H=config.H,
                                num_layers=config.num_lstm_layers)
        self.mode_updater = GatedModeUpdater(H=config.H, M=config.M,
                                              b_kappa_init=-2.0)
        self.mode_prior = ModeRulePrior(M=config.M, R=config.R)
        self.selector = LinearRuleSelector(R=config.R, H=config.H)

        # ---- Learnable scale (sigmoid-bounded) ----
        self.s_Q_raw = nn.Parameter(torch.tensor(config.s_Q_raw_init))

        # ---- Active rule mask for pruning ----
        self.register_buffer("_active_rule_mask", torch.ones(config.R, dtype=torch.bool))

        # ---- Lapse rate (fixed during training) ----
        self.lambda_lapse = config.lambda_lapse

        # ---- Fuzzy-OR components ----
        # Rule reliability: lambda_rule = sigmoid(lambda_rule_raw), shape (R,)
        init_logit = math.log(0.2 / 0.8)  # logit(0.2) ≈ -1.386
        self.lambda_rule_raw = nn.Parameter(torch.full((config.R,), init_logit))

        # Support scale and numerical epsilon (fixed buffers)
        self.register_buffer('c_support', torch.tensor(0.5))
        self.register_buffer('or_eps', torch.tensor(1e-4))

        # ---- Annealing state ----
        self._gamma: float = config.gamma_start
        self._lambda_L1: float = 0.0
        self._lambda_div: float = config.lambda_div
        self._rho_gate_margin: float = config.rho_gate_margin_start

        # ---- Ablation mode (set by experiment scripts, None = full model) ----
        self._ablation_mode: Optional[str] = None
        # Extended ablation controls (backward compatible, defaults preserve existing behavior)
        self._override_no_residual: bool = False   # skip residual MLP when True
        self._override_gamma: Optional[float] = None  # override gamma (None = use self._gamma)
        self._mean_alpha: Optional[torch.Tensor] = None  # per-rule mean availability (R,)

        # ---- LSTM state cache (TBPTT) ----
        self._h_cache: Optional[torch.Tensor] = None
        self._c_cache: Optional[torch.Tensor] = None

    # ==================================================================
    # Context management
    # ==================================================================

    def reset_context(self) -> None:
        self._h_cache = None
        self._c_cache = None
        self.mode_updater.reset()

    def detach_context(self) -> None:
        if self._h_cache is not None:
            self._h_cache = self._h_cache.detach()
        if self._c_cache is not None:
            self._c_cache = self._c_cache.detach()
        self.mode_updater.detach_cache()

    def set_annealing(self, gamma: float, lambda_L1: float, lambda_div: float,
                       rho_gate_margin: float = 0.25) -> None:
        self._gamma = gamma
        self._lambda_L1 = lambda_L1
        self._lambda_div = lambda_div
        self._rho_gate_margin = rho_gate_margin

    def set_lapse(self, lapse: float) -> None:
        self.lambda_lapse = lapse

    # ==================================================================
    # Scales
    # ==================================================================

    def _get_s_Q(self) -> torch.Tensor:
        return 0.1 + 9.9 * torch.sigmoid(self.s_Q_raw)

    # ==================================================================
    # Input construction
    # ==================================================================

    def _build_x_t(self, s_t: torch.Tensor, f_t: torch.Tensor,
                   legal_t: torch.Tensor) -> torch.Tensor:
        batch, device = s_t.shape[0], s_t.device
        A = f_t.shape[1]
        eye = torch.eye(A, device=device).unsqueeze(0).expand(batch, -1, -1)
        s_t_exp = s_t.unsqueeze(1).expand(-1, A, -1)
        legal_exp = legal_t.unsqueeze(-1)
        return torch.cat([s_t_exp, f_t, eye, legal_exp], dim=-1)

    @staticmethod
    def build_x_t_batch(s_seq: torch.Tensor, f_seq: torch.Tensor,
                        l_seq: torch.Tensor) -> torch.Tensor:
        B, T, device = s_seq.shape[0], s_seq.shape[1], s_seq.device
        A = f_seq.shape[2]
        eye = torch.eye(A, device=device).view(1, 1, A, A).expand(B, T, -1, -1)
        s_exp = s_seq.unsqueeze(2).expand(-1, -1, A, -1)
        l_exp = l_seq.unsqueeze(-1)
        return torch.cat([s_exp, f_seq, eye, l_exp], dim=-1)

    # ==================================================================
    # Forward pass (single timestep)
    # ==================================================================

    def forward(self, s_t: torch.Tensor, f_t: torch.Tensor,
                legal_t: torch.Tensor, p_t: Optional[torch.Tensor] = None,
                x_t: Optional[torch.Tensor] = None,
                return_pruning_tensors: bool = False) -> dict:
        # Step 1: Input construction
        if x_t is None:
            x_t = self._build_x_t(s_t, f_t, legal_t)

        # Step 2-3: Context
        h_t, c_t = self.lstm(s_t, h_prev=self._h_cache, c_prev=self._c_cache)
        self._h_cache = h_t
        self._c_cache = c_t
        m_t, kappa_t = self.mode_updater(h_t)

        # Step 4: Predicates (with optional ablation overrides)
        gamma_val = self._gamma if self._override_gamma is None else self._override_gamma
        pred_out = self.predicates(x_t, h_t=h_t, m_t=m_t, gamma=gamma_val,
                                   no_residual=self._override_no_residual)
        mu = pred_out["mu"]  # (B, K, 4)

        # Step 5: Rules
        rule_out = self.rules(mu,
                              tau_gate=self.config.tau_gate,
                              tau_polarity=self.config.tau_polarity,
                              rho_gate_margin=self._rho_gate_margin,
                              training=self.training)
        z_soft = rule_out['z_soft']         # (R, K)
        z_hard = rule_out['z_hard']         # (R, K)

        return self._forward_fuzzy_or(
            rule_out, mu, h_t, m_t, kappa_t, pred_out,
            z_soft, z_hard, return_pruning_tensors)

    # ==================================================================
    # Fuzzy-OR aggregation path
    # ==================================================================

    def _forward_fuzzy_or(self, rule_out: dict, mu: torch.Tensor,
                          h_t: torch.Tensor, m_t: torch.Tensor,
                          kappa_t: torch.Tensor, pred_out: dict,
                          z_soft: torch.Tensor, z_hard: torch.Tensor,
                          return_pruning_tensors: bool) -> dict:
        """Fuzzy-OR aggregation path (default).

        Rule availability:  alpha = sigmoid(W_alpha @ h_t + b_alpha + P^T @ m_t)
        Rule reliability:   lambda_rule = sigmoid(lambda_rule_raw)
        Fuzzy support:      p = c_support * lambda_rule * alpha * g_state * A_act
        Noisy-OR:           S = 1 - prod(1-p)
        Scoring:            Q = s_Q * centered_logit(S)

        (对照 ArticleWriting/补充说明2-架构与训练方案.md §2.5)
        """
        device = h_t.device
        B = h_t.shape[0]

        A_act = rule_out['A_act']                               # (B, R, 4)
        g_state = torch.exp(rule_out['log_g_state'])            # (B, R)

        # Rule availability: independent sigmoid (no softmax, no floor)
        fast_logits = h_t @ self.selector.w_alpha.T + self.selector.b_alpha  # (B, R)
        mode_logits = m_t @ self.mode_prior.P                                # (B, R)

        # Context pathway ablation (within fuzzy-OR, no aggregation change)
        if self._ablation_mode == "no_slow":
            alpha = torch.sigmoid(fast_logits)                   # remove m_t
        elif self._ablation_mode == "no_fast":
            alpha = torch.sigmoid(mode_logits)                   # remove h_t
        elif self._ablation_mode == "no_both":
            alpha = torch.full((B, fast_logits.shape[1]), 0.5,   # constant 0.5
                               device=device, dtype=fast_logits.dtype)
        elif self._ablation_mode == "mean_alpha":
            # Use per-rule mean availability computed on training set
            mean_a = self._mean_alpha.to(device) if self._mean_alpha is not None \
                     else torch.full((fast_logits.shape[1],), 0.5, device=device)
            alpha = mean_a.unsqueeze(0).expand(B, -1)            # (B, R)
        else:
            alpha = torch.sigmoid(fast_logits + mode_logits)     # full model

        # Rule reliability (global, per-rule)
        lambda_rule = torch.sigmoid(self.lambda_rule_raw)                    # (R,)

        # Active rule mask
        active = self._active_rule_mask.to(device)

        # R=0 fallback
        R_dim = self.rules.R
        if active.sum() == 0:
            return {
                "pi": torch.full((B, 4), 0.25, device=device),
                "Q": torch.zeros(B, 4, device=device),
                "mu": mu,
                "A_act": torch.zeros(B, R_dim, 4, device=device),
                "log_g_state": rule_out['log_g_state'],
                "alpha": torch.zeros(B, R_dim, device=device),
                "lambda_rule": lambda_rule.detach(),
                "p": torch.zeros(B, R_dim, 4, device=device),
                "S": torch.full((B, 4), 0.5, device=device),
                "g_state": torch.zeros(B, R_dim, device=device),
                "support": torch.zeros(B, R_dim, 4, device=device),
                "z_soft": z_soft, "z_hard": z_hard,
                "h_t": h_t, "m_t": m_t, "kappa_t": kappa_t,
                "c_k": pred_out["c_k"], "tau_k": pred_out["tau_k"],
            }

        # p = c_support * lambda_rule * alpha * g_state * A_act
        p = (self.c_support * lambda_rule.view(1, -1, 1)
             * alpha.unsqueeze(-1) * g_state.unsqueeze(-1) * A_act)  # (B, R, 4)

        # Mask inactive rules
        p = p * active.view(1, -1, 1).float()

        # Numerical clamp
        p = p.clamp(0.0, 1.0 - self.or_eps)

        # Noisy-OR: S = 1 - prod(1-p)
        log_no_fire = torch.log1p(-p).sum(dim=1)                # (B, 4)
        S = 1.0 - torch.exp(log_no_fire)                        # (B, 4)
        S = S.clamp(self.or_eps, 1.0 - self.or_eps)

        # Scoring: Q = s_Q * centered_logit(S)
        s_Q = self._get_s_Q()
        logit_S = torch.logit(S, eps=self.or_eps)               # (B, 4)
        centered_logit = logit_S - logit_S.mean(dim=-1, keepdim=True)
        Q = s_Q * centered_logit

        # Policy
        pi_rule = F.softmax(Q / self.config.T_pi, dim=-1)
        pi = (1.0 - self.lambda_lapse) * pi_rule + self.lambda_lapse / 4.0

        # Fuzzy support for L_div (g_state * A_act, not e_act)
        support = g_state.unsqueeze(-1) * A_act                  # (B, R, 4)

        result = {
            "pi": pi, "Q": Q, "pi_rule": pi_rule,
            "mu": mu,
            "A_act": A_act, "log_g_state": rule_out['log_g_state'],
            "alpha": alpha, "lambda_rule": lambda_rule,
            "p": p, "S": S,
            "g_state": g_state,
            "support": support,
            "log_no_fire": log_no_fire,
            "z_soft": z_soft, "z_hard": z_hard,
            "h_t": h_t, "m_t": m_t, "kappa_t": kappa_t,
            "c_k": pred_out["c_k"], "tau_k": pred_out["tau_k"],
        }

        if return_pruning_tensors:
            # Marginal contribution: delta_r = p_r * prod_{i!=r}(1-p_i)
            log_no_fire_all = torch.log1p(-p)                    # (B, R, 4)
            log_sum = log_no_fire_all.sum(dim=1, keepdim=True)   # (B, 1, 4)
            prod_except_r = torch.exp(log_sum - log_no_fire_all) # prod_{i!=r}(1-p_i)
            delta = p * prod_except_r                            # (B, R, 4)
            result["delta"] = delta
            result["log_no_fire_all"] = log_no_fire_all

        return result

    # ==================================================================
    # Training loss
    # ==================================================================

    def compute_loss(self, s_t: torch.Tensor, f_t: torch.Tensor,
                     legal_t: torch.Tensor, labels: torch.Tensor
                     ) -> tuple[torch.Tensor, dict]:
        out = self.forward(s_t, f_t, legal_t)
        B = labels.shape[0]
        device = labels.device

        pi_clamped = out["pi"].clamp_min(1e-8)
        frame_nll = -pi_clamped[torch.arange(B, device=device), labels].log()
        nll = frame_nll.mean()

        # L1 on soft inclusion gates (masked)
        l1_mask = self.rules.l1_mask.to(device)  # (R, K)
        z_s = out["z_soft"]                      # (R, K)
        L1 = (z_s * l1_mask).sum() / l1_mask.sum().clamp_min(1.0)

        # L_div: based on fuzzy support (g_state * A_act)
        e_valid = out["support"]                                  # (B, R, 4)
        R = e_valid.shape[1]
        E = e_valid.permute(1, 0, 2).reshape(R, -1)   # (R, 4B)
        E = F.normalize(E, p=2, dim=-1, eps=1e-8)
        sim = E @ E.T
        eye = torch.eye(R, device=device, dtype=torch.bool)
        sim = sim.masked_fill(eye, 0.0)
        L_div = F.relu(sim - self.config.div_threshold).pow(2).mean()

        loss = nll + self._lambda_L1 * L1 + self._lambda_div * L_div

        with torch.no_grad():
            acc = (out["pi"].argmax(-1) == labels).float().mean().item()
            stats = {
                "nll": nll.item(), "L1": L1.item(), "L_div": L_div.item(),
                "loss": loss.item(), "acc": acc,
            }
        return loss, stats

    # ==================================================================
    # Pruning support
    # ==================================================================

    def set_active_rules(self, active_indices: list[int]) -> None:
        self._active_rule_mask.zero_()
        if active_indices:
            idx = torch.as_tensor(active_indices, dtype=torch.long,
                                  device=self._active_rule_mask.device)
            self._active_rule_mask[idx] = True

    def delete_rule(self, idx: int) -> None:
        self.rules.delete_rule(idx)
        self.selector.delete_row(idx)
        self.mode_prior.delete_column(idx)
        keep = [i for i in range(self._active_rule_mask.shape[0]) if i != idx]
        self.register_buffer("_active_rule_mask",
                             self._active_rule_mask[keep].clone())
        keep_lambda = [i for i in range(self.lambda_rule_raw.shape[0]) if i != idx]
        self.lambda_rule_raw = nn.Parameter(self.lambda_rule_raw.data[keep_lambda])

    def shrink_to(self, keep_indices: list[int]) -> None:
        # Rebuild RuleBank
        old_rules = list(self.rules.rules)
        self.rules.rules = nn.ModuleList([old_rules[i] for i in keep_indices])
        self.rules.R = len(keep_indices)

        # Shrink selector
        old_w = self.selector.w_alpha.data
        old_b = self.selector.b_alpha.data
        self.selector.w_alpha = nn.Parameter(
            torch.stack([old_w[i] for i in keep_indices], dim=0))
        self.selector.b_alpha = nn.Parameter(
            torch.stack([old_b[i] for i in keep_indices], dim=0))
        self.selector.R = len(keep_indices)

        # Shrink mode prior
        old_P = self.mode_prior.P.data
        self.mode_prior.P = nn.Parameter(
            torch.stack([old_P[:, i] for i in keep_indices], dim=1))
        self.mode_prior.R = len(keep_indices)

        # Shrink active mask
        self.register_buffer("_active_rule_mask",
                             self._active_rule_mask[keep_indices].clone())

        # Shrink lambda_rule_raw
        self.lambda_rule_raw = nn.Parameter(self.lambda_rule_raw.data[keep_indices])

        # Shrink seed anchor mask and update l1_mask in RuleBank
        self.rules.seed_anchor_mask = self.rules.seed_anchor_mask[keep_indices]
        self.rules.l1_mask = (~self.rules.seed_anchor_mask).float()
