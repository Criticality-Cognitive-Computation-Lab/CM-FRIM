"""
Weighted Mixture CM-FRIM: replaces noisy-OR aggregation with normalized
rule-weight mixing.  All other components (predicates, rules, context,
regularization) are identical to the standard CM-FRIM.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from part3_model.model import CMFRIM


class WeightedMixtureCMFRIM(CMFRIM):
    """CM-FRIM variant with normalized weighted-mixture rule aggregation.

    Instead of noisy-OR S = 1 - prod(1-p), this model uses:

        u_{t,r}   = m_r * lambda_r * alpha_{t,r} * g^{state}_{t,r}
        omega_{t,r} = u_{t,r} / (sum_j u_{t,j} + epsilon)
        S^{Mix}_{t,a} = sum_r omega_{t,r} * A^{act}_{t,r}(a)

    The weighted mixture expresses normalized rule competition: increasing
    one rule's relative weight reduces the mixture proportion of others.
    Noisy-OR expresses non-competitive evidence accumulation.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _forward_weighted_mixture(
        self, rule_out: dict, mu: torch.Tensor,
        h_t: torch.Tensor, m_t: torch.Tensor,
        kappa_t: torch.Tensor, pred_out: dict,
        z_soft: torch.Tensor, z_hard: torch.Tensor,
        return_pruning_tensors: bool,
    ) -> dict:
        """Weighted-mixture aggregation path.

        Rule availability and reliability are computed identically to
        noisy-OR.  The difference is in how per-rule action evidence is
        combined: normalized weights instead of independent probabilistic
        accumulation.
        """
        device = h_t.device
        B = h_t.shape[0]

        A_act = rule_out["A_act"]  # (B, R, 4)
        g_state = torch.exp(rule_out["log_g_state"])  # (B, R)

        # Rule availability (identical to noisy-OR)
        fast_logits = h_t @ self.selector.w_alpha.T + self.selector.b_alpha
        mode_logits = m_t @ self.mode_prior.P

        if self._ablation_mode == "no_slow":
            alpha = torch.sigmoid(fast_logits)
        elif self._ablation_mode == "no_fast":
            alpha = torch.sigmoid(mode_logits)
        elif self._ablation_mode == "no_both":
            alpha = torch.full((B, fast_logits.shape[1]), 0.5,
                               device=device, dtype=fast_logits.dtype)
        elif self._ablation_mode == "mean_alpha":
            mean_a = self._mean_alpha.to(device) if self._mean_alpha is not None \
                     else torch.full((fast_logits.shape[1],), 0.5, device=device)
            alpha = mean_a.unsqueeze(0).expand(B, -1)
        else:
            alpha = torch.sigmoid(fast_logits + mode_logits)

        # Rule reliability (identical)
        lambda_rule = torch.sigmoid(self.lambda_rule_raw)  # (R,)

        # Active rule mask
        active = self._active_rule_mask.to(device)
        R_dim = self.rules.R

        # R=0 fallback
        if active.sum() == 0:
            return {
                "pi": torch.full((B, 4), 0.25, device=device),
                "Q": torch.zeros(B, 4, device=device),
                "mu": mu,
                "A_act": torch.zeros(B, R_dim, 4, device=device),
                "log_g_state": rule_out["log_g_state"],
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

        # Has-action mask (from rule_out)
        has_action_hard = rule_out.get("has_action_hard",
                                        torch.ones(R_dim, device=device))
        has_action_ste = rule_out.get("has_action_ste",
                                       torch.ones(R_dim, device=device))

        # ---- Weighted-mixture computation ----
        # u_{t,r} = m_r * lambda_r * alpha_{t,r} * g^{state}_{t,r}
        u = (has_action_ste.view(1, -1)
             * lambda_rule.view(1, -1)
             * alpha
             * g_state)  # (B, R)

        u = u * active.view(1, -1).float()
        u = u.clamp_min(1e-8)

        # omega_{t,r} = u_{t,r} / sum_j u_{t,j}
        omega = u / (u.sum(dim=-1, keepdim=True) + 1e-8)  # (B, R)

        # S^{Mix}_{t,a} = sum_r omega_{t,r} * A^{act}_{t,r}(a)
        S = (omega.unsqueeze(-1) * A_act).sum(dim=1)  # (B, 4)
        S = S.clamp(self.or_eps, 1.0 - self.or_eps)

        # Scoring (identical to noisy-OR)
        s_Q = self._get_s_Q()
        logit_S = torch.logit(S, eps=self.or_eps)
        centered_logit = logit_S - logit_S.mean(dim=-1, keepdim=True)
        Q = s_Q * centered_logit

        # Policy (identical)
        pi_rule = F.softmax(Q / self.config.T_pi, dim=-1)
        pi = (1.0 - self.lambda_lapse) * pi_rule + self.lambda_lapse / 4.0

        # Support for L_div
        support = g_state.unsqueeze(-1) * A_act  # (B, R, 4)

        # p for compatibility (treat omega * A_act as per-rule contribution)
        p = omega.unsqueeze(-1) * A_act  # (B, R, 4)

        result = {
            "pi": pi, "Q": Q, "pi_rule": pi_rule,
            "mu": mu,
            "A_act": A_act, "log_g_state": rule_out["log_g_state"],
            "alpha": alpha, "lambda_rule": lambda_rule,
            "p": p, "S": S,
            "g_state": g_state,
            "support": support,
            "omega": omega,
            "z_soft": z_soft, "z_hard": z_hard,
            "h_t": h_t, "m_t": m_t, "kappa_t": kappa_t,
            "c_k": pred_out["c_k"], "tau_k": pred_out["tau_k"],
        }

        if return_pruning_tensors:
            result["delta"] = p  # marginal contribution in mixture = p itself
            result["log_no_fire_all"] = torch.zeros(B, R_dim, 4, device=device)

        return result

    def forward(self, s_t, f_t, legal_t, p_t=None, x_t=None,
                return_pruning_tensors=False):
        # Reuse CM-FRIM forward but swap aggregation at the final step
        if x_t is None:
            x_t = self._build_x_t(s_t, f_t, legal_t)

        h_t, c_t = self.lstm(s_t, h_prev=self._h_cache, c_prev=self._c_cache)
        self._h_cache = h_t
        self._c_cache = c_t
        m_t, kappa_t = self.mode_updater(h_t)

        gamma_val = self._gamma if self._override_gamma is None else self._override_gamma
        pred_out = self.predicates(x_t, h_t=h_t, m_t=m_t, gamma=gamma_val,
                                   no_residual=self._override_no_residual)
        mu = pred_out["mu"]

        rule_out = self.rules(mu,
                              tau_gate=self.config.tau_gate,
                              tau_polarity=self.config.tau_polarity,
                              rho_gate_margin=self._rho_gate_margin,
                              training=self.training)
        z_soft = rule_out["z_soft"]
        z_hard = rule_out["z_hard"]

        return self._forward_weighted_mixture(
            rule_out, mu, h_t, m_t, kappa_t, pred_out,
            z_soft, z_hard, return_pruning_tensors)
