"""
MLP-Predicate baseline: small MLP per predicate replacing fixed single-feature binding.
"""

import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from part3_model.model import CMFRIM

FEATURE_GROUPS = [
    [20, 0, 5], [20, 0], [21, 3, 5], [22, 7, 6], [23, 10, 6],
    [29, 20, 0], [30, 7, 22], [36], [28, 15],
    [0, 1, 9], [0, 9], [3, 11], [7, 12], [10, 13], [15, 28], [16, 34, 36],
]


class MLPPredicate(nn.Module):
    """Per-predicate MLP with FiLM (Feature-wise Linear Modulation) by context.

    Architecture (matching CM-FRIM's separation of features and context):
        features ─→ Linear ─→ hidden ──┬──→ Linear ─→ sigmoid ─→ μ
                                       │
        [h_t, m_t] ─→ film_gamma ─→ γ │   (tanh-bounded scale)
        [h_t, m_t] ─→ film_beta  ─→ β │   (zero-init shift)
                                       │
                  hidden_mod = hidden + gamma · (γ ⊙ hidden + β)

    gamma = 0 → hidden_mod = hidden (pure feature detector, no context).
    gamma = 1 → context modulates hidden activations via learned FiLM params.

    Head weight/bias and both FiLM projections are zero-initialised, so at
    initialisation μ ≈ σ(0) ≈ 0.5 for all actions.
    """

    def __init__(self, feature_indices, H, M, hidden=8):
        super().__init__()
        self.feature_indices = feature_indices
        n_in = len(feature_indices)

        # Feature pathway
        self.base = nn.Linear(n_in, hidden)          # features → hidden
        self.head = nn.Linear(hidden, 1)              # hidden → logit

        # FiLM context modulators
        ctx_dim = H + M
        self.film_gamma = nn.Linear(ctx_dim, hidden)  # per-neuron gain
        self.film_beta  = nn.Linear(ctx_dim, hidden)  # per-neuron bias

        # Zero-init: at start, context contributes nothing, μ ≈ 0.5
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.zeros_(self.film_gamma.bias)
        nn.init.zeros_(self.film_beta.weight)
        nn.init.zeros_(self.film_beta.bias)

    def forward(self, x_t, h_t, m_t, gamma=1.0):
        B, A, _ = x_t.shape

        feats = x_t[:, :, self.feature_indices]              # (B, A, n_in)
        h = torch.relu(self.base(feats))                     # (B, A, hidden)

        # Context → per-neuron scale / shift
        ctx = torch.cat([h_t, m_t], dim=-1)                  # (B, H+M)
        film_g = torch.tanh(self.film_gamma(ctx)).unsqueeze(1)  # (B, 1, hidden)
        film_b = self.film_beta(ctx).unsqueeze(1)                # (B, 1, hidden)

        # FiLM: context modulates hidden representation
        h_mod = h + gamma * (film_g * h + film_b)            # (B, A, hidden)

        return torch.sigmoid(self.head(h_mod).squeeze(-1))   # (B, A)


class MLPPredicateBank(nn.Module):
    def __init__(self, d_x, H, M, hidden=8):
        super().__init__()
        self.predicates = nn.ModuleList([MLPPredicate(FEATURE_GROUPS[i], H, M, hidden) for i in range(len(FEATURE_GROUPS))])
        self.K = len(FEATURE_GROUPS)

    def forward(self, x_t, h_t, m_t, gamma=1.0):
        mu = torch.stack([p(x_t, h_t, m_t, gamma=gamma) for p in self.predicates], dim=1)
        return {"mu": mu, "c_k": None, "tau_k": None}


class MLPPredicateCMFRIM(CMFRIM):
    def __init__(self, config, feature_map=None, directions=None, d_x=39,
                 predicate_groups=None, is_action_mask=None, is_state_mask=None, seed_anchor_mask=None):
        super().__init__(config, feature_map=feature_map or [], directions=directions or [],
                         d_x=d_x, predicate_groups=predicate_groups,
                         is_action_mask=is_action_mask, is_state_mask=is_state_mask,
                         seed_anchor_mask=seed_anchor_mask)
        dev = next(self.parameters()).device
        self.predicates = MLPPredicateBank(d_x, config.H, config.M).to(dev)

    def forward(self, s_t, f_t, legal_t, p_t=None, x_t=None):
        if x_t is None: x_t = self._build_x_t(s_t, f_t, legal_t)
        h_t, c_t = self.lstm(s_t, h_prev=self._h_cache, c_prev=self._c_cache)
        self._h_cache = h_t; self._c_cache = c_t
        m_t, kappa_t = self.mode_updater(h_t)
        pred_out = self.predicates(x_t, h_t, m_t, gamma=self._gamma)
        mu = pred_out["mu"]
        rule_out = self.rules(mu, tau_gate=self.config.tau_gate,
                              tau_polarity=self.config.tau_polarity,
                              rho_gate_margin=self._rho_gate_margin, training=self.training)
        z_soft = rule_out['z_soft']; z_hard = rule_out['z_hard']
        return self._forward_fuzzy_or(rule_out, mu, h_t, m_t, kappa_t, pred_out, z_soft, z_hard, return_pruning_tensors=False)


def train_mlp_predicate(data_dir, output_dir, device, epochs=80, seq_length=64):
    from part5_exp.baselines._train_utils import train_tbptt_baseline
    from part3_model.rules import initialize_seed_rules

    def _make_model(config, fm, dr, is_act, is_state, d_x):
        seed_mask = torch.zeros(config.R, config.K, dtype=torch.bool)
        model = MLPPredicateCMFRIM(config, feature_map=fm, directions=dr, d_x=d_x,
                                    is_action_mask=is_act, is_state_mask=is_state,
                                    seed_anchor_mask=seed_mask)
        rng = torch.Generator(device='cpu').manual_seed(config.seed)
        initialize_seed_rules(model.rules, model.rules.seed_anchor_mask, rng)
        model.rules.l1_mask = (~model.rules.seed_anchor_mask).float()
        return model

    return train_tbptt_baseline(
        model_factory=_make_model,
        data_dir=data_dir, output_dir=output_dir, device=device,
        epochs=epochs, seq_length=seq_length,
        model_name="MLP-Pred", model_filename="mlp_predicate.pt",
        build_x_batch_fn=CMFRIM.build_x_t_batch,
    )
