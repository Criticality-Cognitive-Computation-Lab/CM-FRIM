"""
Variant A+B: TF-Both — Transformer 规则 + Transformer 上下文.

保留: PredicateBank, ModeUpdater.
替代: RuleBank → TFEncoder (谓词语义 → Q), ContextLSTM → TransformerContextEncoder.
不使用 RuleBank、fuzzy-OR、softmax router。与 TF-RuleBank 一致的黑盒规则管线。
"""

import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class TFBothModel(nn.Module):
    """TF-Both: PredicateBank + TransformerContext + TFEncoder → Q."""

    def __init__(self, config, feature_map, directions, d_x,
                 predicate_groups=None, is_action_mask=None, is_state_mask=None):
        super().__init__()
        self.config = config
        from part3_model.predicates import PredicateBank
        from part3_model.context import GatedModeUpdater
        from part5_exp.baselines.tf_rulebank import TFEncoder
        from part5_exp.baselines.tf_context import TransformerContextEncoder
        n_action = is_action_mask.sum().item() if is_action_mask is not None else 9
        self.predicates = PredicateBank(
            K=config.K, d_x=d_x, H=config.H, M=config.M, d_s=config.d_s,
            feature_map=feature_map, directions=directions,
            predicate_groups=predicate_groups, K_action=n_action,
            c_mod_max=config.c_mod_max, tau_mod_max=config.tau_mod_max,
            tau_min=config.tau_min, tau_max=config.tau_max,
            alpha_res_max=config.alpha_res_max, alpha_res_init=config.alpha_res_init)
        self.lstm = TransformerContextEncoder(
            d_s=config.d_s, d_model=config.H, window_size=64)
        self.mode_updater = GatedModeUpdater(H=config.H, M=config.M, b_kappa_init=-2.0)
        self.encoder = TFEncoder(K=config.K, H=config.H)
        self.lambda_lapse = config.lambda_lapse
        self._gamma = config.gamma_start
        self._h_cache = None; self._c_cache = None
        self.register_buffer("_active_rule_mask", torch.ones(config.R, dtype=torch.bool))
        self.rules = type('obj', (object,), {'R': config.R})()

    def reset_context(self):
        self._h_cache = None; self._c_cache = None
        self.lstm.reset()
        self.mode_updater.reset()

    def detach_context(self):
        if self._h_cache is not None: self._h_cache = self._h_cache.detach()
        if self._c_cache is not None: self._c_cache = self._c_cache.detach()
        self.lstm.detach_buffer()
        self.mode_updater.detach_cache()

    def set_aggregation(self, mode): pass
    def set_active_rules(self, indices): pass
    def set_lapse(self, lapse): self.lambda_lapse = lapse

    def forward(self, s_t, f_t, legal_t, p_t=None, x_t=None, return_pruning_tensors=False):
        B = s_t.shape[0]; dev = s_t.device
        if x_t is None: x_t = self._build_x_t(s_t, f_t, legal_t)

        h_t, c_t = self.lstm(s_t, h_prev=self._h_cache, c_prev=self._c_cache)
        self._h_cache = h_t; self._c_cache = c_t
        m_t, kappa_t = self.mode_updater(h_t)

        pred_out = self.predicates(x_t, h_t=h_t, m_t=m_t, gamma=self._gamma)
        mu = pred_out["mu"]  # (B, K, 4)

        _, Q = self.encoder(mu, h_t)  # (B, 4)
        pi_rule = F.softmax(Q / self.config.T_pi, dim=-1)
        pi = (1.0 - self.lambda_lapse) * pi_rule + self.lambda_lapse / 4.0

        out = {"pi": pi, "Q": Q, "pi_rule": pi_rule, "h_t": h_t, "m_t": m_t, "kappa_t": kappa_t}
        if return_pruning_tensors:
            out["S"] = pi_rule; out["p"] = torch.zeros(B, 1, 4, device=dev)
        return out

    def _build_x_t(self, s_t, f_t, legal_t):
        B, dev = s_t.shape[0], s_t.device
        A = f_t.shape[1]
        eye = torch.eye(A, device=dev).unsqueeze(0).expand(B, -1, -1)
        return torch.cat([s_t.unsqueeze(1).expand(-1, A, -1), f_t, eye, legal_t.unsqueeze(-1)], dim=-1)

    @staticmethod
    def build_x_t_batch(s_seq, f_seq, l_seq):
        B, T, dev = s_seq.shape[0], s_seq.shape[1], s_seq.device
        A = f_seq.shape[2]
        eye = torch.eye(A, device=dev).view(1, 1, A, A).expand(B, T, -1, -1)
        return torch.cat([s_seq.unsqueeze(2).expand(-1, -1, A, -1), f_seq, eye, l_seq.unsqueeze(-1)], dim=-1)


def train_tf_both(data_dir, output_dir, device, epochs=80, seq_length=64):
    from part5_exp.baselines._train_utils import train_tbptt_baseline

    def _make_model(config, fm, dr, is_act, is_state, d_x):
        return TFBothModel(config, feature_map=fm, directions=dr, d_x=d_x,
                           is_action_mask=is_act, is_state_mask=is_state)

    return train_tbptt_baseline(
        model_factory=_make_model,
        data_dir=data_dir, output_dir=output_dir, device=device,
        epochs=epochs, seq_length=seq_length,
        model_name="TF-Both", model_filename="tf_both.pt",
        build_x_batch_fn=TFBothModel.build_x_t_batch,
    )
