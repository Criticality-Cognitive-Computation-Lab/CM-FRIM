"""
Variant B: TF-Context — Transformer 上下文编码器替代 ContextLSTM.

CM-FRIM 架构，保留谓词检测器、RuleBank、模式更新器、路由器。
ContextLSTM → causal Transformer 上下文编码器 (sliding window K=64).
"""

import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from part3_model.model import CMFRIM


class TransformerContextEncoder(nn.Module):
    """Causal Transformer replacing ContextLSTM, with sliding window buffer."""

    def __init__(self, d_s=19, d_model=128, nhead=4, n_layers=2,
                 window_size=64, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.window_size = window_size
        self.state_proj = nn.Linear(d_s, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, window_size, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256,
            batch_first=True, dropout=dropout)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self._buffer = None

    def reset(self): self._buffer = None
    def detach_buffer(self):
        if self._buffer is not None: self._buffer = self._buffer.detach()

    def forward(self, s_t, h_prev=None, c_prev=None):
        B = s_t.shape[0]
        if self._buffer is None or self._buffer.shape[0] != B:
            self._buffer = torch.zeros(B, 0, self.d_model, device=s_t.device)
        tok = self.state_proj(s_t).unsqueeze(1)
        self._buffer = torch.cat([self._buffer, tok], dim=1)
        if self._buffer.shape[1] > self.window_size:
            self._buffer = self._buffer[:, -self.window_size:, :]
        L = self._buffer.shape[1]
        x = self._buffer + self.pos_embed[:, :L, :]
        mask = torch.triu(torch.ones(L, L, device=s_t.device, dtype=torch.bool), diagonal=1)
        out = self.transformer(x, mask=mask)
        h_t = out[:, -1, :]
        return h_t, h_t


class TFContextCMFRIM(CMFRIM):
    """CM-FRIM with TransformerContextEncoder replacing ContextLSTM.

    Preserves PredicateBank, RuleBank (STE gate), ModeUpdater, and
    fuzzy-OR aggregation.  Only the context encoder is replaced.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        dev = next(self.parameters()).device
        self.lstm = TransformerContextEncoder(
            d_s=self.config.d_s, d_model=self.config.H, window_size=64).to(dev)

    def reset_context(self) -> None:
        """Clear both CM-FRIM state caches and Transformer sliding-window buffer."""
        super().reset_context()
        self.lstm.reset()

    def detach_context(self) -> None:
        """Detach TBPTT state: CM-FRIM caches + Transformer buffer."""
        super().detach_context()
        self.lstm.detach_buffer()


def train_tf_context(data_dir, output_dir, device, epochs=80, seq_length=64):
    from part5_exp.baselines._train_utils import train_tbptt_baseline
    from part3_model.rules import initialize_seed_rules

    def _make_model(config, fm, dr, is_act, is_state, d_x):
        seed_mask = torch.zeros(config.R, config.K, dtype=torch.bool)
        model = TFContextCMFRIM(config, feature_map=fm, directions=dr, d_x=d_x,
                                is_action_mask=is_act, is_state_mask=is_state,
                                seed_anchor_mask=seed_mask)
        rng = torch.Generator(device='cpu').manual_seed(config.seed)
        initialize_seed_rules(model.rules, seed_mask, rng)
        model.rules.l1_mask = (~seed_mask).float()
        return model

    return train_tbptt_baseline(
        model_factory=_make_model,
        data_dir=data_dir, output_dir=output_dir, device=device,
        epochs=epochs, seq_length=seq_length,
        model_name="TF-Context", model_filename="tf_context.pt",
        build_x_batch_fn=CMFRIM.build_x_t_batch,
    )
