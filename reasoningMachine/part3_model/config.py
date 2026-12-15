"""
CM-FRIM model configuration — fuzzy-OR architecture.

Reference:
    ArticleWriting/补充说明2-架构与训练方案.md — full architecture specification
"""

from dataclasses import dataclass
import json


@dataclass
class CMFRIMConfig:
    # =========================================================================
    # Dimensions (d_a, d_x inferred from data at runtime)
    # =========================================================================
    d_s: int = 19           # state feature dimension
    A: int = 4              # number of actions {UP, DOWN, LEFT, RIGHT}

    # =========================================================================
    # Predicates and modes
    # =========================================================================
    K: int = 16             # number of atomic fuzzy predicates
    M: int = 5              # number of policy modes

    # =========================================================================
    # Rules
    # =========================================================================
    R: int = 128            # number of rule templates

    # =========================================================================
    # LSTM
    # =========================================================================
    H: int = 128            # LSTM hidden dimension
    num_lstm_layers: int = 1

    # =========================================================================
    # STE gate temperatures
    # =========================================================================
    tau_gate: float = 1.0               # inclusion gate temperature
    tau_polarity: float = 1.0           # polarity gate temperature
    rho_gate_margin: float = 0.25               # inclusion dead-zone threshold (final)
    rho_gate_margin_start: float = 0.0          # dead-zone start value (warmup)
    rho_gate_margin_warmup_start_frac: float = 0.0    # epoch frac: margin=0 until
    rho_gate_margin_warmup_end_frac: float = 0.25      # epoch frac: margin reaches 0.25

    # =========================================================================
    # Linear annealing (gamma): context modulation strength
    # =========================================================================
    gamma_start: float = 0.05
    gamma_end: float = 1.0
    anneal_frac: float = 0.6        # linear over first 60% of epochs

    # =========================================================================
    # Modulation magnitude constraints
    # =========================================================================
    c_mod_max: float = 0.30         # threshold modulation cap (was 0.15)
    tau_mod_max: float = 0.80       # width modulation cap (was 0.5)

    # =========================================================================
    # Bounded tau
    # =========================================================================
    tau_min: float = 0.05           # minimum fuzzy width
    tau_max: float = 5.0            # maximum fuzzy width

    # =========================================================================
    # Residual MLP
    # =========================================================================
    alpha_res_max: float = 0.25     # upper bound for alpha_res
    alpha_res_init: float = 0.10    # initial alpha_res value

    # =========================================================================
    # Fuzzy-OR aggregation
    # =========================================================================
    aggregation: str = "fuzzy_or"   # "fuzzy_or" (default) or "router" (ablation)
    c_support: float = 0.5          # global support scale
    or_eps: float = 1e-4            # epsilon for noisy-OR numerical safety

    # =========================================================================
    # Rule availability & reliability
    # =========================================================================
    lambda_rule_init: float = 0.2           # initial lambda_r reliability (before sigmoid)
    w_alpha_init_std: float = 1e-3          # small init for rule-availability weights

    # =========================================================================
    # L1 predicate sparsity regularisation (masked + adaptive)
    # =========================================================================
    lambda_L1: float = 0.01             # L1 ceiling (base schedule endpoint)
    lambda_L1_start_frac: float = 0.075   # L1 starts at 7.5% of total epochs
    lambda_L1_end_frac: float = 0.375      # L1 reaches max at 37.5% of total epochs
    lambda_L1_warmup_frac: float = 0.0625  # first 6.25% epochs lambda_L1 = 0
    target_total_preds: float = 4.0     # adaptive L1 target (avg predicates/rule)
    k_l1: float = 0.5                   # adaptive L1 adjustment rate

    # =========================================================================
    # Rule diversity regularisation (L_div)
    # =========================================================================
    lambda_div: float = 0.01            # initial value
    lambda_div_max: float = 0.1         # EMA calibration ceiling
    div_threshold: float = 0.8          # cosine similarity threshold
    div_target_ratio: float = 0.075     # target: lambda_div * L_div ~= 7.5% of NLL
    div_ema_beta: float = 0.9           # EMA decay rate
    div_update_rate: float = 0.2        # lambda_div smoothing update rate
    div_calibrate_every: int = 5        # calibrate every N epochs

    # =========================================================================
    # Global lapse rate
    # =========================================================================
    lambda_lapse: float = 0.15          # fixed during training
    lambda_lapse_max: float = 0.30      # grid-search ceiling

    # =========================================================================
    # Scoring scale (bounded sigmoid parameterisation)
    # =========================================================================
    s_Q_raw_init: float = -2.3026       # -> s_Q = 1.0

    # =========================================================================
    # Training
    # =========================================================================
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 64
    seq_length: int = 64
    total_epochs: int = 80
    early_stopping_patience: int = 10
    val_every_n_epochs: int = 3
    val_subset_ratio: float = 0.3
    grad_clip_norm: float = 1.0

    # =========================================================================
    # Action
    # =========================================================================
    T_pi: float = 1.0                   # action softmax temperature (fixed)

    # =========================================================================
    # Numerical safety
    # =========================================================================
    epsilon: float = 1e-8
    log_clamp: float = 10.0
    z_clamp: float = 10.0

    # =========================================================================
    # Miscellaneous
    # =========================================================================
    seed: int = 42
    device: str = "cuda"

    # =========================================================================
    # Post-init validation
    # =========================================================================
    def __post_init__(self):
        """Validate parameter ranges."""
        assert self.K >= 1
        assert self.R >= 1
        assert self.M >= 1
        assert self.H >= 1
        assert 0.0 <= self.gamma_start < self.gamma_end <= 1.0
        assert self.rho_gate_margin >= 0.0
        assert self.lambda_L1 >= 0.0
        assert self.lambda_div_max >= 0.0
        assert self.lambda_lapse_max >= 0.0
        assert 0.0 < self.tau_min < self.tau_max
        assert 0.0 < self.alpha_res_init <= self.alpha_res_max
        assert self.aggregation in ("fuzzy_or", "router")
        assert 0.0 < self.c_support <= 1.0
        assert 0.0 < self.or_eps < 0.1

    def to_dict(self) -> dict:
        """Export to JSON-serialisable dict."""
        d = {}
        for k, v in self.__dict__.items():
            d[k] = list(v) if isinstance(v, tuple) else v
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CMFRIMConfig":
        """Restore from dict (checkpoint loading). Only matching fields are used."""
        fields = cls.__dataclass_fields__
        filtered = {}
        for k, v in d.items():
            if k in fields:
                if isinstance(fields[k].default, tuple) and isinstance(v, list):
                    filtered[k] = tuple(v)
                else:
                    filtered[k] = v
        return cls(**filtered)

    def save(self, path: str):
        """Save config to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "CMFRIMConfig":
        """Load config from JSON file."""
        with open(path) as f:
            return cls.from_dict(json.load(f))


def production_config() -> CMFRIMConfig:
    """Production training config (default values)."""
    return CMFRIMConfig()


def small_debug_config() -> CMFRIMConfig:
    """Small-scale debug config for CPU quick validation."""
    return CMFRIMConfig(
        K=4, R=8, H=32, M=3,
        total_epochs=5, batch_size=64,
    )
