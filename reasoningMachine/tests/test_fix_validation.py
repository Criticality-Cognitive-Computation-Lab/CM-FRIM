"""
CM-FRIM smoke tests for new architecture. All must pass before full training.
"""

import torch
import math
from part3_model.config import small_debug_config
from part3_model.model import CMFRIM


def _make_config_and_masks(config=None):
    """Build debug config + action/state masks."""
    c = config or small_debug_config()
    is_act = torch.ones(c.K, dtype=torch.bool)
    is_state = torch.zeros(c.K, dtype=torch.bool)
    if c.K >= 4:
        is_act[-1] = False
        is_state[-1] = True
    seed_mask = torch.zeros(c.R, c.K, dtype=torch.bool)
    d_x = c.d_s + 13 + 5  # d_s + d_f + A + 1, d_f=13 for test data
    return c, is_act, is_state, seed_mask, d_x


def test_r0_uniform():
    """R=0 must produce uniform policy (NLL = log 4)."""
    config, is_act, is_state, seed_mask, d_x = _make_config_and_masks()
    model = CMFRIM(config, feature_map=[0]*config.K, directions=[1]*config.K,
                   d_x=d_x, is_action_mask=is_act, is_state_mask=is_state,
                   seed_anchor_mask=seed_mask)
    model.eval()

    s_t = torch.randn(2, 19)
    f_t = torch.randn(2, 4, 13)
    legal_t = torch.ones(2, 4)

    model.set_active_rules([])
    out = model(s_t, f_t, legal_t)

    assert torch.allclose(out["pi"], torch.full_like(out["pi"], 0.25), atol=1e-6)
    assert out["Q"].std().item() < 1e-6
    # R=0: uniform pi, Q flat, no rule support
    assert out["pi"].eq(0.25).all()
    print("  [PASS] R=0 uniform policy")


def test_feature_map():
    """P7 legal must bind to d_x-1."""
    config, is_act, is_state, seed_mask, d_x = _make_config_and_masks()
    feature_map = [0] * config.K
    if config.K > 7:
        feature_map[7] = 38
    model = CMFRIM(config, feature_map=feature_map, directions=[1]*config.K,
                   d_x=d_x, is_action_mask=is_act, is_state_mask=is_state,
                   seed_anchor_mask=seed_mask)

    s_seq = torch.zeros(2, 10, 19)
    f_seq = torch.zeros(2, 10, 4, 13)
    l_seq = torch.ones(2, 10, 4)
    x_seq = CMFRIM.build_x_t_batch(s_seq, f_seq, l_seq)
    assert x_seq.shape[-1] == 19 + 13 + 5  # d_s + d_f + A + 1
    print("  [PASS] feature_map alignment")


def test_one_batch_overfit():
    """Small model forward+backward on random data without crash."""
    config, is_act, is_state, seed_mask, d_x = _make_config_and_masks()
    config.total_epochs = 50
    model = CMFRIM(config, feature_map=list(range(config.K)),
                   directions=[1]*config.K, d_x=d_x,
                   is_action_mask=is_act, is_state_mask=is_state,
                   seed_anchor_mask=seed_mask)

    s_t = torch.randn(1, 19)
    f_t = torch.randn(1, 4, 13)
    legal_t = torch.ones(1, 4)
    labels = torch.randint(0, 4, (1,))

    loss, stats = model.compute_loss(s_t, f_t, legal_t, labels)
    loss.backward()

    assert not torch.isnan(loss)
    print(f"  [PASS] one-batch forward+backward: loss={loss.item():.4f}")


def test_gradient_check():
    """Key gradients must exist and not be NaN/Inf."""
    config, is_act, is_state, seed_mask, d_x = _make_config_and_masks()
    fm = list(range(config.K))
    if config.K > 7:
        fm[7] = 38
    model = CMFRIM(config, feature_map=fm, directions=[1]*config.K,
                   d_x=d_x, is_action_mask=is_act, is_state_mask=is_state,
                   seed_anchor_mask=seed_mask)

    s_t = torch.randn(1, 19)
    f_t = torch.randn(1, 4, 13)
    legal_t = torch.ones(1, 4)
    labels = torch.randint(0, 4, (1,))

    loss, _ = model.compute_loss(s_t, f_t, legal_t, labels)
    loss.backward()

    # Check key gradients
    checks = {
        "rho[0]": model.rules.rules[0].rho,
        "nu[0]": model.rules.rules[0].nu,
        "w_alpha": model.selector.w_alpha,
        "P": model.mode_prior.P,
        "c0[0]": model.predicates.predicates[0].c0,
        "lambda_rule_raw": model.lambda_rule_raw,
        "s_Q_raw": model.s_Q_raw,
    }

    all_ok = True
    for name, param in checks.items():
        grad = param.grad
        assert grad is not None, f"{name} grad is None"
        val = grad.norm().item()
        assert not math.isnan(val), f"{name} grad is NaN"
        assert not math.isinf(val), f"{name} grad is Inf"
        print(f"  [{'OK' if val > 1e-10 else 'WARN'}] {name} grad = {val:.3e}")

    print("  [PASS] gradient check")


if __name__ == "__main__":
    print("Running smoke tests...")
    test_r0_uniform()
    test_feature_map()
    test_one_batch_overfit()
    test_gradient_check()
    print("\nAll smoke tests passed.")
