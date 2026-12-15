"""
CM-FRIM smoke tests.

Verifies:
    1. Model construction
    2. Forward pass shapes + value ranges
    3. Loss computation + backward pass
    4. legal is NOT hard-masked
    5. TBPTT: LSTM/m_t state propagation across steps, inter-sequence reset
    6. detach_context graph detachment
"""

import torch
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _make_debug_config():
    from part3_model.config import small_debug_config
    return small_debug_config()


def _make_feature_info(config):
    """Create feature_map, directions, and masks for the debug config (K=4).

    Feature index ranges for x_t = concat[s_t(19), f_t(13), e_a(4), legal(1)] = 37-dim:
      - State features:  [0, 18]   (d_s=19)
      - Action features: [19, 31]  (d_f=13)
      - One-hot action:  [32, 35]  (A=4)
      - Legal:           36        (1)
    Action predicates must bind to indices >= d_s; state preds to < d_s.
    """
    d_s = 19
    fm = [20, 21, 0, 3]                              # P0,P1=action feat, P2,P3=state feat
    dr = [+1, -1, +1, +1]                             # directions per predicate
    is_act = torch.tensor([True, True, False, False])  # 2 action, 2 state predicates
    is_state = torch.tensor([False, False, True, True])
    seed_mask = torch.zeros(config.R, config.K, dtype=torch.bool)
    return fm, dr, is_act, is_state, seed_mask


def _make_batch(config, batch=4):
    return {
        "s_t": torch.randn(batch, config.d_s),
        "f_t": torch.randn(batch, 4, 13),  # d_f from data, not config
        "legal_t": torch.ones(batch, 4),
        "p_t": torch.zeros(batch, 4),
    }


def test_model_build():
    """Model builds successfully, parameters are countable."""
    from part3_model.model import CMFRIM
    config = _make_debug_config()
    fm, dr, is_act, is_state, seed_mask = _make_feature_info(config)
    model = CMFRIM(config, feature_map=fm, directions=dr, d_x=37,
                   is_action_mask=is_act, is_state_mask=is_state,
                   seed_anchor_mask=seed_mask)
    n = sum(p.numel() for p in model.parameters())
    assert n > 0
    print(f"  [OK] Model built: {n:,} params  K={config.K} R={config.R} H={config.H}")


def test_forward_shapes():
    """Forward pass output shapes are correct."""
    from part3_model.model import CMFRIM
    config = _make_debug_config()
    fm, dr, is_act, is_state, seed_mask = _make_feature_info(config)
    model = CMFRIM(config, feature_map=fm, directions=dr, d_x=37,
                   is_action_mask=is_act, is_state_mask=is_state,
                   seed_anchor_mask=seed_mask)
    batch = 4
    out = model.forward(**_make_batch(config, batch))

    assert out["pi"].shape == (batch, 4), f"pi: {out['pi'].shape}"
    assert out["mu"].shape == (batch, config.K, 4)
    assert out["h_t"].shape == (batch, config.H)
    assert out["m_t"].shape == (batch, config.M)
    assert out["kappa_t"].shape == (batch, 1)
    # fuzzy-OR path keys
    assert "A_act" in out or "e_act" in out, "Missing rule activation key"
    assert "alpha" in out, "Missing rule availability key"
    print(f"  [OK] Forward shapes: pi={out['pi'].shape} mu={out['mu'].shape}")


def test_forward_value_ranges():
    """Forward output values are in valid ranges."""
    from part3_model.model import CMFRIM
    config = _make_debug_config()
    fm, dr, is_act, is_state, seed_mask = _make_feature_info(config)
    model = CMFRIM(config, feature_map=fm, directions=dr, d_x=37,
                   is_action_mask=is_act, is_state_mask=is_state,
                   seed_anchor_mask=seed_mask)
    out = model.forward(**_make_batch(config, 8))

    assert (out["pi"].sum(-1) - 1.0).abs().max() < 1e-5, "pi not normalized"
    assert (out["mu"] >= 0).all() and (out["mu"] <= 1).all(), "mu not in [0,1]"
    assert (out["m_t"] >= 0).all(), "m_t has negative values"
    assert (out["kappa_t"] >= 0).all() and (out["kappa_t"] <= 1).all(), "kappa not in [0,1]"
    # Fuzzy-OR: A_act in [0,1]
    if "A_act" in out:
        assert (out["A_act"] >= 0).all() and (out["A_act"] <= 1).all(), "A_act not in [0,1]"
    # alpha >= 0
    assert (out["alpha"] >= 0).all(), "alpha has negative values"
    print(f"  [OK] Value ranges: mu in [{out['mu'].min():.2f},{out['mu'].max():.2f}] "
          f"kappa in [{out['kappa_t'].min():.2f},{out['kappa_t'].max():.2f}]")


def test_loss_backward():
    """Loss is computable, all parameters have gradients."""
    from part3_model.model import CMFRIM
    config = _make_debug_config()
    fm, dr, is_act, is_state, seed_mask = _make_feature_info(config)
    model = CMFRIM(config, feature_map=fm, directions=dr, d_x=37,
                   is_action_mask=is_act, is_state_mask=is_state,
                   seed_anchor_mask=seed_mask)

    batch_data = _make_batch(config, 8)
    labels = torch.randint(0, 4, (8,))

    loss, stats = model.compute_loss(
        batch_data["s_t"], batch_data["f_t"], batch_data["legal_t"], labels)
    assert not torch.isnan(loss), "Loss is NaN"
    assert loss.requires_grad

    loss.backward()
    no_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    # s_route_raw, W_q are router-only — unused in fuzzy-OR mode (expected)
    expected_unused = {'s_route_raw', 'W_q.weight', 'W_q.bias'}
    unexpected = [n for n in no_grad if n not in expected_unused]
    assert len(unexpected) == 0, f"Unexpected parameters without gradient: {unexpected}"
    print(f"  [OK] Loss backward: loss={loss.item():.4f} nll={stats['nll']:.4f}"
          f"  (router-only params unused: {len(no_grad)})")


def test_illegal_not_masked():
    """legal=0 actions still have probability > 0 (not hard-masked)."""
    from part3_model.model import CMFRIM
    config = _make_debug_config()
    fm, dr, is_act, is_state, seed_mask = _make_feature_info(config)
    model = CMFRIM(config, feature_map=fm, directions=dr, d_x=37,
                   is_action_mask=is_act, is_state_mask=is_state,
                   seed_anchor_mask=seed_mask)

    batch = _make_batch(config, 1)
    batch["legal_t"] = torch.zeros(1, 4)  # all illegal
    pi = model.forward(**batch)["pi"]

    assert (pi.sum(-1) - 1.0).abs().max() < 1e-5
    assert (pi > 0).all(), "Illegal actions are hard-masked"
    print("  [OK] legal is NOT a hard mask")


def test_sequence_stateful():
    """LSTM/m_t propagate across steps, reset clears state."""
    from part3_model.model import CMFRIM
    config = _make_debug_config()
    fm, dr, is_act, is_state, seed_mask = _make_feature_info(config)
    model = CMFRIM(config, feature_map=fm, directions=dr, d_x=37,
                   is_action_mask=is_act, is_state_mask=is_state,
                   seed_anchor_mask=seed_mask)

    b1 = _make_batch(config, 2)
    b2 = _make_batch(config, 2)

    out1 = model.forward(**b1)
    out2 = model.forward(**b2)
    # h_t should differ across consecutive steps (state cache)
    assert not torch.allclose(out1["h_t"], out2["h_t"], atol=1e-4), "h_t should change across sequence"

    model.reset_context()
    out1b = model.forward(**b1)
    assert torch.allclose(out1["h_t"], out1b["h_t"], atol=1e-6), "First step after reset should match"
    print("  [OK] Sequence state propagation + reset")


def test_detach_context():
    """detach_context breaks computation graph across chunks.

    After detach_context(), the cached LSTM state no longer tracks gradients
    from previous steps, enabling TBPTT without accumulating BPTT across chunks.
    """
    from part3_model.model import CMFRIM
    config = _make_debug_config()
    fm, dr, is_act, is_state, seed_mask = _make_feature_info(config)
    model = CMFRIM(config, feature_map=fm, directions=dr, d_x=37,
                   is_action_mask=is_act, is_state_mask=is_state,
                   seed_anchor_mask=seed_mask)

    # First forward — creates fresh LSTM state
    out = model.forward(**_make_batch(config, 2))
    # After forward, h_cache needs grad (part of current computation graph)
    assert model._h_cache is not None

    # Detach: break graph so next chunk doesn't backprop through this one
    model.detach_context()
    assert model._h_cache is not None  # values preserved
    assert model._h_cache.requires_grad is False  # but graph detached

    # Reset clears everything
    model.reset_context()
    assert model._h_cache is None
    print("  [OK] detach_context / reset_context")


if __name__ == "__main__":
    print("=" * 60)
    print("CM-FRIM Smoke Tests")
    print("=" * 60)
    test_model_build()
    test_forward_shapes()
    test_forward_value_ranges()
    test_loss_backward()
    test_illegal_not_masked()
    test_sequence_stateful()
    test_detach_context()
    print()
    print("=" * 60)
    print("All tests passed")
    print("=" * 60)
