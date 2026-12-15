"""Check current Noisy-OR marginal and budget-based pruning interfaces."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from part3_model.prune import compute_noisy_or_tensors, select_best_from_curve


def test_marginal_equals_actual_support_drop():
    p = torch.tensor([[[.1, .2], [.3, .4], [.2, .1]]], dtype=torch.float64)
    support = 1 - (1-p).prod(dim=1)
    result = compute_noisy_or_tensors({'p': p, 'S': support}, torch.device('cpu'), torch.tensor([0]))
    for r in range(3):
        reduced = p.clone()
        reduced[:, r] = 0
        drop = support - (1-(1-reduced).prod(dim=1))
        torch.testing.assert_close(result['delta'][:, r], drop)


def test_zero_support_has_zero_contribution():
    p = torch.zeros((2, 3, 4))
    result = compute_noisy_or_tensors({'p': p, 'S': torch.zeros((2, 4))},
                                    torch.device('cpu'), torch.tensor([1]))
    assert result['delta'].shape == (1, 3, 4)
    assert torch.count_nonzero(result['delta']) == 0


def test_budget_selection_requires_both_constraints():
    curve = [dict(R=128, tune_nll=1., tune_acc=.8),
             dict(R=16, tune_nll=1.005, tune_acc=.79),
             dict(R=8, tune_nll=1.006, tune_acc=.7)]
    assert select_best_from_curve(curve, 1., .8)['R'] == 16


def test_budget_selection_falls_back_to_full_model():
    curve = [dict(R=128, tune_nll=1., tune_acc=.8),
             dict(R=8, tune_nll=1.2, tune_acc=.9)]
    assert select_best_from_curve(curve, 1., .8)['R'] == 128
