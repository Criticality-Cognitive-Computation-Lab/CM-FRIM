"""Each published control has its own executable module entry point."""
import subprocess
import sys
from pathlib import Path
import pytest

MODULES = ['persistence_control.baseline', 'persistence_control.matched_prediction',
           'persistence_control.model_rollouts', 'persistence_control.mixture_evaluation',
           'persistence_control.mixture_reweighting', 'refit_control.prepare_subset',
           'refit_control.train', 'refit_control.evaluate', 'scenario_analysis.compare_models',
           'manifold.controlled_geometry', 'rule_audit.refit_rules', 'control_utils.validate_results']


@pytest.mark.parametrize('module', MODULES)
def test_help(module):
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable, '-m', 'part5_exp.'+module, '--help'],
                          cwd=root, capture_output=True, text=True, timeout=40)
    assert result.returncode == 0, result.stderr


def test_matched_budget_rejected():
    result=subprocess.run([sys.executable, '-m', 'part5_exp.refit_control.train',
                          '--condition', 'matched_games', '--dataset', 'human',
                          '--seed', '42', '--epochs', '80', '--device', 'cpu'],
                         cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode != 0
    assert '35-epoch' in result.stderr
