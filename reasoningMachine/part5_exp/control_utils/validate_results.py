"""Validate E5 output invariants against source data and the submitted audit."""

from __future__ import annotations

import json

from part5_exp.control_utils.paths import OUTPUTS, REASONING


def load(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def close(actual: float, expected: float, tolerance: float = 0.001) -> None:
    if abs(actual - expected) > tolerance:
        raise AssertionError(f"Expected {expected:.6f}, got {actual:.6f}")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=__import__("pathlib").Path, default=OUTPUTS)
    args = parser.parse_args()
    output_root = args.output_root
    for dataset in ("human", "monkey"):
        scenario = load(output_root / "scenario_analysis" / dataset / "result.json")
        original = load(REASONING / "outputs/experiments" /
                        f"exp_offline_{dataset}/offline_results.json")
        whole = scenario["results"]["all"]
        close(whole["cmfrim_nll"], original["cmfrim_test"]["nll"])
        close(whole["lstm_nll"], original["blackbox_lstm"]["nll"])
        close(whole["cmfrim_accuracy"], original["cmfrim_test"]["accuracy"])
        close(whole["lstm_accuracy"], original["blackbox_lstm"]["accuracy"])

        probe_lists = []
        balanced_frame_lists = []
        for seed in (42, 17, 73):
            manifold = load(output_root / "exp_manifold" / dataset /
                            f"seed{seed}/result.json")
            probes = manifold["probe_indices"]
            assert manifold["probe_count"] == len(probes) == 128
            assert len(set(map(tuple, probes))) == 128
            assert manifold["frames"] == 2000
            assert manifold["global"]["semantic"]["shape"] == [2000, 2048]
            probe_lists.append(probes)
            balanced = load(output_root / "exp_manifold" / dataset /
                            f"seed{seed}/balanced_10x50.json")
            assert balanced["frames"] == 500
            assert balanced["probe_count"] == 128
            assert balanced["probe_indices"] == probes
            selection = balanced["validation_selection"]
            assert len(selection["game_ids"]) == 10
            assert len(selection["frame_indices"]) == 500
            assert len(set(map(tuple, selection["frame_indices"]))) == 500
            balanced_frame_lists.append(selection["frame_indices"])
            rules = load(output_root / "refit_rules" / dataset /
                         f"seed{seed}/summary.json")
            assert len(rules["rules"]) == rules["pruning_stats"]["R_final"]
            assert rules["n_action_bearing_rules"] <= rules["n_nonempty_rules"]
            assert rules["n_nonempty_rules"] <= len(rules["rules"])
        assert probe_lists[0] == probe_lists[1] == probe_lists[2]
        assert balanced_frame_lists[0] == balanced_frame_lists[1] == balanced_frame_lists[2]
        print(f"{dataset}: scenarios, three manifold fits, balanced sensitivity, and three rule fits verified")


if __name__ == "__main__":
    main()
