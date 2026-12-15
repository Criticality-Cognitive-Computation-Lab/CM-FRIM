"""Rebuild pruning for each fit and summarize discrete rule motifs."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import torch

from part5_exp.control_utils.paths import OUTPUTS, REASONING, save_json
from part5_exp.control_utils.provenance import fit_paths, new_output, sha256


RULE_HEADER = re.compile(r"^Rule\s+(\d+)\b")
LITERAL = re.compile(r"P(\d+)\(([+-])\)")


def _feature_name(index: int, d_s: int = 19, d_f: int = 13, n_actions: int = 4) -> str:
    from part2_preprocess.schemas import ACTION_FEATURE_NAMES, STATE_FEATURE_NAMES

    if index < d_s:
        return f"state.{STATE_FEATURE_NAMES[index]}"
    index -= d_s
    if index < d_f:
        return f"action.{ACTION_FEATURE_NAMES[index]}"
    index -= d_f
    if index < n_actions:
        return f"action_one_hot.{index}"
    if index == n_actions:
        return "action.legal_mask"
    return f"unknown_feature_{index + d_s + d_f}"


def _parse_rule_blocks(text: str) -> list[dict]:
    rules = []
    current = None
    for line in text.splitlines():
        heading = RULE_HEADER.match(line)
        if heading:
            if current is not None:
                rules.append(current)
            current = {"original_rule_id": int(heading.group(1)), "literals": []}
        elif current is not None:
            match = LITERAL.search(line)
            if match:
                current["literals"].append([int(match.group(1)), match.group(2)])
    if current is not None:
        rules.append(current)
    return rules


def summarize(pruning_dir: Path, checkpoint: Path, output: Path,
              refresh_summary: bool = False) -> Path:
    from .semantic_definitions import ACTION_CONCEPTS, STATE_CONCEPTS, MOTIFS

    all_rules_path = pruning_dir / "rules_all.txt"
    old_pruned_rules_path = pruning_dir / "rules_pruned.txt"
    stats_path = pruning_dir / "pruning_stats.json"
    pruned_path = pruning_dir / "pruned_calibrated.pt"
    for path in (all_rules_path, old_pruned_rules_path, stats_path, pruned_path):
        if not path.exists():
            raise FileNotFoundError(f"Incomplete pruning output: {path}")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    all_rules = _parse_rule_blocks(all_rules_path.read_text(encoding="utf-8"))
    rule_by_id = {rule["original_rule_id"]: rule for rule in all_rules}
    active = [int(index) for index in stats["final_active_indices"]]
    if len(all_rules) != int(stats["R_initial"]) or len(rule_by_id) != len(all_rules):
        raise AssertionError("Full rule export does not match initial rule count")
    rules = [rule_by_id[index] for index in active]
    old_export = _parse_rule_blocks(old_pruned_rules_path.read_text(encoding="utf-8"))
    old_by_id = {rule["original_rule_id"]: rule for rule in old_export}
    mismatched_old_export = sum(
        old_by_id.get(index, {}).get("literals") != rule_by_id[index]["literals"]
        for index in active
    )
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    pruned_ckpt = torch.load(pruned_path, map_location="cpu", weights_only=False)
    feature_map = ckpt["feature_map"]
    directions = ckpt["directions"]
    runtime = ckpt.get("runtime", {})
    d_s = int(runtime.get("d_s", 19))
    d_f = int(runtime.get("d_f", 13))
    config = ckpt["config"]
    tau_min = float(config["tau_min"] if isinstance(config, dict) else config.tau_min)
    tau_max = float(config["tau_max"] if isinstance(config, dict) else config.tau_max)
    state = pruned_ckpt["model_state_dict"]

    def predicate_details(idx: int, sign: str) -> dict:
        prefix = f"predicates.predicates.{idx}."
        c0 = float(state[prefix + "c0"].item())
        tau_raw = float(state[prefix + "tau_raw"].item())
        baseline_tau = tau_min + (tau_max - tau_min) / (1 + math.exp(-tau_raw))
        feature = int(feature_map[idx])
        direction = int(directions[idx])
        phrases = ACTION_CONCEPTS.get(feature, STATE_CONCEPTS.get(feature))
        if phrases is None:
            raise ValueError(f"No audited semantic phrase for P{idx}, feature {feature}")
        meaning = phrases[0] if ((sign == "+") == (direction > 0)) else phrases[1]
        return {"predicate": idx, "literal_sign": sign,
                "mapped_feature": _feature_name(feature, d_s, d_f),
                "feature_index": feature, "meaning": meaning,
                "predicate_direction": direction,
                "base_threshold": c0, "base_width": baseline_tau}

    for rule in rules:
        rule["motif"] = ",".join(f"P{idx}{sign}" for idx, sign in rule["literals"])
        rule["predicate_details"] = [
            predicate_details(int(idx), sign)
            for idx, sign in rule["literals"]
        ]
    motifs = Counter(rule["motif"] for rule in rules)
    n_nonempty = sum(bool(rule["literals"]) for rule in rules)
    n_action_bearing = sum(any(idx < 9 for idx, _ in rule["literals"]) for rule in rules)
    n_state_only = sum(bool(rule["literals"]) and
                       all(idx >= 9 for idx, _ in rule["literals"]) for rule in rules)
    action_motifs = {rule["motif"] for rule in rules
                     if any(idx < 9 for idx, _ in rule["literals"])}
    semantic_motif_counts = {
        name: sum(any(idx < 9 for idx, _ in rule["literals"]) and
                  any(literal["meaning"] in meanings
                      for literal in rule["predicate_details"])
                  for rule in rules)
        for name, meanings in MOTIFS.items()
    }
    if len(rules) != int(stats["R_final"]):
        raise AssertionError("Parsed rule count differs from pruning statistics")
    if refresh_summary:
        if not output.exists():
            raise FileNotFoundError(f"Cannot refresh a missing summary: {output}")
        target = output
    else:
        target = new_output(output)
    corrected_text = output.parent / "rules_pruned_corrected.txt"
    if corrected_text.exists() and not refresh_summary:
        raise FileExistsError(corrected_text)
    lines = []
    for rule in rules:
        lines.append(f"Rule {rule['original_rule_id']} [active_preds={len(rule['literals'])}]")
        state_meanings = [item["meaning"] for item in rule["predicate_details"]
                          if item["predicate"] >= 9]
        action_meanings = [item["meaning"] for item in rule["predicate_details"]
                           if item["predicate"] < 9]
        lines.append("  IF: " + (" AND ".join(state_meanings) if state_meanings else "any state"))
        lines.append("  THEN: " + (" AND ".join(action_meanings)
                                   if action_meanings else "no action support after pruning"))
        for literal in rule["predicate_details"]:
            lines.append(
                f"  P{literal['predicate']}({literal['literal_sign']}): "
                f"{literal['meaning']} [{literal['mapped_feature']}], "
                f"direction={literal['predicate_direction']:+d}, "
                f"base_threshold={literal['base_threshold']:.4f}, "
                f"base_width={literal['base_width']:.4f}"
            )
    corrected_text.write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json(target, {
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": sha256(checkpoint),
        "pruned_checkpoint_sha256": sha256(pruned_path),
        "pruning_stats": {key: stats.get(key) for key in
                          ("R_initial", "R_final", "base_nll", "final_nll",
                           "base_acc", "final_acc", "best_lapse")},
        "n_unique_discrete_motifs": len(motifs),
        "n_nonempty_rules": n_nonempty,
        "n_action_bearing_rules": n_action_bearing,
        "n_state_only_rules": n_state_only,
        "n_unique_action_bearing_motifs": len(action_motifs),
        "semantic_motif_counts": semantic_motif_counts,
        "n_mismatched_rules_in_original_pruned_export": mismatched_old_export,
        "rule_source": "rules_all.txt filtered by pruning_stats.json final_active_indices",
        "corrected_text": str(corrected_text),
        "literal_count_distribution": dict(Counter(len(rule["literals"]) for rule in rules)),
        "motif_frequencies": dict(sorted(motifs.items(), key=lambda pair: (-pair[1], pair[0]))),
        "rules": rules,
        "interpretation_note": "Literal signs refer to learned predicate truth values, not direct raw-feature signs. Thresholds and widths are unmodulated baselines; actual meanings vary with context and residual correction.",
    })
    return output


def run(dataset: str, seed: int, device_name: str = "cuda",
        output_root: Path = OUTPUTS, summarize_only: bool = False,
        refresh_summary: bool = False) -> Path:
    checkpoint, data_dir = fit_paths(dataset, seed, output_root)
    root = output_root / "refit_rules" / dataset / f"seed{seed}"
    pruning_dir = (REASONING / "outputs/models" / dataset / "pruned"
                   if seed == 42 else root / "pruning")
    summary_path = root / "summary.json"
    if summary_path.exists() and not refresh_summary:
        raise FileExistsError(summary_path)
    if refresh_summary and not summarize_only:
        raise ValueError("Refreshing a summary requires --summarize-only")
    if seed == 42 and not pruning_dir.exists():
        raise FileNotFoundError(f"Submitted-fit pruning output is absent: {pruning_dir}")
    if not summarize_only and seed != 42:
        if pruning_dir.exists():
            raise FileExistsError(f"Pruning directory exists; inspect before rerun: {pruning_dir}")
        command = [sys.executable, "-u", "-m", "part3_model.prune",
                   "--checkpoint", str(checkpoint), "--data-dir", str(data_dir),
                   "--output", str(pruning_dir), "--device", device_name]
        subprocess.run(command, cwd=REASONING, check=True)
    return summarize(pruning_dir, checkpoint, summary_path, refresh_summary)


import argparse

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("human", "monkey"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--summarize-only', action='store_true')
    parser.add_argument('--refresh-summary', action='store_true')
    args = parser.parse_args()
    print(run(args.dataset, args.seed, args.device, args.output_root, args.summarize_only, args.refresh_summary), flush=True)

if __name__ == "__main__":
    main()
