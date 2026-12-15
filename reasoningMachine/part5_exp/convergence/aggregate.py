"""Aggregate completed intervention outputs into CSV and JSON."""

from __future__ import annotations

import argparse
import csv
import json

from .common import DEFAULT_CONFIG, HERE, level_name, load_config, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()
    study = load_config(args.config)
    rows = []
    missing = []
    for games in study["requested_training_games"]:
        path = HERE / "outputs" / level_name(games) / "interventions.json"
        if not path.exists():
            missing.append(str(path))
            continue
        with path.open(encoding="utf-8") as handle:
            result = json.load(handle)
        row = {
            "requested_games": games,
            "source": "nested_35_epoch",
            "base_nll": result["base"]["nll"],
            "base_acc": result["base"]["acc"],
        }
        for name, values in result["interventions"].items():
            row[f"{name}_delta_nll"] = values["delta_nll"]
            row[f"{name}_acc"] = values["acc"]
        rows.append(row)
    if missing and not args.allow_missing:
        raise FileNotFoundError("Missing results:\n" + "\n".join(missing))
    if not rows:
        raise RuntimeError("No intervention results found")

    manifest_path = HERE / "manifests" / "nested_subsets_seed42.json"
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    actual = {item["requested_games"]: item["actual_games"] for item in manifest["levels"]}
    for row in rows:
        row["actual_games"] = actual[row["requested_games"]]

    reference = study.get("existing_full_reference")
    if reference:
        reference_path = HERE.parents[1] / reference["interventions_file"]
        with reference_path.open(encoding="utf-8") as handle:
            result = json.load(handle)
        reference_row = {
            "requested_games": reference["training_games"],
            "source": "existing_full_reference",
            "base_nll": result["cmfrim_full"]["nll"],
            "base_acc": result["cmfrim_full"]["acc"],
            "fixed_predicate_semantics_delta_nll": result["fixed_predicate_semantics"]["delta_nll"],
            "fixed_predicate_semantics_acc": result["fixed_predicate_semantics"]["acc"],
            "no_fast_delta_nll": result["no_fast"]["delta_nll"],
            "no_fast_acc": result["no_fast"]["acc"],
            "mean_availability_delta_nll": result["mean_availability"]["delta_nll"],
            "mean_availability_acc": result["mean_availability"]["acc"],
            "fully_static_delta_nll": result["fully_static"]["delta_nll"],
            "fully_static_acc": result["fully_static"]["acc"],
            "no_slow_delta_nll": result["no_slow"]["delta_nll"],
            "no_slow_acc": result["no_slow"]["acc"],
            "actual_games": reference["training_games"],
        }
        rows.append(reference_row)

    aggregate_dir = HERE / "outputs" / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (aggregate_dir / "convergence_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(
        aggregate_dir / "convergence_results.json",
        {"study_id": study["study_id"], "seed": study["seed"], "rows": rows, "missing": missing},
    )
    print(f"Aggregated {len(rows)} levels; missing={len(missing)}")


if __name__ == "__main__":
    main()
