# Human and macaque reasoning analysis

Primary repository: https://github.com/Criticality-Cognitive-Computation-Lab/CM-FRIM .

This project preprocesses Pac-Man trajectories from humans and macaques, fits
CM-FRIM and comparison models, extracts readable rules and contextual
modulation, and evaluates the fitted agents offline and in closed-loop
simulation.

Run every command below from the `reasoningMachine` directory. Paths in the
code and commands are relative to this directory, so the repository may be
placed anywhere on the local machine.

## 1. Environment

Python 3.10 or later is required. The formal experiments used Ubuntu and an
NVIDIA RTX 4090. CPU execution is supported by the main entry points but is
substantially slower for training and model evaluation.

```bash
cd reasoningMachine
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For CUDA training, install the PyTorch build matching the local CUDA driver
from the official PyTorch installation instructions before installing the
remaining requirements.

## 2. Data and saved artifacts

Human and macaque recordings are not redistributed by this project. Obtain them
from the original study: https://doi.org/10.1016/j.cub.2024.10.074 and
https://github.com/lab-decision-making-mechanism/Language-of-Problem-Solving .
Follow the provider's access instructions; contact the original authors if
complete recordings are unavailable. Place authorized input files as below.

The expected raw-data layout is:

```text
project_data/
├── data/                 # macaque CSV files: train/, val/, test/
└── data_human/           # human CSV files: train/, val/, test/
```

This repository does not distribute behavioral data or saved experiment results.
The following steps generate preprocessed arrays, checkpoints and analysis
outputs locally from recordings obtained through the original provider.

## 3. Data inspection and preprocessing

Inspect both datasets and create the descriptive reports:

```bash
python -m part1_inspection.run_inspection
```

Convert raw CSV trajectories into model-ready arrays:

```bash
python -m part2_preprocess.run_preprocess \
  --data-type monkey \
  --input-dir project_data/data \
  --output-dir outputs/preprocessed/monkey

python -m part2_preprocess.run_preprocess \
  --data-type human \
  --input-dir project_data/data_human \
  --output-dir outputs/preprocessed/human
```

Each output directory contains `train.npz`, `val.npz`, `test.npz`, and
`meta.json`.

## 4. Fit CM-FRIM and comparison models

Fit one CM-FRIM model per dataset:

```bash
python -m part3_model.train \
  --data-dir outputs/preprocessed/monkey \
  --output-dir outputs/models/monkey \
  --device cuda

python -m part3_model.train \
  --data-dir outputs/preprocessed/human \
  --output-dir outputs/models/human \
  --device cuda
```

The primary checkpoint is `final_calibrated.pt` in each output directory.
Fit all comparison models with:

```bash
python -m part5_exp.baselines.run \
  --data-dir outputs/preprocessed/monkey \
  --output-dir outputs/baselines/monkey \
  --device cuda --all

python -m part5_exp.baselines.run \
  --data-dir outputs/preprocessed/human \
  --output-dir outputs/baselines/human \
  --device cuda --all
```

Use `--device cpu --config debug --epochs 1 --no-amp` with
`part3_model.train` for a short interface check. It is not a substitute for the
formal fit.

## 5. Main analyses

Set the checkpoint paths once for readability:

```bash
MONKEY_MODEL=outputs/models/monkey/final_calibrated.pt
HUMAN_MODEL=outputs/models/human/final_calibrated.pt
```

Offline prediction and comparison-model evaluation:

```bash
python -m part5_exp.offline.run \
  --checkpoint "$MONKEY_MODEL" \
  --data-dir outputs/preprocessed/monkey \
  --baselines-dir outputs/baselines/monkey \
  --output-dir outputs/experiments/exp_offline_monkey \
  --device cuda
```

Interventions on contextual computation:

```bash
python -m part5_exp.ablation.run \
  --checkpoint "$MONKEY_MODEL" \
  --data-dir outputs/preprocessed/monkey \
  --baselines-dir outputs/baselines/monkey \
  --output-dir outputs/experiments/exp_ablation_monkey \
  --device cuda
```

Rule pruning:

```bash
python -m part3_model.prune \
  --checkpoint "$MONKEY_MODEL" \
  --data-dir outputs/preprocessed/monkey \
  --output outputs/models/monkey_pruned \
  --device cuda
```

Contextual semantics and manifold-related measurements:

```bash
python -m part5_exp.semantic.run \
  --checkpoint "$MONKEY_MODEL" \
  --data-dir outputs/preprocessed/monkey \
  --output-dir outputs/experiments/exp_semantic_monkey \
  --device cuda

python -m part5_exp.residual.run \
  --checkpoint "$MONKEY_MODEL" \
  --data-dir outputs/preprocessed/monkey \
  --output-dir outputs/experiments/exp_residual_monkey \
  --device cuda
```

Cross-species rule comparison requires both fitted checkpoints:

```bash
python -m part5_exp.cross_species.run \
  --monkey-checkpoint "$MONKEY_MODEL" \
  --human-checkpoint "$HUMAN_MODEL" \
  --output-dir outputs/experiments/exp_cross_species \
  --device cuda

python scripts/cross_species_analysis.py
```

Closed-loop evaluation in the simulator:

```bash
python -m part5_exp.closed_loop.run \
  --checkpoint "$MONKEY_MODEL" \
  --baselines-dir outputs/baselines/monkey \
  --data-type monkey \
  --n-episodes 50 \
  --output-dir outputs/experiments/exp_closed_loop_monkey \
  --device cuda
```

Repeat the relevant commands with the human checkpoint, human preprocessed
data, and human baseline directory to obtain the corresponding human results.

## 6. Training-size convergence study

This isolated appendix experiment uses nested macaque training subsets. Its
full design and interpretation boundary are documented in
`part5_exp/convergence/README.md`.

```bash
python -m part5_exp.convergence.prepare_subsets
python -m part5_exp.convergence.run_convergence
```

The second command is a dry run that prints all fit and evaluation commands.
Add `--execute` only when the printed paths and configuration have been
checked. Aggregate completed runs with:

```bash
python -m part5_exp.convergence.aggregate
python -m part5_exp.convergence.plot_convergence
```

## 7. Verification

Generate the four main-text experimental figures with:

```bash
python -m part6_plot.paper_figures
```

Outputs are written to `outputs/figures/`. The manifold plot expects the
128-probe seed-42 summaries at
`outputs/experiments/exp_manifold/{human,monkey}/seed42/result.json`.
The hand-authored teaser is not generated by this command. LLM collection is
excluded from this code distribution.

The following checks do not train a formal model or overwrite formal outputs:

```bash
python tests/test_smoke.py
python -m tests.test_fix_validation
python -m part2_preprocess.run_preprocess --help
python -m part3_model.train --help
python -m part5_exp.convergence.run_convergence --help
```

Full training is stochastic and GPU-dependent. Preserve the supplied
checkpoints and result files when comparing a reproduction with the reported
results.

## 8. Additional controls

Run from `reasoningMachine/` after preparing original data, checkpoints and
LSTM baseline checkpoints. All outputs below are beneath `outputs/experiments/`.
Commands refuse to overwrite existing runs; `--help` explains isolated output
roots and explicitly requested summary refresh options. No old results are
bundled. Run fits sequentially on one GPU.

### Persistence and complementary information

```bash
python -m part5_exp.persistence_control.baseline --dataset human --offline-only
python -m part5_exp.persistence_control.matched_prediction --dataset human --device cpu
python -m part5_exp.persistence_control.mixture_evaluation --dataset human --device cpu
python -m part5_exp.persistence_control.mixture_reweighting --dataset human --device cpu
```

Repeat for `--dataset monkey`. Baseline results go to `persistence_control/`;
mixture results go to `persistence_mixture/`. The lapse uses training data,
mixture weights validation data, and final metrics test data. The baseline
continues the recorded direction if passable, otherwise picks the first legal
direction in up/down/left/right order. Human closed-loop maps lack item markers
and are rejected. For an explicit matched macaque simulator check:

```bash
MAP=project_data/data/train/omegaL-17-Dec-2020-1_3l.csv
python -m part5_exp.persistence_control.baseline --dataset monkey --episodes 500 --max-steps 1300 --map-csv "$MAP"
python -m part5_exp.persistence_control.model_rollouts --dataset monkey --episodes 500 --max-steps 1300 --map-csv "$MAP" --device cuda
```

Do not compare these reruns to historical rollouts with different maps.

### Independent fits and matched game counts

```bash
for DATASET in human monkey; do
  for SEED in 17 73; do
    python -m part5_exp.refit_control.train --condition independent --dataset "$DATASET" --seed "$SEED" --epochs 80 --device cuda
    python -m part5_exp.refit_control.evaluate --condition independent --dataset "$DATASET" --seed "$SEED" --device cuda
  done
done
python -m part5_exp.refit_control.prepare_subset --games 62 --seed 42
for DATASET in human monkey; do
  python -m part5_exp.refit_control.train --condition matched_games --dataset "$DATASET" --seed 42 --epochs 35 --device cuda
  python -m part5_exp.refit_control.evaluate --condition matched_games --dataset "$DATASET" --seed 42 --device cuda
done
```

Outputs `independent_fits/<dataset>/seed<seed>/` and
`matched_games/<dataset>/seed42/` contain run.json, data links, checkpoints and
evaluation.json. Matched games control 62 complete training games and 35 epochs,
not ghost count or frame count. New independent fits use 80 epochs; original
macaque seed42 uses 35. For isolated roots pass the same `--output-root` to
subset preparation, fitting, evaluation and subsequent analyses.

### Scenarios, 128-probe geometry and independently pruned rules

```bash
for DATASET in human monkey; do
  python -m part5_exp.scenario_analysis.compare_models --dataset "$DATASET" --device cuda --bootstrap 5000
  for SEED in 42 17 73; do
    python -m part5_exp.manifold.controlled_geometry --dataset "$DATASET" --seed "$SEED" --device cuda
    python -m part5_exp.manifold.controlled_geometry --dataset "$DATASET" --seed "$SEED" --device cuda --balanced-games 10 --frames-per-game 50
    python -m part5_exp.rule_audit.refit_rules --dataset "$DATASET" --seed "$SEED" --device cuda
  done
done
python -m part5_exp.control_utils.validate_results
python -m part6_plot.paper_figures
```

The geometry defaults are 128 training probes and 2,000 validation frames.
Outputs are `scenario_analysis/<dataset>/result.json`,
`exp_manifold/<dataset>/seed<seed>/{result,balanced_10x50}.json`, and
`refit_rules/<dataset>/seed<seed>/summary.json`. Seed42 rules require the original
`outputs/models/<dataset>/pruned/` artifacts from the pruning step. Other fits
are pruned independently, never using seed42 rule IDs. Validation checks these
outputs against original whole-test metrics and internal consistency. It needs
all six formal geometry/rule runs and both balanced checks per dataset.
