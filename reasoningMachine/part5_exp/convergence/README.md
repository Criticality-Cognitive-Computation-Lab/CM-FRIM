# Macaque training-size convergence study

This directory contains an isolated, exploratory robustness check for the
appendix. It does not modify the existing preprocessing, model-training, or
ablation code. The scripts call those tested interfaces and write every new
artifact below this directory.

## Question and scope

The test asks whether the estimated contribution of contextual adjustment
stabilizes as more macaque games are used for training. It uses one deterministic
nested sampling sequence (seed 42) and a common 35-epoch budget. It supports a
method-validity check. It is not a multi-seed uncertainty analysis.

The four nested subsets contain 62, 250, 500, and 1,000 games. The existing
1,336-game model remains the endpoint reference and is not retrained in this
exploratory check. The aggregate file marks this point as
`existing_full_reference`. The figure uses a separate diamond because the
formal full-data model used its original training budget rather than the common
35-epoch exploratory budget.

All levels use the same formal macaque validation and test files. Subsets are
nested at the complete-game level. No frames from a game are split across levels.

## Environment

Run from `reasoningMachine`:

```bash
source ../.venv/bin/activate
```

If the virtual environment lacks a project dependency, use the environment that
was used for the formal CM-FRIM training. No new dependency is required by these
scripts. The configuration file is JSON-compatible YAML and is parsed by the
standard library.

## 1. Prepare and audit subsets

```bash
python -m part5_exp.convergence.prepare_subsets
```

This creates:

- `generated_data/train_*.npz`;
- `manifests/nested_subsets_seed42.json`;
- SHA-256 hashes for the source split files and every generated subset;
- exact game indices, frame counts, and label counts.

Regeneration is deliberately refused unless `--force` is passed.

## 2. Inspect commands without running training

```bash
python -m part5_exp.convergence.run_convergence
```

This creates isolated `run_data/games_*` views and prints the commands. It does
not train unless `--execute` is supplied.

## 3. Smoke test

The smoke test uses the 62-game subset, CPU, one epoch, and no AMP:

```bash
python -m part5_exp.convergence.run_convergence \
  --games 62 --stage fit --epochs 1 --device cpu --no-amp --execute
```

Use a temporary copy of the convergence directory if you do not want this smoke
checkpoint beside the later formal result. A successful import and dry run are
also checked by:

```bash
python -m compileall -q part5_exp/convergence
python -m part5_exp.convergence.run_convergence --games 62 --stage fit
```

After the smoke checkpoint exists, verify every intervention path on two games:

```bash
python -m part5_exp.convergence.evaluate_interventions \
  --games 62 --device cpu --smoke-games 2
```

This writes `interventions_smoke.json`. It never replaces a formal
full-validation result.

## 4. Formal local runs

Each training level is independent after subset preparation. Run sequentially
on one GPU:

```bash
for N in 62 250 500 1000; do
  python -m part5_exp.convergence.run_convergence \
    --games "$N" --stage fit --execute
done
```

Do not run several GPU fits in parallel on one GPU. Evaluation can start for a
level as soon as its fit completes:

```bash
python -m part5_exp.convergence.run_convergence \
  --games 62 --stage evaluate --execute
```

The evaluator reuses the existing intervention functions. It records the full
validation NLL and accuracy, then measures:

- concept meanings held constant (`fixed_predicate_semantics` is the legacy code key);
- fast contextual path removed;
- rule influence held at its temporal mean;
- fully context-independent inference;
- slow contextual path removed as a secondary check.

The legacy key is retained in machine-readable output for compatibility. Paper
text should use "held constant" or "maintained across contexts," not "fixed."

## 5. Aggregate and plot

```bash
python -m part5_exp.convergence.aggregate
python -m part5_exp.convergence.plot_convergence
```

Outputs:

- `outputs/aggregate/convergence_results.csv`;
- `outputs/aggregate/convergence_results.json`;
- `outputs/aggregate/convergence.pdf`;
- `outputs/aggregate/convergence.png`.

The figure is 3.3 inches wide for a single AAAI column. It belongs in the
appendix. The main text should mention only that the nested-data check supports
the stability of the method estimates, if the observed curve actually does so.

## Interpretation boundary

One seed can show stabilization along one nested sample sequence. It cannot
estimate sampling or initialization uncertainty. Use wording such as "the
estimates stabilize along the tested nested sequence." Avoid "converges,"
"proves robustness," or species-general claims unless later multi-seed tests
support them.
