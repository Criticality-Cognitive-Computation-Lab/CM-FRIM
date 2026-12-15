# CM-FRIM

The primary repository is maintained by the
[Criticality-Cognitive-Computation Lab](https://github.com/Criticality-Cognitive-Computation-Lab/CM-FRIM).
Please use that repository for the code, extended paper, and future updates.

Code for **Stable Rules, Adaptive Meanings: Context-Modulated Rules in Cognitive
Reasoning**, accepted at AAAI-27. All code is under `reasoningMachine/`:
preprocessing, models, simulation, evaluation, pruning, manifold/rule analyses,
additional controls, and main-text plots. LLM collection code is excluded.

The [extended paper with appendices](https://github.com/Criticality-Cognitive-Computation-Lab/CM-FRIM/blob/main/paper/extended.pdf) contains the main paper,
complete model derivations, experimental settings, extracted rules, and additional
controls. The published proceedings DOI will be added when available.

```bash
git clone https://github.com/Criticality-Cognitive-Computation-Lab/CM-FRIM.git
cd CM-FRIM
python3 -m venv .venv
source .venv/bin/activate
pip install -r reasoningMachine/requirements.txt
pip install pytest
python -m pytest reasoningMachine/tests -q
cd reasoningMachine
python -m part5_exp.refit_control.train --help
```

Follow `reasoningMachine/README.md` for the full experiment sequence. Install
a PyTorch build compatible with your GPU driver. Original human/macaque data
come from Yang et al. (2025), *A Language Model of Problem Solving in Humans
and Macaque Monkeys*, under the provider's terms. Data, weights and additional
results are not included; code regenerates results from the required inputs.

The code is licensed under the MIT License (see `LICENSE`). The paper PDF is not
covered by the software license. This license does
not grant rights to third-party behavioral data or change dependency licenses.
Behavioral data will not be redistributed; see the original study
and provider links in `reasoningMachine/project_data/README.md`.
