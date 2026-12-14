# Requirement-conditioned PPO for airfoil shape optimisation

[中文说明](README.zh-CN.md) · [Experiment inputs](configs/ablation_conditions.csv) · [MIT licence](LICENSE)

This repository implements a reusable policy for two-dimensional airfoil
optimisation. The policy updates 14 class–shape transformation (CST) coefficients
while conditioning on lift, section area and objective preferences. A shared
candidate pool lets several preferences select from the same aerodynamic calls.

The repository contains source code, tests and the nine physical inputs for
the conditioning study. Simulation outputs, trained weights, solver binaries,
Fluent files and manuscript drafts stay outside version control. Reproducing
the study requires training new policies. This release covers the PPO, XFOIL
and evolutionary workflows.

## Installation and offline checks

Use Python 3.10–3.12. From the repository root, create and activate a virtual
environment. On Windows the activation command is
`.venv\Scripts\Activate.ps1`. On Linux use `source .venv/bin/activate`.

```text
python -m venv .venv
```

After activation, run the following commands. For a specific hardware build,
install your preferred PyTorch 2.6.0 wheel before installing the requirements.

```text
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/train_study.py generalisation
python scripts/train_study.py conditioning
```

These commands run offline tests and print the training plans. The two
plans comprise three and nine training jobs, respectively. To run them, install
[XFOIL](https://web.mit.edu/drela/Public/web/xfoil/) separately, make the
`xfoil` executable available on PATH, and use the commands below on your
compute host. Record the environment with `python -m pip freeze` for each run.
Use the same environment to train and evaluate. Only load trusted checkpoints.

## Generalisation and evolutionary comparisons

The main experiment uses FiLM-PPO trained on 135 conditions. Each seed uses
the checkpoint at step 300,000, even when PPO finishes a batch after that step.
The benchmark generator reconstructs the prior input designs from fixed seeds
and checks for overlap before freezing the 90 test conditions.

```text
python scripts/train_study.py generalisation --execute
python scripts/generate_v9_final_blind_protocol.py
python scripts/evaluate_v9_final_blind.py --seed 0
python scripts/evaluate_v9_final_blind.py --seed 1
python scripts/evaluate_v9_final_blind.py --seed 2
python scripts/run_v9_final_baselines.py
python scripts/run_baseline_centered_ea_control.py
python scripts/rebuild_v9_final_report.py
python scripts/summarize_v9_final_budget_table.py
```

The 90 rows cover interpolation, single-variable extrapolation and joint
extrapolation. Each seed uses 45 individual conditions plus nine groups of
five preferences, for 54 pools. A pool permits up to 1,000 attempted XFOIL
calls. The final rollout can have a reduced step limit. The 500-call policy
comparison uses the existing chronological prefix.

Both MOEA/D and NSGA-II use pymoo. Random initialisation uses 100 individuals
for 10 generations. Baseline-centred initialisation uses 40 for 25. Both run
on three physical requirements with seeds 0, 1 and 2. Each new manifest
records the installed pymoo version. The dependency range in
`requirements.txt` describes compatibility. The historical run manifests did
not record the exact pymoo build.

## Conditioning study

The nine new physical requirements have three points in each regime. The input
CSV expands them to 45 reporting rows. The three methods use matched schedules
and different model directories.

| Architecture | Conditioning |
|---|---|
| `neutral-film` | Trainable gain and shift. The multiplicative factor starts at one after PPO initialisation. |
| `beta-only` | Unit gain with a learned shift. |
| `concat-matched` | Direct concatenation with matched network capacity. |

```text
python scripts/train_study.py conditioning --execute
python scripts/evaluate_conditioning.py --models-root models/conditioning --results-root results/conditioning
```

The evaluator uses a 500-call budget per method, seed and physical
requirement. It records calls from an unfinished boundary trajectory and
excludes that trajectory from selection. The five reporting weights are
0.18, 0.34, 0.49, 0.66 and 0.82. The main and neutral-initialised FiLM
policies use separate checkpoints. Earlier experimental checkpoints with
custom Python module names may require their original environment.

## Records and recovery

- Training refuses to overwrite an existing run. Use `--seeds 1 2` on a
  training plan to limit it to those seeds. There is no automatic training
  restart from an intermediate checkpoint.
- Append `--resume` to an interrupted evaluation command to continue a
  matching run. Keep the input CSV, code and checkpoints unchanged.
- Training history stores per-episode condition names, termination reasons,
  validity flags and solver diagnostics. Call index zero is the reset.
  The generalisation evaluator records the call sequence in
  `candidate_progress.jsonl`. The conditioning evaluator also writes
  `xfoil_evaluations.csv` for each method and seed.
- A solver call is an attempted evaluation at the design angle. A missing
  convergence flag means unknown. An invalid aerodynamic result alone cannot
  establish why a solver output is missing. Initialisation is accounted for
  separately. Shared preferences do not create independent replications.

The original MIT copyright notice is retained in [LICENSE](LICENSE).
