# Risk-Aware Robot Navigation — COGS 188 Final Project

This package contains an **independent, executed implementation based on the uploaded proposal**. It is not a copy of the team's existing project. Review the code, results, academic collaboration rules, and implementation choices before submitting. At report creation the original GitHub main branch had no implementation or results; no files have been pushed there by this workflow.

## Contents
- `FinalProject_RiskAwareNavigation.ipynb`: editable final-report notebook; figures are embedded.
- `FinalProject_RiskAwareNavigation.pdf`: report for team review and eventual submission.
- `experiment.py`: actual simulator, first-visit Monte Carlo, Q-learning, nominal A* with replanning, validation checks, tuning and evaluation.
- `analyze.py`: aggregate metrics, validate episode/transition counts, generate figures.
- `make_report.py`: creates the notebook/PDF using the measured results and report prose. The prose discusses the saved run; if experiments are modified, review the prose and update any hard-coded interpretations before regenerating.
- `results/`: actual CSV logs and map/seed configuration; `summary.csv` contains aggregate metrics.
- `figures/`: four report figures.

## Reproduce
Use Python 3.12 or 3.13 in an isolated environment. From this directory:

```bash
python -m pip install -r requirements.txt
python experiment.py
python analyze.py
python make_report.py
```

The original run used Python 3.13, NumPy, Numba, and a Linux Intel Xeon CPU. Numba's first execution compiles the kernels. `make_report.py` requires WeasyPrint and its native dependencies; if not available, use the provided PDF or export the notebook via Jupyter. New runs overwrite CSVs and timing results may vary. Check the narrative against any changed run.

## Experiment design
24×24 map, 17 actions, four hazard phases, five conditions, five final seeds, 100 evaluation episodes per seed/algorithm/condition. Each final RL run has exactly 250,000 transitions. MC uses first-visit sample averages; its logged `alpha` is a placeholder and not used. A* uses a known nominal transition graph, not future random errors. The simulator uses a precomputed transition table for efficient sampling. No Gymnasium package or physical robot is required. All data are synthetic.

Evaluation event codes: 0 timeout, 1 goal, 2 collision. Transition event code 0 indicates a nonterminal transition. State ID = (phase × 24 + y) × 24 + x. Movement outcome codes: 0 nominal, 1 fail, 2 clockwise, 3 counterclockwise. Action IDs 0–7 are one-cell directions; 8–15 are the same directions with two-cell length; 16 is wait. Each episode begins at phase 0. See `experiment.py` for precise direction order and collision rules.

## Result provenance
The saved experiment includes 12,500,000 final RL training steps, 3,500,000 tuning steps, 7,500 final evaluation episodes and 840,520 final evaluation transitions. MC obtained zero final successes; this negative finding is preserved. The report distinguishes successful routes from collisions and timeouts.