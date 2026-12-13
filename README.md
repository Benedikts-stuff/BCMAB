<h1 align="center">BCMAB</h1>

<p align="center"><i>Budgeted Contextual Multi-Armed Bandits: code of my B.Sc. thesis at KIT (2025)</i></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
    <img src=".github/assets/banner-light.svg" alt="BCMAB — Context-aware bandit algorithms under a budget" width="100%">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.15-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.15">
  <img src="https://img.shields.io/badge/scikit--learn-1.5-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn 1.5">
  <img src="https://img.shields.io/badge/NumPy-2.1-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy 2.1">
  <img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="License MIT">
</p>

<p align="center"><b>24 budget-aware contextual bandit configurations (linear, Gaussian-process and neural) benchmarked on synthetic data and real ad-campaign data.</b></p>

Ads, recommendations and experiments all have to pick an action that pays off while spending a
limited budget, and the best action depends on the context. This repository extends greedy, UCB,
Thompson-sampling and EXP4 bandits to the budgeted contextual setting, with linear, Gaussian-process
and neural models of reward and cost, and evaluates them with 50 seeded runs per algorithm at budget
B = 1000. On an environment built from real Facebook ad-campaign data, GP Thompson sampling reaches a
final cumulative regret of 2.46 ± 0.34, against 177.49 ± 5.14 for plain LinUCB.

<p align="center"><img src=".github/assets/results-facebook-thompson.png" alt="Cumulative regret over normalized spent budget (left) and distribution of the final regret per run (right) for six Thompson-sampling variants on the Facebook ad-campaign environment" width="85%"></p>
<p align="center"><i>Thompson-sampling variants on the Facebook ad-campaign environment (B = 1000, 50 runs, 95 % error bars). The violins share the legend above, so their axis has no tick labels.</i></p>

## Highlights

- **24 algorithm configurations in three families** ([`experiment/config.py`](experiment/config.py)):
  greedy (b-greedy with linear, GP and neural models, ε-first with linear and GP models, linear
  ε-greedy, plus an EXP4 ensemble over four of the bandits), UCB (c-LinUCB, m-LinUCB, LinUCB,
  budget-CB, ω-UCB with linear, GP and neural models, GP-UCB, improved GP-UCB) and Thompson sampling
  (linear, c-TS, β-TS, two GP-TS schedules, GP β-TS).
- **Six benchmark settings** ([`experiment/environments.py`](experiment/environments.py)): linear
  reward and cost with uniform or Beta(0.5, 0.5) weights, each with continuous or Bernoulli feedback,
  a non-linear `sin` reward, and the Facebook environment; plus an adversarial variant whose weights
  are reshuffled every 299 rounds.
- **A real-data environment**: three campaigns of the Facebook ad-campaign dataset (761 ad groups)
  are the arms; contexts are drawn from an impression-weighted Gaussian KDE and per-campaign GP
  regressors give the expected click-through rate (reward) and cost per click (cost)
  ([`experiment/data/process_data.py`](experiment/data/process_data.py)).
- **Checked reproducibility**: seed = run index. Re-running the current code on macOS arm64 with the
  pinned versions, but torch 2.5.1 (the PyTorch version of the thesis runs), reproduced 310 of 313
  checked logged runs bit for bit
  ([`experiment/results/reproduction_check.csv`](experiment/results/reproduction_check.csv)): the
  linear algorithms at seeds 0-2 in every log of the six settings, and the GP, neural and EXP4
  algorithms at seed 0 in the linear and non-linear logs and the Facebook UCB and Thompson-sampling
  logs (there are no Facebook logs of the greedy family or EXP4). The three exceptions and the
  effect of the newer pinned PyTorch on the neural bandits are described under Results.
- **Parallel runs and thesis-style figures**: 50 runs per algorithm in worker processes, cumulative
  regret over normalized budget with 95 % intervals and violins of the final regret
  ([`experiment/plotting.py`](experiment/plotting.py)).

## Quickstart

Python 3.12. `requirements.txt` pins the versions the reproduction checks ran with, except PyTorch:
it pins torch 2.15.0 instead of 2.5.1 because of known security vulnerabilities in 2.5.1. This only
affects the neural bandits (see [PyTorch version](#pytorch-version)).

```bash
git clone https://github.com/Benedikts-stuff/BCMAB.git && cd BCMAB
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run the tests (one to two minutes; the exact-reproduction tests run on macOS arm64 with the pinned
NumPy and are skipped elsewhere):

```bash
python -m unittest discover -s tests -t .
```

Run the UCB family on the linear setting with 4 runs and a small budget (a few minutes). Logs and
the figure go to `outputs/experiments/`:

```bash
python -m experiment.run_experiments --settings linear --families ucb --n-runs 4 --budget 100
```

The figures use LaTeX fonts (libertine, newtxmath, sourcesanspro); without a TeX installation add
`--no-latex`. Without arguments, `run_experiments` runs the full thesis grid (6 settings × 3
families × 50 runs at B = 1000), which takes hours. `python -m experiment.run_experiments --help`
lists all options. New runs never write into `experiment/logs/` or `experiment/plots/`, the thesis
results. The scripts in `scripts/` redraw the remaining thesis figures into `outputs/figures/`, for
example:

```bash
python -m scripts.figures.adaptive_epsilon
```

## How it works

```mermaid
flowchart LR
  A["Context x_t<br/>uniform [0,1]^5 or Facebook KDE"] --> B["Bandit<br/>select_arm(x_t, t)"]
  B --> C["Environment<br/>reward r_a(x), cost c_a(x)"]
  C --> D["Bandit update<br/>ridge regression · GP · neural net"]
  C --> E["Regret<br/>clip(max r/c − r_a/c_a, 0, 1)"]
  D --> F{"Budget left?"}
  E --> F
  F -- yes --> A
  F -- no --> G["Log CSV"] --> H["Interpolate on 100 budget points<br/>mean ± 95 % CI, violins"]
```

In every round the runner ([`experiment/runner.py`](experiment/runner.py)) samples a context, asks
the bandit for one of three arms, reveals that arm's reward and cost and charges the expected cost to
the budget of 1000. The per-round regret compares the chosen reward/cost ratio with the best one and
is clipped to [0, 1]. The bandits differ in how they model reward and cost (per-arm ridge regression,
Gaussian processes or small MLPs) and in how they trade off exploration: optimistic ratios (UCB),
posterior samples (Thompson sampling), decaying random exploration (greedy) or exponential weights
over other bandits (EXP4).

## Results

Mean final cumulative regret ± 95 % interval (1.96 · standard error, normal approximation) over 50
runs at B = 1000; lower is better. Source: [`experiment/results/final_regret_summary.csv`](experiment/results/final_regret_summary.csv),
computed by `python -m experiment.summarize_logs` from the original logs. "Re-run" is the outcome of
[`experiment/results/reproduction_check.csv`](experiment/results/reproduction_check.csv). Both tables
are selections; the summary file has all 178 rows.

**Facebook ad-campaign environment** (the ten lowest of the 17 UCB and Thompson-sampling
configurations, and plain LinUCB)

| Algorithm | Final regret | Re-run |
|---|---:|---|
| GP TS Chowdhury | 2.46 ± 0.34 | identical (seed 0) |
| GP TS Srinivas | 3.51 ± 0.53 | identical (seed 0) |
| GP ω-UCB | 4.16 ± 0.14 | identical (seed 0) |
| GP UCB | 6.07 ± 1.62 | identical (seed 0) |
| GP β-TS | 6.94 ± 0.17 | identical (seed 0) |
| i-GP UCB | 10.16 ± 9.54 | identical (seed 0) |
| c-LinUCB Xia | 10.48 ± 0.59 | identical (seeds 0-2) |
| budget CB | 10.64 ± 1.00 | identical (seeds 0-2) |
| β-TS | 13.03 ± 0.25 | identical (seeds 0-2) |
| m-LinUCB Xia | 15.18 ± 0.67 | identical (seeds 0-2) |
| LinUCB | 177.49 ± 5.14 | identical (seeds 0-2) |

**Synthetic linear setting** (from the greedy, UCB and Thompson-sampling logs: the seven lowest final
regrets that reproduce, the best of the greedy log and plain LinUCB; EXP4 from
`experiment_exp4_logs_linear_hybrid.csv`)

| Algorithm | Family | Final regret | Re-run |
|---|---|---:|---|
| c-LinUCB Xia | UCB | 5.11 ± 0.58 | identical (seeds 0-2) |
| GP ω-UCB | UCB | 7.73 ± 0.46 | identical (seed 0) |
| GP TS Chowdhury | TS | 9.12 ± 0.60 | identical (seed 0) |
| EXP4 | EXP4 | 9.12 ± 0.67 | identical (seed 0) |
| m-LinUCB Xia | UCB | 9.19 ± 1.03 | identical (seeds 0-2) |
| Lin ω-UCB | UCB | 9.49 ± 0.52 | identical (seeds 0-2) |
| β-TS | TS | 13.63 ± 0.67 | identical (seeds 0-2) |
| Contextual c-TS | TS | 14.25 ± 0.63 | identical (seeds 0-2) |
| Linear b-Greedy | greedy | 17.19 ± 1.55 | identical (seeds 0-2) |
| LinUCB | UCB | 251.50 ± 17.68 | identical (seeds 0-2) |

Three logged runs do not match the current code: GP TS Srinivas in the Thompson-sampling logs of the
linear and non-linear settings and GP First in the linear greedy log. The re-runs match the later
EXP4-experiment logs of the same settings instead, so these three logs most likely come from an
earlier revision of the two algorithms; they are not used in the tables above. Not every row of the
summary was re-checked (`rerun_check` says which were).
All result figures of the thesis are in [`experiment/plots/`](experiment/plots/) (contents listed in its README).

### PyTorch version

The thesis runs and the reproduction checks used torch 2.5.1. `requirements.txt` pins torch 2.15.0
instead, because 2.5.1 has known security vulnerabilities (among them CVE-2025-32434 and
CVE-2026-24747). Only the two neural bandits (Neural b-Greedy and Neural ω-UCB) use PyTorch, and
most of their individual runs are not reproduced with 2.15.0: weight initialization, data
shuffling, forward passes and gradients are unchanged, but the Adam updates differ in the last bits,
and once an arm choice flips the run follows a different trajectory. Two comparisons at B = 1000 on
macOS arm64 show the size of the effect:

- Seeds 0-4 in the linear, non-linear and Facebook settings (30 runs): 6 runs were identical, the
  other 24 diverged after 897 to 1823 rounds. The final cumulative regret changed by at most 0.70
  per run in absolute terms and by at most 3.1 % in relative terms; the five-seed means changed by
  at most 0.15.
- Seeds 7, 11 and 23 in the linear Bernoulli and linear Beta settings (12 runs): no run was
  identical, the runs diverged after 715 to 1874 rounds and their lengths differed by up to
  11 rounds. In the linear Bernoulli setting, where the final regret is in the hundreds, the final
  regret changed by up to 23.6 per run (6.1 %); in the linear Beta setting by up to 0.67 (2.7 %).

The changes go in both directions and are of the order of the seed-to-seed variation. The few-seed
means shifted by less than the half-widths of the 95 % intervals of the corresponding 50-run means
of the thesis ([`experiment/results/final_regret_summary.csv`](experiment/results/final_regret_summary.csv);
there is no Facebook log of the greedy family).
With torch 2.5.1, all 25 runs of the first comparison that have a thesis log matched it bit for
bit. With the pinned torch 2.15.0, `check_reproduction` reports six of the seven neural rows of
`reproduction_check.csv` as different (304 instead of 310 of 313 identical). The other algorithms do
not use PyTorch; their re-runs (seeds 0-2 of all 22 configurations in the linear and Facebook
settings, B = 100) were identical with both versions. The tests pass with both versions.

To reproduce the neural results of the thesis bit for bit (macOS arm64), install torch 2.5.1 with
the other pinned versions in a separate environment outside the repository and use it only for
that:

```bash
python3.12 -m venv ../bcmab-torch251 && source ../bcmab-torch251/bin/activate
grep -v '^torch==' requirements.txt > ../requirements-torch251.txt
pip install -r ../requirements-torch251.txt torch==2.5.1
```

## Project structure

```text
experiment/
  bandits/            linear/ · gp/ · neural/ · exp4/ algorithm implementations
  data/               Facebook dataset, pre-processing, context samplers
  config.py           algorithm families and benchmark settings
  environments.py     reward and cost functions
  runner.py           one seeded run; executor.py runs many in parallel
  plotting.py         interpolation and thesis figures
  run_experiments.py  command-line entry point
  grid_search.py      parameter tuning of the linear bandits
  summarize_logs.py   final-regret table from the logs
  check_reproduction.py  re-runs seeds and compares them with the logs
  plots/              thesis figures (PDF)
  results/            final-regret summary and reproduction checks
scripts/
  adversarial_demo/   EXP3 vs. UCB in an adversarial bandit (thesis figure)
  figures/            other thesis figures (exploration rate, Beta densities, non-linear reward, KDE)
tests/                reproduction, smoke, data, config, executor, plotting, CLI and grid-search tests
```

## Background

This is the code of my bachelor's thesis *Leveraging Context Information in Budgeted Multi-Armed
Bandits* at the Karlsruhe Institute of Technology (KIT), Department of Informatics, 2025
([PDF](https://benedikt-engel.me/BachelorArbeit.pdf)). The original logs of the thesis runs (about
1.4 GB) are not part of the repository; `summarize_logs` and `check_reproduction` need them in
`experiment/logs/` and write to `outputs/results/`.

The Facebook ad-campaign data in [`experiment/data/`](experiment/data/) is a cleaned subset of a
public dataset from Kaggle and is subject to its own terms; the MIT license below covers the code only.

## License

Released under the MIT license — see [LICENSE](LICENSE).

<p align="center"><sub>Built by <a href="https://github.com/Benedikts-stuff">Benedikt Engel</a></sub></p>
