"""Re-run single seeds of the thesis experiments and compare them with the original logs.

The original logs (``experiment/logs/*.csv``, about 1.4 GB) are not part of the repository.
For each algorithm and seed the run is repeated with the current code and compared row by row
(reward, cumulative regret, normalized used budget) with the logged run; the comparison is
exact, not approximate. Results are appended to ``--out`` (default
``outputs/results/reproduction_check.csv``); the tracked ``experiment/results/reproduction_check.csv``
collects the checks of the thesis logs.

Usage (from the repository root)::

    python -m experiment.check_reproduction --setting linear \\
        --logs experiment/logs/experiment_logs_linear_ucb.csv --seeds 0 1 2 --jobs 8
"""
import argparse
import os
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import multiprocess as mp
import numpy as np
import pandas as pd

from experiment.config import BUDGET, N_FEATURES, SETTINGS, algorithm_families
from experiment.runner import Runner

VALUE_COLUMNS = ["reward", "cumulative_regret", "normalized_used_budget"]
DEFAULT_OUT = Path("outputs") / "results" / "reproduction_check.csv"


def algorithm_specs(budget: float) -> Dict[str, Tuple[type, dict]]:
    """Label -> (class, parameters) over all configured families."""
    return {label: (cls, params) for family in algorithm_families(budget).values() for label, cls, params in family}


def read_log(path: Path) -> pd.DataFrame:
    """Read a thesis log with exact float parsing (``round_trip``); drops repeated header rows."""
    df = pd.read_csv(path, low_memory=False, float_precision="round_trip")
    df = df[df["round"] != "round"]
    for column in ["round", "run_index", "seed"]:
        df[column] = df[column].astype(int)
    for column in VALUE_COLUMNS:
        df[column] = df[column].astype(float)
    return df


def rerun(job: Tuple[str, str, int, float]) -> pd.DataFrame:
    setting_name, label, seed, budget = job
    warnings.filterwarnings("ignore")
    setting = SETTINGS[setting_name]
    cls, params = algorithm_specs(budget)[label]
    reward_function, cost_function = setting.make_functions()
    runner = Runner(label, cls, params, reward_function, cost_function, setting.context_class, N_FEATURES,
                    n_runs=1, b=budget, bernoulli=setting.bernoulli)
    return runner.run_single(seed, seed)


def compare(rerun_log: pd.DataFrame, logged: pd.DataFrame) -> dict:
    logged = logged.sort_values("round")
    same_length = len(rerun_log) == len(logged)
    identical = same_length and np.array_equal(rerun_log[VALUE_COLUMNS].values, logged[VALUE_COLUMNS].values)
    return {"rounds_rerun": len(rerun_log), "rounds_log": len(logged), "bit_identical": bool(identical),
            "final_regret_rerun": rerun_log["cumulative_regret"].iloc[-1],
            "final_regret_log": logged["cumulative_regret"].iloc[-1]}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Compare re-runs of single seeds with the thesis logs.")
    parser.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    parser.add_argument("--logs", type=Path, nargs="+", required=True, help="thesis log files of this setting")
    parser.add_argument("--algorithms", nargs="+", help="labels to check (default: every configured label in the logs)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--budget", type=float, default=BUDGET)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    logs = {path: read_log(path) for path in args.logs}
    known = algorithm_specs(args.budget)
    labels: List[str] = args.algorithms or sorted({label for df in logs.values() for label in df["algorithm"].unique()
                                                   if label in known})
    jobs = [(args.setting, label, seed, args.budget) for label in labels for seed in args.seeds]

    with mp.get_context("spawn").Pool(min(args.jobs, len(jobs))) as pool:
        reruns = pool.map(rerun, jobs)

    rows = []
    for (_, label, seed, _), rerun_log in zip(jobs, reruns):
        for path, df in logs.items():
            logged = df[(df["algorithm"] == label) & (df["seed"] == seed)]
            if logged.empty:
                continue
            row = {"log_file": path.name, "setting": args.setting, "algorithm": label, "seed": seed}
            row.update(compare(rerun_log, logged))
            rows.append(row)
            print(f"{path.name} | {label} | seed {seed} | bit_identical={row['bit_identical']}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, mode="a", index=False, header=not args.out.exists())


if __name__ == "__main__":
    main()
