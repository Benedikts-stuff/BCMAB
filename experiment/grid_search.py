"""Grid search over the parameter ``delta`` of LinUCB Tor in the linear setting.

For every candidate value the algorithm is run 30 times (seed = run index) with budget 10000; the
value with the lowest final cumulative regret of the first run (run index 0) is written to
``<out-dir>/results_grid_search.csv`` (one column per algorithm with rows algorithm, regret and
parameter). This is how the tracked ``experiment/results_grid_search.csv`` was produced.

Usage (from the repository root)::

    python -m experiment.grid_search
"""
import argparse
import warnings
from pathlib import Path
from typing import List

import pandas as pd

from experiment.bandits.linear.fixed_lin_ucb_tor import FixedTorLinUCB
from experiment.config import N_FEATURES, SETTINGS
from experiment.executor import Executor
from experiment.plotting import interp_plot

ALGORITHM = "LinUCB Tor"
RANGES_XIA = [0.2, 0.4, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0]


def run_grid_search(budget: float, n_runs: int, out_dir: Path, values: List[float] = RANGES_XIA) -> pd.DataFrame:
    """Evaluate every candidate value and return the best one in the results-file layout."""
    setting = SETTINGS["linear"]
    reward_function, cost_function = setting.make_functions()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "grid_search_logs.csv"

    best = None
    for value in values:
        params = {"context_dim": N_FEATURES, "n_arms": 3, "delta": value}
        executor = Executor([(ALGORITHM, FixedTorLinUCB, params)], reward_function, cost_function,
                            setting.context_class, n_features=N_FEATURES, n_runs=n_runs, b=budget,
                            filename=log_file, bernoulli=setting.bernoulli)
        executor.run_all(overwrite=True)

        regret = interp_plot(log_file)["summed"].iloc[0]
        print(f"{ALGORITHM} {value}: final regret {regret:.4f}", flush=True)
        if best is None or best["regret"] > regret:
            best = {"algorithm": ALGORITHM, "regret": regret, "parameter": value}

    return pd.DataFrame({ALGORITHM: best})


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Grid search over delta of LinUCB Tor.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs") / "grid_search")
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore")
    results = run_grid_search(10000, 30, args.out_dir)
    results.to_csv(args.out_dir / "results_grid_search.csv")
    print(results)


if __name__ == "__main__":
    main()
