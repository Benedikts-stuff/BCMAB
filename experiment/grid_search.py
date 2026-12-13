"""Grid search over one parameter of a linear bandit in the linear setting.

For every candidate value the algorithm is run ``--n-runs`` times (seed = run index) with budget
``--budget``; the value with the lowest final cumulative regret is written to
``<out-dir>/results_grid_search.csv`` (one column per algorithm with rows algorithm, regret and
parameter, the format of ``experiment/results_grid_search.csv``).

By default the final regret of the first run (run index 0) decides, which is how the tracked
``experiment/results_grid_search.csv`` was produced. ``--select-by mean`` uses the mean final
regret over all runs instead, which is less noisy.

Usage (from the repository root)::

    python -m experiment.grid_search --algorithm "LinUCB Tor" --budget 10000 --n-runs 30
"""
import argparse
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple, Type

import numpy as np
import pandas as pd

from experiment.bandits.linear.beta_thompson_sampling import BetaThompsonSampling
from experiment.bandits.linear.budget_confidence_ball import BudgetCB
from experiment.bandits.linear.budget_greedy import LinBudgetGreedy
from experiment.bandits.linear.c_lin_ucb import CLinUCB
from experiment.bandits.linear.c_lin_ucb_xia import XiaCLinUCB
from experiment.bandits.linear.c_thompson_sampling import CThompsonSampling
from experiment.bandits.linear.epsilon_first import LinEpsilonFirst
from experiment.bandits.linear.fixed_c_lin_ucb_tor import FixedTorCLinUCB
from experiment.bandits.linear.fixed_lin_ucb import FixedLinUCB
from experiment.bandits.linear.fixed_lin_ucb_tor import FixedTorLinUCB
from experiment.bandits.linear.lin_omega_ucb import LinOmegaUCB
from experiment.bandits.linear.thompson_sampling import ThompsonSampling
from experiment.config import N_FEATURES, SETTINGS
from experiment.executor import Executor
from experiment.plotting import interp_plot

RANGES_GREEDY = [0.001, 0.005, 0.01]
RANGES_FIRST = [0.7, 0.8, 0.9, 1, 1.2]
RANGES_XIA = [0.2, 0.4, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0]
RANGES_OMEGA = [0.001, 0.005, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35]
RANGES_THOMPSON = [0.001, 0.005, 0.01, 0.05, 0.1, 0.15]
RANGES_BETA_THOMPSON = [500, 800, 1000, 2000, 10000]

#: label -> (bandit class, name of the tuned parameter, candidate values)
PARAMETER_GRIDS: Dict[str, Tuple[Type, str, List[float]]] = {
    "LinGreedy": (LinBudgetGreedy, "epsilon", RANGES_GREEDY),
    "LinFirst": (LinEpsilonFirst, "epsilon", RANGES_FIRST),
    "XiaLinCUCB": (XiaCLinUCB, "alpha", RANGES_XIA),
    "LinOmegaUCB": (LinOmegaUCB, "p", RANGES_OMEGA),
    "ThompsonSampling": (ThompsonSampling, "v", RANGES_THOMPSON),
    "betaThompsonSampling": (BetaThompsonSampling, "s", RANGES_BETA_THOMPSON),
    "CThompsonSampling": (CThompsonSampling, "v", RANGES_THOMPSON),
    "Fixed LinCUCB Tor": (FixedTorCLinUCB, "delta", RANGES_FIRST),
    "Fixed LinUCB Tor": (FixedTorLinUCB, "delta", RANGES_FIRST),
    "budget CB": (BudgetCB, "budget", RANGES_XIA),
    "LinUCB": (FixedLinUCB, "delta", RANGES_XIA),
    "LinUCB Tor": (FixedTorLinUCB, "delta", RANGES_XIA),
    "c-LinUCB": (CLinUCB, "delta", RANGES_XIA),
}


def bandit_params(algorithm: str, value: float, budget: float) -> Dict[str, Any]:
    bandit_class, name, _ = PARAMETER_GRIDS[algorithm]
    params = {"context_dim": N_FEATURES, "n_arms": 3, name: value}
    if bandit_class is LinEpsilonFirst:
        params["budget"] = budget
    return params


def run_grid_search(algorithm: str, budget: float, n_runs: int, out_dir: Path, select_by: str = "first-run",
                    values: List[float] = None) -> pd.DataFrame:
    """Evaluate every candidate value and return the best one in the results-file layout."""
    bandit_class, _, grid = PARAMETER_GRIDS[algorithm]
    values = grid if values is None else values
    setting = SETTINGS["linear"]
    reward_function, cost_function = setting.make_functions()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "grid_search_logs.csv"

    best = None
    for value in values:
        executor = Executor([(algorithm, bandit_class, bandit_params(algorithm, value, budget))], reward_function,
                            cost_function, setting.context_class, n_features=N_FEATURES, n_runs=n_runs, b=budget,
                            filename=log_file, bernoulli=setting.bernoulli)
        executor.run_all(overwrite=True)

        summed = interp_plot(log_file)["summed"]
        regret = summed.iloc[0] if select_by == "first-run" else float(np.nanmean(summed))
        print(f"{algorithm} {value}: final regret {regret:.4f}", flush=True)
        if best is None or best["regret"] > regret:
            best = {"algorithm": algorithm, "regret": regret, "parameter": value}

    return pd.DataFrame({algorithm: best})


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Grid search over one parameter of a linear bandit.")
    parser.add_argument("--algorithm", choices=sorted(PARAMETER_GRIDS), default="LinUCB Tor")
    parser.add_argument("--budget", type=float, default=10000)
    parser.add_argument("--n-runs", type=int, default=30)
    parser.add_argument("--values", type=float, nargs="+", help="candidate values (default: the built-in grid)")
    parser.add_argument("--select-by", choices=["first-run", "mean"], default="first-run")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs") / "grid_search")
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore")
    results = run_grid_search(args.algorithm, args.budget, args.n_runs, args.out_dir, args.select_by, args.values)
    results.to_csv(args.out_dir / "results_grid_search.csv")
    print(results)


if __name__ == "__main__":
    main()
