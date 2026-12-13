"""Runs a list of algorithms in one environment and logs them to one CSV file."""
import os
from typing import Any, Dict, List, Tuple, Type, Union

from experiment.logger import append_to_csv
from experiment.runner import Runner

AlgorithmSpec = Tuple[str, Type, Dict[str, Any]]


class Executor:
    """Runs every ``(label, bandit_class, params)`` in ``algorithms`` for ``n_runs`` seeded runs."""

    def __init__(self, algorithms: List[AlgorithmSpec], reward_function, cost_function, generator: Type,
                 n_features: int, n_runs: int, b: float, filename: Union[str, os.PathLike], bernoulli: bool):
        self.algorithms = algorithms
        self.reward_function = reward_function
        self.cost_function = cost_function
        self.generator = generator
        self.n_features = n_features
        self.n_runs = n_runs
        self.budget = b
        self.filename = filename
        self.bernoulli = bernoulli

    def run_all(self) -> None:
        """Run every algorithm and append its log to ``filename`` from this (single) process.

        Rows are ordered by algorithm (in list order), run index and round.
        """
        if os.path.exists(self.filename):
            os.remove(self.filename)

        for algo_name, bandit_class, bandit_params in self.algorithms:
            print(f"Running experiment for {algo_name}...", flush=True)
            runner = Runner(algo_name, bandit_class, bandit_params, self.reward_function, self.cost_function,
                            self.generator, self.n_features, self.n_runs, self.budget, self.bernoulli)
            append_to_csv(runner.run_experiment(), self.filename)
