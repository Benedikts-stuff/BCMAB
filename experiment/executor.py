"""Runs a list of algorithms in one environment and logs them to one CSV file."""
import os
from typing import Any, Dict, List, Tuple, Type, Union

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
        if os.path.exists(self.filename):
            os.remove(self.filename)

        for algo_name, bandit_class, bandit_params in self.algorithms:
            print(f"Running experiment for {algo_name}...", flush=True)
            runner = Runner(algo_name, bandit_class, bandit_params, self.reward_function, self.cost_function,
                            self.generator, self.n_features, self.n_runs, self.budget, self.filename, self.bernoulli)
            runner.run_experiment()
