"""Runs a list of algorithms in one environment and logs them to one CSV file."""
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple, Type, Union

from experiment.logger import append_to_csv
from experiment.runner import Runner

AlgorithmSpec = Tuple[str, Type, Dict[str, Any]]

#: Folders with the logs and figures of the thesis runs; the executor never writes into them.
PROTECTED_DIRS = (Path(__file__).resolve().parent / "logs", Path(__file__).resolve().parent / "plots")


def is_inside(path: Union[str, os.PathLike], directory: Union[str, os.PathLike]) -> bool:
    """Whether ``path`` is ``directory`` or lies below it.

    Existing folders are compared by identity (``os.path.samefile``), which also catches other
    spellings of the same folder on case-insensitive file systems such as the macOS default;
    paths that do not exist yet are compared case-insensitively.
    """
    path, directory = Path(path).resolve(), Path(directory).resolve()
    for candidate in (path, *path.parents):
        if candidate.exists() and directory.exists():
            if os.path.samefile(candidate, directory):
                return True
        elif str(candidate).casefold() == str(directory).casefold():
            return True
    return False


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

    def run_all(self, overwrite: bool = False) -> None:
        """Run every algorithm and append its log to ``filename`` from this (single) process.

        Rows are ordered by algorithm (in list order), run index and round. An existing
        ``filename`` is only replaced if ``overwrite`` is set; otherwise ``FileExistsError`` is
        raised before anything runs. Files inside :data:`PROTECTED_DIRS` are refused even with
        ``overwrite``, so the thesis logs cannot be lost.
        """
        for protected in PROTECTED_DIRS:
            if is_inside(self.filename, protected):
                raise PermissionError(f"refusing to write {self.filename}: {protected} holds the thesis results")
        if os.path.exists(self.filename):
            if not overwrite:
                raise FileExistsError(f"{self.filename} already exists; pass overwrite=True to replace it")
            os.remove(self.filename)
        os.makedirs(os.path.dirname(os.path.abspath(self.filename)), exist_ok=True)

        for algo_name, bandit_class, bandit_params in self.algorithms:
            print(f"Running experiment for {algo_name}...", flush=True)
            runner = Runner(algo_name, bandit_class, bandit_params, self.reward_function, self.cost_function,
                            self.generator, self.n_features, self.n_runs, self.budget, self.bernoulli)
            append_to_csv(runner.run_experiment(), self.filename)
