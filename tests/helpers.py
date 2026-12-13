"""Shared helpers for the test suite."""
import platform
import warnings

import numpy as np

from experiment.config import N_FEATURES, SETTINGS
from experiment.runner import Runner

#: Exact float reproduction depends on the BLAS/LAPACK build and library versions. The reference
#: values were recorded on macOS arm64 (Accelerate) with the versions in requirements.txt and
#: torch 2.5.1; the short neural reference runs also match with torch 2.15.0.
REFERENCE_PLATFORM = platform.system() == "Darwin" and platform.machine() == "arm64" and np.__version__ == "2.1.2"


def run_once(label, bandit_class, params, setting="linear", budget=15, seed=0):
    """Run one seeded simulation in-process and return its log DataFrame."""
    warnings.filterwarnings("ignore")
    spec = SETTINGS[setting]
    reward_function, cost_function = spec.make_functions()
    runner = Runner(label, bandit_class, params, reward_function, cost_function, spec.context_class, N_FEATURES,
                    n_runs=1, b=budget, bernoulli=spec.bernoulli)
    return runner.run_single(seed, seed)
