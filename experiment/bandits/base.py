"""Common interface of all budgeted contextual bandits in this package."""
from typing import Protocol

import numpy as np

#: Small constant that keeps reward/cost ratios finite when a cost estimate is zero.
RATIO_EPS = 1e-8


class BudgetedBandit(Protocol):
    """A learner that picks one of ``n_arms`` arms per round and observes reward and cost.

    The experiment runner calls ``select_arm`` once per round and then ``update`` with the
    observed reward and cost of the chosen arm. A run ends when the budget is spent.
    """

    def select_arm(self, context: np.ndarray, t: int) -> int:
        """Return the arm to play in round ``t`` (0-based) for ``context``."""
        ...

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        """Incorporate the observed ``reward`` and ``cost`` of ``arm`` played at ``context``."""
        ...
