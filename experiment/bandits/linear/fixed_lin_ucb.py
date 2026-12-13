"""LinUCB variant with a clipped cost lower bound (grid-search candidate, not in the thesis grid)."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.linear.base import RidgeArmModels


class FixedLinUCB:
    """LinUCB whose pessimistic cost estimate is clipped to at least ``RATIO_EPS``.

    ``delta`` is accepted for interface compatibility with the grid search but not used.
    """

    def __init__(self, n_arms: int, context_dim: int, delta: float):
        self.n_arms = n_arms
        self.context_dim = context_dim
        self.delta = delta
        self.model = RidgeArmModels(n_arms, context_dim)

    def select_arm(self, context: np.ndarray, t: int) -> int:
        expected_rewards = self.model.expected_rewards(context)
        expected_costs = self.model.expected_costs(context)
        uncertainty = self.model.uncertainties(context)
        ci = (1 + np.sqrt(np.log(2 * (t + 1)) / 2)) * np.sqrt(uncertainty)

        upper = expected_rewards + ci
        lower = np.clip(expected_costs - ci, RATIO_EPS, None)
        return np.argmax(upper / lower)

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.model.update(arm, context, reward, cost)
