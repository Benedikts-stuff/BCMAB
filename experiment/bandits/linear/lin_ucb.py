"""LinUCB adapted to budgets: optimistic reward over pessimistic cost."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.linear.base import RidgeArmModels


class LinUCB:
    """LinUCB ratio index.

    Reward and cost bounds share the width ``(1 + sqrt(log(2(t + 1)) / 2)) * ||x||_{A^-1}``; the
    arm with the largest ``(reward + width) / (cost - width)`` is played.
    """

    def __init__(self, n_arms: int, context_dim: int):
        self.n_arms = n_arms
        self.context_dim = context_dim
        self.model = RidgeArmModels(n_arms, context_dim)

    def select_arm(self, context: np.ndarray, t: int) -> int:
        expected_rewards = self.model.expected_rewards(context)
        expected_costs = self.model.expected_costs(context)
        uncertainty = self.model.uncertainties(context)
        ci = (1 + np.sqrt(np.log(2 * (t + 1)) / 2)) * np.sqrt(uncertainty)

        upper = expected_rewards + ci
        lower = expected_costs - ci
        return np.argmax(upper / (lower + RATIO_EPS))

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.model.update(arm, context, reward, cost)
