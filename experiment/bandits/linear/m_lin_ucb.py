"""m-LinUCB (Xia et al.): clipped optimistic reward over clipped pessimistic cost."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.linear.base import RidgeArmModels


class MLinUCB:
    """Index ``min(r_a + e_a, 1) / max(c_a - e_a, RATIO_EPS)`` with ``e_a = alpha * sqrt(log(t + 1) / n_a)``."""

    def __init__(self, n_arms: int, context_dim: int, alpha: float):
        self.n_arms = n_arms
        self.context_dim = context_dim
        self.alpha = alpha
        self.arm_counts = np.ones(n_arms)
        self.model = RidgeArmModels(n_arms, context_dim)

    def select_arm(self, context: np.ndarray, t: int) -> int:
        expected_rewards = self.model.expected_rewards(context)
        expected_costs = self.model.expected_costs(context)
        bonus = np.array([self.alpha * np.sqrt(np.log(t + 1) / self.arm_counts[arm]) for arm in range(self.n_arms)])

        index = np.clip(expected_rewards + bonus, None, 1) / np.clip(expected_costs - bonus, RATIO_EPS, None)
        return np.argmax(index)

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.model.update(arm, context, reward, cost)
        self.arm_counts[arm] += 1
