"""Linear b-greedy: epsilon-greedy with an exploration rate that decays over rounds."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.linear.base import RidgeArmModels


class LinBudgetGreedy:
    """Explores with probability ``min(1, epsilon * K / (t + 1))``, otherwise plays the best ratio.

    Each arm is played once first.
    """

    def __init__(self, context_dim: int, n_arms: int, epsilon: float):
        self.context_dim = context_dim
        self.n_arms = n_arms
        self.alpha = epsilon
        self.model = RidgeArmModels(n_arms, context_dim)

    def select_arm(self, context: np.ndarray, t: int) -> int:
        if t < self.n_arms:
            return t

        epsilon = min(1, self.alpha * (self.n_arms / (t + 1)))
        if np.random.rand() < epsilon:
            return np.random.choice(self.n_arms)
        expected_rewards = self.model.expected_rewards(context)
        expected_costs = self.model.expected_costs(context)
        return np.argmax(expected_rewards / (expected_costs + RATIO_EPS))

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.model.update(arm, context, reward, cost)
