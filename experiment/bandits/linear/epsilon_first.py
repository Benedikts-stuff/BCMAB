"""Linear epsilon-first: explore with a fixed share of the budget, then exploit."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.linear.base import RidgeArmModels


class LinEpsilonFirst:
    """Plays uniformly at random until ``epsilon * budget`` is spent, then greedily by ratio.

    The models are only updated during the exploration phase.
    """

    def __init__(self, context_dim: int, n_arms: int, epsilon: float, budget: float):
        self.context_dim = context_dim
        self.n_arms = n_arms
        self.alpha = epsilon
        self.total_budget = budget
        self.exploration_budget = self.alpha * self.total_budget
        self.model = RidgeArmModels(n_arms, context_dim)

    def select_arm(self, context: np.ndarray, t: int) -> int:
        if self.exploration_budget > 0:
            return np.random.choice(self.n_arms)
        expected_rewards = self.model.expected_rewards(context)
        expected_costs = self.model.expected_costs(context)
        return np.argmax(expected_rewards / (expected_costs + RATIO_EPS))

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        if self.exploration_budget > 0:
            self.model.update(arm, context, reward, cost)
            self.exploration_budget -= cost
