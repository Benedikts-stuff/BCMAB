"""beta-TS: Thompson sampling from Beta distributions around linear estimates."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.linear.base import RidgeArmModels


class BetaThompsonSampling:
    """Samples reward and cost from ``Beta(k * mu, k * (1 - mu))`` with ``k = n_a * s / ||x||^2_{A^-1}``.

    The point estimates ``mu`` are clipped to ``[eps, 1 - eps]``. Each arm is played once first.
    """

    def __init__(self, n_arms: int, context_dim: int, s: float):
        self.n_arms = n_arms
        self.context_dim = context_dim
        self.s = s
        self.arm_counts = np.ones(n_arms)
        self.model = RidgeArmModels(n_arms, context_dim)

    def select_arm(self, context: np.ndarray, t: int) -> int:
        if t < self.n_arms:
            return t

        uncertainty = self.model.uncertainties(context)
        k = [self.arm_counts[arm] * self.s * 1 / uncertainty[arm] for arm in range(self.n_arms)]

        rewards = np.clip(self.model.expected_rewards(context), RATIO_EPS, 1 - RATIO_EPS)
        sampled_reward = np.array([np.random.beta(k[arm] * rewards[arm], k[arm] * (1 - rewards[arm]), 1)
                                   for arm in range(self.n_arms)])
        costs = np.clip(self.model.expected_costs(context), RATIO_EPS, 1 - RATIO_EPS)
        sampled_cost = np.array([np.random.beta(k[arm] * costs[arm], k[arm] * (1 - costs[arm]), 1)
                                 for arm in range(self.n_arms)])

        return np.argmax(sampled_reward / (sampled_cost + RATIO_EPS))

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.model.update(arm, context, reward, cost)
        self.arm_counts[arm] += 1
