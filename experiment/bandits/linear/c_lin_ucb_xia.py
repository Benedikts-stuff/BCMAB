"""c-LinUCB (Xia et al.): ratio of point estimates plus a count-based bonus."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.linear.base import RidgeArmModels


class XiaCLinUCB:
    """Index ``r_a / c_a + alpha * sqrt(log(t + 1) / n_a) / c_a`` with linear estimates of r and c."""

    def __init__(self, n_arms: int, context_dim: int, alpha: float):
        self.n_arms = n_arms
        self.context_dim = context_dim
        self.alpha = alpha
        self.arm_counts = np.ones(n_arms)
        self.model = RidgeArmModels(n_arms, context_dim)
        self.reward_prediction = 0  # estimated reward of the last chosen arm (read by EXP4)

    def select_arm(self, context: np.ndarray, t: int) -> int:
        expected_rewards = self.model.expected_rewards(context)
        expected_costs = self.model.expected_costs(context)
        bonus = np.array([self.alpha * np.sqrt(np.log(t + 1) / self.arm_counts[arm]) for arm in range(self.n_arms)])

        index = expected_rewards / (expected_costs + RATIO_EPS) + bonus / (expected_costs + RATIO_EPS)
        arm = np.argmax(index)
        self.reward_prediction = expected_rewards[arm]
        return arm

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.model.update(arm, context, reward, cost)
        self.arm_counts[arm] += 1
