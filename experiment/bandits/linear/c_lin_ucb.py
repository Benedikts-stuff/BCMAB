"""c-LinUCB with the LinUCB confidence width on the reward only (grid-search candidate)."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.linear.base import RidgeArmModels


class CLinUCB:
    """Ratio index ``(reward + width) / cost`` with the LinUCB width ``(1 + sqrt(log(2(t+1))/2)) ||x||_{A^-1}``.

    ``delta`` is accepted for interface compatibility with the grid search but not used.
    """

    def __init__(self, n_arms: int, context_dim: int, delta: float):
        self.n_arms = n_arms
        self.context_dim = context_dim
        self.delta = delta
        self.model = RidgeArmModels(n_arms, context_dim)

    def select_arm(self, context: np.ndarray, t: int) -> int:
        ratio = []
        for arm in range(self.n_arms):
            A_inv = np.linalg.inv(self.model.A[arm])
            expected_reward = np.dot(self.model.theta_reward[arm], context)
            expected_cost = np.dot(self.model.theta_cost[arm], context)
            uncertainty = context.dot(A_inv).dot(context)
            ci = (1 + np.sqrt(np.log(2 * (t + 1)) / 2)) * np.sqrt(uncertainty)
            ratio.append((expected_reward + ci) / (expected_cost + RATIO_EPS))
        return np.argmax(ratio)

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.model.update(arm, context, reward, cost)
