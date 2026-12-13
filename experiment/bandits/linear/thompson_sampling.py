"""Contextual Thompson sampling with Gaussian posteriors for reward and cost."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.linear.base import RidgeArmModels


class ThompsonSampling:
    """Samples ``theta ~ N(theta_hat, v^2 inv(A))`` for reward and cost and plays the best sampled ratio."""

    def __init__(self, n_arms: int, context_dim: int, v: float):
        self.n_arms = n_arms
        self.context_dim = context_dim
        self.variance = v
        self.model = RidgeArmModels(n_arms, context_dim)

    def sample_theta(self, mean: np.ndarray) -> np.ndarray:
        return np.array([
            np.random.multivariate_normal(mean[arm], self.variance**2 * np.linalg.inv(self.model.A[arm]))
            for arm in range(self.n_arms)
        ])

    def select_arm(self, context: np.ndarray, t: int) -> int:
        theta_r = self.sample_theta(self.model.theta_reward)
        theta_c = self.sample_theta(self.model.theta_cost)

        rewards = np.array([np.dot(theta_r[arm], context) for arm in range(self.n_arms)])
        costs = np.array([np.dot(theta_c[arm], context) for arm in range(self.n_arms)])
        return np.argmax(rewards / (costs + RATIO_EPS))

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.model.update(arm, context, reward, cost)
