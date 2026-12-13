"""GP Thompson sampling with the GP-UCB confidence schedule of Srinivas et al."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.gp.base import GPBandit


class GPTSSrinivas(GPBandit):
    """Samples reward and cost from ``N(mu, beta_t sigma^2)`` with ``beta_t = 2 log(2000 t^2 pi^2 / 0.6)``.

    ``delta`` is accepted for interface compatibility; the schedule uses a fixed 0.1. Each arm is
    played once first.
    """

    def __init__(self, n_arms: int, context_dim: int, delta: float = 0.1):
        super().__init__(n_arms, context_dim)
        self.delta = delta
        self.arm_counts = np.ones(n_arms)
        self.reward_prediction = 0  # posterior mean reward of the last chosen arm (read by EXP4)

    def compute_beta_t(self, t: int) -> float:
        return 2 * np.log(2000 * t**2 * np.pi**2 * 1 / (6 * 0.1))

    def select_arm(self, context: np.ndarray, t: int) -> int:
        if t < self.n_arms:
            return t

        rewards = []
        costs = []
        means = []
        for arm in range(self.n_arms):
            mu, sigma = self.gps[arm].predict(context.reshape(1, -1), return_std=True)
            means.append(mu.item())
            mu_c, sigma_c = self.gps_c[arm].predict(context.reshape(1, -1), return_std=True)
            beta_t = self.compute_beta_t(t)
            beta_t_c = self.compute_beta_t(t)
            rewards.append(np.random.normal(mu, np.sqrt(beta_t) * sigma))
            costs.append(np.random.normal(mu_c, np.sqrt(beta_t_c) * sigma_c))

        ratio = np.array(rewards) / (np.array(costs) + RATIO_EPS)
        arm = np.argmax(ratio)
        self.reward_prediction = means[arm]
        return arm

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.arm_counts[arm] += 1
        super().update(reward, cost, arm, context)
