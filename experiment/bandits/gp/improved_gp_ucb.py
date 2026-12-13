"""Improved GP-UCB (i-GP UCB) with information-gain based confidence widths."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.gp.base import GPBandit, information_gain


class ImprovedGPUCB(GPBandit):
    """Index ``(mu_r + beta_r sqrt(K_r)) / (mu_c - beta_c sqrt(K_c))``.

    ``beta = B + R sqrt(2 (gain + 1 + log(2 / delta)))``, where ``B`` and ``B_c`` are running
    maxima of the posterior-mean norms and ``gain`` is the information gain of the posterior
    covariance. Each arm is played once first.
    """

    def __init__(self, n_arms: int, context_dim: int, delta: float = 0.1):
        super().__init__(n_arms, context_dim)
        self.B = 1
        self.B_c = 1
        self.R = 1
        self.delta = delta

    def compute_beta_t(self, gain: float, B: float) -> float:
        return B + self.R * np.sqrt(2 * (gain + 1 + np.log(2 / self.delta)))

    def select_arm(self, context: np.ndarray, t: int) -> int:
        if t < self.n_arms:
            return t

        rewards, costs = [], []
        for arm in range(self.n_arms):
            mu, K_t = self.gps[arm].predict(context.reshape(1, -1), return_cov=True)
            mu_c, K_t_c = self.gps_c[arm].predict(context.reshape(1, -1), return_cov=True)

            gain = information_gain(K_t, self.gps[arm].alpha)
            gain_c = information_gain(K_t_c, self.gps_c[arm].alpha)

            self.B = max(self.B, np.sqrt(np.sum(mu ** 2)))
            self.B_c = max(self.B_c, np.sqrt(np.sum(mu_c ** 2)))

            beta_t = self.compute_beta_t(gain, self.B)
            beta_t_c = self.compute_beta_t(gain_c, self.B_c)

            rewards.append(mu + beta_t * np.sqrt(K_t))
            costs.append(mu_c - beta_t_c * np.sqrt(K_t_c) + RATIO_EPS)

        return np.argmax(np.array(rewards) / np.array(costs))
