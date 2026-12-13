"""GP Thompson sampling with the confidence schedule of Chowdhury and Gopalan."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.gp.base import GPBandit, information_gain


class GPTSChowdhury(GPBandit):
    """Samples from ``N(mu, beta_t^2 K)`` with ``beta_t = B + R sqrt(2 (gain + 1 + log(2 / delta)))``.

    ``B`` and ``B_c`` are running maxima of the posterior-mean norms (reward and cost) and
    ``gain`` is the information gain of the posterior covariance. Each arm is played once first.
    """

    def __init__(self, n_arms: int, context_dim: int, delta: float = 0.1):
        super().__init__(n_arms, context_dim)
        self.delta = delta
        self.B = 1  # running upper bound on the RKHS norm of the reward function
        self.B_c = 1  # same for the cost function
        self.R = 1  # reward scale
        self.reward_prediction = 0  # posterior mean reward of the last chosen arm (read by EXP4)

    def compute_beta_t(self, gain: float, B: float) -> float:
        return B + self.R * np.sqrt(2 * (gain + 1 + np.log(2 / self.delta)))

    def select_arm(self, context: np.ndarray, t: int) -> int:
        if t < self.n_arms:
            return t

        rewards = []
        costs = []
        means = []
        for arm in range(self.n_arms):
            mu, K_t = self.gps[arm].predict(context.reshape(1, -1), return_cov=True)
            means.append(mu.item())
            mu_c, K_t_c = self.gps_c[arm].predict(context.reshape(1, -1), return_cov=True)

            self.B = max(self.B, np.sqrt(np.sum(mu ** 2)))
            self.B_c = max(self.B_c, np.sqrt(np.sum(mu_c ** 2)))

            gain = information_gain(K_t, self.gps[arm].alpha)
            gain_c = information_gain(K_t_c, self.gps_c[arm].alpha)

            beta_t = self.compute_beta_t(gain, self.B)
            beta_t_c = self.compute_beta_t(gain_c, self.B_c)

            rewards.append(np.random.normal(mu, beta_t * np.sqrt(K_t)))
            costs.append(np.random.normal(mu_c, beta_t_c * np.sqrt(K_t_c)))

        ratio = np.array(rewards) / (np.array(costs) + RATIO_EPS)
        arm = np.argmax(ratio)
        self.reward_prediction = means[arm]
        return arm
