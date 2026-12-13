"""GP beta-TS: Beta-distributed samples around GP posterior means."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.gp.base import GPBandit, information_gain


class GPBetaTS(GPBandit):
    """Samples from ``Beta(k mu, k (1 - mu))`` with ``k = clip(1 / gain, 1, n_a) * n_a``.

    ``gain`` is the information gain of the GP posterior covariance at the context, so the
    concentration grows as the GP becomes certain. Each arm is played once first.
    """

    def __init__(self, n_arms: int, context_dim: int, delta: float = 0.1):
        super().__init__(n_arms, context_dim)
        self.delta = delta
        self.arm_counts = np.ones(n_arms)

    def select_arm(self, context: np.ndarray, t: int) -> int:
        if t < self.n_arms:
            return t

        rewards = []
        costs = []
        for arm in range(self.n_arms):
            mu, K_t = self.gps[arm].predict(context.reshape(1, -1), return_cov=True)
            mu_c, K_t_c = self.gps_c[arm].predict(context.reshape(1, -1), return_cov=True)

            gain = information_gain(K_t, self.gps[arm].alpha)
            gain_c = information_gain(K_t_c, self.gps_c[arm].alpha)

            scale = np.clip(1 / gain, 1.0, self.arm_counts[arm])
            scale_c = np.clip(1 / gain_c, 1.0, self.arm_counts[arm])

            sampled_reward = np.random.beta(np.clip(scale * self.arm_counts[arm] * mu, RATIO_EPS, None),
                                            np.clip(scale * self.arm_counts[arm] * (1 - mu), RATIO_EPS, None))
            sampled_cost = np.random.beta(np.clip(scale_c * self.arm_counts[arm] * mu_c, RATIO_EPS, None),
                                          np.clip(scale_c * self.arm_counts[arm] * (1 - mu_c), RATIO_EPS, None))

            rewards.append(sampled_reward)
            costs.append(sampled_cost)

        return np.argmax(np.array(rewards) / np.array(costs))

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.arm_counts[arm] += 1
        super().update(reward, cost, arm, context)
