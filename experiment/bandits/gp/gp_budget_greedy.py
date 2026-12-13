"""GP b-greedy: decaying epsilon-greedy on GP posterior means."""
import numpy as np

from experiment.bandits.gp.base import GPBandit


class GPBudgetGreedy(GPBandit):
    """Explores with probability ``min(1, epsilon * K / (t + 1))``, otherwise plays ``argmax mu_r / mu_c``."""

    def __init__(self, n_arms: int, context_dim: int, epsilon: float):
        super().__init__(n_arms, context_dim)
        self.epsilon = epsilon
        self.reward_prediction = 0  # posterior mean reward of the last greedy choice (read by EXP4)

    def select_arm(self, context: np.ndarray, t: int) -> int:
        epsilon = min(1, self.epsilon * (self.n_arms / (t + 1)))

        if np.random.rand() < epsilon:
            return np.random.choice(self.n_arms)

        rewards = []
        costs = []
        for arm in range(self.n_arms):
            mu, _ = self.gps[arm].predict(context.reshape(1, -1), return_cov=True)
            mu_c, _ = self.gps_c[arm].predict(context.reshape(1, -1), return_cov=True)
            rewards.append(mu.item())
            costs.append(mu_c.item())

        arm = np.argmax(np.array(rewards) / np.array(costs))
        self.reward_prediction = rewards[arm]
        return arm
