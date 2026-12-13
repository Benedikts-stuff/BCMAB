"""GP First: GP-based epsilon-first with an information-weighted exploration budget."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.gp.base import GPBandit, information_gain


class GPEpsilonFirst(GPBandit):
    """Explores uniformly until ``epsilon * budget`` is spent, then plays ``argmax mu_r / mu_c``.

    During exploration each cost is charged with the factor ``max(2 / (mean gain_c + mean gain), 1)``,
    so exploration ends sooner while the GPs still learn a lot per sample. The GPs are only
    updated during exploration.
    """

    def __init__(self, n_arms: int, context_dim: int, budget: float, epsilon: float = 0.1):
        super().__init__(n_arms, context_dim)
        self.epsilon = epsilon
        self.budget = budget
        self.exploration_budget = self.epsilon * self.budget
        self.gain = [1 for _ in range(n_arms)]
        self.gain_c = [1 for _ in range(n_arms)]

    def select_arm(self, context: np.ndarray, t: int) -> int:
        if self.exploration_budget > 0:
            self.gain = []
            self.gain_c = []
            for arm in range(self.n_arms):
                _, K_t = self.gps[arm].predict(context.reshape(1, -1), return_cov=True)
                _, K_t_c = self.gps_c[arm].predict(context.reshape(1, -1), return_cov=True)
                self.gain.append(information_gain(K_t, self.gps[arm].alpha))
                self.gain_c.append(information_gain(K_t_c, self.gps_c[arm].alpha))
            return np.random.choice(self.n_arms)

        rewards = []
        costs = []
        for arm in range(self.n_arms):
            mu, _ = self.gps[arm].predict(context.reshape(1, -1), return_cov=True)
            mu_c, _ = self.gps_c[arm].predict(context.reshape(1, -1), return_cov=True)
            rewards.append(mu.item())
            costs.append(mu_c.item())

        return np.argmax(np.array(rewards) / (np.array(costs) + RATIO_EPS))

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        if self.exploration_budget > 0:
            self.exploration_budget -= np.clip(2 / (np.mean(self.gain_c) + np.mean(self.gain)), 1, None) * cost
            super().update(reward, cost, arm, context)
