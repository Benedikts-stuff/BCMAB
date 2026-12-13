"""Neural b-greedy: decaying epsilon-greedy on neural reward and cost estimates."""
import numpy as np
import torch

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.neural.network import TRAIN_LIMIT, NeuralBandit


class NeuralBudgetGreedy(NeuralBandit):
    """Explores with probability ``min(1, alpha * K / (t + 1))``, otherwise plays the best predicted ratio.

    Each arm is played once first.
    """

    def __init__(self, n_arms: int, context_dim: int, alpha: float):
        super().__init__(n_arms, context_dim)
        self.alpha = alpha

    def select_arm(self, context: np.ndarray, t: int) -> int:
        if t < self.n_arms:
            return t

        epsilon = min(1, self.alpha * (self.n_arms / (t + 1)))
        if np.random.rand() < epsilon:
            return np.random.randint(self.n_arms)

        x = torch.tensor(context, dtype=torch.double).unsqueeze(0)
        with torch.no_grad():
            rewards = np.array([self.models[a](x).numpy().squeeze(0) for a in range(self.n_arms)])
            costs = np.array([self.models_c[a](x).numpy().squeeze(0) for a in range(self.n_arms)])
        return np.argmax(rewards / (costs + RATIO_EPS))

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.contexts_seen[arm].append(context)
        self.rewards_seen[arm].append(reward)
        self.costs_seen[arm].append(cost)

        if sum(len(v) for v in self.contexts_seen) < TRAIN_LIMIT:
            self._train_arm(arm)
