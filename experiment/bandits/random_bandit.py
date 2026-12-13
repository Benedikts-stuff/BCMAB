"""Uniformly random baseline."""
import numpy as np


class RandomBandit:
    """Plays an arm chosen uniformly at random and ignores all feedback."""

    def __init__(self, n_arms: int, context_dim: int):
        self.n_arms = n_arms
        self.context_dim = context_dim

    def select_arm(self, context: np.ndarray, t: int) -> int:
        return np.random.randint(0, self.n_arms)

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        return
