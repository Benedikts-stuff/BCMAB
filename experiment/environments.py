"""Reward and cost functions of the benchmark environments.

Every environment maps a context to one expected value per arm. The runner instantiates one
object for the reward and one for the cost and calls ``reinitialize_weights`` at the start of
each run (reward with ``seed``, cost with ``seed + 42``), so every run sees new, reproducible
weights.
"""
from typing import Protocol, Sequence

import numpy as np

from experiment.data.process_data import load_facebook_data


class Environment(Protocol):
    """Expected reward (or cost) of every arm for a context."""

    def __call__(self, context: np.ndarray, t: int) -> Sequence[float]:
        ...

    def reinitialize_weights(self, seed: int) -> None:
        ...


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    """Scale every row whose sum exceeds 1 to sum 1 (in place), so ``w . x <= 1`` for ``x`` in [0, 1]^d."""
    for i in range(weights.shape[0]):
        row_sum = np.sum(weights[i])
        if row_sum > 1:
            weights[i] /= row_sum
    return weights


class Linear:
    """``clip(W x, 1e-8, 1)`` with per-arm weights drawn from ``Beta(a, b)``.

    ``a = b = 1`` gives uniform weights, ``a = b = 0.5`` the U-shaped variant of the thesis.
    """

    def __init__(self, n_arms: int, n_features: int, a: float, b: float):
        self.n_arms = n_arms
        self.a = a
        self.b = b
        self.n_features = n_features
        self.weights = np.array([np.random.beta(self.a, self.b, self.n_features) for _ in range(self.n_arms)])
        self.weights = normalize_weights(self.weights)

    def __call__(self, context: np.ndarray, t: int) -> np.ndarray:
        return np.clip(np.dot(self.weights, context), 1e-8, 1)

    def reinitialize_weights(self, seed: int) -> None:
        np.random.seed(seed)
        self.weights = np.array([np.random.beta(self.a, self.b, self.n_features) for _ in range(self.n_arms)])
        self.weights = normalize_weights(self.weights)


class NonLinear:
    """``clip(0.5 + 0.4 sin(5 w.x) - 0.1 (w.x)^2, 0, 1)`` with Beta-distributed weights."""

    def __init__(self, n_arms: int, n_features: int, a: float, b: float):
        self.n_arms = n_arms
        self.a = a
        self.b = b
        self.n_features = n_features
        self.weights = np.random.beta(a, b, (n_arms, n_features))
        self.weights = normalize_weights(self.weights)

    def __call__(self, context: np.ndarray, t: int) -> np.ndarray:
        dot_product = np.dot(self.weights, context)
        value = 0.5 + 0.4 * np.sin(5 * dot_product) - 0.1 * (dot_product ** 2)
        return np.clip(value, 0, 1)

    def reinitialize_weights(self, seed: int) -> None:
        np.random.seed(seed)
        self.weights = np.random.beta(self.a, self.b, (self.n_arms, self.n_features))
        self.weights = normalize_weights(self.weights)


class AdversarialLinear:
    """Linear values ``W x`` whose arm-to-weight assignment is reshuffled every 299 rounds."""

    def __init__(self, n_arms: int, n_features: int, a: float, b: float):
        self.n_arms = n_arms
        self.a = a
        self.b = b
        self.n_features = n_features
        self.weights = np.random.beta(a, b, (n_arms, n_features))
        self.weights = normalize_weights(self.weights)

    def __call__(self, context: np.ndarray, t: int) -> np.ndarray:
        if t % 299 == 0:
            np.random.shuffle(self.weights)
        return np.dot(self.weights, context)

    def reinitialize_weights(self, seed: int) -> None:
        np.random.seed(seed)
        self.weights = np.random.beta(self.a, self.b, (self.n_arms, self.n_features))
        self.weights = normalize_weights(self.weights)


class FacebookReward:
    """Expected reward of each campaign: GP-predicted CTR, clipped to [1e-8, 0.001] and scaled by 1000."""

    def __init__(self, n_arms: int):
        self.n_arms = n_arms
        self.models = load_facebook_data().train_gp_models_reward()

    def __call__(self, context: np.ndarray, t: int) -> list:
        return [np.clip(self.models[arm].predict(context.reshape(1, -1), return_std=False), 1e-8, 0.001)[0] * 1000
                for arm in range(self.n_arms)]

    def reinitialize_weights(self, seed: int) -> None:
        return


class FacebookCost:
    """Expected cost of each campaign: GP-predicted min-max scaled CPC (not clipped)."""

    def __init__(self, n_arms: int):
        self.n_arms = n_arms
        self.models = load_facebook_data().train_gp_models_cost()

    def __call__(self, context: np.ndarray, t: int) -> list:
        return [self.models[arm].predict(context.reshape(1, -1), return_std=False)[0] for arm in range(self.n_arms)]

    def reinitialize_weights(self, seed: int) -> None:
        return
