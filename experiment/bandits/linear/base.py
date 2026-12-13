"""Per-arm ridge regression shared by all linear bandits."""
import numpy as np


class RidgeArmModels:
    """Independent ridge-regression models of reward and cost for every arm.

    Each arm ``a`` keeps one design matrix ``A[a] = reg * I + sum x x^T`` that is shared by the
    reward and cost models, and the response vectors ``b_reward[a]`` and ``b_cost[a]``. After
    every update the estimates are ``theta = inv(A) @ b``.

    The arithmetic (explicit inverse, per-arm dot products) is kept exactly as in the thesis
    experiments so that the logged runs remain bit-for-bit reproducible.
    """

    def __init__(self, n_arms: int, dim: int, reg: float = 1):
        self.n_arms = n_arms
        self.dim = dim
        self.A = np.array([reg * np.identity(dim) for _ in range(n_arms)])
        self.b_reward = np.zeros((n_arms, dim))
        self.b_cost = np.zeros((n_arms, dim))
        self.theta_reward = np.zeros((n_arms, dim))
        self.theta_cost = np.zeros((n_arms, dim))

    def update(self, arm: int, context: np.ndarray, reward: float, cost: float) -> None:
        """Add one observation of ``arm`` and refresh its parameter estimates."""
        self.update_statistics(arm, context, reward, cost)
        A_inv = np.linalg.inv(self.A[arm])
        self.theta_reward[arm] = A_inv.dot(self.b_reward[arm])
        self.theta_cost[arm] = A_inv.dot(self.b_cost[arm])

    def update_statistics(self, arm: int, context: np.ndarray, reward: float, cost: float) -> None:
        """Add one observation without recomputing ``theta`` (for bandits that solve on demand)."""
        self.A[arm] += np.outer(context, context)
        self.b_reward[arm] += reward * context
        self.b_cost[arm] += cost * context

    def expected_rewards(self, context: np.ndarray) -> np.ndarray:
        """Point estimate ``theta_reward[a] . x`` for every arm."""
        return np.array([np.dot(self.theta_reward[a], context) for a in range(self.n_arms)])

    def expected_costs(self, context: np.ndarray) -> np.ndarray:
        """Point estimate ``theta_cost[a] . x`` for every arm."""
        return np.array([np.dot(self.theta_cost[a], context) for a in range(self.n_arms)])

    def uncertainties(self, context: np.ndarray) -> np.ndarray:
        """Squared Mahalanobis norm ``x^T inv(A[a]) x`` for every arm."""
        A_inv = np.array([np.linalg.inv(self.A[a]) for a in range(self.n_arms)])
        return np.array([context.dot(A_inv[a]).dot(context) for a in range(self.n_arms)])
