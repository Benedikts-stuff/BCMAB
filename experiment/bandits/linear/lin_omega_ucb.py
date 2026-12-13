"""Lin omega-UCB: Wilson-score style bounds on linear reward and cost estimates."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.linear.base import RidgeArmModels


class LinOmegaUCB:
    """Ratio of an upper reward bound and a lower cost bound from the omega-UCB quadratic.

    For an arm with ``n`` pulls and estimate ``mu`` the bounds are the roots of
    ``(n + z^2 eta) w^2 - (2 n mu + z^2 eta) w + n mu^2 = 0`` with ``z = sqrt(2 p log(t + 2))``
    and ``eta = ||x||^2_{A^-1} / (mu (1 - mu))``. Each arm is played once first.
    """

    def __init__(self, n_arms: int, context_dim: int, p: float):
        self.n_arms = n_arms
        self.context_dim = context_dim
        self.p = p
        self.arm_counts = np.zeros(n_arms)
        self.model = RidgeArmModels(n_arms, context_dim)

    def _bound(self, b: np.ndarray, arm: int, context: np.ndarray, t: int, upper: bool) -> float:
        A_inv = np.linalg.inv(self.model.A[arm])
        theta_hat = A_inv.dot(b[arm])
        mu = theta_hat.dot(context)

        eta = np.dot(context, A_inv).dot(context) / (mu * (1 - mu))
        arm_count = self.arm_counts[arm]
        z = np.sqrt(2 * self.p * np.log(t + 2))

        A = arm_count + z**2 * eta
        B = 2 * arm_count * mu + z**2 * eta
        C = arm_count * mu**2
        x = np.sqrt((B**2 / (4 * A**2)) - (C / A))
        if upper:
            return (B / (2 * A)) + x
        return (B / (2 * A)) - x + RATIO_EPS

    def select_arm(self, context: np.ndarray, t: int) -> int:
        if t < self.n_arms:
            return t

        upper = np.array([self._bound(self.model.b_reward, arm, context, t, True) for arm in range(self.n_arms)])
        lower = np.array([self._bound(self.model.b_cost, arm, context, t, False) for arm in range(self.n_arms)])
        return np.argmax(upper / lower)

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.model.update(arm, context, reward, cost)
        self.arm_counts[arm] += 1
