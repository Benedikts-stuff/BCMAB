"""Shared Gaussian-process machinery of the GP bandits."""
import numpy as np
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C

from experiment.bandits.gp.gpr import BoundedIterGPR

#: The GPs are refitted after every update until this many observations have been collected.
REFIT_LIMIT = 500


def make_gp() -> BoundedIterGPR:
    """GP with kernel ``C(1.0) * RBF(0.2)``, ``alpha = 1e-6`` and 10 optimizer restarts."""
    kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=0.2, length_scale_bounds=(1e-5, 2))
    return BoundedIterGPR(kernel=kernel, alpha=1e-6, normalize_y=True, n_restarts_optimizer=10)


def information_gain(K: np.ndarray, noise: float) -> float:
    """``max(0.5 * log det(I + K / noise), 1e-3)`` for a posterior covariance ``K``."""
    sign, logdet = np.linalg.slogdet(np.identity(K.shape[0]) + K / noise)
    return max(0.5 * logdet, 1e-3)


class GPBandit:
    """Base class holding one reward GP and one cost GP per arm.

    ``update`` stores the observation and refits both GPs of the played arm (reward first,
    then cost) as long as fewer than :data:`REFIT_LIMIT` observations were collected in total.
    Subclasses implement ``select_arm``.
    """

    def __init__(self, n_arms: int, context_dim: int):
        self.n_arms = n_arms
        self.context_dim = context_dim
        self.gps = [make_gp() for _ in range(n_arms)]
        self.gps_c = [make_gp() for _ in range(n_arms)]
        self.arm_contexts = [[] for _ in range(n_arms)]
        self.arm_rewards = [[] for _ in range(n_arms)]
        self.arm_costs = [[] for _ in range(n_arms)]

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.arm_contexts[arm].append(context)
        self.arm_rewards[arm].append(reward)
        self.arm_costs[arm].append(cost)

        if sum(len(v) for v in self.arm_contexts) < REFIT_LIMIT:
            self.gps[arm].fit(np.array(self.arm_contexts[arm]), np.array(self.arm_rewards[arm]))
            self.gps_c[arm].fit(np.array(self.arm_contexts[arm]), np.array(self.arm_costs[arm]))
