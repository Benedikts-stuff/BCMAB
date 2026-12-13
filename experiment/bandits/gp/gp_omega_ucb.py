"""GP omega-UCB: omega-UCB bounds around GP posterior means."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.gp.base import GPBandit


class GPOmegaUCB(GPBandit):
    """Ratio of omega-UCB upper reward and lower cost bounds, widened by ``0.5 log(1 + sigma^2 / 0.01^2)``.

    ``z = sqrt(2 p log(t + 2))`` and ``eta = 1``. Each arm is played once first.
    """

    def __init__(self, n_arms: int, context_dim: int, p: float):
        super().__init__(n_arms, context_dim)
        self.arm_counts = np.ones(n_arms)
        self.p = p

    def calculate_upper_confidence_bound(self, context: np.ndarray, t: int) -> np.ndarray:
        upper = []
        for i in range(self.n_arms):
            mu_r, sigma = self.gps[i].predict(context.reshape(1, -1), return_std=True)
            arm_count = self.arm_counts[i]
            z = np.sqrt(2 * self.p * np.log(t + 2))
            eta = 1

            A = arm_count + z**2 * eta
            B = 2 * arm_count * mu_r + z**2 * eta  # the general form has a factor (M - m) = 1 here
            C = arm_count * mu_r**2
            gain = 0.5 * np.log(1 + sigma ** 2 / 0.01 ** 2)
            x = np.sqrt(np.clip((B**2 / (4 * A**2)) - (C / A), 0, None))
            ucb = np.clip((B / (2 * A)) + gain * x, 0, 1)
            upper.append(ucb[0])
        return np.array(upper)

    def calculate_lower_confidence_bound(self, context: np.ndarray, t: int) -> np.ndarray:
        lower = []
        for i in range(self.n_arms):
            mu_c, sigma = self.gps_c[i].predict(context.reshape(1, -1), return_std=True)
            arm_count = self.arm_counts[i]
            z = np.sqrt(2 * self.p * np.log(t + 2))
            eta = 1

            A = arm_count + z**2 * eta
            B = 2 * arm_count * mu_c + z**2 * eta  # the general form has a factor (M - m) = 1 here
            C = arm_count * mu_c**2
            x = np.sqrt(np.clip((B**2 / (4 * A**2)) - (C / A), 0, None))
            gain = 0.5 * np.log(1 + sigma ** 2 / 0.01 ** 2)
            omega_c = np.clip((B / (2 * A)) - gain * x, RATIO_EPS, 1)
            lower.append(omega_c[0])
        return np.array(lower)

    def select_arm(self, context: np.ndarray, t: int) -> int:
        if t < self.n_arms:
            return t
        upper = self.calculate_upper_confidence_bound(context, t)
        lower = self.calculate_lower_confidence_bound(context, t)
        return np.argmax(upper / lower)

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.arm_counts[arm] += 1
        super().update(reward, cost, arm, context)
