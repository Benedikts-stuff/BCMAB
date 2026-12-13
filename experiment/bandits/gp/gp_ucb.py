"""GP-UCB for budgets: GP upper reward bound over GP lower cost bound."""
import numpy as np

from experiment.bandits.gp.base import GPBandit


class GPUCB(GPBandit):
    """Index ``(mu_r + sqrt(beta_t) sigma_r) / (mu_c - sqrt(beta_t) sigma_c + gamma)``.

    ``beta_t = 2 log(d t^2 pi^2 / (6 * 0.1))`` with ``d = 2000``. Each arm is played once first.
    """

    def __init__(self, n_arms: int, context_dim: int, gamma: float):
        super().__init__(n_arms, context_dim)
        self.gamma = gamma
        self.d = 2000  # mean cost * budget: uniform cost (mean 0.5) and budget 1000

    def calculate_upper_confidence_bound(self, context: np.ndarray, t: int) -> np.ndarray:
        ucb_values = []
        for arm in range(self.n_arms):
            mu, sigma = self.gps[arm].predict(context.reshape(1, -1), return_std=True)
            beta = 2 * np.log(self.d * t**2 * np.pi**2 / (6 * 0.1))
            ucb = mu + np.sqrt(beta) * sigma
            ucb_values.append(ucb[0])
        return np.array(ucb_values)

    def calculate_lower_confidence_bound(self, context: np.ndarray, t: int) -> np.ndarray:
        lcb_values = []
        for arm in range(self.n_arms):
            mu, sigma = self.gps_c[arm].predict(context.reshape(1, -1), return_std=True)
            beta = 2 * np.log(self.d * t**2 * np.pi**2 * 1 / (6 * 0.1))
            lcb = mu - np.sqrt(beta) * sigma
            lcb_values.append(lcb[0] + self.gamma)
        return np.array(lcb_values)

    def select_arm(self, context: np.ndarray, t: int) -> int:
        if t < self.n_arms:
            return t

        upper = self.calculate_upper_confidence_bound(context, t)
        lower = self.calculate_lower_confidence_bound(context, t)
        return np.argmax(upper / lower)
