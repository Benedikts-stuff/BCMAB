"""Budget-CB: confidence-ball bandit with optimistic reward and cost vectors."""
import numpy as np

from experiment.bandits.linear.base import RidgeArmModels


class BudgetCB:
    """Moves the reward estimate towards and the cost estimate away from ``x`` by ``epsilon_t``.

    ``epsilon_t = C * sqrt(d log(1 + t L^2 / (rho d)) + 2 log(1/delta) + S sqrt(rho))`` with
    ``delta = 1 / budget``; the index is ``min(<x, v_r>, 1) / max(<x, v_c>, lambda)``.
    """

    def __init__(self, n_arms: int, context_dim: int, budget: float):
        self.d = context_dim
        self.n_arms = n_arms
        self.rho = 2  # ridge regularisation (1 is the textbook default)
        self.delta = 1 / budget  # confidence parameter
        self.L = 5  # bound on ||x||_2
        self.S = 1  # bound on ||theta||_2
        self.C = 0.001  # scale of the confidence radius (0.001 and 0.005 work well)
        self.lamda = 0.0001  # lower bound on the cost of every arm
        self.model = RidgeArmModels(n_arms, context_dim, reg=self.rho)

    def calculate_epsilon(self, t: int) -> float:
        return self.C * np.sqrt(np.clip(
            self.d * np.log(1 + t * self.L**2 / (self.rho * self.d)) + 2 * np.log(1 / self.delta) + self.S * np.sqrt(
                self.rho), 0, None))

    def select_arm(self, context: np.ndarray, t: int) -> int:
        epsilon = self.calculate_epsilon(t)

        if t < self.n_arms:
            return t

        values = []
        for i in range(self.n_arms):
            A_inv = np.linalg.inv(self.model.A[i])
            mu_r = np.dot(A_inv, self.model.b_reward[i])
            mu_c = np.dot(A_inv, self.model.b_cost[i])

            direction = mu_c - context
            norm_direction = direction / np.linalg.norm(direction)
            v_c_min = mu_c + epsilon * norm_direction

            direction = context - mu_r
            norm_direction = direction / np.linalg.norm(direction)
            v_r_max = mu_r + epsilon * norm_direction

            values.append(min(np.dot(context, v_r_max), 1) / max(np.dot(context, v_c_min), self.lamda))

        return np.argmax(np.array(values))

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.model.update_statistics(arm, context, reward, cost)
