"""Neural omega-UCB: omega-UCB bounds around neural reward and cost estimates."""
import numpy as np
import torch

from experiment.bandits.neural.network import TRAIN_LIMIT, NeuralBandit


class NeuralOmegaUCB(NeuralBandit):
    """Ratio of the omega-UCB upper reward bound and lower cost bound with ``z = sqrt(2 p log t)``.

    Each arm is played once first.
    """

    def __init__(self, n_arms: int, context_dim: int, p: float):
        super().__init__(n_arms, context_dim)
        self.arm_counts = np.ones(n_arms, dtype=np.float64)
        self.p = p

    def select_arm(self, context: np.ndarray, t: int) -> int:
        if t < self.n_arms:
            self.contexts_seen[t].append(context)
            return t

        x = torch.tensor(context, dtype=torch.double).unsqueeze(0)
        with torch.no_grad():
            mu_r = np.array([self.models[a](x).numpy().squeeze(0).item() for a in range(self.n_arms)])
            mu_c = np.array([self.models_c[a](x).numpy().squeeze(0).item() for a in range(self.n_arms)])

        z = np.sqrt(2 * self.p * np.log(t))

        A = self.arm_counts + z**2
        B_r = 2 * self.arm_counts * mu_r + z**2
        B_c = 2 * self.arm_counts * mu_c + z**2
        C_r = self.arm_counts * mu_r**2
        C_c = self.arm_counts * mu_c**2

        x_r = np.sqrt(np.clip((B_r**2 / (4 * A**2)) - (C_r / A), 0, None))
        x_c = np.sqrt(np.clip((B_c**2 / (4 * A**2)) - (C_c / A), 0, None))

        omega_r = (B_r / (2 * A)) + x_r
        omega_c = (B_c / (2 * A)) - x_c

        arm = np.argmax(omega_r / omega_c)
        self.contexts_seen[arm].append(context)
        return arm

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.arm_counts[arm] += 1
        self.rewards_seen[arm].append(reward)
        self.costs_seen[arm].append(cost)

        if sum(len(v) for v in self.contexts_seen) < TRAIN_LIMIT:
            self._train_arm(arm)
