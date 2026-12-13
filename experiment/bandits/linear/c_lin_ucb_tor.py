"""c-LinUCB (Tor-style): optimism on the reward only."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.linear.base import RidgeArmModels


class TorCLinUCB:
    """Ratio index ``(reward + width) / cost`` with the count-based width of :class:`TorLinUCB`.

    ``budget`` is accepted for interface compatibility but not used.
    """

    def __init__(self, n_arms: int, context_dim: int, budget: float):
        self.n_arms = n_arms
        self.context_dim = context_dim
        self.arm_counts = np.ones(n_arms)
        self.model = RidgeArmModels(n_arms, context_dim)

    def select_arm(self, context: np.ndarray, t: int) -> int:
        expected_rewards = self.model.expected_rewards(context)
        expected_costs = self.model.expected_costs(context)
        a = (t + 1) * np.log(t + 1) + 1
        ci = np.sqrt(np.clip(2 * np.log(a) / self.arm_counts, 0, None))

        upper = expected_rewards + ci
        lower = expected_costs
        return np.argmax(upper / (lower + RATIO_EPS))

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        self.model.update(arm, context, reward, cost)
        self.arm_counts[arm] += 1
