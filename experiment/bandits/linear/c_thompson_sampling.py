"""Contextual c-TS: Thompson sampling on the reward, point estimate for the cost."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.linear.thompson_sampling import ThompsonSampling


class CThompsonSampling(ThompsonSampling):
    """Samples only the reward parameters; the cost uses the ridge estimate."""

    def select_arm(self, context: np.ndarray, t: int) -> int:
        theta_r = self.sample_theta(self.model.theta_reward)

        rewards = np.array([np.dot(theta_r[arm], context) for arm in range(self.n_arms)])
        costs = self.model.expected_costs(context)
        return np.argmax(rewards / (costs + RATIO_EPS))
