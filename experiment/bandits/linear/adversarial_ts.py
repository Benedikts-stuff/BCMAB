"""Thompson sampling that forgets its models every 300 rounds (for adversarial settings)."""
import numpy as np

from experiment.bandits.base import RATIO_EPS
from experiment.bandits.linear.base import RidgeArmModels
from experiment.bandits.linear.thompson_sampling import ThompsonSampling


class AdversarialThompsonSampling(ThompsonSampling):
    """Contextual TS with clipped samples and a full model reset every 300 rounds."""

    def select_arm(self, context: np.ndarray, t: int) -> int:
        theta_r = self.sample_theta(self.model.theta_reward)
        theta_c = self.sample_theta(self.model.theta_cost)

        rewards = np.clip(np.array([np.dot(theta_r[arm], context) for arm in range(self.n_arms)]), 0, 1)
        costs = np.clip(np.array([np.dot(theta_c[arm], context) for arm in range(self.n_arms)]), RATIO_EPS, 1)

        if t % 300 == 0:
            self.reset()

        return np.argmax(rewards / costs)

    def reset(self) -> None:
        self.model = RidgeArmModels(self.n_arms, self.context_dim)
