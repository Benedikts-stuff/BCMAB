"""Reward generators for the EXP3-vs-UCB demo: an adversary that reshuffles the arm means and a fixed one."""
import random
from typing import List


class Adversary:
    """Returns the arm means, reshuffled every 50 rounds (the list is shuffled in place)."""

    def __init__(self, rewards: List[float], seed: int):
        random.seed(seed)
        self.rewards = rewards

    def dynamically_changing_rewards(self, round: int) -> List[float]:
        if round % 50 == 0:
            random.shuffle(self.rewards)
        return self.rewards

    def randomly_changing_rewards(self, round: int) -> List[float]:
        """Alternative adversary: every 100 rounds each mean moves by up to +-0.1 (clipped to [0, 1])."""
        if round % 100 == 0:
            self.rewards = [reward + random.uniform(-0.1, 0.1) for reward in self.rewards]
            self.rewards = [min(max(reward, 0), 1) for reward in self.rewards]
        return self.rewards

    def mean_rewards(self, round: int, max_pulled_arm: int) -> List[float]:
        """Alternative adversary: lowers the most pulled arm by 0.1 and raises the others by 0.05."""
        for i in range(len(self.rewards)):
            if i == max_pulled_arm:
                self.rewards[i] = max(0, self.rewards[i] - 0.1)
            else:
                self.rewards[i] = min(1, self.rewards[i] + 0.05)
        return self.rewards


class Friend:
    """Stochastic (stationary) setting: always returns the same arm means."""

    def __init__(self, rewards: List[float], seed: int):
        random.seed(seed)
        self.rewards = rewards

    def dynamically_changing_rewards(self, round: int) -> List[float]:
        return self.rewards
