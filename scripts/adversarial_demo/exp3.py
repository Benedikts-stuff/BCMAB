"""EXP3-style learner whose experts are the six orderings of the arm means."""
from itertools import permutations

import numpy as np


class EXP3:
    """Exponential weights over six experts; each expert recommends the arm it ranks highest."""

    def __init__(self, eta, n_rounds, k_arms, reward_generator, seed):
        np.random.seed(seed)
        self.eta = min(eta, np.sqrt(np.log(k_arms) / (k_arms * n_rounds)))  # adaptive learning rate
        self.n_rounds = n_rounds
        self.k_arms = k_arms
        self.reward_generator = reward_generator
        self.reward_history = []

        # One expert per ordering of the reward means (3! = 6 experts).
        self.expert_permutations = list(permutations([0.1, 0.3, 0.6]))
        self.n_experts = len(self.expert_permutations)

        # Expert weights, starting uniform.
        self.Q_t = np.ones(self.n_experts) / self.n_experts

    def select_expert(self):
        """Draw an expert from the softmax of the weights."""
        P_expert = np.exp(self.eta * self.Q_t) / np.sum(np.exp(self.eta * self.Q_t))
        return np.random.choice(self.n_experts, p=P_expert)

    def select_arm_from_expert(self, expert_permutation):
        """The arm the expert ranks highest."""
        return np.argmax(expert_permutation)

    def update_expert_weights(self, chosen_expert, reward):
        """Importance-weighted exponential update of the chosen expert, then renormalise."""
        estimated_reward = reward / (self.Q_t[chosen_expert] + 1e-6)  # avoid division by zero
        self.Q_t[chosen_expert] *= np.exp(self.eta * estimated_reward)
        self.Q_t /= np.sum(self.Q_t)

    def run(self):
        for i in range(self.n_rounds):
            chosen_expert = self.select_expert()
            arm = self.select_arm_from_expert(self.expert_permutations[chosen_expert])

            rewards = self.reward_generator.dynamically_changing_rewards(i)
            reward = rewards[arm]
            self.reward_history.append(reward)

            self.update_expert_weights(chosen_expert, reward)

            # Explore less when the recent rewards fluctuate strongly.
            if i > 10 and np.var(self.reward_history[-10:]) > 0.05:
                self.eta *= 0.95
