from itertools import permutations

import numpy as np
import random


np.random.seed(42)
random.seed(42)

import numpy as np
from itertools import permutations


class EXP3:
    def __init__(self, eta, n_rounds, k_arms, reward_generator, seed):
        np.random.seed(seed)
        self.eta = min(eta, np.sqrt(np.log(k_arms) / (k_arms * n_rounds)))  # Adaptive eta
        self.n_rounds = n_rounds
        self.k_arms = k_arms
        self.reward_generator = reward_generator
        self.reward_history = []

        # Generiere alle 6 möglichen Permutationen der Reward-Mean Reihenfolgen
        self.expert_permutations = list(permutations([0.1, 0.3, 0.6]))  # Alle möglichen Anordnungen
        self.n_experts = len(self.expert_permutations)  # Anzahl der Experten = 6

        # EXP4-Gewicht für jeden Experten (startet mit uniformer Verteilung)
        self.Q_t = np.ones(self.n_experts) / self.n_experts

    def select_expert(self):
        """ Wählt den besten Experten basierend auf EXP4-Strategie. """
        P_expert = np.exp(self.eta * self.Q_t) / np.sum(np.exp(self.eta * self.Q_t))  # Softmax-Normalisierung
        chosen_expert = np.random.choice(self.n_experts, p=P_expert)
        return chosen_expert

    def select_arm_from_expert(self, expert_permutation):
        """ Wählt den besten Arm basierend auf der Expertenvorhersage (höchster Wert). """
        return np.argmax(expert_permutation)  # Der Arm mit dem höchsten Wert wird gewählt

    def update_expert_weights(self, chosen_expert, reward):
        """ EXP4-Gewichtungsupdate für Experten. """
        estimated_reward = reward / (self.Q_t[chosen_expert] + 1e-6)  # Verhindert Division durch Null
        self.Q_t[chosen_expert] *= np.exp(self.eta * estimated_reward)
        self.Q_t /= np.sum(self.Q_t)  # Normalisieren

    def run(self):
        for i in range(self.n_rounds):
            # Wähle einen Experten mit EXP4
            chosen_expert = self.select_expert()
            chosen_permutation = self.expert_permutations[chosen_expert]  # Experten-Permutation

            # Wähle den besten Arm basierend auf dieser Permutation
            arm = self.select_arm_from_expert(chosen_permutation)

            # Beobachte die tatsächlichen Rewards vom adversarial Generator
            rewards = self.reward_generator.dynamically_changing_rewards(i)
            reward = rewards[arm]
            self.reward_history.append(reward)

            # Update EXP4-Gewichtungen für die Experten
            self.update_expert_weights(chosen_expert, reward)

            # 🔥 Falls sich Rewards stark ändern, reduziere `eta` (weniger Exploration)
            if i > 10 and np.var(self.reward_history[-10:]) > 0.05:
                self.eta *= 0.95



