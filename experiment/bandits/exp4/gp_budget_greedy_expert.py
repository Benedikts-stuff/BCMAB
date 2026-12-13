import numpy as np
from sklearn.gaussian_process.kernels import RBF

from experiment.bandits.gp.gpr import BoundedIterGPR
from sklearn.gaussian_process.kernels import ConstantKernel as C

class GPBudgetGreedyExpert:
    def __init__(self, n_arms, context_dim, epsilon):
        self.n_arms = n_arms
        self.n_features = context_dim

        self.kernels = [C(1.0, (1e-3, 1e3)) *RBF(length_scale=0.2, length_scale_bounds=(1e-5, 2)) for _ in range(n_arms)]
        self.gps = [
            BoundedIterGPR(kernel=kernel, alpha=1e-6, normalize_y=True, n_restarts_optimizer=10)
            for kernel in self.kernels
        ]

        self.kernels_c = [C(1.0, (1e-3, 1e3)) * RBF(length_scale=0.2, length_scale_bounds=(1e-5, 2)) for _ in range(n_arms)]
        self.gps_c = [
            BoundedIterGPR(kernel=kernel, alpha=1e-6, normalize_y=True, n_restarts_optimizer=10)
            for kernel in self.kernels_c
        ]

        self.arm_contexts = [[] for _ in range(n_arms)]
        self.arm_rewards = [[] for _ in range(n_arms)]
        self.arm_costs = [[] for _ in range(n_arms)]

        self.B = 0.2 #max kernel norm
        self.R = 1#max reward
        self.epsilon = epsilon #
        self.gamma = 1e-8
        self.noise_var = 0.01

        self.arm_counts = np.ones(n_arms)
        self.reward_prediction = 0

    def select_arm(self, context, round):
        self.gain = []
        self.gain_c = []
        epsilon = min(1, self.epsilon * (self.n_arms / (round + 1)))

        if np.random.rand() < epsilon:
            return np.random.choice(self.n_arms)
        else:
            rewards = []
            costs = []

            for arm in range(self.n_arms):
                mu, K_t = self.gps[arm].predict(context.reshape(1, -1), return_cov=True)
                mu_c, K_t_c = self.gps_c[arm].predict(context.reshape(1, -1), return_cov=True)

                rewards.append(mu.item())
                costs.append(mu_c.item())

            ratio = np.array(rewards) / np.array(costs)
            chosen_arm =np.argmax(ratio)
            self.reward_prediction = rewards[chosen_arm]
            return chosen_arm

    def update(self, reward, cost, chosen_arm, context):
        self.arm_contexts[chosen_arm].append(context)
        self.arm_rewards[chosen_arm].append(reward)
        self.arm_costs[chosen_arm].append(cost)
        self.arm_counts[chosen_arm] +=1

        if sum(len(v) for v in self.arm_contexts) < 500:
            self.gps[chosen_arm].fit(
                np.array(self.arm_contexts[chosen_arm]),
                np.array(self.arm_rewards[chosen_arm])
            )

            self.gps_c[chosen_arm].fit(
                np.array(self.arm_contexts[chosen_arm]),
                np.array(self.arm_costs[chosen_arm])
            )
