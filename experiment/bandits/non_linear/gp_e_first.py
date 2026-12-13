import numpy as np
from sklearn.gaussian_process.kernels import RBF
from torch.nn.utils.prune import identity

from experiment.bandits.non_linear.models.gpr import MyGPR
from sklearn.gaussian_process.kernels import ConstantKernel as C

class GP_First:
    def __init__(self, n_arms, context_dim, budget, epsilon= 0.1):
        self.n_arms = n_arms
        self.n_features = context_dim

        self.kernels = [C(1.0, (1e-3, 1e3)) *RBF(length_scale=0.2, length_scale_bounds=(1e-5, 2)) for _ in range(n_arms)]
        self.gps = [
            MyGPR(kernel=kernel, alpha=1e-6, normalize_y=True, n_restarts_optimizer=10)
            for kernel in self.kernels
        ]

        self.kernels_c = [C(1.0, (1e-3, 1e3)) * RBF(length_scale=0.2, length_scale_bounds=(1e-5, 2)) for _ in range(n_arms)]
        self.gps_c = [
            MyGPR(kernel=kernel, alpha=1e-6, normalize_y=True, n_restarts_optimizer=10)
            for kernel in self.kernels_c
        ]

        self.arm_contexts = [[] for _ in range(n_arms)]
        self.arm_rewards = [[] for _ in range(n_arms)]
        self.arm_costs = [[] for _ in range(n_arms)]

        self.B = 0.2 #max kernel norm
        self.R = 1#max reward
        self.epsilon = epsilon
        self.gamma = 1e-8
        self.noise_var = 0.01

        self.budget = budget
        self.exploration_budget =self.epsilon * self.budget

        self.gain = [1 for _ in range(n_arms)]
        self.gain_c = [1 for _ in range(n_arms)]

        self.arm_counts = np.ones(n_arms)

    def select_arm(self, context, round):
        self.gain = []
        self.gain_c = []

        if self.exploration_budget  > 0:
            for arm in range(self.n_arms):
                mu, K_t = self.gps[arm].predict(context.reshape(1, -1), return_cov=True)
                mu_c, K_t_c = self.gps_c[arm].predict(context.reshape(1, -1), return_cov=True)

                noise = self.gps[arm].alpha
                sign, logdet = np.linalg.slogdet(np.identity(K_t.shape[0]) + K_t / noise)
                noise_c = self.gps_c[arm].alpha
                sign_c, logdet_c = np.linalg.slogdet(np.identity(K_t_c.shape[0]) + K_t_c / noise_c)

                gain = max(0.5 * logdet, 1e-3)
                gain_c = max(0.5 * logdet_c, 1e-3)

                self.gain.append(gain), self.gain_c.append(gain_c)

            return np.random.choice(self.n_arms)

        else:
            rewards = []
            costs = []

            for arm in range(self.n_arms):
                mu, K_t = self.gps[arm].predict(context.reshape(1, -1), return_cov=True)
                mu_c, K_t_c = self.gps_c[arm].predict(context.reshape(1, -1), return_cov=True)

                rewards.append(mu.item())
                costs.append(mu_c.item())

                sign, logdet = np.linalg.slogdet(np.identity(K_t.shape[0]) + K_t / self.noise_var ** 2)
                sign_c, logdet_c = np.linalg.slogdet(np.identity(K_t.shape[0]) + K_t_c / self.noise_var ** 2)

                gain = max(0.5 * logdet, 1e-3)
                gain_c = max(0.5 * logdet_c, 1e-3)

                self.gain.append(gain), self.gain_c.append(gain_c)

            ratio = np.array(rewards) / (np.array(costs) + self.gamma)
            return np.argmax(ratio)

    def update(self, reward, cost, chosen_arm,  context):
        if self.exploration_budget  > 0:
            self.arm_contexts[chosen_arm].append(context)
            self.arm_rewards[chosen_arm].append(reward)
            self.arm_costs[chosen_arm].append(cost)
            self.arm_counts[chosen_arm] += 1
            self.exploration_budget -= (np.clip(2/(np.mean(self.gain_c) + np.mean(self.gain)),1, None)  * cost)

            if sum(len(v) for v in self.arm_contexts) < 500:
                self.gps[chosen_arm].fit(
                    np.array(self.arm_contexts[chosen_arm]),
                    np.array(self.arm_rewards[chosen_arm])
                )

                self.gps_c[chosen_arm].fit(
                    np.array(self.arm_contexts[chosen_arm]),
                    np.array(self.arm_costs[chosen_arm])
                )
