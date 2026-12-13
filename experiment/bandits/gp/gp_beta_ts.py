import numpy as np
from sklearn.gaussian_process.kernels import RBF
from experiment.bandits.gp.gpr import BoundedIterGPR
from sklearn.gaussian_process.kernels import ConstantKernel as C

class GPBetaTS:
    def __init__(self, n_arms, context_dim, delta= 0.1):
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

        self.B = 1 #max kernel norm
        self.R = 1#max reward
        self.delta = delta
        self.gamma = 1e-8
        self.noise_var = 0.01

        self.sigma_t_1 = np.array([2.5 for _ in range(self.n_arms)])
        self.sigma_t_1_c = np.array([2.5 for _ in range(self.n_arms)])

        self.arm_counts = np.ones(n_arms)

    def select_arm(self, context, round):
        if round < self.n_arms:
            return round

        rewards = []
        costs = []
        for arm in range(self.n_arms):
            mu, K_t = self.gps[arm].predict(context.reshape(1, -1), return_cov=True)
            mu_c, K_t_c = self.gps_c[arm].predict(context.reshape(1, -1), return_cov=True)

            noise  = self.gps[arm].alpha
            sign, logdet = np.linalg.slogdet(np.identity(K_t.shape[0]) + K_t / noise)
            noise_c = self.gps_c[arm].alpha
            sign_c, logdet_c = np.linalg.slogdet(np.identity(K_t_c.shape[0]) + K_t_c / noise_c)

            gain = max(0.5 * logdet, 1e-3)
            gain_c = max(0.5 * logdet_c, 1e-3)

            scale = np.clip(1/gain, 1.0, self.arm_counts[arm])
            scale_c = np.clip(1/gain_c, 1.0, self.arm_counts[arm])

            sampled_reward = np.random.beta(np.clip(scale *self.arm_counts[arm] * mu, self.gamma, None),
                                            np.clip(scale * self.arm_counts[arm] * (1-mu),self.gamma,None))
            sampled_cost = np.random.beta(np.clip(scale_c * self.arm_counts[arm] * mu_c, self.gamma, None),
                                            np.clip(scale_c * self.arm_counts[arm] * (1-mu_c), self.gamma, None))

            rewards.append(sampled_reward)
            costs.append(sampled_cost)

        ratio = np.array(rewards) / np.array(costs)
        return np.argmax(ratio)

    def update(self, reward, cost, chosen_arm,  context):
        self.arm_contexts[chosen_arm].append(context)
        self.arm_rewards[chosen_arm].append(reward)
        self.arm_costs[chosen_arm].append(cost)
        self.arm_counts[chosen_arm] += 1

        if sum(len(v) for v in self.arm_contexts) < 500:
            self.gps[chosen_arm].fit(
                np.array(self.arm_contexts[chosen_arm]),
                np.array(self.arm_rewards[chosen_arm])
            )

            self.gps_c[chosen_arm].fit(
                np.array(self.arm_contexts[chosen_arm]),
                np.array(self.arm_costs[chosen_arm])
            )
