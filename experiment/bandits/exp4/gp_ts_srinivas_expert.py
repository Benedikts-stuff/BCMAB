import numpy as np
from sklearn.gaussian_process.kernels import RBF
from sklearn.gaussian_process.kernels import ConstantKernel as C
from experiment.bandits.gp.gpr import BoundedIterGPR

class GPTSSrinivasExpert:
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
        self.delta = delta # initialisierung
        self.gamma = 1e-8
        self.arm_counts = np.ones(n_arms)
        self.reward_prediction = 0

    def compute_beta_t(self, round):
        beta_t = 2 * np.log(2000 * round**2 * np.pi**2 * 1/(6*0.1))
        return beta_t

    def select_arm(self, context, round):
        if round < self.n_arms:
            return round

        rewards = []
        costs = []
        pred = []
        for arm in range(self.n_arms):
            mu, sigma = self.gps[arm].predict(context.reshape(1, -1), return_std=True)
            pred.append(mu.item())
            mu_c, sigma_c = self.gps_c[arm].predict(context.reshape(1, -1), return_std=True)
            beta_t = self.compute_beta_t(round)
            beta_t_c = self.compute_beta_t(round)
            rewards.append(np.random.normal(mu, np.sqrt(beta_t) * sigma))
            costs.append(np.random.normal(mu_c, np.sqrt(beta_t_c) * sigma_c))

        ratio = np.array(rewards)/(np.array(costs) + self.gamma)
        arm =np.argmax(ratio)
        self.reward_prediction = pred[arm]
        return arm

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