import numpy as np
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from experiment.bandits.gp.gpr import BoundedIterGPR

class GPTSChowdhury:
    def __init__(self, n_arms, context_dim, delta=0.1):

        self.n_arms = n_arms
        self.n_features = context_dim
        self.delta = delta
        self.gamma = 1e-8

        self.kernels = [C(1.0, (1e-3, 1e3)) * RBF(length_scale=0.2, length_scale_bounds=(1e-5, 2)) for _ in
                        range(n_arms)]
        self.gps = [
            BoundedIterGPR(kernel=kernel, alpha=1e-6, normalize_y=True, n_restarts_optimizer=10)
            for kernel in self.kernels
        ]

        self.kernels_c = [C(1.0, (1e-3, 1e3)) * RBF(length_scale=0.2, length_scale_bounds=(1e-5, 2)) for _ in
                          range(n_arms)]
        self.gps_c = [
            BoundedIterGPR(kernel=kernel, alpha=1e-6, normalize_y=True, n_restarts_optimizer=10)
            for kernel in self.kernels_c
        ]

        self.B = 1  # Obergrenze für die RKHS-Norm der Funktion (initial)
        self.B_c = 1  # Obergrenze für Kosten
        self.R = 1  # Maximale Belohnung (zum Skalieren von Beta_t)

        # Speicherung der bisherigen Datenpunkte für GP
        self.arm_contexts = [[] for _ in range(n_arms)]
        self.arm_rewards = [[] for _ in range(n_arms)]
        self.arm_costs = [[] for _ in range(n_arms)]

    def compute_beta_t(self, gain, B):

        return B + self.R * np.sqrt(2 * (gain + 1 + np.log(2 / self.delta)))

    def update(self, reward, cost, chosen_arm,  context):
        self.arm_contexts[chosen_arm].append(context)
        self.arm_rewards[chosen_arm].append(reward)
        self.arm_costs[chosen_arm].append(cost)

        if sum(len(v) for v in self.arm_contexts) < 500:
            self.gps[chosen_arm].fit(
                np.array(self.arm_contexts[chosen_arm]),
                np.array(self.arm_rewards[chosen_arm])
            )

            self.gps_c[chosen_arm].fit(
                np.array(self.arm_contexts[chosen_arm]),
                np.array(self.arm_costs[chosen_arm])
            )

    def select_arm(self, context, round):

        if round < self.n_arms:
            return round

        rewards = []
        costs = []

        for arm in range(self.n_arms):
            mu, K_t = self.gps[arm].predict(context.reshape(1, -1), return_cov=True)
            mu_c, K_t_c = self.gps_c[arm].predict(context.reshape(1, -1), return_cov=True)

            self.B = max(self.B, np.sqrt(np.sum(mu ** 2)))
            self.B_c = max(self.B_c, np.sqrt(np.sum(mu_c ** 2)))

            noise = self.gps[arm].alpha
            sign, logdet = np.linalg.slogdet(np.identity(K_t.shape[0]) + K_t / noise)
            noise_c = self.gps_c[arm].alpha
            sign_c, logdet_c = np.linalg.slogdet(np.identity(K_t_c.shape[0]) + K_t_c / noise_c)

            gain = max(0.5 * logdet, 1e-3)
            gain_c = max(0.5 * logdet_c, 1e-3)

            beta_t = self.compute_beta_t(gain, self.B)
            beta_t_c = self.compute_beta_t(gain_c, self.B_c)

            f_sample = np.random.normal(mu, beta_t * np.sqrt(K_t))
            f_sample_c = np.random.normal(mu_c, beta_t_c * np.sqrt(K_t_c))

            rewards.append(f_sample)
            costs.append(f_sample_c)

        ratio = np.array(rewards) / (np.array(costs) + self.gamma)
        chosen_arm = np.argmax(ratio)

        return chosen_arm
