import numpy as np
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from experiment.bandits.non_linear.gp_b_greedy import GP_b_Greedy
from experiment.bandits.non_linear.gp_omega_ucb import GPWUCB
from experiment.bandits.linear.lin_c_UCB_Xia import XiaLinCUCB
from experiment.bandits.linear.lin_omega_ucb import LinOmegaUCB
from experiment.bandits.non_linear.gp_ts import GPTS2
from experiment.bandits.non_linear.gp_b_thompson_sampling import GPTS
from experiment.bandits.linear.beta_thompson_sampling import BetaThompsonSampling
from experiment.bandits.non_linear.gp_b_thompson_sampling import GPTS
from experiment.bandits.non_linear.gp_e_first import GP_First

class EXP4_v1:
    def __init__(self, context_dim, n_arms, eta=1, gamma=0.00001):

        self.n_features = context_dim
        self.n_arms = n_arms
        self.n_experts = 8  # 1x Lineares Modell, 1x Gaussian Process
        self.eta = eta
        self.gamma = gamma

        self.last_chosen_expert = None
        # Expertengewichte Q_t initialisieren (uniforme Verteilung)
        self.Q_t = np.ones(self.n_experts) / self.n_experts

        self.experts = [GP_b_Greedy(self.n_arms, self.n_features, 4),
                    GP_First(self.n_arms, self.n_features, 1000,0.1),
                    XiaLinCUCB(self.n_arms, self.n_features, 0.25),
                    GPWUCB(self.n_arms, self.n_features, 0.25),GPTS(self.n_arms, self.n_features, 0.1), LinOmegaUCB(self.n_arms, self.n_features, 0.25), GPTS2(self.n_arms, self.n_features, 0.1),
                    BetaThompsonSampling(self.n_arms, self.n_features, 1)]

    def softmax(self, x):
        ex = np.exp(x)
        return ex / np.sum(ex)

    def select_arm(self, context, round):
        if round < self.n_experts:
            self.last_chosen_expert = round
            return self.experts[round].select_arm(context, round)

        if round == self.n_experts:
            self.Q_t = np.ones(self.n_experts) / self.n_experts

        expert = np.random.choice(self.n_experts, p=self.Q_t)
        self.last_chosen_expert = expert
        expert_advice = self.experts[expert].select_arm(context, round)

        return expert_advice

    def update(self, reward, cost, chosen_arm,  context):
        chosen_expert = self.last_chosen_expert

        estimated_rewards = np.ones(self.n_experts)
        estimated_rewards[chosen_expert] = 1 - (1-reward/(cost+reward + self.gamma))

        exp_values = np.exp(self.eta * estimated_rewards) * self.Q_t
        self.Q_t = exp_values / np.sum(exp_values)

        for expert in self.experts:
            expert.update(reward, cost, chosen_arm, context)



