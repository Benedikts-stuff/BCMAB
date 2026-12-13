import numpy as np
from experiment.bandits.exp4.gp_budget_greedy_expert import GPBudgetGreedyExpert
from experiment.bandits.exp4.c_lin_ucb_xia_expert import XiaCLinUCBExpert
from experiment.bandits.exp4.gp_ts_chowdhury_expert import GPTSChowdhuryExpert
from experiment.bandits.exp4.gp_ts_srinivas_expert import GPTSSrinivasExpert

class EXP4:
    def __init__(self, context_dim, n_arms, eta=1, gamma=0.00001):

        self.n_features = context_dim
        self.n_arms = n_arms
        self.n_experts = 4  # 1x Lineares Modell, 1x Gaussian Process
        self.eta = eta
        self.gamma = gamma
        self.prediction = 1

        self.last_chosen_expert = None
        self.Q_t = np.ones(self.n_experts) / self.n_experts

        self.experts = [GPBudgetGreedyExpert(self.n_arms, self.n_features, 4),
                    XiaCLinUCBExpert(self.n_arms, self.n_features, 0.25),GPTSSrinivasExpert(self.n_arms, self.n_features, 0.1), GPTSChowdhuryExpert(self.n_arms, self.n_features, 0.1)]


    def select_arm(self, context, round):
        if round < self.n_experts:
            self.last_chosen_expert = round
            return self.experts[round].select_arm(context, round)

        expert = np.random.choice(self.n_experts, p=self.Q_t)

        if round < self.n_experts:
            expert = round
            self.Q_t = np.ones(self.n_experts) / self.n_experts



        self.last_chosen_expert = expert
        expert_advice = self.experts[expert].select_arm(context, round)
        self.prediction =self.experts[expert].reward_prediction

        return expert_advice

    def update(self, reward, cost, chosen_arm,  context):
        chosen_expert = self.last_chosen_expert

        estimated_rewards = np.ones(self.n_experts)
        error = np.abs(reward - self.prediction)
        tolerance = 0.0001
        adjusted_error = np.where(error < tolerance, 0, error)
        estimated_rewards[chosen_expert] = 1 - ((1/self.Q_t[chosen_expert]) * adjusted_error)

        exp_values = np.exp(self.eta * estimated_rewards) * self.Q_t
        self.Q_t = exp_values / np.sum(exp_values)  # EXP4 Update

        for expert in self.experts:
            expert.update(reward, cost, chosen_arm, context)


