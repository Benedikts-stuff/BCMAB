"""EXP4 over four budgeted bandits used as experts."""
import numpy as np

from experiment.bandits.gp.gp_budget_greedy import GPBudgetGreedy
from experiment.bandits.gp.gp_ts_chowdhury import GPTSChowdhury
from experiment.bandits.gp.gp_ts_srinivas import GPTSSrinivas
from experiment.bandits.linear.c_lin_ucb_xia import XiaCLinUCB


class EXP4:
    """Exponential weights over the experts GP b-greedy, c-LinUCB (Xia), GP TS (Srinivas) and GP TS (Chowdhury).

    In round ``t >= 4`` an expert is drawn from the weights ``Q_t`` and its arm is played. The
    weight of the drawn expert is updated with the importance-weighted accuracy of its reward
    prediction, ``1 - |r - r_hat| / Q_t[e]`` (errors below 1e-4 count as zero); the other experts
    receive an estimate of 1. Every expert observes every reward and cost. Rounds 0-3 let each
    expert choose once.
    """

    def __init__(self, context_dim: int, n_arms: int, eta: float = 1):
        self.context_dim = context_dim
        self.n_arms = n_arms
        self.n_experts = 4
        self.eta = eta
        self.prediction = 1

        self.last_chosen_expert = None
        self.Q_t = np.ones(self.n_experts) / self.n_experts

        self.experts = [GPBudgetGreedy(n_arms, context_dim, 4),
                        XiaCLinUCB(n_arms, context_dim, 0.25),
                        GPTSSrinivas(n_arms, context_dim, 0.1),
                        GPTSChowdhury(n_arms, context_dim, 0.1)]

    def select_arm(self, context: np.ndarray, t: int) -> int:
        if t < self.n_experts:
            self.last_chosen_expert = t
            return self.experts[t].select_arm(context, t)

        expert = np.random.choice(self.n_experts, p=self.Q_t)
        self.last_chosen_expert = expert
        advice = self.experts[expert].select_arm(context, t)
        self.prediction = self.experts[expert].reward_prediction
        return advice

    def update(self, reward: float, cost: float, arm: int, context: np.ndarray) -> None:
        chosen_expert = self.last_chosen_expert

        estimated_rewards = np.ones(self.n_experts)
        error = np.abs(reward - self.prediction)
        tolerance = 0.0001
        adjusted_error = np.where(error < tolerance, 0, error)
        estimated_rewards[chosen_expert] = 1 - ((1 / self.Q_t[chosen_expert]) * adjusted_error)

        exp_values = np.exp(self.eta * estimated_rewards) * self.Q_t
        self.Q_t = exp_values / np.sum(exp_values)

        for expert in self.experts:
            expert.update(reward, cost, arm, context)
