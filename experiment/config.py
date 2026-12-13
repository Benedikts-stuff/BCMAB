"""Algorithm families and benchmark settings of the thesis experiments.

The labels are the algorithm names written to the logs and shown in the figures. The order of
each family is the run order and determines the colours of the figures.
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Type

from experiment.bandits.exp4.exp4 import EXP4
from experiment.bandits.gp.gp_beta_ts import GPBetaTS
from experiment.bandits.gp.gp_budget_greedy import GPBudgetGreedy
from experiment.bandits.gp.gp_epsilon_first import GPEpsilonFirst
from experiment.bandits.gp.gp_omega_ucb import GPOmegaUCB
from experiment.bandits.gp.gp_ts_chowdhury import GPTSChowdhury
from experiment.bandits.gp.gp_ts_srinivas import GPTSSrinivas
from experiment.bandits.gp.gp_ucb import GPUCB
from experiment.bandits.gp.improved_gp_ucb import ImprovedGPUCB
from experiment.bandits.linear.beta_thompson_sampling import BetaThompsonSampling
from experiment.bandits.linear.budget_confidence_ball import BudgetCB
from experiment.bandits.linear.budget_greedy import LinBudgetGreedy
from experiment.bandits.linear.c_lin_ucb_tor import TorCLinUCB
from experiment.bandits.linear.c_lin_ucb_xia import XiaCLinUCB
from experiment.bandits.linear.c_thompson_sampling import CThompsonSampling
from experiment.bandits.linear.epsilon_first import LinEpsilonFirst
from experiment.bandits.linear.epsilon_greedy import LinEpsilonGreedy
from experiment.bandits.linear.lin_omega_ucb import LinOmegaUCB
from experiment.bandits.linear.lin_ucb import LinUCB
from experiment.bandits.linear.lin_ucb_tor import TorLinUCB
from experiment.bandits.linear.m_lin_ucb import MLinUCB
from experiment.bandits.linear.thompson_sampling import ThompsonSampling
from experiment.bandits.neural.neural_greedy import NeuralBudgetGreedy
from experiment.bandits.neural.neural_omega_ucb import NeuralOmegaUCB
from experiment.data.context import FacebookData, SyntheticContext
from experiment.environments import AdversarialLinear, FacebookCost, FacebookReward, Linear, NonLinear

#: ``(label, bandit class, constructor arguments)``
AlgorithmSpec = Tuple[str, Type, Dict[str, Any]]

BUDGET = 1000
N_RUNS = 50
N_FEATURES = 5
N_ARMS = 3


def algorithm_families(budget: float = BUDGET) -> Dict[str, List[AlgorithmSpec]]:
    """The algorithm families of the thesis; ``budget`` is passed to the budget-aware algorithms."""
    greedy = [
        ("GP b-Greedy", GPBudgetGreedy, {"context_dim": 5, "n_arms": 3, "epsilon": 4}),
        ("Linear b-Greedy", LinBudgetGreedy, {"context_dim": 5, "n_arms": 3, "epsilon": 4}),
        (r"Linear $\epsilon$-First", LinEpsilonFirst, {"context_dim": 5, "n_arms": 3, "epsilon": 0.1, "budget": budget}),
        ("GP First", GPEpsilonFirst, {"context_dim": 5, "n_arms": 3, "budget": budget, "epsilon": 0.1}),
        (r"Linear $\epsilon$-Greedy", LinEpsilonGreedy, {"context_dim": 5, "n_arms": 3, "epsilon": 0.1}),
        ("Neural b-Greedy", NeuralBudgetGreedy, {"context_dim": 5, "n_arms": 3, "alpha": 4}),
        ("EXP4", EXP4, {"context_dim": 5, "n_arms": 3}),
    ]

    ucb = [
        ("c-LinUCB Tor", TorCLinUCB, {"context_dim": 5, "n_arms": 3, "budget": budget}),
        ("c-LinUCB Xia", XiaCLinUCB, {"context_dim": 5, "n_arms": 3, "alpha": 0.25}),
        ("m-LinUCB Xia", MLinUCB, {"context_dim": 5, "n_arms": 3, "alpha": 0.25}),
        (r"Lin $\omega$-UCB", LinOmegaUCB, {"context_dim": 5, "n_arms": 3, "p": 0.25}),
        ("LinUCB", LinUCB, {"context_dim": 5, "n_arms": 3}),
        ("budget CB", BudgetCB, {"context_dim": 5, "n_arms": 3, "budget": budget}),
        ("LinUCB Tor", TorLinUCB, {"context_dim": 5, "n_arms": 3, "budget": budget}),
        (r"Neural $\omega$-UCB", NeuralOmegaUCB, {"context_dim": 5, "n_arms": 3, "p": 0.25}),
        ("GP UCB", GPUCB, {"context_dim": 5, "n_arms": 3, "gamma": 0.1}),
        ("i-GP UCB", ImprovedGPUCB, {"context_dim": 5, "n_arms": 3, "delta": 0.1}),
        (r"GP $\omega$-UCB", GPOmegaUCB, {"context_dim": 5, "n_arms": 3, "p": 0.25}),
    ]

    thompson = [
        ("Contextual TS", ThompsonSampling, {"context_dim": 5, "n_arms": 3, "v": 0.1}),
        (r"$\beta$-TS", BetaThompsonSampling, {"context_dim": 5, "n_arms": 3, "s": 1}),
        ("Contextual c-TS", CThompsonSampling, {"context_dim": 5, "n_arms": 3, "v": 0.1}),
        ("GP TS Srinivas", GPTSSrinivas, {"context_dim": 5, "n_arms": 3, "delta": 0.1}),
        ("GP TS Chowdhury", GPTSChowdhury, {"context_dim": 5, "n_arms": 3, "delta": 0.1}),
        (r"GP $\beta$-TS", GPBetaTS, {"context_dim": 5, "n_arms": 3, "delta": 0.1}),
    ]

    # EXP4 next to its experts and the strongest linear baselines (the "hybrid" experiments).
    exp4 = [
        ("EXP4", EXP4, {"context_dim": 5, "n_arms": 3}),
        ("GP b-Greedy", GPBudgetGreedy, {"context_dim": 5, "n_arms": 3, "epsilon": 4}),
        ("c-LinUCB Xia", XiaCLinUCB, {"context_dim": 5, "n_arms": 3, "alpha": 0.25}),
        ("Neural b-Greedy", NeuralBudgetGreedy, {"context_dim": 5, "n_arms": 3, "alpha": 4}),
        ("GP TS Srinivas", GPTSSrinivas, {"context_dim": 5, "n_arms": 3, "delta": 0.1}),
        ("GP TS Chowdhury", GPTSChowdhury, {"context_dim": 5, "n_arms": 3, "delta": 0.1}),
        (r"Lin $\omega$-UCB", LinOmegaUCB, {"context_dim": 5, "n_arms": 3, "p": 0.25}),
        (r"$\beta$-TS", BetaThompsonSampling, {"context_dim": 5, "n_arms": 3, "s": 1}),
    ]

    return {"greedy": greedy, "ucb": ucb, "thompson": thompson, "exp4": exp4}


@dataclass(frozen=True)
class Setting:
    """An environment: reward and cost function classes, their arguments and the context source."""

    reward_class: Type
    cost_class: Type
    params: Dict[str, Any]
    context_class: Type
    bernoulli: bool = False

    def make_functions(self):
        """Instantiate ``(reward_function, cost_function)``."""
        return self.reward_class(**self.params), self.cost_class(**self.params)


SYNTHETIC_UNIFORM = {"n_arms": N_ARMS, "n_features": N_FEATURES, "a": 1, "b": 1}
SYNTHETIC_BETA = {"n_arms": N_ARMS, "n_features": N_FEATURES, "a": 0.5, "b": 0.5}
FACEBOOK = {"n_arms": N_ARMS}

SETTINGS: Dict[str, Setting] = {
    "linear": Setting(Linear, Linear, SYNTHETIC_UNIFORM, SyntheticContext),
    "linear_bernoulli": Setting(Linear, Linear, SYNTHETIC_UNIFORM, SyntheticContext, bernoulli=True),
    "linear_beta_bernoulli": Setting(Linear, Linear, SYNTHETIC_BETA, SyntheticContext, bernoulli=True),
    "linear_beta": Setting(Linear, Linear, SYNTHETIC_BETA, SyntheticContext),
    "non_linear": Setting(NonLinear, NonLinear, SYNTHETIC_UNIFORM, SyntheticContext),
    "facebook": Setting(FacebookReward, FacebookCost, FACEBOOK, FacebookData),
    "adversarial": Setting(AdversarialLinear, AdversarialLinear, SYNTHETIC_UNIFORM, SyntheticContext),
}

#: The grid of the thesis: six settings x three families (EXP4 runs inside the greedy family).
DEFAULT_SETTINGS = ("linear", "linear_bernoulli", "linear_beta_bernoulli", "linear_beta", "non_linear", "facebook")
DEFAULT_FAMILIES = ("greedy", "ucb", "thompson")
