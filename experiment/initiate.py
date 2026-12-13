from experiment.bandits.linear.lin_ucb import LinUCB
from experiment.bandits.linear.linear_b_thompson_sampling import ThompsonSampling
from experiment.bandits.exp_4.exp4 import EXP4
from experiment.bandits.linear.lin_c_UCB_Xia import XiaLinCUCB
from experiment.bandits.linear.m_lin_ucb import mLinUCB
from experiment.bandits.linear.beta_thompson_sampling import BetaThompsonSampling
from experiment.bandits.linear.epsilon_first import LinFirst
from experiment.bandits.linear.fixed_greedy import FixGreedy
from experiment.bandits.linear.budget_confidence_ball import BudgetCB
from experiment.bandits.linear.lin_greedy import LinGreedy
from experiment.bandits.linear.lin_omega_ucb import LinOmegaUCB
from experiment.bandits.linear.lin_ucb_tor import TorLinUCB
from experiment.bandits.linear.lin_c_ucb_tor import TorLinCUCB
from experiment.bandits.linear.c_linear_b_thompson_sampling import CThompsonSampling
from experiment.bandits.non_linear.beta_gp_thompson_sampling import Beta_GPTS
from experiment.bandits.non_linear.gp_ts import GPTS2
from experiment.bandits.non_linear.budgeted_gp_ucb import GPUCB
from experiment.bandits.non_linear.improved_gp_ucb import iGPUCB
from experiment.bandits.non_linear.gp_b_thompson_sampling import GPTS
from experiment.bandits.non_linear.gp_e_first import GP_First
from experiment.bandits.non_linear.gp_b_greedy import GP_b_Greedy
from experiment.bandits.non_linear.gp_omega_ucb import GPWUCB
from experiment.bandits.non_linear.nerual_omega_ucb import NeuralOmegaUCB
from experiment.bandits.non_linear.neural_greedy import NeuralGreedy
from experiment.bandits.linear.adverserial_ts import AdvThompsonSampling

from experiment.functions import Linear, NonLinear, AddDataReward, AddDataCost
from experiment.executor import Executor
from experiment.data.context import SyntheticContext, FacebookData
from experiment.plot import interp_plot, create_global_color_mapping, plot_combined_regret
import warnings

warnings.filterwarnings("ignore")


if __name__ == "__main__":
    budget =1000

    greedy = [
        ("GP b-Greedy", GP_b_Greedy, {"context_dim": 5, "n_arms": 3, "epsilon": 4}),
        ("Linear b-Greedy", LinGreedy, {"context_dim": 5, "n_arms": 3, "epsilon": 4}),
        (r"Linear $\epsilon$-First", LinFirst, {"context_dim": 5, "n_arms": 3, "epsilon": 0.1, "budget": budget}),
        ("GP First", GP_First, {"context_dim": 5, "n_arms": 3, "budget": budget, "epsilon": 0.1}),
        (r"Linear $\epsilon$-Greedy", FixGreedy, {"context_dim": 5, "n_arms": 3, "epsilon": 0.1}),
        ("Neural b-Greedy", NeuralGreedy, {"context_dim": 5, "n_arms": 3, "alpha": 4}),
        ("EXP4", EXP4, {"context_dim": 5, "n_arms": 3}),
    ]

    ucb = [
        ("c-LinUCB Tor", TorLinCUCB, {"context_dim": 5, "n_arms": 3, "budget": budget}),
        ("c-LinUCB Xia", XiaLinCUCB, {"context_dim": 5, "n_arms": 3, "alpha": 0.25}),
        ("m-LinUCB Xia", mLinUCB, {"context_dim": 5, "n_arms": 3, "alpha": 0.25}),
        (r"Lin $\omega$-UCB", LinOmegaUCB, {"context_dim": 5, "n_arms": 3, "p": 0.25}),
        ("LinUCB", LinUCB, {"context_dim": 5, "n_arms": 3}),
        ("budget CB", BudgetCB, {"context_dim": 5, "n_arms": 3, "budget": budget}),
        ("LinUCB Tor", TorLinUCB, {"context_dim": 5, "n_arms": 3, "budget": budget}),
        (r"Neural $\omega$-UCB", NeuralOmegaUCB, {"context_dim": 5, "n_arms": 3, "p": 0.25}),
        ("GP UCB", GPUCB, {"context_dim": 5, "n_arms": 3, "gamma": 0.1}),
        ("i-GP UCB", iGPUCB, {"context_dim": 5, "n_arms": 3, "delta": 0.1}),
        (r"GP $\omega$-UCB", GPWUCB, {"context_dim": 5, "n_arms": 3, "p": 0.25}),
    ]

    thompson = [
        ("Contextual TS", ThompsonSampling, {"context_dim": 5, "n_arms": 3, "v": 0.1}),
        (r"$\beta$-TS", BetaThompsonSampling, {"context_dim": 5, "n_arms": 3, "s": 1}),
        ("Contextual c-TS", CThompsonSampling, {"context_dim": 5, "n_arms": 3, "v": 0.1}),
        ("GP TS Srinivas", GPTS, {"context_dim": 5, "n_arms": 3, "delta": 0.1}),
        ("GP TS Chowdhury", GPTS2, {"context_dim": 5, "n_arms": 3, "delta": 0.1}),
        (r"GP $\beta$-TS", Beta_GPTS, {"context_dim": 5, "n_arms": 3, "delta": 0.1}),
    ]



    hybrid = [
        ("EXP4", EXP4, {"context_dim": 5, "n_arms": 3}),
        ("GP b-Greedy", GP_b_Greedy, {"context_dim": 5, "n_arms": 3, "epsilon": 4}),
        ("c-LinUCB Xia", XiaLinCUCB, {"context_dim": 5, "n_arms": 3, "alpha": 0.25}),
        ("Neural b-Greedy", NeuralGreedy, {"context_dim": 5, "n_arms": 3, "alpha": 4}),
        ("GP TS Srinivas", GPTS, {"context_dim": 5, "n_arms": 3, "delta": 0.1}),
        ("GP TS Chowdhury", GPTS2, {"context_dim": 5, "n_arms": 3, "delta": 0.1}),
        (r"Lin $\omega$-UCB", LinOmegaUCB, {"context_dim": 5, "n_arms": 3, "p": 0.25}),
        (r"$\beta$-TS", BetaThompsonSampling, {"context_dim": 5, "n_arms": 3, "s": 1}),
    ]

    parameter_synthetic = {
        "n_arms": 3,
        "n_features": 5,
        "a": 1,
        "b": 1,
    }

    parameter_synthetic_beta = {
        "n_arms": 3,
        "n_features": 5,
        "a": 0.5,
        "b": 0.5,
    }

    parameter_fb = {
        "n_arms":3
    }

    experiments = {"greedy": greedy,"ucb": ucb, "thompson": thompson}
    settings = {"linear": [Linear, Linear, parameter_synthetic,SyntheticContext, False],
                "linear_bernoulli": [Linear, Linear, parameter_synthetic,SyntheticContext, True],
                "linear_beta_bernoulli": [Linear, Linear, parameter_synthetic_beta,SyntheticContext, True],
                "linear_beta": [Linear, Linear, parameter_synthetic_beta, SyntheticContext, False],
                "non_linear": [NonLinear, NonLinear, parameter_synthetic,SyntheticContext, False],
                "facebook": [AddDataReward, AddDataCost, parameter_fb,FacebookData, False]}

    for name, param in settings.items():
        reward_function = param[0](**param[2])
        cost_function = param[1](**param[2])
        context = param[3]
        bernoulli = param[4]

        for key, value in experiments.items():
            filename = f"experiment_logs_{name}_{key}.csv"

            executor = Executor(value, reward_function, cost_function, context,
                                n_features=5, n_runs=50, b=budget, filename=filename, bernoulli=bernoulli)
            executor.run_all()

            plot_data = interp_plot(filename)
            color_mapping = create_global_color_mapping(plot_data["algorithm"].unique())
            plot_combined_regret(plot_data, plot_data, color_mapping)