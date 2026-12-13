"""Run the thesis experiment grid and draw one figure per setting and algorithm family."""
import warnings

from experiment.config import BUDGET, DEFAULT_FAMILIES, DEFAULT_SETTINGS, N_FEATURES, N_RUNS, SETTINGS, \
    algorithm_families
from experiment.executor import Executor
from experiment.plotting import create_global_color_mapping, interp_plot, plot_combined_regret

warnings.filterwarnings("ignore")


def main() -> None:
    families = algorithm_families(BUDGET)
    for name in DEFAULT_SETTINGS:
        setting = SETTINGS[name]
        reward_function, cost_function = setting.make_functions()

        for key in DEFAULT_FAMILIES:
            filename = f"experiment_logs_{name}_{key}.csv"

            executor = Executor(families[key], reward_function, cost_function, setting.context_class,
                                n_features=N_FEATURES, n_runs=N_RUNS, b=BUDGET, filename=filename,
                                bernoulli=setting.bernoulli)
            executor.run_all()

            plot_data = interp_plot(filename)
            color_mapping = create_global_color_mapping(plot_data["algorithm"].unique())
            plot_combined_regret(plot_data, color_mapping, f"combined_plot_{name}_{key}.pdf")


if __name__ == "__main__":
    main()
