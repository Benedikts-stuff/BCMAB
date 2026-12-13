"""Run the budgeted contextual bandit experiments and draw one figure per setting and family.

Without arguments this runs the thesis grid: six settings x the greedy, UCB and Thompson-sampling
families, 50 seeded runs per algorithm (seed = run index) at budget 1000. That takes hours.

Logs go to ``<out-dir>/logs/experiment_logs_<setting>_<family>.csv`` and figures to
``<out-dir>/plots/combined_plot_<setting>_<family>.pdf``. Existing files are never replaced
unless ``--overwrite`` is given, and the folders with the thesis results (``experiment/logs`` and
``experiment/plots``) cannot be used as output.

Usage (from the repository root)::

    python -m experiment.run_experiments --settings linear --families ucb --n-runs 4 --budget 100
"""
import argparse
import os
import warnings
from pathlib import Path
from typing import List, Sequence

from experiment.config import BUDGET, DEFAULT_FAMILIES, DEFAULT_SETTINGS, N_FEATURES, N_RUNS, SETTINGS, \
    algorithm_families
from experiment.executor import PROTECTED_DIRS, Executor, is_inside
from experiment.plotting import create_global_color_mapping, interp_plot, plot_combined_regret

PACKAGE_DIR = Path(__file__).resolve().parent


def output_paths(out_dir: Path, setting: str, family: str):
    return (out_dir / "logs" / f"experiment_logs_{setting}_{family}.csv",
            out_dir / "plots" / f"combined_plot_{setting}_{family}.pdf")


def check_outputs(out_dir: Path, settings: Sequence[str], families: Sequence[str], overwrite: bool) -> None:
    """Fail before any run starts if the output would touch thesis results or existing files."""
    for target in (out_dir / "logs", out_dir / "plots"):
        for protected in PROTECTED_DIRS:
            if is_inside(target, protected):
                raise SystemExit(f"refusing to write into {protected}: it holds the thesis results")
    if overwrite:
        return
    existing = [path for s in settings for f in families for path in output_paths(out_dir, s, f) if path.exists()]
    if existing:
        raise SystemExit(f"{existing[0]} already exists; choose another --out-dir or pass --overwrite")


def run(settings: Sequence[str], families: Sequence[str], n_runs: int, budget: float, out_dir: Path,
        overwrite: bool = False, plots: bool = True, thesis_style: bool = True) -> List[Path]:
    """Run every (setting, family) pair; returns the written log files."""
    check_outputs(out_dir, settings, families, overwrite)
    configured = algorithm_families(budget)
    written = []
    for name in settings:
        setting = SETTINGS[name]
        reward_function, cost_function = setting.make_functions()

        for family in families:
            log_file, plot_file = output_paths(out_dir, name, family)
            executor = Executor(configured[family], reward_function, cost_function, setting.context_class,
                                n_features=N_FEATURES, n_runs=n_runs, b=budget, filename=log_file,
                                bernoulli=setting.bernoulli)
            executor.run_all(overwrite=overwrite)
            written.append(log_file)

            if plots:
                plot_data = interp_plot(log_file)
                plot_file.parent.mkdir(parents=True, exist_ok=True)
                color_mapping = create_global_color_mapping(plot_data["algorithm"].unique())
                plot_combined_regret(plot_data, color_mapping, plot_file, thesis_style=thesis_style)
    return written


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run budgeted contextual bandit experiments.")
    parser.add_argument("--settings", nargs="+", default=list(DEFAULT_SETTINGS), choices=sorted(SETTINGS))
    parser.add_argument("--families", nargs="+", default=list(DEFAULT_FAMILIES),
                        choices=sorted(algorithm_families()))
    parser.add_argument("--n-runs", type=int, default=N_RUNS, help="seeded runs per algorithm (at most 100)")
    parser.add_argument("--budget", type=float, default=BUDGET)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs") / "experiments")
    parser.add_argument("--overwrite", action="store_true", help="replace existing logs and figures in --out-dir")
    parser.add_argument("--no-plots", action="store_true", help="only write the logs")
    parser.add_argument("--no-latex", action="store_true", help="draw the figures without LaTeX fonts")
    args = parser.parse_args(argv)
    if not 1 <= args.n_runs <= 100:
        parser.error("--n-runs must be between 1 and 100")

    # Silence sklearn convergence and torch shape warnings here and in the spawned workers.
    warnings.filterwarnings("ignore")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    run(args.settings, args.families, args.n_runs, args.budget, args.out_dir, args.overwrite,
        plots=not args.no_plots, thesis_style=not args.no_latex)


if __name__ == "__main__":
    main()
