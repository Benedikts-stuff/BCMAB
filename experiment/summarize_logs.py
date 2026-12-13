"""Final-regret summary of the thesis logs, the source of the result tables in the README.

Every log in ``--log-dir`` (default ``experiment/logs``, kept locally and not in git) is
interpolated with :func:`experiment.plotting.interp_plot`, exactly as for the figures. The
final regret of a run is the maximum of its interpolated cumulative-regret curve; per algorithm
the script reports the mean, the population standard deviation and the half-width
``1.96 * std / sqrt(n)`` of a normal-approximation 95% interval.

If ``experiment/results/reproduction_check.csv`` exists, the column ``rerun_check`` states for
each log and algorithm whether re-running seeds with the current code gave bit-identical logs.

The table is written to ``--out`` (default ``outputs/results/final_regret_summary.csv``); the
tracked ``experiment/results/final_regret_summary.csv`` is this output for the thesis logs.

Usage (from the repository root)::

    python -m experiment.summarize_logs
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.plotting import interp_plot

RESULTS_DIR = Path("experiment") / "results"


def parse_log_name(name: str):
    """``experiment_logs_<setting>_<family>.csv`` or ``experiment_exp4_logs_<setting>_<variant>.csv``."""
    stem = Path(name).stem
    match = re.fullmatch(r"experiment_logs_(.+)_(greedy|ucb|thompson)", stem)
    if match:
        return match.group(1), match.group(2)
    match = re.fullmatch(r"experiment_exp4_logs_(.+)_(hybrid2?|Adverserial)", stem)
    if match:
        setting = "adversarial" if match.group(2) == "Adverserial" else match.group(1)
        return setting, "exp4"
    raise ValueError(f"unexpected log file name: {name}")


def rerun_status(checks: pd.DataFrame) -> str:
    seeds = sorted(checks["seed"].unique())
    seed_text = f"seed {seeds[0]}" if len(seeds) == 1 else f"seeds {seeds[0]}-{seeds[-1]}"
    if checks["bit_identical"].all():
        return f"identical ({seed_text})"
    return f"differs ({seed_text})"


def summarize(log_dir: Path, checks: pd.DataFrame = None) -> pd.DataFrame:
    rows = []
    for path in sorted(log_dir.glob("*.csv")):
        setting, family = parse_log_name(path.name)
        for algorithm, group in interp_plot(path).groupby("algorithm"):
            final = group["summed"].dropna().values
            n = len(final)
            row = {
                "log_file": path.name,
                "setting": setting,
                "family": family,
                "algorithm": algorithm,
                "n_runs": n,
                "final_regret_mean": float(np.mean(final)),
                "final_regret_std": float(np.std(final)),
                "ci95_halfwidth": float(1.96 * np.std(final) / np.sqrt(n)),
            }
            if checks is not None:
                match = checks[(checks["log_file"] == path.name) & (checks["algorithm"] == algorithm)]
                row["rerun_check"] = rerun_status(match) if len(match) else "not checked"
            rows.append(row)
        print("summarized", path.name, flush=True)
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Summarize the final regret of the thesis logs.")
    parser.add_argument("--log-dir", type=Path, default=Path("experiment") / "logs")
    parser.add_argument("--checks", type=Path, default=RESULTS_DIR / "reproduction_check.csv")
    parser.add_argument("--out", type=Path, default=Path("outputs") / "results" / "final_regret_summary.csv")
    args = parser.parse_args(argv)

    checks = pd.read_csv(args.checks) if args.checks.exists() else None
    summary = summarize(args.log_dir, checks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
