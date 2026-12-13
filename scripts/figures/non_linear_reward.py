"""The non-linear reward shape ``0.5 + 0.4 sin(5x) - 0.1 x^2`` on [0, 1].

Usage (from the repository root): ``python -m scripts.figures.non_linear_reward [--out-dir DIR]``.
Writes ``non_linear_reward.pdf`` to ``--out-dir`` (default ``outputs/figures``); the PDF next to
this script is the figure used in the thesis.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def non_linear_reward(x):
    return 0.5 + 0.4 * np.sin(5 * x) - 0.1 * (x**2)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("outputs") / "figures")
    args = parser.parse_args(argv)

    x = np.linspace(0, 1, 999)
    data = pd.DataFrame({'x': x, 'y': non_linear_reward(x)})

    plt.rcParams['text.usetex'] = True
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['text.latex.preamble'] = r'\usepackage{libertine}\usepackage[libertine]{newtxmath}'

    sns.lineplot(x="x", y="y", data=data, color="blue", linestyle="-", linewidth=2)

    plt.xlabel(r"$x$", fontsize=14)
    plt.ylabel(r"$f(x)$", fontsize=14)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out_dir / "non_linear_reward.pdf", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()
