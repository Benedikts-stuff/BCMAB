"""Exploration rate ``min(1, 4 * 5 / (t + 1))`` of the b-greedy algorithms over 1000 rounds.

Usage (from the repository root): ``python -m scripts.figures.adaptive_epsilon [--out-dir DIR]``.
Writes ``adaptive_epsilon.pdf`` to ``--out-dir`` (default ``outputs/figures``); the PDF next to
this script is the figure used in the thesis.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def adaptive_epsilon(t):
    return np.minimum(1, 4 * 5 / (t + 1))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("outputs") / "figures")
    args = parser.parse_args(argv)

    x = np.linspace(0, 999, 999)
    data = pd.DataFrame({'x': x, 'y': adaptive_epsilon(x)})

    plt.rcParams['text.usetex'] = True
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['text.latex.preamble'] = r'\usepackage{libertine}\usepackage[libertine]{newtxmath}'

    sns.lineplot(x="x", y="y", data=data, color="blue", linestyle="-", linewidth=2)

    plt.title(r"Adaptive $\epsilon$", fontsize=14)
    plt.xlabel(r"$t$", fontsize=14)
    plt.ylabel(r"$\epsilon$", fontsize=14)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out_dir / "adaptive_epsilon.pdf", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()
