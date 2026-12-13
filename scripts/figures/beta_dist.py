"""Four Beta densities with mean ~0.71 and growing concentration (illustrates beta-TS).

Usage (from the repository root): ``python -m scripts.figures.beta_dist [--out-dir DIR]``.
Writes ``four_beta_distributions_narrow.pdf`` to ``--out-dir`` (default ``outputs/figures``); the PDF next to
this script is the figure used in the thesis.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("outputs") / "figures")
    args = parser.parse_args(argv)

    plt.rcParams['text.usetex'] = True
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['text.latex.preamble'] = r'''
    \usepackage{libertine}
    \usepackage[libertine]{newtxmath}
    \usepackage[scaled=.92]{sourcesanspro}
'''

    params = [(5, 2), (20, 8), (50, 20), (500, 200)]
    titles = [r'$\mathcal{B}(5, 2)$',
              r'$\mathcal{B}(20, 8)$',
              r'$\mathcal{B}(50, 20)$',
              r'$\mathcal{B}(500, 200)$']

    x = np.linspace(0.01, 1 - 0.01, 1000)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    for ax, (a, b), title in zip(axes.flatten(), params, titles):
        pdf = beta.pdf(x, a, b)

        ax.plot(x, pdf, color='blue', lw=2, label=f'Beta({a}, {b})')
        ax.fill_between(x, pdf, color='blue', alpha=0.3)

        ax.set_title(title, fontsize=20)
        ax.set_xlabel(r'$x$', fontsize=16)
        ax.set_ylabel(r'$f(x)$', fontsize=16)
        ax.set_xlim(0, 1)

        y_max = np.max(pdf) * 1.1
        ax.set_ylim(0, y_max)
        ax.grid(True, linestyle='--', alpha=0.6)

        mean = a / (a + b)
        variance = (a * b) / (((a + b) ** 2) * (a + b + 1))
        std = np.sqrt(variance)
        info_text = fr'$\mu = {mean:.2f}$' + '\n' + fr'$\sigma = {std:.2f}$'
        ax.text(0.65, 0.8 * y_max, info_text, fontsize=14, bbox=dict(facecolor='white', alpha=0.8))

    plt.tight_layout()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out_dir / 'four_beta_distributions_narrow.pdf', dpi=300)
    plt.close()


if __name__ == "__main__":
    main()
