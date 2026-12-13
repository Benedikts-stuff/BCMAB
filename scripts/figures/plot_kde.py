"""Marginal and pairwise KDEs of the scaled Facebook context features.

Usage (from the repository root): ``python -m scripts.figures.plot_kde [--out-dir DIR]``.
Writes ``plot_kde.pdf`` to ``--out-dir`` (default ``outputs/figures``); the PDF next to
this script is the figure used in the thesis.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from experiment.data.process_data import PreProcessData


class KDEVisualizer:
    """4x2 grid: marginal KDEs of age and the interests (left), pairwise KDEs with data points (right)."""

    def __init__(self, df, kde):
        self.df = df
        self.kde = kde
        self.feature_columns = ["age", "interest1", "interest2", "interest3"]

    def plot_combined_kde(self, output_path):
        fig, axes = plt.subplots(4, 2, figsize=(12, 10))

        for i, col in enumerate(self.feature_columns):
            ax = axes[i, 0]
            sns.kdeplot(self.df[col], ax=ax, fill=True, color="b")
            ax.set_title(f"KDE of {col}", fontsize=14)
            ax.set_xlabel(col, fontsize=14)
            ax.set_ylabel("Density", fontsize=14)

        pairs = [("age", "interest1"), ("interest1", "interest2"), ("interest2", "interest3"), ("age", "interest3")]

        for i, (x, y) in enumerate(pairs):
            ax = axes[i, 1]
            sns.kdeplot(x=self.df[x], y=self.df[y], fill=True, cmap="Blues", ax=ax)
            sns.scatterplot(x=self.df[x], y=self.df[y], ax=ax, color="red", alpha=0.3, s=5)
            ax.set_title(f"KDE of {x} vs {y}", fontsize=14)
            ax.set_xlabel(x, fontsize=14)
            ax.set_ylabel(y, fontsize=14)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("outputs") / "figures")
    args = parser.parse_args(argv)

    plt.rcParams['text.usetex'] = True
    plt.rcParams['font.family'] = 'sourcesanspro'
    plt.rcParams['text.latex.preamble'] = (
        r'\usepackage{libertine}'
        r'\usepackage[libertine]{newtxmath}'
        r'\RequirePackage[scaled=.92]{sourcesanspro}'
    )

    preprocessor = PreProcessData()
    visualizer = KDEVisualizer(preprocessor.df, preprocessor.get_kde())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    visualizer.plot_combined_kde(args.out_dir / "plot_kde.pdf")


if __name__ == "__main__":
    main()
