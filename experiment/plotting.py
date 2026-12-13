"""Interpolation of the run logs and the thesis-style regret figures."""
import os
from typing import Dict, Iterable, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

#: Number of points on the normalized-budget axis that every run is interpolated onto.
N_INTERPOLATION_POINTS = 100


def interp_plot(csv_path: Union[str, os.PathLike], x_col: str = "normalized_used_budget",
                y_col: str = "cumulative_regret") -> pd.DataFrame:
    """Interpolate every run's cumulative regret onto a common normalized-budget grid.

    Returns one block of 100 rows per algorithm with the mean curve (``y_col``), its standard
    deviation (population, ``ddof=0``), a normal-approximation 95% interval ``mean +- 1.96 * SE``
    and, in ``summed``, the final regret of each run (the maximum of its interpolated curve;
    padded with NaN to 100 entries).

    The regret and budget columns are downcast to float32 before interpolating. This is how the
    thesis figures were computed and is kept so that they can be reproduced exactly.
    """
    df = pd.read_csv(csv_path, header=0)
    df["cumulative_regret"] = pd.to_numeric(df["cumulative_regret"], errors="coerce", downcast="float")
    df["normalized_used_budget"] = pd.to_numeric(df["normalized_used_budget"], errors="coerce", downcast="float")
    df["round"] = pd.to_numeric(df["round"], errors="coerce", downcast="integer")
    df["run_index"] = pd.to_numeric(df["run_index"], errors="coerce", downcast="integer")
    df["seed"] = pd.to_numeric(df["seed"], errors="coerce", downcast="integer")

    df[x_col] = pd.to_numeric(df[x_col], errors="coerce")
    df[y_col] = pd.to_numeric(df[y_col], errors="coerce")
    df = df.dropna(subset=[x_col, y_col])

    new_axis_xs = np.linspace(0, 1, N_INTERPOLATION_POINTS)

    results = []
    for algo, algo_group in df.groupby("algorithm"):
        interpolated_runs = []
        for _, run_group in algo_group.groupby("run_index"):
            sorted_run = run_group.sort_values(by=x_col).drop_duplicates(x_col)
            interpolated_runs.append(np.interp(new_axis_xs, sorted_run[x_col], sorted_run[y_col]))
        interpolated_runs = np.array(interpolated_runs)

        midy = np.mean(interpolated_runs, axis=0)
        std = np.std(interpolated_runs, axis=0)
        n = interpolated_runs.shape[0]
        se = std / np.sqrt(n)
        ci_lower = midy - 1.96 * se
        ci_upper = midy + 1.96 * se

        summed = [np.max(regret) for regret in interpolated_runs]
        summed = np.pad(summed, (0, len(new_axis_xs) - len(summed)), mode='constant', constant_values=np.nan)

        results.append(pd.DataFrame({
            "algorithm": algo,
            x_col: new_axis_xs,
            y_col: midy,
            "summed": summed,
            "std": std,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
        }))

    return pd.concat(results, ignore_index=True)


def create_global_color_mapping(algorithms: Iterable[str]) -> Dict[str, Tuple[float, float, float]]:
    """Assign viridis colours to the algorithms in the given order."""
    algorithms = list(algorithms)
    palette = sns.color_palette("viridis", n_colors=len(algorithms))
    return {name: palette[i] for i, name in enumerate(algorithms)}


def apply_thesis_style() -> None:
    """LaTeX text with Libertine/newtxmath/Source Sans fonts and the font sizes of the thesis figures."""
    plt.rcParams['text.usetex'] = True
    plt.rcParams['font.family'] = 'sourcesanspro'
    plt.rcParams['text.latex.preamble'] = (
        r'\usepackage{libertine}'
        r'\usepackage[libertine]{newtxmath}'
        r'\RequirePackage[scaled=.92]{sourcesanspro}'
    )

    plt.rcParams.update({
        'axes.labelsize': 16,
        'axes.titlesize': 18,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 12,
        'lines.linewidth': 3,
        'xtick.major.width': 2,
        'ytick.major.width': 2,
    })


def plot_combined_regret(plot_data: pd.DataFrame, color_mapping: Dict[str, Tuple[float, float, float]],
                         output_path: Union[str, os.PathLike], thesis_style: bool = True) -> None:
    """Save the thesis figure for one log to ``output_path``.

    Left: cumulative regret over normalized budget (mean with 95% error bars) per algorithm.
    Right: violins of the final regret per run. ``plot_data`` is the output of :func:`interp_plot`.
    ``thesis_style`` renders text with LaTeX (needs a TeX installation with the libertine,
    newtxmath and sourcesanspro packages).
    """
    if thesis_style:
        apply_thesis_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), gridspec_kw={'height_ratios': [0.15, 1], 'width_ratios': [1, 1]})

    axes[0, 0].axis("off")
    axes[0, 1].axis("off")

    ax1 = axes[1, 0]
    for algorithm, data in plot_data.groupby("algorithm"):
        color = color_mapping[algorithm]
        sns.lineplot(x="normalized_used_budget", y="cumulative_regret", data=data, label=algorithm,
                     color=color, linewidth=3, ax=ax1)

        sampled_data = data.iloc[np.arange(15, len(data), 15)]
        ax1.errorbar(sampled_data["normalized_used_budget"], sampled_data["cumulative_regret"],
                     yerr=[np.clip(sampled_data["cumulative_regret"] - sampled_data["ci_lower"], 0, None),
                           np.clip(sampled_data["ci_upper"] - sampled_data["cumulative_regret"], 0, None)],
                     fmt='o', color=color, capsize=4, elinewidth=1.5, markeredgewidth=1.5)

    ax1.set_xlabel("Normalized Spent Budget")
    ax1.set_ylabel("Cumulative Regret")
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["0", "1"], fontsize=14)
    ax1.grid(True, axis='y', linestyle='--', alpha=0.7)

    ax2 = axes[1, 1]
    sns.violinplot(x="algorithm", y="summed", data=plot_data, inner="quart",
                   palette=color_mapping, density_norm="area", cut=1, ax=ax2)

    # The violins carry no tick labels; the shared legend above both panels names the algorithms.
    ax2.set_xticklabels([])
    ax2.set_xlabel("Algorithm", labelpad=15)
    ax2.xaxis.set_label_coords(0.5, -0.075)
    ax2.xaxis.label.set_rotation(0)
    ax2.set_ylabel("Summed Regret Distribution")
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha="right")
    ax2.grid(True, axis='y', linestyle='--', alpha=0.7)

    handles, labels = ax1.get_legend_handles_labels()
    ax1.legend().remove()

    legend_ax = fig.add_axes([0.1, 0.83, 0.8, 0.07])
    legend_ax.legend(handles, labels, loc="center", ncol=len(labels) // 2, frameon=False, fontsize=14)
    legend_ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
