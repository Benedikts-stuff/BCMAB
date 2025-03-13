import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns


def interp_plot(csv_path, x_col="normalized_used_budget", y_col="cumulative_regret"):
    df = pd.read_csv(csv_path, header=0)
    print(df.dtypes)
    print(df.head())
    df["cumulative_regret"] = pd.to_numeric(df["cumulative_regret"], errors="coerce", downcast="float")
    df["normalized_used_budget"] = pd.to_numeric(df["normalized_used_budget"], errors="coerce", downcast="float")
    df["round"] = pd.to_numeric(df["round"], errors="coerce", downcast="integer")
    df["run_index"] = pd.to_numeric(df["run_index"], errors="coerce", downcast="integer")
    df["seed"] = pd.to_numeric(df["seed"], errors="coerce", downcast="integer")

    print(df.dtypes)
    print(df.head())

    df[x_col] = pd.to_numeric(df[x_col], errors="coerce")
    df[y_col] = pd.to_numeric(df[y_col], errors="coerce")
    df = df.dropna(subset=[x_col, y_col])

    new_axis_xs = np.linspace(0, 1, 100)

    results = []

    for algo, algo_group in df.groupby("algorithm"):
        interpolated_runs = []

        for _, run_group in algo_group.groupby("run_index"):
            sorted_run = run_group.sort_values(by=x_col).drop_duplicates(x_col)

            interp_y = np.interp(new_axis_xs, sorted_run[x_col], sorted_run[y_col])
            interpolated_runs.append(interp_y)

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
            "ci_upper": ci_upper
        }))


    final_df = pd.concat(results, ignore_index=True)
    return final_df




def create_global_color_mapping(plot_data):

    n_colors = len(plot_data)
    palette = sns.color_palette("viridis", n_colors=n_colors)

    color_mapping = {name: palette[i] for i, name in enumerate(plot_data)}
    return color_mapping


def adjust_plot_style():
    """Setzt die globale Plot-Stilkonfiguration für bessere Lesbarkeit."""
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


def plot_combined_regret(plot_data_line, plot_data_violin, color_mapping):
    adjust_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), gridspec_kw={'height_ratios': [0.15, 1], 'width_ratios': [1, 1]})

    axes[0, 0].axis("off")
    axes[0, 1].axis("off")

    ax1 = axes[1, 0]
    for algorithm, data in plot_data_line.groupby("algorithm"):
        color = color_mapping[algorithm]
        sns.lineplot(x="normalized_used_budget", y="cumulative_regret", data=data, label=algorithm,
                     color=color, linewidth=3, ax=ax1)

        sampled_indices = np.arange(15, len(data), 15)
        sampled_data = data.iloc[sampled_indices]

        ax1.errorbar(sampled_data["normalized_used_budget"], sampled_data["cumulative_regret"],
                     yerr=[np.clip(sampled_data["cumulative_regret"] - sampled_data["ci_lower"], 0, None),
                           np.clip(sampled_data["ci_upper"] - sampled_data["cumulative_regret"], 0, None)],
                     fmt='o', color=color, capsize=4, elinewidth=1.5, markeredgewidth=1.5)

    ax1.set_xlabel("Normalized Spent Budget")
    ax1.set_ylabel("Cumulative Regret")

    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["0", "1"], fontsize=14)
    #ax1.set_ylim(0, 30)

    ax1.grid(True, axis='y', linestyle='--', alpha=0.7)


    ax2 = axes[1, 1]
    sns.violinplot(x="algorithm", y="summed", data=plot_data_violin, inner="quart",
                   palette=color_mapping, scale="area", cut=1, ax=ax2)

    ax2.set_xticklabels([])

    ax2.set_xlabel("Algorithm", labelpad=15)
    ax2.xaxis.set_label_coords(0.5, -0.075)
    ax2.xaxis.label.set_rotation(0)

    ax2.set_ylabel("Summed Regret Distribution")
    max_violin = plot_data_violin["summed"].max()

    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha="right")
    ax2.grid(True, axis='y', linestyle='--', alpha=0.7)

    handles, labels = ax1.get_legend_handles_labels()
    ax1.legend().remove()

    legend_ax = fig.add_axes([0.1, 0.83, 0.8, 0.07])
    legend_ax.legend(handles, labels, loc="center", ncol=len(labels) // 2, frameon=False, fontsize=14)
    legend_ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig("./plot_facebook_ucb.pdf", dpi=300, bbox_inches="tight")
    plt.show()
