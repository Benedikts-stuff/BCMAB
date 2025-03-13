from process_data import PreProcessData
import matplotlib.pyplot as plt
import seaborn as sns


plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'sourcesanspro'
plt.rcParams['text.latex.preamble'] = (
    r'\usepackage{libertine}'
    r'\usepackage[libertine]{newtxmath}'
    r'\RequirePackage[scaled=.92]{sourcesanspro}'
)

class KDEVisualizer:
    def __init__(self, df, kde):

        self.df = df
        self.kde = kde
        self.feature_columns = ["age", "interest1", "interest2", "interest3"]

    def plot_combined_kde(self):
        fig, axes = plt.subplots(4, 2, figsize=(12, 10))  # Grid-Layout 4x2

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
        plt.savefig("./plot_kde.pdf", dpi=300, bbox_inches="tight")
        plt.show()



preprocessor = PreProcessData("facebook-ad-campaign-data.csv")
df = preprocessor.df
kde = preprocessor.get_kde()


visualizer = KDEVisualizer(df, kde)
visualizer.plot_combined_kde()