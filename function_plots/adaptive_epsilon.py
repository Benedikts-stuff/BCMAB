import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def adaptive_epsilon(t):
    return np.minimum(1, 4 * 5 / (t + 1))  # Vermeide Division durch Null mit np.minimum


x = np.linspace(0, 999, 999)  # Werte von 0 bis 999
Y = adaptive_epsilon(x)


data = pd.DataFrame({
    'x': x,
    'y': Y
})

# Setze LaTeX-Schriftarten für Konsistenz (optional)
plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'serif'
plt.rcParams['text.latex.preamble'] = r'\usepackage{libertine}\usepackage[libertine]{newtxmath}'


sns.lineplot(x="x", y="y", data=data,
             color="blue", linestyle="-", linewidth=2)


plt.title(r"Adaptive $\epsilon$", fontsize=14)
plt.xlabel(r"$t$",  fontsize=14)
plt.ylabel(r"$\epsilon$", fontsize=14)

plt.savefig("adaptive_epsilon.pdf", dpi=300)
plt.show()