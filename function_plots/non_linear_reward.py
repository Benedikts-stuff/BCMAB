import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def adaptive_epsilon(t):
    return  0.5 + 0.4 * np.sin(5 * t) - 0.1 * (t**2)

x = np.linspace(0, 1, 999)
Y = adaptive_epsilon(x)

data = pd.DataFrame({
    'x': x,
    'y': Y
})

plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'serif'
plt.rcParams['text.latex.preamble'] = r'\usepackage{libertine}\usepackage[libertine]{newtxmath}'

sns.lineplot(x="x", y="y", data=data,
             color="blue", linestyle="-", linewidth=2)

plt.xlabel(r"$x$",  fontsize=14)
plt.ylabel(r"$f(x)$", fontsize=14)

plt.savefig("non_linear_reward.pdf", dpi=300)
plt.show()