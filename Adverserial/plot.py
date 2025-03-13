import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns

from adversary import Adversary  # Korrigierter Importpfad
from adversary import Friend  # Falls dein "stochastischer" Gegner hier liegt
from ucb import UCB_Bandit
from exp3 import EXP3

# Setze den Seed für Reproduzierbarkeit
np.random.seed(42)
random.seed(42)

# Problem-Parameter
n_arms = 3
n_rounds = 300
delta = [1]
eta = [1]
probs = [0.1, 0.3, 0.6]
repetitions = 1

# Regret-Speicher
rewards1 = np.zeros(n_rounds)
rewards2 = np.zeros(n_rounds)
rewards3 = np.zeros(n_rounds)
rewards4 = np.zeros(n_rounds)

# Adversarial Setting
np.random.seed(42)
adversary = Adversary(probs, seed=42)  # Seed für Variabilität angepasst
bandit_exp = EXP3(eta=1, n_rounds=n_rounds, k_arms=n_arms, reward_generator=adversary, seed=42)
bandit_exp.run()
rewards1 += bandit_exp.reward_history

bandit_ucb = UCB_Bandit(n_arms=n_arms, delta=0.3, n_rounds=n_rounds, reward_generator=adversary, seed=42)
bandit_ucb.run()
rewards2 += bandit_ucb.reward_history

# Stochastic Bandit Setting
reward_generator = Friend(probs, seed=42)  # Seed angepasst

bandit_exp_normal = EXP3(eta=np.random.choice(eta), n_rounds=n_rounds, k_arms=n_arms, reward_generator=reward_generator, seed=42)
bandit_exp_normal.run()
rewards3 += bandit_exp_normal.reward_history

bandit_ucb_normal = UCB_Bandit(n_arms=n_arms, delta=np.random.choice(delta), n_rounds=n_rounds, reward_generator=reward_generator, seed=42)
bandit_ucb_normal.run()
rewards4 += bandit_ucb_normal.reward_history

# Optimaler Reward für Regret-Berechnung
optimal_reward = np.full(n_rounds, np.max(probs))
regret_exp3_adv = np.cumsum(optimal_reward) - np.cumsum(rewards1 / repetitions)
regret_ucb_adv = np.cumsum(optimal_reward) - np.cumsum(rewards2 / repetitions)
regret_exp3 = np.cumsum(optimal_reward) - np.cumsum(rewards3 / repetitions)
regret_ucb = np.cumsum(optimal_reward) - np.cumsum(rewards4 / repetitions)

# Setze LaTeX-Schriftarten für Konsistenz (falls LaTeX nicht verfügbar ist, kann dies ignoriert werden)
plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'serif'
plt.rcParams['text.latex.preamble'] = r'\usepackage{libertine}\usepackage[libertine]{newtxmath}'

# 📊 Regret-Plot mit Seaborn
sns.lineplot(x=np.arange(n_rounds), y=regret_ucb_adv, label=r'UCB adversarial setting', linewidth=2)
sns.lineplot(x=np.arange(n_rounds), y=regret_exp3, label=r'EXP3 classic setting', linewidth=2)
sns.lineplot(x=np.arange(n_rounds), y=regret_ucb, label=r'UCB classic setting', linewidth=2)
sns.lineplot(x=np.arange(n_rounds), y=regret_exp3_adv, label=r'EXP3 adversarial setting', linewidth=2)

#plt.ylim(0, 20)
plt.title(r"Adaptive $\epsilon$", fontsize=14)
plt.xlabel(r"$t$", fontsize=14)
plt.ylabel(r"Cumulative Regret", fontsize=14)

plt.savefig("adversarial_exp3.pdf", dpi=300)
plt.show()
