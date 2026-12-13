"""Cumulative regret of EXP3 and UCB in an adversarial and a stochastic three-armed bandit.

Usage (from the repository root): ``python -m scripts.adversarial_demo.plot [--out-dir DIR]``.
Writes ``adversarial_exp3.pdf`` to ``--out-dir`` (default ``outputs/figures``); the PDF next to
this script is the figure used in the thesis.
"""
import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from scripts.adversarial_demo.adversary import Adversary, Friend
from scripts.adversarial_demo.exp3 import EXP3
from scripts.adversarial_demo.ucb import UCBBandit


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("outputs") / "figures")
    args = parser.parse_args(argv)

    np.random.seed(42)
    random.seed(42)

    n_arms = 3
    n_rounds = 300
    delta = [1]
    eta = [1]
    probs = [0.1, 0.3, 0.6]
    repetitions = 1

    rewards1 = np.zeros(n_rounds)
    rewards2 = np.zeros(n_rounds)
    rewards3 = np.zeros(n_rounds)
    rewards4 = np.zeros(n_rounds)

    # Adversarial setting. Note that the adversary shuffles ``probs`` in place.
    np.random.seed(42)
    adversary = Adversary(probs, seed=42)
    bandit_exp = EXP3(eta=1, n_rounds=n_rounds, k_arms=n_arms, reward_generator=adversary, seed=42)
    bandit_exp.run()
    rewards1 += bandit_exp.reward_history

    bandit_ucb = UCBBandit(n_arms=n_arms, delta=0.3, n_rounds=n_rounds, reward_generator=adversary, seed=42)
    bandit_ucb.run()
    rewards2 += bandit_ucb.reward_history

    # Stochastic setting.
    reward_generator = Friend(probs, seed=42)

    bandit_exp_normal = EXP3(eta=np.random.choice(eta), n_rounds=n_rounds, k_arms=n_arms,
                             reward_generator=reward_generator, seed=42)
    bandit_exp_normal.run()
    rewards3 += bandit_exp_normal.reward_history

    bandit_ucb_normal = UCBBandit(n_arms=n_arms, delta=np.random.choice(delta), n_rounds=n_rounds,
                                  reward_generator=reward_generator, seed=42)
    bandit_ucb_normal.run()
    rewards4 += bandit_ucb_normal.reward_history

    # Regret against always playing the best mean.
    optimal_reward = np.full(n_rounds, np.max(probs))
    regret_exp3_adv = np.cumsum(optimal_reward) - np.cumsum(rewards1 / repetitions)
    regret_ucb_adv = np.cumsum(optimal_reward) - np.cumsum(rewards2 / repetitions)
    regret_exp3 = np.cumsum(optimal_reward) - np.cumsum(rewards3 / repetitions)
    regret_ucb = np.cumsum(optimal_reward) - np.cumsum(rewards4 / repetitions)

    plt.rcParams['text.usetex'] = True
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['text.latex.preamble'] = r'\usepackage{libertine}\usepackage[libertine]{newtxmath}'

    sns.lineplot(x=np.arange(n_rounds), y=regret_ucb_adv, label=r'UCB adversarial setting', linewidth=2)
    sns.lineplot(x=np.arange(n_rounds), y=regret_exp3, label=r'EXP3 classic setting', linewidth=2)
    sns.lineplot(x=np.arange(n_rounds), y=regret_ucb, label=r'UCB classic setting', linewidth=2)
    sns.lineplot(x=np.arange(n_rounds), y=regret_exp3_adv, label=r'EXP3 adversarial setting', linewidth=2)

    # The title is kept as in the figure used in the thesis.
    plt.title(r"Adaptive $\epsilon$", fontsize=14)
    plt.xlabel(r"$t$", fontsize=14)
    plt.ylabel(r"Cumulative Regret", fontsize=14)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out_dir / "adversarial_exp3.pdf", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()
