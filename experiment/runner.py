"""Simulation of one bandit algorithm in one environment until the budget is spent."""
import random
from typing import Any, Dict, Type

import multiprocess as mp
import numpy as np
import pandas as pd
import torch

from experiment.logger import Logger

#: Added to every cost before reward/cost ratios are formed in the regret computation.
REGRET_EPS = 1e-8


class Runner:
    """Runs ``n_runs`` independent, seeded repetitions of one bandit algorithm.

    Run ``i`` uses seed ``i``: the global torch, NumPy and ``random`` RNGs are seeded, the bandit
    is constructed, then the reward weights are drawn with ``seed`` and the cost weights with
    ``seed + 42``. Each round the runner samples a context, asks the bandit for an arm, reveals
    the arm's reward and cost (Bernoulli draws if ``bernoulli``) and charges the expected cost to
    the budget. The per-round regret is ``clip(max_a r_a/c_a - r_chosen/c_chosen, 0, 1)``.
    """

    def __init__(self, algo_name: str, bandit_class: Type, bandit_params: Dict[str, Any],
                 reward_function, cost_function, generator: Type, n_features: int,
                 n_runs: int = 10, b: float = 1000, bernoulli: bool = False):
        self.algo_name = algo_name
        self.bandit_class = bandit_class
        self.bandit_params = bandit_params
        self.n_runs = n_runs
        self.generator = generator(n_features)
        self.get_reward = reward_function
        self.get_cost = cost_function
        self.B = b
        self.bernoulli = bernoulli

    def run_single(self, seed: int, run_index: int) -> pd.DataFrame:
        """Simulate one run and return its per-round log (see :data:`experiment.logger.LOG_DTYPES`)."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        bandit = self.bandit_class(**self.bandit_params)
        budget = self.B
        round_num = 0
        logger = Logger()
        cumulative_regret = 0

        # New environment weights for this run.
        self.get_reward.reinitialize_weights(seed)
        self.get_cost.reinitialize_weights(seed + 42)

        while budget > 0:
            context = self.generator.sample()
            action = bandit.select_arm(context, round_num)
            reward = self.get_reward(context, round_num)
            cost = self.get_cost(context, round_num)
            if self.bernoulli:
                bandit.update(np.random.binomial(1, reward[action]), np.random.binomial(1, cost[action]), action,
                              context)
            else:
                bandit.update(reward[action], cost[action], action, context)

            ratio = reward[action] / (cost[action] + REGRET_EPS)
            optimal_ratio = np.max(np.array(reward) / (np.array(cost) + REGRET_EPS))
            regret = np.clip(optimal_ratio - ratio, 0, 1)
            cumulative_regret += regret
            normalized_used_budget = (self.B - budget) / self.B

            logger.log(self.algo_name, round_num, reward[action], cumulative_regret, normalized_used_budget,
                       run_index, seed)

            budget -= cost[action]
            round_num += 1

        print(f"finished run {seed} of {self.algo_name}", flush=True)
        return logger.to_frame()

    def _run_args(self, args) -> pd.DataFrame:
        seed, run_index = args
        return self.run_single(seed, run_index)

    def run_experiment(self) -> pd.DataFrame:
        """Run all ``n_runs`` repetitions in parallel worker processes.

        The workers return their logs instead of writing to a shared file; the result is ordered
        by run index and round.
        """
        ctx = mp.get_context('spawn')
        with ctx.Pool(mp.cpu_count()) as pool:
            frames = pool.map(self._run_args, [(i, i) for i in range(self.n_runs)])
        return pd.concat(frames, ignore_index=True)
