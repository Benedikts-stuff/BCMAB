"""Every algorithm runs end to end on a small budget and produces a well-formed log."""
import unittest

from experiment.bandits.linear.adversarial_ts import AdversarialThompsonSampling
from experiment.bandits.linear.c_lin_ucb import CLinUCB
from experiment.bandits.linear.fixed_c_lin_ucb_tor import FixedTorCLinUCB
from experiment.bandits.linear.fixed_lin_ucb import FixedLinUCB
from experiment.bandits.linear.fixed_lin_ucb_tor import FixedTorLinUCB
from experiment.bandits.random_bandit import RandomBandit
from experiment.config import algorithm_families
from experiment.logger import LOG_DTYPES
from tests.helpers import run_once

EXTRA = [
    ("Adversarial TS", AdversarialThompsonSampling, {"context_dim": 5, "n_arms": 3, "v": 0.1}),
    ("Fixed LinUCB", FixedLinUCB, {"context_dim": 5, "n_arms": 3, "delta": 0.8}),
    ("Fixed LinUCB Tor", FixedTorLinUCB, {"context_dim": 5, "n_arms": 3, "delta": 0.8}),
    ("Fixed c-LinUCB Tor", FixedTorCLinUCB, {"context_dim": 5, "n_arms": 3, "delta": 2}),
    ("c-LinUCB", CLinUCB, {"context_dim": 5, "n_arms": 3, "delta": 2}),
    ("Random", RandomBandit, {"context_dim": 5, "n_arms": 3}),
]


class SmokeTest(unittest.TestCase):
    def test_all_algorithms_run(self):
        specs = {label: (cls, params) for family in algorithm_families(15).values() for label, cls, params in family}
        specs.update({label: (cls, params) for label, cls, params in EXTRA})
        for label, (cls, params) in specs.items():
            with self.subTest(algorithm=label):
                log = run_once(label, cls, params, "linear", budget=15)
                self.assertEqual(list(log.columns), list(LOG_DTYPES))
                self.assertTrue((log["algorithm"] == label).all())
                self.assertEqual(list(log["round"]), list(range(len(log))))
                self.assertTrue((log["cumulative_regret"].diff().dropna() >= 0).all())
                self.assertLess(log["normalized_used_budget"].iloc[-1], 1)

    def test_runs_are_deterministic(self):
        cls, params = {label: (c, p) for label, c, p in algorithm_families(15)["thompson"]}["GP TS Chowdhury"]
        first = run_once("GP TS Chowdhury", cls, params, "facebook", budget=15, seed=3)
        second = run_once("GP TS Chowdhury", cls, params, "facebook", budget=15, seed=3)
        self.assertTrue(first.equals(second))


if __name__ == "__main__":
    unittest.main()
