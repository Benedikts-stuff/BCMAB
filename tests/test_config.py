"""The experiment configuration matches the grid used for the thesis."""
import unittest

from experiment.config import DEFAULT_FAMILIES, DEFAULT_SETTINGS, SETTINGS, algorithm_families

# (label, class name, parameters) in run order, as in the thesis runs (budget 1000).
EXPECTED = {
    "greedy": [
        ("GP b-Greedy", "GPBudgetGreedy", {"context_dim": 5, "n_arms": 3, "epsilon": 4}),
        ("Linear b-Greedy", "LinBudgetGreedy", {"context_dim": 5, "n_arms": 3, "epsilon": 4}),
        (r"Linear $\epsilon$-First", "LinEpsilonFirst", {"context_dim": 5, "n_arms": 3, "epsilon": 0.1, "budget": 1000}),
        ("GP First", "GPEpsilonFirst", {"context_dim": 5, "n_arms": 3, "budget": 1000, "epsilon": 0.1}),
        (r"Linear $\epsilon$-Greedy", "LinEpsilonGreedy", {"context_dim": 5, "n_arms": 3, "epsilon": 0.1}),
        ("Neural b-Greedy", "NeuralBudgetGreedy", {"context_dim": 5, "n_arms": 3, "alpha": 4}),
        ("EXP4", "EXP4", {"context_dim": 5, "n_arms": 3}),
    ],
    "ucb": [
        ("c-LinUCB Tor", "TorCLinUCB", {"context_dim": 5, "n_arms": 3, "budget": 1000}),
        ("c-LinUCB Xia", "XiaCLinUCB", {"context_dim": 5, "n_arms": 3, "alpha": 0.25}),
        ("m-LinUCB Xia", "MLinUCB", {"context_dim": 5, "n_arms": 3, "alpha": 0.25}),
        (r"Lin $\omega$-UCB", "LinOmegaUCB", {"context_dim": 5, "n_arms": 3, "p": 0.25}),
        ("LinUCB", "LinUCB", {"context_dim": 5, "n_arms": 3}),
        ("budget CB", "BudgetCB", {"context_dim": 5, "n_arms": 3, "budget": 1000}),
        ("LinUCB Tor", "TorLinUCB", {"context_dim": 5, "n_arms": 3, "budget": 1000}),
        (r"Neural $\omega$-UCB", "NeuralOmegaUCB", {"context_dim": 5, "n_arms": 3, "p": 0.25}),
        ("GP UCB", "GPUCB", {"context_dim": 5, "n_arms": 3, "gamma": 0.1}),
        ("i-GP UCB", "ImprovedGPUCB", {"context_dim": 5, "n_arms": 3, "delta": 0.1}),
        (r"GP $\omega$-UCB", "GPOmegaUCB", {"context_dim": 5, "n_arms": 3, "p": 0.25}),
    ],
    "thompson": [
        ("Contextual TS", "ThompsonSampling", {"context_dim": 5, "n_arms": 3, "v": 0.1}),
        (r"$\beta$-TS", "BetaThompsonSampling", {"context_dim": 5, "n_arms": 3, "s": 1}),
        ("Contextual c-TS", "CThompsonSampling", {"context_dim": 5, "n_arms": 3, "v": 0.1}),
        ("GP TS Srinivas", "GPTSSrinivas", {"context_dim": 5, "n_arms": 3, "delta": 0.1}),
        ("GP TS Chowdhury", "GPTSChowdhury", {"context_dim": 5, "n_arms": 3, "delta": 0.1}),
        (r"GP $\beta$-TS", "GPBetaTS", {"context_dim": 5, "n_arms": 3, "delta": 0.1}),
    ],
}


class ConfigTest(unittest.TestCase):
    def test_families_match_thesis_grid(self):
        families = algorithm_families(1000)
        for family, expected in EXPECTED.items():
            with self.subTest(family=family):
                actual = [(label, cls.__name__, params) for label, cls, params in families[family]]
                self.assertEqual(actual, expected)

    def test_default_grid(self):
        self.assertEqual(DEFAULT_FAMILIES, ("greedy", "ucb", "thompson"))
        self.assertEqual(DEFAULT_SETTINGS,
                         ("linear", "linear_bernoulli", "linear_beta_bernoulli", "linear_beta", "non_linear", "facebook"))
        self.assertTrue(set(DEFAULT_SETTINGS) <= set(SETTINGS))

    def test_settings(self):
        self.assertEqual(SETTINGS["linear"].params, {"n_arms": 3, "n_features": 5, "a": 1, "b": 1})
        self.assertEqual(SETTINGS["linear_beta"].params, {"n_arms": 3, "n_features": 5, "a": 0.5, "b": 0.5})
        self.assertTrue(SETTINGS["linear_bernoulli"].bernoulli)
        self.assertTrue(SETTINGS["linear_beta_bernoulli"].bernoulli)
        self.assertFalse(SETTINGS["facebook"].bernoulli)


if __name__ == "__main__":
    unittest.main()
