"""The grid search imports, runs from any folder and writes only into its output folder."""
import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from experiment.grid_search import bandit_params, main, run_grid_search

OLD_OUTPUTS = ("results_grid_search.csv", "grid_search_logs.csv")


class GridSearchTest(unittest.TestCase):
    def test_writes_only_to_out_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name in OLD_OUTPUTS:
                (tmp / name).write_text("keep\n")
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                results = run_grid_search("LinUCB Tor", budget=15, n_runs=2, out_dir=tmp / "out", values=[0.8, 2.0])
            finally:
                os.chdir(cwd)

            for name in OLD_OUTPUTS:
                self.assertEqual((tmp / name).read_text(), "keep\n")
            self.assertTrue((tmp / "out" / "grid_search_logs.csv").exists())
            self.assertEqual(list(results.index), ["algorithm", "regret", "parameter"])
            self.assertIn(results.loc["parameter", "LinUCB Tor"], [0.8, 2.0])

    def test_epsilon_first_gets_the_budget(self):
        self.assertEqual(bandit_params("LinFirst", 0.9, 15),
                         {"context_dim": 5, "n_arms": 3, "epsilon": 0.9, "budget": 15})
        self.assertEqual(bandit_params("LinOmegaUCB", 0.1, 15), {"context_dim": 5, "n_arms": 3, "p": 0.1})

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            main(["--algorithm", "LinFirst", "--values", "0.8", "0.9", "--budget", "15", "--n-runs", "2",
                  "--select-by", "mean", "--out-dir", tmp])
            results = pd.read_csv(Path(tmp) / "results_grid_search.csv", index_col=0)
            self.assertEqual(list(results.columns), ["LinFirst"])
            self.assertIn(float(results.loc["parameter", "LinFirst"]), [0.8, 0.9])


if __name__ == "__main__":
    unittest.main()
