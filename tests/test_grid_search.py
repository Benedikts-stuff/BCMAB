"""The grid search imports, runs from any folder and writes only into its output folder."""
import os
import tempfile
import unittest
from pathlib import Path

from experiment.grid_search import run_grid_search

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
                results = run_grid_search(budget=15, n_runs=2, out_dir=tmp / "out", values=[0.8, 2.0])
            finally:
                os.chdir(cwd)

            for name in OLD_OUTPUTS:
                self.assertEqual((tmp / name).read_text(), "keep\n")
            self.assertTrue((tmp / "out" / "grid_search_logs.csv").exists())
            self.assertEqual(list(results.index), ["algorithm", "regret", "parameter"])
            self.assertIn(results.loc["parameter", "LinUCB Tor"], [0.8, 2.0])


if __name__ == "__main__":
    unittest.main()
