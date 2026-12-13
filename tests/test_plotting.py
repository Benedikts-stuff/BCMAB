"""The regret figure is written to the requested path."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import matplotlib

matplotlib.use("Agg")

from experiment.config import algorithm_families  # noqa: E402
from experiment.logger import append_to_csv  # noqa: E402
from experiment.plotting import create_global_color_mapping, interp_plot, plot_combined_regret  # noqa: E402
from tests.helpers import run_once  # noqa: E402


class PlottingTest(unittest.TestCase):
    def test_figure_is_saved_to_output_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            log = tmp / "log.csv"
            for label, cls, params in algorithm_families(15)["ucb"][:2]:
                for seed in range(3):
                    append_to_csv(run_once(label, cls, params, budget=15, seed=seed), log)

            data = interp_plot(log)
            self.assertEqual(len(data), 2 * 100)
            output = tmp / "figures" / "regret.pdf"
            output.parent.mkdir()
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                # Render without LaTeX so that the test does not need a TeX installation.
                with mock.patch("experiment.plotting.apply_thesis_style"):
                    plot_combined_regret(data, create_global_color_mapping(data["algorithm"].unique()), output)
            finally:
                os.chdir(cwd)

            self.assertGreater(output.stat().st_size, 0)
            self.assertFalse((tmp / "plot_facebook_ucb.pdf").exists())


if __name__ == "__main__":
    unittest.main()
