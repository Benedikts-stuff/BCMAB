"""The algorithms reproduce reference runs of the pre-refactor code bit for bit (on the reference platform).

The linear references are the thesis runs themselves; the GP, neural and EXP4 references are short
runs whose whole trajectory is compared.
"""
import json
import os
import unittest
from pathlib import Path

from experiment.config import algorithm_families
from tests.helpers import REFERENCE_PLATFORM, run_once

FIXTURES = Path(__file__).parent / "fixtures"


def algorithm_specs(budget):
    return {label: (cls, params) for family in algorithm_families(budget).values() for label, cls, params in family}


@unittest.skipUnless(REFERENCE_PLATFORM or os.environ.get("BCMAB_REFERENCE") == "1",
                     "exact reproduction is only checked on macOS arm64 with numpy 2.1.2 "
                     "(set BCMAB_REFERENCE=1 to force)")
class ReproductionTest(unittest.TestCase):
    def test_linear_setting_matches_reference(self):
        reference = json.loads((FIXTURES / "reference_linear.json").read_text())
        specs = algorithm_specs(reference["budget"])
        for label, seeds in reference["runs"].items():
            cls, params = specs[label]
            for seed, expected in seeds.items():
                with self.subTest(algorithm=label, seed=seed):
                    log = run_once(label, cls, params, reference["setting"], reference["budget"], int(seed))
                    self.assertEqual(len(log), expected["rounds"])
                    self.assertEqual(log["cumulative_regret"].iloc[-1], expected["final_cumulative_regret"])

    def test_gp_neural_and_exp4_trajectories_match_reference(self):
        reference = json.loads((FIXTURES / "reference_gp_neural_exp4.json").read_text())
        specs = algorithm_specs(reference["budget"])
        for label, expected in reference["runs"].items():
            cls, params = specs[label]
            with self.subTest(algorithm=label):
                log = run_once(label, cls, params, reference["setting"], reference["budget"], reference["seed"])
                self.assertEqual(len(log), expected["rounds"])
                self.assertEqual(log["cumulative_regret"].tolist(), expected["cumulative_regret"])
                self.assertEqual(log["normalized_used_budget"].tolist(), expected["normalized_used_budget"])


if __name__ == "__main__":
    unittest.main()
