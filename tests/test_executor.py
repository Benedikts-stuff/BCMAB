"""The executor writes complete, deterministic logs from parallel runs."""
import tempfile
import unittest
from pathlib import Path

from experiment.bandits.linear.lin_ucb import LinUCB
from experiment.bandits.linear.thompson_sampling import ThompsonSampling
from experiment.config import N_FEATURES, SETTINGS
from experiment.executor import PROTECTED_DIRS, Executor, is_inside
from experiment.logger import append_to_csv
from experiment.runner import Runner

ALGORITHMS = [("LinUCB", LinUCB, {"context_dim": 5, "n_arms": 3}),
              ("Contextual TS", ThompsonSampling, {"context_dim": 5, "n_arms": 3, "v": 0.1})]
N_RUNS, BUDGET = 3, 20


class ExecutorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.setting = SETTINGS["linear"]

    def tearDown(self):
        self.tmp.cleanup()

    def run_executor(self, filename, **kwargs):
        reward_function, cost_function = self.setting.make_functions()
        Executor(ALGORITHMS, reward_function, cost_function, self.setting.context_class, n_features=N_FEATURES,
                 n_runs=N_RUNS, b=BUDGET, filename=filename, bernoulli=False).run_all(**kwargs)

    def test_parallel_log_equals_sequential_runs(self):
        parallel = self.dir / "parallel.csv"
        self.run_executor(parallel)

        sequential = self.dir / "sequential.csv"
        reward_function, cost_function = self.setting.make_functions()
        for label, cls, params in ALGORITHMS:
            runner = Runner(label, cls, params, reward_function, cost_function, self.setting.context_class,
                            N_FEATURES, n_runs=N_RUNS, b=BUDGET)
            for i in range(N_RUNS):
                append_to_csv(runner.run_single(i, i), sequential)

        text = parallel.read_text()
        self.assertEqual(text.count("algorithm,round"), 1)
        self.assertEqual(text, sequential.read_text())

    def test_existing_log_is_not_overwritten(self):
        existing = self.dir / "thesis_log.csv"
        existing.write_text("original\n")
        with self.assertRaises(FileExistsError):
            self.run_executor(existing)
        self.assertEqual(existing.read_text(), "original\n")

    def test_overwrite_replaces_existing_log(self):
        existing = self.dir / "old_log.csv"
        existing.write_text("original\n")
        self.run_executor(existing, overwrite=True)
        self.assertTrue(existing.read_text().startswith("algorithm,round"))

    def test_thesis_folders_are_refused_even_with_overwrite(self):
        for protected in PROTECTED_DIRS:
            # A differently cased spelling names the same folder on case-insensitive file systems.
            upper = protected.parent.parent / protected.parent.name.upper() / protected.name.upper()
            for target in (protected / "guard_test.csv", upper / "guard_test.csv"):
                with self.subTest(target=target), self.assertRaises(PermissionError):
                    self.run_executor(target, overwrite=True)

    def test_is_inside(self):
        inner = self.dir / "Results" / "logs"
        inner.mkdir(parents=True)
        self.assertTrue(is_inside(inner / "log.csv", inner))
        self.assertTrue(is_inside(self.dir / "results" / "LOGS" / "log.csv", inner))
        self.assertTrue(is_inside(inner / "new" / "log.csv", self.dir / "results"))
        self.assertFalse(is_inside(self.dir / "Results" / "other.csv", inner))
        self.assertFalse(is_inside(self.dir / "logs" / "log.csv", inner))


if __name__ == "__main__":
    unittest.main()
