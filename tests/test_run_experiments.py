"""The experiment CLI never writes into the thesis results and never replaces files silently."""
import tempfile
import unittest
from pathlib import Path

from experiment.run_experiments import PACKAGE_DIR, PROTECTED_DIRS, check_outputs, output_paths


class OutputGuardTest(unittest.TestCase):
    def test_thesis_folders_are_refused(self):
        for protected in PROTECTED_DIRS:
            # PACKAGE_DIR.parent / "EXPERIMENT" is the package folder on case-insensitive file systems.
            for out_dir in (protected, protected / "sub", PACKAGE_DIR, PACKAGE_DIR.parent / PACKAGE_DIR.name.upper()):
                with self.subTest(out_dir=out_dir), self.assertRaises(SystemExit):
                    check_outputs(out_dir, ["linear"], ["ucb"], overwrite=True)

    def test_other_folders_are_allowed(self):
        check_outputs(PACKAGE_DIR.parent / "outputs" / "experiments", ["linear"], ["ucb"], overwrite=True)

    def test_existing_outputs_need_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            check_outputs(out_dir, ["linear"], ["ucb"], overwrite=False)

            log_file, _ = output_paths(out_dir, "linear", "ucb")
            log_file.parent.mkdir(parents=True)
            log_file.write_text("existing\n")
            with self.assertRaises(SystemExit):
                check_outputs(out_dir, ["linear"], ["ucb"], overwrite=False)
            check_outputs(out_dir, ["linear"], ["ucb"], overwrite=True)
            self.assertEqual(log_file.read_text(), "existing\n")


if __name__ == "__main__":
    unittest.main()
