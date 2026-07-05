from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class CliTests(unittest.TestCase):
    def test_help_runs(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "urban_wrf_cnn.cli", "--help"],
            check=True,
            text=True,
            capture_output=True,
        )
        self.assertIn("urban-wrf-cnn", result.stdout)

    def test_make_sample_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tiny_sample.npz"
            subprocess.run(
                [sys.executable, "-m", "urban_wrf_cnn.cli", "make-sample", "--out", str(out)],
                check=True,
                text=True,
                capture_output=True,
            )
            self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main()
