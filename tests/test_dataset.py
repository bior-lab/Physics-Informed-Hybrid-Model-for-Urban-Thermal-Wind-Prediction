from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from urban_wrf_cnn.dataset import build_windows, load_npz, make_tiny_sample


class DatasetTests(unittest.TestCase):
    def test_tiny_sample_schema_and_windows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = make_tiny_sample(Path(tmp) / "tiny_sample.npz", grids=5, hours=72, seed=1)
            data = load_npz(path)
            self.assertEqual(data["static"].shape, (5, 11))
            self.assertEqual(data["series"].shape, (5, 72, 2))
            x_static, x_seq, y = build_windows(data["static"], data["series"], window=24, horizon=24)
            self.assertEqual(x_static.shape[1], 11)
            self.assertEqual(x_seq.shape[1:], (24, 2))
            self.assertEqual(y.shape[1:], (24, 2))


if __name__ == "__main__":
    unittest.main()
