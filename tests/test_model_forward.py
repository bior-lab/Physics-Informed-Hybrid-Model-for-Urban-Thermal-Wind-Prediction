from __future__ import annotations

import unittest


class ModelForwardTests(unittest.TestCase):
    def test_forward_shape_when_torch_available(self) -> None:
        try:
            import torch
            from urban_wrf_cnn.models import UrbanWRFCNN
        except ModuleNotFoundError:
            self.skipTest("PyTorch is not installed in this environment.")

        model = UrbanWRFCNN()
        x_static = torch.zeros(2, 11)
        x_seq = torch.zeros(2, 24, 2)
        out = model(x_static, x_seq)
        self.assertEqual(tuple(out.shape), (2, 24, 2))
        self.assertEqual(model.receptive_field_hours, 25)


if __name__ == "__main__":
    unittest.main()
