from __future__ import annotations

from pathlib import Path

from urban_wrf_cnn.dataset import make_tiny_sample


def main() -> None:
    out = make_tiny_sample(Path("sample_data") / "tiny_sample.npz")
    print(f"Wrote {out}")
    print("Next: urban-wrf-cnn train --config configs/sample_config.yaml")


if __name__ == "__main__":
    main()
