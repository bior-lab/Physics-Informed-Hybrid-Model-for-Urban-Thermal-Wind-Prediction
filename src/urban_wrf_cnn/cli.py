from __future__ import annotations

import argparse
import json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="urban-wrf-cnn",
        description="Train, evaluate, and apply WRF-LCZ driven UrbanWRF-CNN thermal-wind models.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    sample = subparsers.add_parser("make-sample", help="Create a tiny synthetic NPZ dataset.")
    sample.add_argument("--out", required=True, help="Output NPZ path, e.g. sample_data/tiny_sample.npz.")
    sample.add_argument("--grids", type=int, default=16)
    sample.add_argument("--hours", type=int, default=96)
    sample.add_argument("--seed", type=int, default=42)
    sample.set_defaults(func=_make_sample)

    train = subparsers.add_parser("train", help="Train from a YAML config.")
    train.add_argument("--config", required=True)
    train.set_defaults(func=_train)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate a checkpoint.")
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.set_defaults(func=_evaluate)

    predict = subparsers.add_parser("predict", help="Predict future T2/W10.")
    predict.add_argument("--config", required=True)
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--out", required=True)
    predict.set_defaults(func=_predict)

    uncertainty = subparsers.add_parser("uncertainty", help="Run MC-style uncertainty output.")
    uncertainty.add_argument("--config", required=True)
    uncertainty.add_argument("--checkpoint", required=True)
    uncertainty.add_argument("--out", required=True)
    uncertainty.add_argument("--mc", type=int, default=50)
    uncertainty.set_defaults(func=_uncertainty)
    return parser


def _make_sample(args) -> None:
    from .dataset import make_tiny_sample

    path = make_tiny_sample(args.out, grids=args.grids, hours=args.hours, seed=args.seed)
    print(f"sample written to {path}")


def _train(args) -> None:
    from .train import run_train

    metrics = run_train(args.config)
    print(json.dumps(metrics, indent=2))


def _evaluate(args) -> None:
    from .evaluate import run_evaluate

    metrics = run_evaluate(args.config, args.checkpoint)
    print(json.dumps(metrics, indent=2))


def _predict(args) -> None:
    from .predict import run_predict

    path = run_predict(args.config, args.checkpoint, args.out)
    print(f"prediction written to {path}")


def _uncertainty(args) -> None:
    from .uncertainty import run_uncertainty

    path = run_uncertainty(args.config, args.checkpoint, args.out, mc=args.mc)
    print(f"uncertainty output written to {path}")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
