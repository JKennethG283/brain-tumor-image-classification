from __future__ import annotations

import argparse

from .evaluate import evaluate_model, save_metrics
from .predict import predict_single_image
from .train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Brain tumor classifier CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--train-dir", required=True)
    train_parser.add_argument("--model-out", default="artifacts/model.joblib")

    eval_parser = subparsers.add_parser("evaluate")
    eval_parser.add_argument("--model-path", default="artifacts/model.joblib")
    eval_parser.add_argument("--test-dir", required=True)
    eval_parser.add_argument("--metrics-out", default="artifacts/metrics.txt")

    pred_parser = subparsers.add_parser("predict")
    pred_parser.add_argument("--model-path", default="artifacts/model.joblib")
    pred_parser.add_argument("--image", required=True)

    args = parser.parse_args()

    if args.command == "train":
        metrics = train_model(args.train_dir, args.model_out)
        print(metrics)
    elif args.command == "evaluate":
        metrics = evaluate_model(args.model_path, args.test_dir)
        save_metrics(metrics, args.metrics_out)
        print(metrics["accuracy"])
    else:
        label = predict_single_image(args.model_path, args.image)
        print(label)


if __name__ == "__main__":
    main()
