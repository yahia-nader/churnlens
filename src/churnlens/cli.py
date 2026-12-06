from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import make_synthetic_churn_data
from .model import train_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a ChurnLens synthetic demo.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo", help="train and evaluate a baseline model")
    demo.add_argument("--output", default="reports")
    demo.add_argument("--threshold", type=float, default=0.5)
    demo.add_argument("--samples", type=int, default=2500)
    args = parser.parse_args()

    if args.command == "demo":
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        data = make_synthetic_churn_data(n_samples=args.samples)
        result = train_baseline(data, threshold=args.threshold)
        (output / "metrics.json").write_text(
            json.dumps(result.metrics, indent=2), encoding="utf-8"
        )
        result.predictions.to_csv(output / "predictions.csv", index_label="row_id")
        print(json.dumps(result.metrics, indent=2))
        print(f"\nSaved reports to: {output.resolve()}")


if __name__ == "__main__":
    main()
