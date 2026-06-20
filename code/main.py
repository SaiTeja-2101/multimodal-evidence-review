"""Command-line entry point.

Examples:
  # Final run on the test set (uses the primary model):
  python code/main.py --input dataset/claims.csv --out output.csv

  # Dev run on a few rows with the cheaper model:
  python code/main.py --input dataset/claims.csv --out out.csv --model-dev --limit 3

  # Offline plumbing test (no API key needed):
  python code/main.py --input dataset/claims.csv --out out.csv --mock
"""
from __future__ import annotations

import argparse

import config
import pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-Modal Evidence Review")
    ap.add_argument("--input", required=True, help="Path to claims CSV.")
    ap.add_argument("--out", required=True, help="Where to write the output CSV.")
    ap.add_argument(
        "--strategy",
        choices=["decomposed", "holistic"],
        default=config.DEFAULT_STRATEGY,
        help="Prompting strategy to use.",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="Override the model id (defaults to the primary model).",
    )
    ap.add_argument(
        "--model-dev",
        action="store_true",
        help="Use the cheaper development model instead of the primary one.",
    )
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N rows.")
    ap.add_argument("--mock", action="store_true", help="Run offline with placeholder answers.")
    args = ap.parse_args()

    model = args.model
    if args.model_dev and not model:
        model = config.MODEL_DEV

    pipeline.run(
        input_path=args.input,
        output_path=args.out,
        strategy=args.strategy,
        model=model,
        mock=args.mock,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
