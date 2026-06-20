"""Evaluation harness.

Runs our system on dataset/sample_claims.csv (which has gold labels), compares
the predictions to the gold answers, and prints a scorecard. It can run BOTH
prompt strategies and show them side by side, so we can pick the better one for
the final output.csv.

Usage:
  python code/evaluation/main.py                      # compare both strategies (dev model)
  python code/evaluation/main.py --strategy decomposed
  python code/evaluation/main.py --model gemini-3.1-pro-preview --limit 6
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make both `code/` and this `code/evaluation/` folder importable from anywhere.
CODE_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(EVAL_DIR))

import config            # noqa: E402
import dataio            # noqa: E402
import metrics           # noqa: E402  (lives in code/evaluation/)
import pipeline          # noqa: E402
from gemini_client import GeminiClient  # noqa: E402

SAMPLE = config.DATASET_DIR / "sample_claims.csv"


def run_strategy(strategy: str, model: str | None, limit: int | None):
    """Run one strategy over the sample set and return (predictions, golds, usage)."""
    golds = dataio.load_claims(SAMPLE)
    if limit:
        golds = golds[:limit]
    history = dataio.load_user_history()
    requirements = dataio.load_evidence_requirements()
    client = GeminiClient(model=model)

    preds = []
    for row in golds:
        preds.append(
            pipeline.process_claim(
                row, history=history, requirements=requirements,
                client=client, strategy=strategy,
            )
        )
    return preds, golds, client.usage.as_dict()


def print_scorecard(name: str, score: dict, usage: dict) -> None:
    print(f"\n=== Strategy: {name}  (n={score['n']}) ===")
    print(f"  claim_status accuracy : {score['field_accuracy']['claim_status']:.1%}  <-- headline")
    for f, acc in score["field_accuracy"].items():
        if f != "claim_status":
            print(f"  {f:22}: {acc:.1%}")
    rf = score["risk_flags"]
    print(f"  risk_flags F1         : {rf['f1']:.2f}  (P={rf['precision']:.2f} R={rf['recall']:.2f})")
    print("  claim_status by object:", {k: f"{v:.0%}" for k, v in score["claim_status_by_object"].items()})
    print("  confusion (gold -> pred):")
    for gold_s, row in score["claim_status_confusion"].items():
        print(f"    {gold_s:22} -> {row}")
    print(f"  usage: {usage}")


def save_row_diff(preds, golds, path: str) -> None:
    """Write a per-row pred-vs-gold table so we can see exactly which rows miss."""
    import csv
    fields = ["claim_status", "issue_type", "object_part", "severity",
              "evidence_standard_met", "valid_image", "risk_flags"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "case", "claim_object",
                    *[f"{x}__pred_vs_gold" for x in fields]])
        for p, g in zip(preds, golds):
            case = p["image_paths"].split("/")[2] if "/" in p["image_paths"] else "?"
            cells = []
            for fld in fields:
                pv, gv = str(p.get(fld, "")), str(g.get(fld, ""))
                mark = "" if pv.lower() == gv.lower() else "  <<MISS"
                cells.append(f"{pv} | {gv}{mark}")
            w.writerow([p["user_id"], case, p["claim_object"], *cells])
    print(f"Saved per-row diff -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate on sample_claims.csv")
    ap.add_argument("--strategy", choices=["decomposed", "holistic", "both"], default="both")
    ap.add_argument("--model", default=None, help="Model id (default: dev model).")
    ap.add_argument("--model-primary", action="store_true", help="Use the primary model.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--save", default=None, help="Optional path to save a JSON results dump.")
    ap.add_argument("--save-rows", default=None, help="Path to save a per-row pred-vs-gold CSV.")
    args = ap.parse_args()

    model = args.model or (config.MODEL_PRIMARY if args.model_primary else config.MODEL_DEV)
    strategies = ["decomposed", "holistic"] if args.strategy == "both" else [args.strategy]

    print(f"Model: {model}")
    results = {}
    for strat in strategies:
        preds, golds, usage = run_strategy(strat, model, args.limit)
        score = metrics.score_all(preds, golds)
        print_scorecard(strat, score, usage)
        results[strat] = {"score": score, "usage": usage}
        if args.save_rows:
            out = args.save_rows if len(strategies) == 1 else f"{strat}_{args.save_rows}"
            save_row_diff(preds, golds, out)

    if len(strategies) == 2:
        a = results["decomposed"]["score"]["field_accuracy"]["claim_status"]
        b = results["holistic"]["score"]["field_accuracy"]["claim_status"]
        winner = "decomposed" if a >= b else "holistic"
        print(f"\n>>> Winner by claim_status accuracy: {winner} "
              f"(decomposed={a:.1%} vs holistic={b:.1%})")

    if args.save:
        Path(args.save).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved results -> {args.save}")


if __name__ == "__main__":
    main()
