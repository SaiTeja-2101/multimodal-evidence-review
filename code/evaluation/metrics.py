"""Scoring helpers for the evaluation harness.

We compare our predictions to the gold labels in sample_claims.csv, field by
field. The headline number is claim_status accuracy (the core decision); we also
report the other fields, a confusion matrix for claim_status, and a set-based
F1 for risk_flags (since that field is a set of tags, not a single value).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

# Fields we score with simple exact-match.
EXACT_FIELDS = [
    "claim_status",
    "issue_type",
    "object_part",
    "severity",
    "evidence_standard_met",
    "valid_image",
]


def field_accuracy(preds: List[Dict], golds: List[Dict], field: str) -> float:
    """Fraction of rows where pred[field] == gold[field] (case-insensitive)."""
    if not preds:
        return 0.0
    hits = sum(
        1
        for p, g in zip(preds, golds)
        if str(p.get(field, "")).strip().lower() == str(g.get(field, "")).strip().lower()
    )
    return hits / len(preds)


def _flag_set(value: str) -> set:
    """Turn a 'a;b;none' string into a set of real flags (drops 'none'/empty)."""
    if not value:
        return set()
    return {x.strip() for x in value.split(";") if x.strip() and x.strip() != "none"}


def risk_flag_f1(preds: List[Dict], golds: List[Dict]) -> Dict[str, float]:
    """Set-based precision/recall/F1 over risk_flags across all rows."""
    tp = fp = fn = 0
    for p, g in zip(preds, golds):
        ps, gs = _flag_set(p.get("risk_flags", "")), _flag_set(g.get("risk_flags", ""))
        tp += len(ps & gs)
        fp += len(ps - gs)
        fn += len(gs - ps)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def claim_status_confusion(preds: List[Dict], golds: List[Dict]) -> Dict[str, Dict[str, int]]:
    """confusion[gold_status][pred_status] = count."""
    matrix: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for p, g in zip(preds, golds):
        matrix[g.get("claim_status", "")][p.get("claim_status", "")] += 1
    return {k: dict(v) for k, v in matrix.items()}


def accuracy_by_object(preds: List[Dict], golds: List[Dict], field: str) -> Dict[str, float]:
    """claim_status (or any field) accuracy split by car/laptop/package."""
    buckets: Dict[str, List[bool]] = defaultdict(list)
    for p, g in zip(preds, golds):
        obj = g.get("claim_object", "?")
        match = str(p.get(field, "")).strip().lower() == str(g.get(field, "")).strip().lower()
        buckets[obj].append(match)
    return {obj: sum(b) / len(b) for obj, b in buckets.items()}


def score_all(preds: List[Dict], golds: List[Dict]) -> Dict:
    """Bundle every metric for one strategy's predictions."""
    return {
        "n": len(preds),
        "field_accuracy": {f: field_accuracy(preds, golds, f) for f in EXACT_FIELDS},
        "risk_flags": risk_flag_f1(preds, golds),
        "claim_status_by_object": accuracy_by_object(preds, golds, "claim_status"),
        "claim_status_confusion": claim_status_confusion(preds, golds),
    }
