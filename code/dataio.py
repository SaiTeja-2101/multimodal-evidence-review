"""CSV loading and output writing.

Loads the input claims plus the two context tables (user history, evidence
requirements), and writes ``output.csv`` with the exact 14-column contract and
the same quoting style as the dataset (all fields quoted).
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import config
from schema import OUTPUT_COLUMNS


def load_claims(path: str | Path) -> List[Dict[str, str]]:
    """Load claims rows (works for both input-only claims.csv and labeled
    sample_claims.csv — extra gold columns are simply kept in the dict)."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_user_history(path: str | Path | None = None) -> Dict[str, Dict[str, str]]:
    path = Path(path) if path else config.DATASET_DIR / "user_history.csv"
    out: Dict[str, Dict[str, str]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["user_id"]] = row
    return out


def load_evidence_requirements(path: str | Path | None = None) -> List[Dict[str, str]]:
    path = Path(path) if path else config.DATASET_DIR / "evidence_requirements.csv"
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def requirements_for_object(
    requirements: List[Dict[str, str]], claim_object: str
) -> List[Dict[str, str]]:
    """Return the requirement rows that apply to a given object (incl. 'all')."""
    co = (claim_object or "").strip().lower()
    return [r for r in requirements if r["claim_object"] in (co, "all")]


def write_output(rows: List[Dict[str, str]], path: str | Path) -> None:
    """Write rows in the exact column order, fully quoted, UTF-8."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL, extrasaction="ignore"
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in OUTPUT_COLUMNS})
