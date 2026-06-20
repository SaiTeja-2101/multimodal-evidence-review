"""Deterministic rules applied AFTER the model answers.

The model gives its best read of the photos. These plain rules then apply the
few things we want to guarantee no matter what the model said:

1. If there are no usable images, we cannot verify anything -> not_enough_information.
2. User-history risk flags are added as context (they never flip the verdict).

Everything here is simple if/then logic so it is easy to explain and audit.
"""
from __future__ import annotations

from typing import Dict, List

from image_utils import PreparedImage


def apply_rules(
    verdict: Dict,
    *,
    images: List[PreparedImage],
    history_flags: str,
) -> Dict:
    """Return an adjusted copy of the model's verdict dict."""
    v = dict(verdict)
    flags = _to_list(v.get("risk_flags"))

    usable = [im for im in images if im.ok]
    missing = [im for im in images if not im.ok]

    # Rule 1: no usable image -> we genuinely cannot judge.
    if not usable:
        v["claim_status"] = "not_enough_information"
        v["evidence_standard_met"] = False
        v["valid_image"] = False
        v["issue_type"] = "unknown"
        v["severity"] = "unknown"
        v["supporting_image_ids"] = []
        _add(flags, "damage_not_visible")
        if missing:
            _add(flags, "cropped_or_obstructed")
        if not v.get("claim_status_justification"):
            v["claim_status_justification"] = (
                "No usable image was available, so the claim cannot be verified."
            )

    # Rule 2: carry over user-history risk flags as additive context.
    hist = _to_list(history_flags)
    if "user_history_risk" in hist:
        _add(flags, "user_history_risk")
    if "manual_review_required" in hist:
        _add(flags, "manual_review_required")

    v["risk_flags"] = flags
    return v


# ---- tiny helpers ----------------------------------------------------------
def _to_list(value) -> List[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [x.strip() for x in value.split(";") if x.strip() and x.strip() != "none"]
    return [x for x in value if x and x != "none"]


def _add(flags: List[str], flag: str) -> None:
    if flag not in flags:
        flags.append(flag)
