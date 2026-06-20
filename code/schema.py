"""Output schema, allowed-value enums, and the deterministic normalizer.

This module is the single source of truth for the 14-column ``output.csv``
contract. Whatever the model returns, every row is coerced here to a
schema-valid record (exact column order, allowed enum values, correct
sentinels) so the final CSV can never drift from ``problem_statement.md``.
"""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- #
# Exact output column order (problem_statement.md §"Required output").
# --------------------------------------------------------------------------- #
OUTPUT_COLUMNS: List[str] = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]

INPUT_COLUMNS: List[str] = ["user_id", "image_paths", "user_claim", "claim_object"]

# --------------------------------------------------------------------------- #
# Allowed values (problem_statement.md §"Allowed values").
# --------------------------------------------------------------------------- #
CLAIM_STATUS = ["supported", "contradicted", "not_enough_information"]

ISSUE_TYPE = [
    "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
    "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown",
]

OBJECT_PART = {
    "car": [
        "front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror",
        "headlight", "taillight", "fender", "quarter_panel", "body", "unknown",
    ],
    "laptop": [
        "screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port",
        "base", "body", "unknown",
    ],
    "package": [
        "box", "package_corner", "package_side", "seal", "label", "contents",
        "item", "unknown",
    ],
}
ALL_OBJECT_PARTS = sorted({p for parts in OBJECT_PART.values() for p in parts})

RISK_FLAGS = [
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
    "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
    "claim_mismatch", "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk", "manual_review_required",
]
# Real flags excluding the "none" sentinel — used when combining multiple flags.
RISK_FLAGS_REAL = [f for f in RISK_FLAGS if f != "none"]

SEVERITY = ["none", "low", "medium", "high", "unknown"]


# --------------------------------------------------------------------------- #
# Pydantic model the LLM fills via Gemini structured output (response_schema).
# Kept permissive (plain strings) so a slightly-off value never hard-fails the
# call; the normalizer below snaps everything to the allowed set afterwards.
# --------------------------------------------------------------------------- #
class ClaimVerdict(BaseModel):
    evidence_standard_met: bool = Field(
        description="True if the image set is sufficient to evaluate the claim."
    )
    evidence_standard_met_reason: str = Field(
        description="Short reason for the evidence-sufficiency decision."
    )
    risk_flags: List[str] = Field(
        default_factory=list,
        description="Risk flags from the allowed list; empty means 'none'.",
    )
    issue_type: str = Field(description="Visible issue type from the allowed list.")
    object_part: str = Field(description="Relevant object part from the allowed list.")
    claim_status: str = Field(
        description="supported | contradicted | not_enough_information"
    )
    claim_status_justification: str = Field(
        description="Concise image-grounded explanation; mention image IDs when helpful."
    )
    supporting_image_ids: List[str] = Field(
        default_factory=list,
        description="Image IDs (e.g. img_1) supporting the decision; empty means 'none'.",
    )
    valid_image: bool = Field(
        description="True if the image set is usable for automated review."
    )
    severity: str = Field(description="none | low | medium | high | unknown")


# --------------------------------------------------------------------------- #
# Normalizer helpers
# --------------------------------------------------------------------------- #
def _coerce_enum(value: Optional[str], allowed: List[str], fallback: str) -> str:
    """Snap ``value`` to the nearest allowed enum, else ``fallback``."""
    if value is None:
        return fallback
    v = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if v in allowed:
        return v
    # light synonym handling for common model phrasings
    synonyms = {
        "shattered": "glass_shatter",
        "glass_shattered": "glass_shatter",
        "broken": "broken_part",
        "missing": "missing_part",
        "torn": "torn_packaging",
        "crushed": "crushed_packaging",
        "water": "water_damage",
        "insufficient": "not_enough_information",
        "not_enough_info": "not_enough_information",
        "inconclusive": "not_enough_information",
        "support": "supported",
        "contradict": "contradicted",
        "mirror": "side_mirror",
        "bumper": "body",
    }
    if v in synonyms and synonyms[v] in allowed:
        return synonyms[v]
    return fallback


def _coerce_bool(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return "true" if str(value).strip().lower() in {"true", "1", "yes"} else "false"


def _normalize_risk_flags(flags) -> str:
    if not flags:
        return "none"
    if isinstance(flags, str):
        flags = [f for part in flags.split(";") for f in [part.strip()]]
    seen, out = set(), []
    for f in flags:
        c = _coerce_enum(f, RISK_FLAGS, fallback="")
        if c and c != "none" and c not in seen:
            seen.add(c)
            out.append(c)
    return ";".join(out) if out else "none"


def normalize_record(
    verdict: "ClaimVerdict | dict",
    *,
    claim_object: str,
    available_image_ids: List[str],
) -> dict:
    """Produce a schema-valid dict of the 10 model-decided output fields.

    ``available_image_ids`` is the set of real IDs for the claim; any
    ``supporting_image_ids`` not in that set are dropped (no hallucinated IDs).
    """
    d = verdict.model_dump() if isinstance(verdict, ClaimVerdict) else dict(verdict)

    claim_object = (claim_object or "").strip().lower()
    part_allowed = OBJECT_PART.get(claim_object, ALL_OBJECT_PARTS + ["unknown"])

    claim_status = _coerce_enum(d.get("claim_status"), CLAIM_STATUS, "not_enough_information")
    issue_type = _coerce_enum(d.get("issue_type"), ISSUE_TYPE, "unknown")
    object_part = _coerce_enum(d.get("object_part"), part_allowed, "unknown")
    severity = _coerce_enum(d.get("severity"), SEVERITY, "unknown")
    risk_flags = _normalize_risk_flags(d.get("risk_flags"))

    # Validate supporting image IDs against the real set; format/none-sentinel.
    avail = set(available_image_ids)
    raw_ids = d.get("supporting_image_ids") or []
    if isinstance(raw_ids, str):
        raw_ids = [x.strip() for x in raw_ids.split(";")]
    ids, seen = [], set()
    for i in raw_ids:
        i = str(i).strip()
        if i and i in avail and i not in seen:
            seen.add(i)
            ids.append(i)
    # If the claim isn't supported, there is nothing to "support" → none.
    if claim_status != "supported":
        supporting = ";".join(ids) if ids else "none"
    else:
        supporting = ";".join(ids) if ids else "none"

    return {
        "evidence_standard_met": _coerce_bool(d.get("evidence_standard_met")),
        "evidence_standard_met_reason": str(d.get("evidence_standard_met_reason", "")).strip()
        or "No reason provided.",
        "risk_flags": risk_flags,
        "issue_type": issue_type,
        "object_part": object_part,
        "claim_status": claim_status,
        "claim_status_justification": str(d.get("claim_status_justification", "")).strip()
        or "No justification provided.",
        "supporting_image_ids": supporting,
        "valid_image": _coerce_bool(d.get("valid_image")),
        "severity": severity,
    }
