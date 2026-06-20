"""The main pipeline: turn one claim row into one output row.

Flow per claim:
  1. Prepare the images (resolve, downscale, check they load).
  2. Ask Gemini for a verdict, using the chosen strategy (holistic or decomposed).
  3. Apply the deterministic rules (history flags, missing-image handling).
  4. Normalize everything to the exact output schema.
  5. Attach the original input columns and return the finished row.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

import config
import dataio
import image_utils
from claim_logic import apply_rules
from gemini_client import GeminiClient
from prompts import decomposed, holistic
from prompts.decomposed import ClaimExtraction
from schema import ClaimVerdict, normalize_record


def _requirement_text(requirements: List[Dict[str, str]], claim_object: str) -> str:
    """Plain text of the evidence rules that apply to this object type."""
    rows = dataio.requirements_for_object(requirements, claim_object)
    return "\n".join(f"- {r['minimum_image_evidence']}" for r in rows)


def process_claim(
    row: Dict[str, str],
    *,
    history: Dict[str, Dict[str, str]],
    requirements: List[Dict[str, str]],
    client: GeminiClient,
    strategy: str,
) -> Dict[str, str]:
    claim_object = row.get("claim_object", "")
    user_claim = row.get("user_claim", "")
    user_id = row.get("user_id", "")

    images = image_utils.prepare_images(row.get("image_paths", ""))
    image_ids = [im.image_id for im in images]
    available_ids = [im.image_id for im in images if im.ok]
    missing = [im.image_id for im in images if not im.ok]
    missing_note = (
        f"WARNING: these image IDs could not be opened and are unavailable: {', '.join(missing)}.\n"
        if missing
        else ""
    )

    hist_row = history.get(user_id, {})
    history_summary = hist_row.get("history_summary", "")
    history_flags = hist_row.get("history_flags", "none")
    req_text = _requirement_text(requirements, claim_object)

    # ---- Step: get the model's verdict via the chosen strategy ----
    if strategy == "holistic":
        p = holistic.build_prompt(
            claim_object=claim_object,
            user_claim=user_claim,
            history_summary=history_summary,
            history_flags=history_flags,
            requirement_text=req_text,
            image_ids=image_ids,
            missing_note=missing_note,
        )
        verdict = client.generate(
            system=p["system"], user=p["user"], images=images, response_model=ClaimVerdict
        )
    else:  # "decomposed" (default)
        e = decomposed.build_extraction_prompt(claim_object=claim_object, user_claim=user_claim)
        extraction = client.generate(
            system=e["system"], user=e["user"], images=[], response_model=ClaimExtraction
        )
        p = decomposed.build_verdict_prompt(
            claim_object=claim_object,
            clean_claim=extraction.clean_claim,
            claimed_parts=extraction.claimed_parts,
            chat_had_instruction=extraction.contains_instruction,
            history_summary=history_summary,
            history_flags=history_flags,
            requirement_text=req_text,
            image_ids=image_ids,
            missing_note=missing_note,
        )
        verdict = client.generate(
            system=p["system"], user=p["user"], images=images, response_model=ClaimVerdict
        )

    # ---- Steps: deterministic rules, then normalize to the schema ----
    adjusted = apply_rules(
        verdict.model_dump(), images=images, history_flags=history_flags
    )
    fields = normalize_record(
        adjusted, claim_object=claim_object, available_image_ids=available_ids
    )

    # ---- Attach the original input columns (unchanged) ----
    return {
        "user_id": user_id,
        "image_paths": row.get("image_paths", ""),
        "user_claim": user_claim,
        "claim_object": claim_object,
        **fields,
    }


def run(
    *,
    input_path: str,
    output_path: str,
    strategy: str = config.DEFAULT_STRATEGY,
    model: str | None = None,
    mock: bool = False,
    limit: int | None = None,
) -> GeminiClient:
    """Process every claim in ``input_path`` and write ``output_path``."""
    claims = dataio.load_claims(input_path)
    if limit:
        claims = claims[:limit]
    history = dataio.load_user_history()
    requirements = dataio.load_evidence_requirements()
    client = GeminiClient(model=model, mock=mock)

    def work(row):
        return process_claim(
            row, history=history, requirements=requirements, client=client, strategy=strategy
        )

    # Process in parallel for speed, but keep output in the original row order.
    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
        rows = list(pool.map(work, claims))

    dataio.write_output(rows, output_path)
    print(f"Wrote {len(rows)} rows -> {output_path}")
    print("Usage:", client.usage.as_dict())
    return client
