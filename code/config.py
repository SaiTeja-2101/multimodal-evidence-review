"""Central configuration for the Multi-Modal Evidence Review system.

All tunables, paths, model IDs, and secret loading live here so the rest of the
code stays declarative. Secrets are read from a git-ignored ``.env`` only
(``GEMINI_API_KEY``) — never hardcoded.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
CACHE_DIR = CODE_DIR / "cache"

# The image paths inside the CSVs are written relative to ``dataset/`` (e.g.
# ``images/test/case_001/img_1.jpg``), so they resolve against DATASET_DIR.
IMAGE_BASE_DIR = DATASET_DIR

# Load .env from the repo root (works regardless of CWD).
load_dotenv(dotenv_path=REPO_ROOT / ".env")


def get_api_key() -> str:
    """Return the Gemini API key from the environment, or raise a clear error."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to a .env file at the repo root "
            "(see code/README.md). Never hardcode the key."
        )
    return key


# --------------------------------------------------------------------------- #
# Models (one-line swappable). IDs verified against the Gemini API model list.
# --------------------------------------------------------------------------- #
# Highest multimodal accuracy + best injection resistance — used for the final
# graded output.csv. (gemini-3-pro-preview was retired; 3.1-pro-preview replaces it.)
MODEL_PRIMARY = os.environ.get("MODEL_PRIMARY", "gemini-3.1-pro-preview")
# Cheaper / faster — used for development and the evaluation strategy comparison.
MODEL_DEV = os.environ.get("MODEL_DEV", "gemini-3-flash-preview")

# Decoding is deterministic where possible (rule §6.2).
TEMPERATURE = 0.0

# --------------------------------------------------------------------------- #
# Strategy: "decomposed" (multi-stage, default) or "holistic" (single call).
# --------------------------------------------------------------------------- #
DEFAULT_STRATEGY = os.environ.get("STRATEGY", "decomposed")

# --------------------------------------------------------------------------- #
# Image preprocessing — downscale to control tokens/cost/latency. The largest
# test image (case_055/img_1.jpg) is ~7.2 MB; we never send that raw.
# --------------------------------------------------------------------------- #
IMAGE_MAX_EDGE = 1024          # px, long edge
IMAGE_JPEG_QUALITY = 85
MAX_IMAGES_PER_CLAIM = 6       # safety cap; no claim in the dataset exceeds this

# --------------------------------------------------------------------------- #
# Resilience / throughput
# --------------------------------------------------------------------------- #
# The key has paid (postpay) billing, so the tight free-tier 5/min cap is gone.
# We keep a generous throttle as a safety rail against accidental runaway bursts;
# lower it to 5 if you ever swap back to a free-tier key.
REQUESTS_PER_MINUTE = int(os.environ.get("REQUESTS_PER_MINUTE", "60"))
MAX_RETRIES = 6
RETRY_BASE_DELAY = 5.0         # seconds, exponential backoff base (fallback)
REQUEST_TIMEOUT = 120          # seconds
# Paid tier handles concurrency fine; a few workers speed up the 44-row run.
MAX_WORKERS = 4
USE_CACHE = True               # content-hash cache to avoid repeat model calls
