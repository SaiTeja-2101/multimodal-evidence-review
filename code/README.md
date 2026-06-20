# Multi-Modal Evidence Review

A system that verifies damage claims (car / laptop / package) by looking at the submitted
photos, reading the claim conversation, and checking user history and minimum-evidence
rules. For each claim it decides whether the images **support**, **contradict**, or give
**not enough information** about the claim, and fills a 14-column output schema.

The guiding rule (from the problem statement): **the images are the source of truth.** The
conversation only says *what to check*; user history only adds *risk context* and never
overrides what the photos clearly show.

---

## How it works (one claim → one output row)

```
claims.csv row
   │
   ▼
[1] image_utils   → resolve photos, downscale big ones, check they load
   │
   ▼
[2] gemini_client → ask Gemini for a verdict (structured JSON), via a strategy:
   │                  - decomposed (default): step 1 understand the claim (text only),
   │                                          step 2 check the photos against it
   │                  - holistic           : one call does everything
   ▼
[3] claim_logic   → deterministic rules (missing images, user-history flags)
   │
   ▼
[4] schema        → force every field to an allowed value, exact 14-column order
   │
   ▼
[5] dataio        → write output.csv
```

### Files
| File | Responsibility |
|---|---|
| `config.py` | Paths, model IDs, all tunables, loads `GEMINI_API_KEY` from `.env`. |
| `schema.py` | The 14-column contract, allowed-value lists, and the normalizer that guarantees a schema-valid row. |
| `image_utils.py` | Resolve / downscale / hash photos; never crash on a missing or corrupt file. |
| `dataio.py` | Read the CSVs; write `output.csv` (exact order, fully quoted). |
| `gemini_client.py` | The only file that calls Gemini. Structured output, `temperature=0`, on-disk cache, rate-limit throttle, retries. |
| `prompts/shared.py` | The rules we give Gemini (source-of-truth, injection defense, severity rubric, allowed values). |
| `prompts/holistic.py` / `prompts/decomposed.py` | The two prompting strategies. |
| `claim_logic.py` | Plain if/then rules applied after the model. |
| `pipeline.py` | Runs the 5 steps per claim. |
| `main.py` | Command-line entry point. |
| `evaluation/` | Scores the system on the labeled sample and compares the two strategies. |

---

## Setup

Requires Python 3.11+.

```bash
pip install google-genai pillow pydantic python-dotenv
```

Create a `.env` file at the repository root (it is git-ignored — never commit it):

```
GEMINI_API_KEY=your_key_here
```

Optional overrides (have sensible defaults): `MODEL_PRIMARY`, `MODEL_DEV`, `STRATEGY`,
`REQUESTS_PER_MINUTE`.

---

## Running

**Generate predictions for the test set (final output):**
```bash
python code/main.py --input dataset/claims.csv --out output.csv
```

**Evaluate on the labeled sample (compare both strategies):**
```bash
python code/evaluation/main.py --strategy both
```

**Useful flags:**
- `--strategy decomposed|holistic` — choose the prompting strategy (default: decomposed).
- `--model-dev` — use the cheaper/faster development model.
- `--model <id>` — use a specific Gemini model id.
- `--limit N` — only process the first N rows (quick test).
- `--mock` — run the whole pipeline offline with placeholder answers (no API key needed).

---

## Models

- **Primary (final run):** `gemini-3.1-pro-preview` — best multimodal accuracy and the most
  resistant to instructions hidden in the chat or in a photo.
- **Development / evaluation:** `gemini-3-flash-preview` — cheaper and faster for iterating.

Both are configurable in `config.py` or via environment variables.

---

## Key design decisions

- **Native Gemini structured output** (`response_schema`): the model returns JSON that
  already matches our form, so there is no fragile text parsing.
- **A deterministic normalizer wraps the model** (`schema.py`): whatever the model says,
  the output CSV is always schema-valid (legal enums, exact column order, real image IDs).
- **Caching + `temperature=0`**: re-runs are deterministic and cost nothing (the cache is
  keyed by model + prompt + image bytes).
- **Rate-limit throttle + smart retries**: paces requests under the API limits and honours
  the API's own "retry in N seconds" hints.
- **No hardcoded test answers**: there is zero per-case logic. Calibration lives in the
  prompt and is validated on the labeled sample only.

See `evaluation/evaluation_report.md` for metrics, the strategy comparison, and the
operational/cost analysis.
