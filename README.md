# FlatHunt

**FlatHunt - Your True Cost of Renting.** An AI auditor for rental listings that
works out the real cost of a home, not just the price in the headline.

This repository implements **all 8 stages of the spec**:

- Stage 1 - site skeleton, SQLite schema, and input protection;
- Stage 2 - Qwen 3.8 27B, a strict JSON Schema, and the independent Evidence Validator;
- Stage 3 - grounded RAG over local realtor practices and landlord mentality,
  available as an internal service and as the standalone REST API
  `POST /api/rag/check-nuances`;
- Stage 4 - commute metrics and the deterministic True Cost Engine
  (monthly, move-in, first-year, time and economic cost);
- Stage 5 - Red Flag Radar (6 categories), Data Confidence, Deal Score ranking,
  and plain-English explanations of ranking changes;
- Stage 6 - saved comparison projects (3–6 listings) and the full REST API:
  add, analyse, correct, resolve risks, re-rank with sliders;
- Stage 7 - the comparison website: 4 steps and 4 linked views (chart,
  priority sliders, side-by-side table, explanation and risk drawer with
  quote highlighting);
- Stage 8 - evaluation suite: model benchmark (A1.2), accuracy on 100
  labelled listings (A3.1), reliability tests R2.1–R2.4 and R3.1–R3.2, and a
  Devpost kit (`docs/devpost_kit.md`).

Listing **photos and screenshots are read by a multimodal (vision) model first**;
Tesseract OCR is only a fallback. Swap in a stronger vision model later by
changing `VISION_MODEL` - no code changes needed.

The live model numbers come from running the evaluation with your API key (see Evaluation).
There are no mock responses pretending to be them.

---

## What is implemented

| Subtask | File | Status |
|---|---|---|
| **T1.1** - single-market config `load_market_config()` | `backend/config.py`, `knowledge_base/markets/tbilisi_ge.json` | ✅ |
| **T1.2** - `validate_raw_listing()`, `normalize_listing_text()` | `backend/services/input_cleaner.py` | ✅ |
| **T1.2** - `extract_text_from_image()` (vision model → OCR fallback) | `backend/services/input_cleaner.py`, `backend/services/vision_extractor.py` | ✅ |
| **T2.1** - `get_qwen_extraction_schema()` | `backend/schemas.py` | ✅ |
| **T2.2** - `build_extraction_prompt()`, `call_qwen_api()` with retry and timeout | `backend/services/qwen_extractor.py` | ✅ |
| **T2.3** - `verify_quote_in_text()`, `sanitize_and_validate_extraction()` | `backend/services/evidence_validator.py` | ✅ |
| **T3.1** - knowledge base: 12 required cards + 3 global cards | `knowledge_base/kb_market_nuances.json` | ✅ |
| **T3.2** - `load_knowledge_base()` | `backend/services/market_rag.py` | ✅ |
| **T3.2** - `retrieve_relevant_nuances()` (BM25 + triggers + structural signals) | `backend/services/market_rag.py` | ✅ |
| **T3.2** - `verify_nuances_with_qwen_rag()` + deterministic fallback | `backend/services/market_rag.py` | ✅ |
| **T3.3** - `POST /api/rag/check-nuances` | `backend/routes/rag.py` | ✅ |
| **T4.1** - `geocode_address()`, `calculate_commute_metrics()` | `backend/services/commute_service.py` | ✅ |
| **T4.2** - `normalize_to_monthly()`, `calculate_true_cost()` | `backend/services/true_cost_engine.py` | ✅ |
| Stage 4 demo endpoint `POST /api/true-cost/calculate` | `backend/routes/cost.py` | ✅ |
| **T5.1** - `build_red_flag_radar()` | `backend/services/red_flag_radar.py` | ✅ |
| **T5.2** - `normalize_weights()`, `calculate_data_confidence()`, `calculate_deal_scores()`, `generate_rank_change_explanation()` | `backend/services/scoring_engine.py` | ✅ |
| Stage 5 endpoints `POST /api/radar/build`, `POST /api/compare/rank` | `backend/routes/compare.py` | ✅ |
| **Stage 6** - project REST API (8 routes from the spec table + photo upload, delete) | `backend/routes/projects.py`, `listings.py`, `compare.py` | ✅ |
| **Stage 6** - pipeline and persistence | `backend/services/project_service.py` | ✅ |
| **Stage 6** - additive auto-migration for an existing `flathunt.db` | `backend/database.py` | ✅ |
| **T7.1** - 4-step flow, one design system, status colours | `frontend/index.html`, `frontend/css/styles.css` | ✅ |
| **T7.2** - Functions 23–34 (API client, inputs, chart, sliders, table, editor, explanation, radar, quote highlight, error banner) | `frontend/js/*.js` | ✅ |
| **T8.1** - `benchmark_models()` (Function 35) | `evaluation/run_model_benchmark.py` | ✅ ready to run live |
| **T8.1** - `evaluate_full_dataset()` (Function 36) + 100 labelled listings | `evaluation/run_accuracy_eval.py`, `evaluation/dataset_100_labeled.jsonl` | ✅ ready to run live |
| **T8.2** - Functions 37–42 (R2.1–R2.4, R3.1–R3.2) | `evaluation/test_reliability_r2_r3.py` | ✅ offline; live with `FLATHUNT_LIVE_EVAL=1` |
| **T8.3** - Devpost kit, A4 review log | `docs/devpost_kit.md`, `docs/A4_review_log.md` | ✅ templates; interviews/video are the team's |
| **R3.1** - structured input errors | `backend/routes/listings.py` | ✅ |
| **R3.2** - `503`/`502` without mock data; RAG falls back to rules | `backend/routes/*.py` | ✅ |
| Database skeleton: the 6 tables from spec section 2 | `backend/models.py`, `backend/database.py` | ✅ |
| FastAPI + static demo page (English UI) | `backend/app.py`, `frontend/` | ✅ |
| Tests | `tests/`, `evaluation/` | ✅ 342 passed + browser run of the full flow |

### Deliberately not here yet


---

## Structure

```
flathunt/
├── .env.example
├── requirements.txt
├── README.md
├── backend/
│   ├── app.py                      # FastAPI, health, markets, static files
│   ├── config.py                   # settings + load_market_config() (T1.1)
│   ├── database.py                 # SQLite, sessions, PRAGMA foreign_keys/WAL
│   ├── models.py                   # Project, UserPoint, Listing, ExtractedField,
│   │                               # RiskFlag, CostSnapshot
│   ├── schemas.py                  # Pydantic contracts + JSON Schemas (T2.1, T3.2)
│   ├── routes/
│   │   ├── projects.py             # Stage 6: create/restore project, places
│   │   ├── listings.py             # validate, extract-image, extract; Stage 6 listing routes
│   │   ├── rag.py                  # POST /api/rag/check-nuances (T3.3)
│   │   ├── cost.py                 # POST /api/true-cost/calculate (Stage 4)
│   │   └── compare.py              # radar, rank (Stage 5); project recalculate (Stage 6)
│   └── services/
│       ├── input_cleaner.py        # T1.2: validation, cleaning, photo pipeline
│       ├── vision_extractor.py     # photo → text through the vision model
│       ├── qwen_extractor.py       # T2.2: prompt, call, retry, JSON Schema
│       ├── evidence_validator.py   # T2.3: quote checks, dropping hallucinations
│       ├── market_rag.py           # T3.2: grounded RAG engine
│       ├── commute_service.py      # T4.1: geocoding, routes, commute maths
│       ├── true_cost_engine.py     # T4.2: C_monthly, C_move, C_annual, C_time, C_economic
│       ├── red_flag_radar.py       # T5.1: risks from Python rules + Qwen + RAG
│       ├── scoring_engine.py       # T5.2: weights, Data Confidence, Deal Score, explanations
│       └── project_service.py      # Stage 6: pipeline, persistence, recompute
├── knowledge_base/
│   ├── kb_market_nuances.json      # T3.1: 15 local-nuance cards
│   └── markets/
│       └── tbilisi_ge.json         # the only supported market
├── frontend/
│   ├── index.html                  # Stage 7 comparison app (4 steps, 4 views)
│   ├── audit.html                  # quick single-listing audit (Stages 2–5 demo)
│   ├── css/styles.css              # one design system
│   ├── vendor/chart.umd.min.js     # Chart.js 4.6.1 (MIT), bundled so it works offline
│   └── js/
│       ├── app.js                  # wires steps and views together
│       ├── api_client.js           # Function 23: fetch wrapper, errors
│       ├── state.js                # single client state, project restore
│       ├── listing_input.js        # Functions 24–25: step 1, step 3 progress
│       ├── preferences_form.js     # step 2: places, budget, value of time
│       ├── chart_view.js           # Function 26: true cost vs. commute
│       ├── sliders_view.js         # Functions 27–28: priorities, always 100 %
│       ├── table_view.js           # Functions 29–30: side by side, inline editor
│       ├── explanation_drawer.js   # Functions 31–33: why it leads, radar, quotes
│       └── error_banner.js         # Function 34: R3.1 / R3.2 messages, retry
├── evaluation/
│   ├── build_dataset.py            # builds the 100 labelled listings
│   ├── dataset_100_labeled.jsonl   # 100 synthetic listings with gold labels
│   ├── benchmark_sample_25.jsonl   # the fixed 25 listings every model is compared on
│   ├── metrics.py                  # scoring + oracle self-check
│   ├── run_model_benchmark.py      # Function 35 (A1.2)
│   ├── run_accuracy_eval.py        # Function 36 (A3.1)
│   ├── test_reliability_r2_r3.py   # Functions 37–42
│   └── results/                    # reports written by the live runs
├── start_windows.bat               # one-click start (Windows)
├── start_mac_linux.sh              # one-click start (macOS / Linux)
├── scripts/launch.py               # key check, free port, opens the browser
├── docs/
│   ├── QUICKSTART.md               # guide for non-programmers (free Groq key)
│   ├── FlatHunt_Spec.md            # the specification (English)
│   ├── A4_review_log.md            # defects caught in AI-written code
│   └── devpost_kit.md              # V1/V2 templates, demo script, checklist
└── tests/
    ├── test_config.py
    ├── test_input_cleaner.py
    ├── test_vision_extractor.py
    ├── test_database.py
    ├── test_schemas.py
    ├── test_qwen_extractor.py
    ├── test_evidence_validator.py
    ├── test_market_rag.py
    ├── test_rag_api.py
    ├── test_commute_service.py
    ├── test_true_cost_engine.py
    ├── test_true_cost_api.py
    ├── test_red_flag_radar.py
    ├── test_scoring_engine.py
    ├── test_compare_api.py
    ├── test_projects_api.py
    ├── test_evaluation_harness.py
    └── test_api.py
```

---

## Quick start for non-programmers

Download the ZIP from GitHub, get a free Groq key, and double-click
**`start_windows.bat`** (Windows) or run **`start_mac_linux.sh`** (Mac/Linux).
The launcher installs everything, asks for the key once, checks it with Groq,
and opens the site. Step-by-step guide: [`docs/QUICKSTART.md`](docs/QUICKSTART.md).

## Quick start for developers (Windows)

```powershell
cd flathunt
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Open .env and fill in QWEN_API_KEY
uvicorn backend.app:app --reload --port 8000
```

Groq is used through its OpenAI-compatible endpoint:

```dotenv
QWEN_API_KEY=your_key
QWEN_BASE_URL=https://api.groq.com/openai/v1
QWEN_MODEL=qwen/qwen3.8-27b
QWEN_TIMEOUT_SEC=25
QWEN_MAX_RETRIES=2
```

`GROQ_API_KEY` works instead of `QWEN_API_KEY`. The real `.env` is excluded from git.

### Photos (vision model)

Photos go to the model in `VISION_MODEL`. If the `VISION_*` values are empty,
the Qwen key, URL, and model are reused. If your Qwen model is text-only, point
`VISION_MODEL` (and, if needed, `VISION_BASE_URL` / `VISION_API_KEY`) at any
OpenAI-compatible model that accepts images:

```dotenv
FLATHUNT_VISION_ENABLED=true
VISION_MODEL=your-multimodal-model
VISION_TIMEOUT_SEC=60
VISION_MAX_RETRIES=1
```

### Commute routes (optional)

Addresses are geocoded with OpenStreetMap Nominatim (free, no key). Walking,
car and bike routes use OpenRouteService when `OPENROUTESERVICE_API_KEY` is set;
without it, and always for public transport, travel time is estimated from
straight-line distance at the market's average speed (transit 18 km/h, walking
4.5 km/h) and labelled `estimated_distance`.

### Using the website (Stage 7)

1. **Add listings.** Paste 3–6 listings, or upload a photo per card, or press
   *Load demo set*. A broken listing keeps its card with the error; the others
   are saved (R3.1). Add the flat's address to get its commute.
2. **Places & budget.** Monthly budget, value of one hour of your time, and the
   places you travel to every week.
3. **Analysis.** Flats are analysed one at a time with progress per flat. If
   Qwen fails, finished flats are kept and *Retry failed only* continues (R3.2).
4. **Compare & audit.**
   - Chart: economic cost per month vs. one-way commute; colour = highest open
     risk, size = Deal Score, hollow = costs still unknown. Click a flat.
   - Sliders: five priorities that always sum to 100 %; the ranking and the
     explanation update 150 ms after you stop (no model call).
   - Table: same rows for every flat. Amber cells are unknown: call the
     landlord, fill in the real value, and everything recalculates
     ("Confirmed by you").
   - Drawer: the selected flat's Red Flag Radar by category (with the
     "Realtors & local mentality (RAG)" block), questions to ask, and the
     original text. Click a quote to highlight it; tick a flag once checked.

The comparison is restored after a reload (project id in the URL hash).
The single-listing audit from earlier stages is still at `/audit.html`.

Open:

- site - <http://127.0.0.1:8000/>
- Swagger - <http://127.0.0.1:8000/docs>
- health - <http://127.0.0.1:8000/api/health>

On first start `flathunt.db` is created in the `flathunt/` root (override with
`FLATHUNT_DATABASE_URL`).

### Tests

```powershell
python -m pytest -q
```

Expected result: `342 passed` (tests/ and evaluation/, all offline). Tests never touch the network: Qwen and the
vision model are replaced by fakes, and the vision model is switched off by
default in tests so a real key in `.env` is never used.

---

## API

### `GET /api/health`

Checks the API, a real SQLite connection, and the market config. If anything is
broken it returns `503` and `status="degraded"` instead of claiming `ok`.

```json
{
  "status": "ok",
  "stage": 8,
  "version": "0.8.0",
  "default_market": "tbilisi_ge",
  "database": "ok",
  "market": "ok",
  "market_error": null,
  "database_error": null
}
```

### `GET /api/markets/{market_id}`

Public view of a market config. Unknown market → `404`.

### `POST /api/listings/validate`

Always returns `200` with a structured result: the UI must show the error for
one card without discarding the others (R3.1).

```powershell
$body = @{
  raw_text = "Apartment for rent in Tbilisi, 1200 GEL per month, deposit 1 month, utilities separate."
} | ConvertTo-Json
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/listings/validate `
  -ContentType "application/json" `
  -Body $body
```

Invalid example:

```json
{
  "is_valid": false,
  "error_code": "UNUSABLE_CONTENT",
  "error_message": "The text has neither rental keywords nor a price with a currency or payment period.",
  "suggestion": "Add an apartment description, price, and rental terms.",
  "normalized": {
    "original_text": "asdfghjkl 12345 !!!",
    "cleaned_text": "asdfghjkl 12345 !!!",
    "detected_language": "en"
  }
}
```

### `POST /api/listings/extract-image`

`multipart/form-data`, field `file`. Accepts PNG/JPEG/WEBP only. The file is
checked (MIME, magic bytes, size, integrity) **before** it is sent anywhere,
then read by the vision model; OCR runs only if the model is unavailable.
`text_source` tells the UI which one was used (`vision_model` or `ocr`).

| Situation | HTTP | `error_code` |
|---|---|---|
| `.txt`, `.zip`, `.exe` | `415` | `UNSUPPORTED_MIME` |
| spoofed extension / magic bytes | `415` | `MIME_MISMATCH` |
| corrupted image | `415` | `CORRUPTED_IMAGE` |
| file too large | `415` | `FILE_TOO_LARGE` |
| neither the vision model nor Tesseract available | `503` | `OCR_UNAVAILABLE` |
| no text found | `422` | `OCR_NO_TEXT` |

### `POST /api/listings/extract`

Stage 2 pipeline: **validate → Qwen → Evidence Validator**. Stateless: nothing
is written to the database yet (persistence arrives in Stage 6).

If the model invents an amount or a quote, the field is reset, `status` becomes
`unknown`, and `warnings` gets an `unverified_ai_claim_dropped` entry.

| Situation | HTTP | `error_code` |
|---|---|---|
| garbage / empty text | `422` | code from `validate_raw_listing` |
| unknown market | `404` | `MARKET_NOT_FOUND` |
| Qwen unavailable after retries | `503` | `AI_SERVICE_UNAVAILABLE` |
| response breaks the schema | `502` | `AI_INVALID_SCHEMA` |
| response is not JSON | `502` | `AI_INVALID_JSON` |

### `POST /api/rag/check-nuances` (Stage 3)

Standalone grounded-RAG check. Can be demonstrated to judges on its own through
Swagger `/docs`.

Request: `{"raw_text": str, "extracted_json": dict | null, "market_id": str | null}`

```powershell
$body = @{
  raw_text = "Cozy 1-bedroom in Saburtalo, 900 GEL per month. Pay first and last month before moving in, no contract."
} | ConvertTo-Json
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/rag/check-nuances `
  -ContentType "application/json" `
  -Body $body
```

Simplified response:

```json
{
  "market_id": "tbilisi_ge",
  "matched_nuances": [
    {
      "kb_doc_id": "NUANCE_NO_CONTRACT_01",
      "title": "Refusal to sign a formal lease",
      "severity": "high",
      "evidence_quote": "no contract",
      "evidence_verified": true,
      "evidence_start_idx": 91,
      "evidence_end_idx": 102,
      "status": "confirmed",
      "source": "qwen_rag",
      "questions_to_ask": ["Are you willing to sign at least a simple written lease..."]
    }
  ],
  "questions_checklist": ["Are you willing to sign at least a simple written lease..."],
  "disclaimer": "This describes common market practices and everyday risks. It is not legal advice..."
}
```

How it works:

1. **Retrieval** (deterministic): BM25 over card titles, triggers and context,
   plus exact trigger matches, plus **structural signals** from the extraction
   JSON (for example `deposit.type == "last_month_payment"` raises
   `NUANCE_LAST_MONTH_VS_DEPOSIT_02`; an agent with an unstated fee raises
   `NUANCE_REALTOR_HIDDEN_FEE_04`). Cards below the `0.25` threshold are dropped.
   When matches are close, high-severity cards are ranked first.
2. **Grounded verification**: Qwen sees only the listing and the retrieved
   cards. It cannot add a card that was not retrieved. Every `evidence_quote`
   goes through `verify_quote_in_text()`; an invented quote drops the nuance.
   A critical omission (agent but no fee) returns `needs_clarification` with no quote.
3. **Fallback (R3.2)**: if Qwen is down, exact trigger matches and structural
   rules still return results, labelled `source="rag_rule_fallback"`.

| Situation | HTTP | `error_code` |
|---|---|---|
| garbage / empty text | `422` | code from `validate_raw_listing` |
| unknown market | `404` | `MARKET_NOT_FOUND` |
| broken knowledge base file | `500` | `RAG_KB_ERROR` |
| Qwen unavailable | `200` | none: rule-based fallback results |

### `POST /api/true-cost/calculate` (Stage 4)

Stateless: geocodes the flat and your places, computes commute metrics, then
runs the True Cost Engine. Pass the `extraction` object from
`/api/listings/extract` as `extracted_fields` (corrected values may be marked
`user_verified: true`).

```json
{
  "extracted_fields": { "rent": {...}, "deposit": {...}, "utilities": {...}, "agency_fee": {...}, "advance_payment": {...} },
  "listing_address": "Chavchavadze Ave 37",
  "user_points": [
    {"label": "University", "address": "Free University", "trips_per_week": 5, "transport_mode": "transit"}
  ],
  "hour_value": 10
}
```

Formulas (spec T4.1–T4.2):

| Value | Formula |
|---|---|
| Commute hours / month | `sum(minutes_one_way * 2 * trips_per_week * 4.33 / 60)` |
| Transit cost / month | `min(sum(trips * 2 * 4.33 * ticket), monthly_pass)`; walking is free, car/bike are not capped |
| `C_monthly` | `Rent + Utilities + Fees_monthly + Transport` |
| `C_move` | `Deposit + AdvanceRent + AgencyFee + OtherUpfront`, split into refundable deposit, last month prepaid, advance rent, non-refundable |
| `C_annual` | `12 * C_monthly + non-refundable one-off costs` (the refundable deposit is **not** a cost) |
| `C_time` | `H_commute * V_hour` (0 with a note when the route is unknown or `V_hour = 0`) |
| `C_economic` | `C_monthly + C_time` |

Rules the engine enforces:

- **Unknown is never 0.** Missing utilities, fees or deposits go to
  `unknown_items`; `known_total` sums only what is known, and the UI shows
  "+ unknown".
- **No double counting.** "Pay first and last month" with the last month
  prepaid instead of a deposit costs 2 months of rent at move-in, not 3.
- **No invented minutes.** If the flat's location is unknown, commute and
  transport are `null` / unknown. With no places added, commute is genuinely 0
  (`route_confidence="no_destinations"`).

| Situation | HTTP | `error_code` |
|---|---|---|
| unknown market | `404` | `MARKET_NOT_FOUND` |
| bad input (negative hour value, unknown transport mode) | `422` | validation error / `INVALID_COST_INPUT` |
| geocoder down | `200` | none: location reported as `api_error`, commute unknown |

### `POST /api/radar/build` (Stage 5)

Red Flag Radar and Data Confidence for one listing. Pass the outputs of the
earlier endpoints unchanged: `extracted_fields` (from `/extract`),
`cost_result` and `commute_metrics` (`true_cost` and `commute` from
`/true-cost/calculate`), `rag_nuances` (`matched_nuances` from `/rag/check-nuances`).

Flags come from three sources and land in six categories:

| Source | Examples | Category |
|---|---|---|
| `python_rule` | move-in cost > 2.5× rent; utilities with no amount; non-refundable agent fee | Financial |
| `python_rule` | contradictions; unknown costs (never counted as 0) | Information |
| `python_rule` | lease not stated; minimum term of 12+ months | Contract |
| `python_rule` | commute over 45 min; no pets | Lifestyle |
| `python_rule` / `qwen` | address not given; paid viewings | Verification |
| `rag_mentality` | no contract, last month instead of deposit, hidden agent | Realtor & Mentality |

Flags are deduplicated by `(category, evidence_quote)`; when a Qwen risk quotes
exactly what a RAG card quotes, the RAG card wins because it carries the
context and questions. Every flag keeps its quote offsets for highlighting.

**Data Confidence** starts at 100: unknown rent −40, utilities amount −15,
deposit −15, agent fee −10, unknown address or approximate route −10, lease
terms −10, each unresolved contradiction −15. A field the user confirmed
(`user_verified: true`) is not penalised.

### `POST /api/compare/rank` (Stage 5)

Ranks 1–6 flats. Each listing: `listing_id`, `title`, `extracted_fields`,
`cost_result`, `commute_metrics`, `red_flags`. Pass `previous_weights` and
`changed_slider` to get a plain-English explanation of what changed.

| Subscore (0–100) | How |
|---|---|
| price | cheapest economic cost / this flat's; cut when over budget (50 % over → 0) |
| commute | 100 at ≤ 15 min one way, 50 at 45 min, 0 at 75 min |
| quietness | from noise wording; no data → neutral 50 marked `?` |
| flexibility | 100 minus: no lease −35, last month instead of deposit −15, 12+ month term −15, 3+ months upfront −15, move-in > 2.5× rent −20, deposit lost on early exit −15 |
| space | area vs. the largest flat, + amenities |

`deal_score = Σ subscore × weight / 100`; weights are normalised to exactly
100. Sorted by `(-deal_score, -data_confidence, listing_id)`, so ties are
deterministic. Example explanation:

> Flat B is now first because you raised the priority of commute time. Its
> monthly cost is 70 GEL higher than Flat A, but the trip is 35 minutes shorter each way.

### Projects (Stage 6)

The full flow from the spec table. Everything is stored in SQLite, so
`GET /api/projects/{id}` restores the page after a reload.

| Method and URL | What it does |
|---|---|
| `POST /api/projects` | Create a comparison: `market_id`, `budget_monthly`, `hour_value`, `weights`, optional `name` |
| `GET /api/projects/{id}` | Full state: places, listings, extraction, true cost, flags, scores, ranking |
| `POST /api/projects/{id}/points` | Replace personal places; addresses are geocoded; costs recomputed |
| `POST /api/projects/{id}/listings` | Add 1–6 listings (`raw_text`, optional `title`, `address`). Unusable text gets a per-item error and **no record** (R3.1). Max 6 per project |
| `POST /api/projects/{id}/listings/image` | Add a listing from a photo (vision model, OCR fallback) |
| `POST /api/projects/{id}/analyze` | Qwen → Evidence Validator → RAG for each pending/failed listing, then Commute → True Cost → Radar → Scoring for the project |
| `PATCH /api/listings/{id}/fields` | Correct a field after calling the landlord (`user_verified=true`), or set the flat's `address`; recomputes without a model call |
| `PATCH /api/risks/{id}/resolve` | Mark a red flag as checked (toggle, or `{"is_resolved": true}`) |
| `POST /api/projects/{id}/recalculate` | Slider move: new weights, new ranking, explanation; no model call |
| `DELETE /api/listings/{id}` | Remove a listing and re-rank |

**Model outage (R3.2).** `analyze` stops at the first outage instead of
spending retries on every listing. Listings already analysed stay saved; the
failed one gets `status="error"` with a retryable `AI_SERVICE_UNAVAILABLE`; the
rest stay `pending`. The response has `status="partial_error"` and a
`retry_hint`. Calling `analyze` again processes only what is left. A schema
error on one listing does not stop the others.

**Recompute without the model.** Corrections, places, and sliders rerun only
the deterministic part. RAG findings are stored as flags and reused, and a
flag the user marked as resolved stays resolved when it comes back.

Editable fields: `address`, `rent` (`amount`, `period`, `currency`),
`deposit` (`amount`, `multiplier_months`, `type`), `utilities` (`amount`,
`status`), `agency_fee` (`amount`, `percent_of_rent`, `status`),
`advance_payment` (`months_required`, `amount`), `contract_terms`
(`min_term_months`, `formal_contract`, `payment_method`), `amenities`
(`area_sqm`, `noise_info`, `pets_allowed`). Correcting a field also resolves
contradictions about it.

**Existing database.** Stage 6 adds a few nullable columns. On start the app
adds missing columns to an existing `flathunt.db` (additive only, nothing is
dropped), so earlier data keeps working.

## Evaluation (Stage 8)

All commands run from the repository root and use `QWEN_API_KEY`,
`QWEN_BASE_URL` and `QWEN_MODEL` from `.env`. Reports go to `evaluation/results/`.

| Spec | Command | Output |
|---|---|---|
| A3.1 accuracy, 100 listings | `python -m evaluation.run_accuracy_eval --pause 10` (add `--resume` to continue an interrupted run) | `accuracy_report.md`, `accuracy_results.json`, `accuracy_by_listing.csv`, `accuracy_by_field.csv` |
| A1.2 benchmark, the fixed 25 listings in `evaluation/benchmark_sample_25.jsonl` × 3 models | `python -m evaluation.run_model_benchmark --models qwen/qwen3.8-27b <open-weight> <hosted> --prices evaluation/prices.json --pause 10` | `model_benchmark.md`, `.csv`, `model_benchmark_details.csv` |
| Models your key can use | `python -m evaluation.run_model_benchmark --list-models` | list |
| R2/R3 against the real model | `FLATHUNT_LIVE_EVAL=1 pytest evaluation` (PowerShell: `$env:FLATHUNT_LIVE_EVAL=1; pytest evaluation`) | pytest output |

**Free tier.** Groq's free tier has per-minute limits. `--pause` spaces the
calls; when the model is rate-limited the accuracy run waits (`--wait-on-limit`,
default 60 s) and retries the same listing, and every finished listing is saved
so `--resume` continues after an interruption. The report counts listings where
RAG had to use its rule fallback because the model was limited.

**Everything is re-checkable.** The 100 listings, the 25-listing benchmark
sample, and the per-listing and per-field result tables are all files in the
repository (`evaluation/`, `evaluation/results/`). Commit the results of the
live runs; oracle runs (`*_oracle*`) are git-ignored.

**Targets (A3.1):** financial fields ≥ 95 %, quote accuracy ≥ 98 %, unknown
handling ≥ 95 %, valid JSON = 100 %. The accuracy script exits with code 1 if a
target is missed and lists every wrong field.

**What is measured.**

| Metric | Meaning |
|---|---|
| Financial accuracy | rent amount/currency/period/status, deposit type/amount/months, utilities status/amount, agent fee status/percent/amount vs. gold, after the Evidence Validator |
| Quote accuracy | share of the model's **raw** quotes that really occur in the listing (before the validator drops the rest) |
| Unknown handling | fields the listing does not state: correct only if left unknown (0 counts as wrong) |
| Hallucination rate | of those fields, how often a concrete value was given anyway |
| Valid JSON | responses that pass the strict JSON Schema |
| Contradiction recall | listings with a planted contradiction where it was found |
| RAG recall | expected local nuances found; advisory "needs clarification" notes are reported separately from false positives |

**About the dataset.** The 100 listings are synthetic: written for this
evaluation from phrases that mirror Tbilisi listings (standard, other
period/currency, short, informal, Russian and mixed, contradictions, realtor
traps, clean). Labels are correct by construction and every gold quote is an
exact substring. This makes the numbers reproducible, but they are not a
substitute for real listings: add real, anonymised listings in the same format
before quoting accuracy publicly. RAG recall on this set is optimistic because
the wording is close to the knowledge-base triggers.

**Oracle mode** (`--oracle`) answers from the gold labels with no network.
It must score 100 %; it checks the evaluation code, not the model. Its files
end in `_oracle` and are not committed.

**R2/R3 tests** run through the website's real REST API. Offline, the real
`call_qwen_api` code runs (JSON parsing, schema validation, retries) and only
the HTTP response is replaced by the oracle. R3.2 outages are always
simulated (HTTP 503 and timeout), checking 3 attempts with 1 s / 2 s backoff,
kept results, no fake data, and recovery.

**Costs.** `cost_per_listing_usd` is computed only from the prices you put in
`--prices` (per 1M input/output tokens, from your provider's price page);
without them it is `n/a`.

---

## Validation error codes

| Code | When |
|---|---|
| `EMPTY_TEXT` | empty string / whitespace only / not a string |
| `UNUSABLE_CONTENT` | garbage: no rental keywords and no price with currency/period |
| `TOO_SHORT` | fewer than 30 characters after cleaning |
| `TRUNCATED_TEXT` | under 60 characters, no price, no closing punctuation |

`asdfghjkl 12345 !!!` deliberately gives `UNUSABLE_CONTENT`, not `TOO_SHORT`:
the garbage check runs before the length check, as in the spec example.

---

## Key decisions

1. **One market, one config.** `load_market_config("warsaw_pl")` raises
   `ValueError` instead of substituting Tbilisi. Market IDs are checked with a
   regex, so `../../etc/passwd` cannot escape `knowledge_base/markets`.
2. **`original_text` is untouchable.** Cleaning returns a copy; the original is
   kept byte for byte so the Evidence Validator can return exact
   `[start_idx, end_idx]` offsets.
3. **No evidence, no fact - enforced in Python.** The model can be wrong, but
   `sanitize_and_validate_extraction()` and the RAG verifier check every quote
   independently.
4. **`unknown ≠ 0`.** Missing utilities, fees, or deposits are never replaced by zero.
5. **Retry only for transient failures.** Timeouts, network drops,
   `408/409/425/429` and `5xx` are retried with `1s`, `2s` backoff; `401/403`
   are not. After the last attempt: a clear error, never mock data.
6. **Strict schemas.** `additionalProperties=false`, all fields required,
   `temperature=0.0`, JSON mode.
7. **Prompt injection.** Listing text and photos are treated as untrusted data;
   the system prompts forbid following instructions found inside them.
8. **Photos through the model, no fake text.** An empty model answer is an
   error, not invented content. Rejected files never reach the model.
9. **Determinism (R2.3).** Language detection is an alphabet heuristic; RAG
   retrieval is fully deterministic with a stable tie-break by `doc_id`.
10. **Two scores, not one.** Deal Score says how good a flat is for your
    priorities; Data Confidence says how much of that is backed by quotes or
    your confirmation. Missing data is a neutral 50 marked "?", never a
    hidden bonus or penalty.
11. **Multilingual listings, English UI.** The interface is English. The
    knowledge base and input checks keep Russian, Georgian and Polish keywords
    so listings in those languages are still understood.

---

## Known limitations (A3.2)

| Area | Limitation | Mitigation |
|---|---|---|
| Markets | Only `tbilisi_ge` (GEL). | A new market is one JSON file plus knowledge-base cards. |
| Model | The AI audit needs `QWEN_API_KEY`. | Without it: a clear 503, never mock data; text checks, RAG fallback, costs and scores still work. |
| Evidence | The validator checks that a quote **exists**, not that the model read it correctly. | Accuracy report (A3.1) and the user's own corrections (`user_verified`). |
| Legal | **The RAG module describes common market practices and everyday risks. It is not legal advice and does not replace a lawyer.** | Shown in the API response and on every page. |
| Commute | Public transport time is a distance estimate at an average city speed (no free transit routing API). | Labelled `estimated_distance`; walking/car/bike use OpenRouteService with a key. |
| Geocoding | Nominatim allows about 1 request per second. | In-memory cache; addresses are geocoded once. |
| Photos | Need a model that accepts images, or Tesseract. | Vision model first, OCR fallback, clear error if neither. |
| Evaluation data | The 100 listings are synthetic. | Replace or extend with real anonymised listings before public claims. |
| Languages | Detection covers en / ru / ka / pl / mixed; the dataset covers en, ru and mixed only. | Add Georgian listings to the dataset. |
| Security | No authentication or rate limiting. | Hackathon prototype; run locally. |
