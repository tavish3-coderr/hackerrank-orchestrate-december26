# Marketing campaign agent (HackerRank Orchestrate, December 2026)

## Setup (Windows PowerShell, Python 3.13)

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r code/requirements.txt

Create `.env` at the repository root containing `GEMINI_API_KEY=...`. The dataset goes in `dataset/`.

## Reproduce output.csv

    python code/main.py

The run resumes from `code/traces/`; add `--no-resume` to start over. A failed case gets no row; re-run to retry.

## Evaluate

    python code/evaluation/main.py

Sample benchmark and ablations (separate folders, so the submission is not touched):

    python code/main.py --input dataset/sample_marketing_requests.csv --output sample_predictions.csv --traces-dir code/traces_sample --usage-report code/evaluation/usage_sample.md
    python code/main.py --input dataset/sample_marketing_requests.csv --output sample_nomedia.csv --traces-dir code/traces_nomedia --usage-report code/evaluation/usage_nomedia.md --no-media
    python code/main.py --input dataset/sample_marketing_requests.csv --output sample_noval.csv --traces-dir code/traces_noval --usage-report code/evaluation/usage_noval.md --no-validator
    python code/evaluation/main.py --ablation no-media=sample_nomedia.csv --ablation no-validator=sample_noval.csv --llm-judge-sample 25

## Architecture

    request row
       |
    [1] Gemini function calling --> get_client_brief / get_case_scopes_and_limits / query_performance /
       |   (completeness guard)     get_ab_tests_and_video_segments / get_campaign_creatives <-- media_cache.json
    [2] Structured CampaignPlan (Pydantic): allocation, comparisons, creative ideas, evidence, rationale
       |
    [3] Deterministic validator --violations--> one LLM repair turn --still invalid--> fail-safe trim
       |
    output row + full JSON trace  -->  evaluation harness

Division of labour: the model makes judgement calls (reading the question and brief, choosing the allocation,
interpreting tests and creatives). Python does anything that must be exact (cutoffs, report deduplication,
metric arithmetic, limits, budget equality). `decision_metrics` are never copied from model text.

| File | Role |
|---|---|
| `db_tools.py` | Cutoff-safe data access, metrics, validator |
| `agent.py` | Model pool, tool loop, synthesis, repair |
| `media_inspector.py` | VLM inspection of uncached media only |
| `schemas.py` | Strict model contracts |
| `probe.py` | Prints data conventions for checking assumptions |

## How comparisons are used

Visible A/B tests are retrieved with per-arm results, assignment method, changed element and held-fixed list.
Non-random or multi-element tests are reported without causal claims. When evidence cannot separate options
the agent proposes a test with a decision rule and, where prices or deadlines are mentioned, feasibility.
Test cost is never deducted from the unallocated budget.

## Data rules and assumptions

- Records with `reported_on` or `delivery_date` after `as_of` are ignored. The one exception: a future report's
  date is surfaced as `expected_on` for a `pending` metric; its values are never read.
- Latest visible report per delivery wins; later review stages break same-date ties.
- Deliveries of the same ad and scope are pooled; any unsettled delivery blocks funding.
- Secondary values are `100 * numerator / denominator`.
- `remaining_capacity` is treated as a count of further outcomes (override: `ORCH_CAPACITY_UNIT=usd|ignore`).
- The latest limit effective on or before `as_of` applies.

## Models, cost, nondeterminism

`gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, round robin with a
62 s cooldown on HTTP 429. Typical case: two calls, three with repair. Measured tokens and estimated cost are
in `evaluation/usage_report.md`. Output is not bit-for-bit reproducible: models sample, and which model serves
a case depends on rate limits. Each trace records the model used at every step.
