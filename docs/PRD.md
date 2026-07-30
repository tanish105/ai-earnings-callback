# PRD: Next Phase — Full-Stack Product + Novice Explainability

This is the working PRD for the next build phase, picking up after Stage 10 (replay mode). Unlike
`roadmap.md`'s high-level stage checklist, this doc has concrete design decisions, function
signatures, and file references so it can be executed directly. Check items off at whatever pace
works — there's no imposed deadline here, the phase groupings below are ordering, not a calendar.

## Why this phase

Two co-equal goals:

1. **Help finance-novice retail investors.** Today the pipeline outputs a bullish/bearish/neutral
   label with a confidence number — meaningless to someone who doesn't know what an abnormal return
   or a neutral band is. This phase adds a plain-language, evidence-backed "why," with honest
   uncertainty framing and a clear disclaimer.
2. **Resume/portfolio value for ML/AI job search.** Today this is a CLI research pipeline. This phase
   turns it into a deployed full-stack product: FastAPI + React/Next.js, live at a public URL.

Stack decisions already made: FastAPI + React/Next.js (full build, not a lightweight dashboard),
free-tier cloud hosting with a public URL, and the user will manually/semi-automatically source more
historical transcripts to grow the dataset past its current ~20-event scale (roadmap's own
Stage 1 milestone of "≥100 events" is still unmet).

## Two verified bugs — fix before anything else

**1. Live/replay signal is silently missing most of its intended weight.**
`live_pipeline.process_submitted_event` (`src/earnings_signal/live_pipeline.py:219-295`) calls
`compute_lm_sentiment_features` and `compute_topic_keyword_features` but **never calls
`compute_finbert_sentiment_features`**. `_rule_score` (`src/earnings_signal/modeling.py:722-748`) is
a weighted sum where 6 of 7 terms are FinBERT-derived (`finbert_v1:full_transcript.sentiment_score_mean`
weight 1.0, plus prepared/QA-gap and FinBERT-derived topic-sentiment terms totaling weight magnitude
~2.0) and only one term (`lm_dictionary_v1:full_transcript.net_positive_rate`, weight 2.0) is not.
Since FinBERT features are never computed for live/replay events, every live submission and every
replay run today scores using only the LM-dictionary term. `replay.py` inherits this since it calls
`process_submitted_event` internally. Verified directly by reading both files, not inferred.

**2. `signal_outputs` schema can't hold two signals for one event.**
`db.py` defines `signal_outputs` with `event_id VARCHAR PRIMARY KEY` (one row per event), but
`run_signal_backtest`/`compare_backtest_strategies` already accept an optional `model_name` filter —
the code assumes multiple models' signals can coexist per event, but the schema doesn't allow it.
`INSERT OR REPLACE` on `event_id` means a second model's write silently clobbers the first. This
blocks "show both the rule-based and trained-model signal" (see Model Serving below) and needs a
migration changing the primary key to `(event_id, model_name)`.

- [x] Migrate `signal_outputs` to PK `(event_id, model_name)` in `db.py` `_apply_migrations`
      (DuckDB can't alter a PK in place — create `signal_outputs_v2`, copy data, rename)
- [x] Add `compute_finbert_sentiment_features(db_path=db_path)` into `process_submitted_event`,
      using a process-cached predictor (see Model Serving)
- [x] Update `replay._create_replay_event` to copy `model_features` + `finbert_chunk_scores` rows
      from `source_event_id` instead of recomputing (see Model Serving)

---

## Phase 1 — Model serving fix

- [x] Add `ModelArtifact` dataclass + `load_model_artifact(artifact_dir, model_name, feature_group)`
      to `modeling.py`, cached per-process (`functools.lru_cache`) — reads the `.pkl`/`.json` pair
      `save_model_artifact` already writes.
- [x] Add `score_event_with_trained_model(event_id, db_path=None, artifact_dir="models",
      model_name=..., feature_group="all", write_signal=True) -> EventSignal` (extend `EventSignal`
      with `feature_coverage: float`). Build a single-row DataFrame reindexed on the artifact's saved
      `feature_columns` (missing → NaN); the pickled `Pipeline` already contains a fitted
      `SimpleImputer`, reuse it as-is rather than building a second imputation path. If
      `feature_coverage < 0.3`, still predict but let the explainability layer down-rank confidence.
      (Note: xgboost artifacts are fitted on integer-encoded labels with no saved label order, so
      `score_event_with_trained_model` explicitly rejects them for now — logistic-regression
      artifacts only.)
- [x] **Decision: rule-baseline stays primary; trained model is secondary/comparison until it earns
      promotion.** At the dataset sizes this phase realistically reaches, a trained classifier's
      out-of-sample behavior is unstable, and the audience (finance novices) will over-trust a
      confident-looking probability. `process_submitted_event` keeps writing `signal_outputs` under
      `live_rule_baseline_v1` as today, and — once a saved artifact exists — also calls
      `score_event_with_trained_model` in a `try/except` (failure adds a warning, never fails the
      submission), writing a second row under e.g. `logistic_regression_v1_all` (possible after the
      PK fix). Frontend shows both, labeled plainly.
- [ ] **Promotion criterion** (data-driven): promote the trained model to co-primary only once
      `run_walk_forward_validation` shows it beating the rule baseline on IC and macro-F1 across ≥2
      consecutive folds. Blocked on Phase 2 data scale-up — the real dataset currently has 0 labeled
      events, so there is nothing to run walk-forward validation against yet.
- [x] Fix replay recompute waste: `replay._create_replay_event` copies `model_features` +
      `finbert_chunk_scores` from the source event (same `INSERT ... SELECT` pattern already used
      there for `transcripts`); `process_submitted_event` skips recomputation when features already
      exist for that event_id. Result: the always-on replay demo never loads torch/transformers.
- [x] Cache the FinBERT predictor (`build_hf_finbert_predictor`) at module level, built lazily on
      first real use, not at process startup.

## Phase 2 — Data scale-up (target: 100-200+ events; runs in parallel with everything else)

- [x] Add `ingest_price_history_batch(tickers, start, end, db_path, provider="yfinance")` to
      `ingest_prices.py`, wrapping the existing single-ticker `ingest_price_history` in a per-ticker
      try/except loop with retry/backoff (yfinance is flaky over batches).
- [x] Add `discover_motley_fool_transcript_urls(ticker) -> list[{date, url}]` to semi-automate
      collecting more source URLs (vs. hand-copying every one) — don't build a second scraper this
      phase, `fetch_transcript_text` in `review_transcripts.py` already generalizes across tickers.
      Implemented by reading the ticker's `fool.com/quote/{exchange}/{ticker}/` page (server-rendered,
      already embeds direct transcript links) rather than scraping a search engine — DuckDuckGo's
      HTML endpoint turned out to be bot-gated (CAPTCHA) when hit via plain `requests`, so that
      approach was abandoned. Best-effort: a handful of tickers use a fool.com slug that differs
      from their trading ticker (e.g. Alphabet is "goog", not "googl") and raise `ValueError`
      rather than silently returning nothing.
- [x] Append harvested rows to `config/stage2_review_sources.csv`, then re-run the existing
      `run_stage2_review` pipeline unmodified. Harvested via `discover_motley_fool_transcript_urls`
      for 10 new tickers (AAPL, GOOGL, NFLX, COST, INTC, QCOM, SBUX, CSCO, INTU, PYPL), each
      candidate URL spot-checked with `fetch_transcript_text` before appending — 31 of 34 discovered
      URLs parsed cleanly. Re-ran `run_stage2_review` against the canonical
      `data/stage2_review/stage2_review.duckdb`: dataset grew from 20 → 51 events (7 → 17 tickers),
      50/51 pass automated quality checks (1 flagged `needs_manual_inspection`, see below). Backfilled
      price history (`ingest_price_history_batch`) for all 17 tickers + QQQ across the full event date
      range; `validate_stage1_data` now returns zero errors/warnings against this database.
      **Found and worth flagging, not fixed here (out of scope for this pass):** fool.com quietly
      changed its call-transcript template sometime around early-to-mid 2025 to a moderator-read
      Q&A digest with no "Prepared Remarks" / "Questions and Answers" headings and no "Operator"
      line — `fetch_transcript_text`'s heading-based extraction (and, separately, `preprocess_transcripts`'s
      section parser) can't reliably handle this newer format yet. Every discovery candidate dated
      2025+ failed cleanly during this harvest (URLs from before that boundary parsed fine); the 51-event
      dataset above is therefore still 2022–early-2025 transcripts only. Growing further past this
      needs either a second, newer-template-aware extraction path in `review_transcripts.py`, or
      sourcing 2025+ quarters from elsewhere.
- [x] Add duplicate `(ticker, earnings_date)` and unknown-ticker checks to `validate_stage1_data` —
      `text_sha256` is now read for the first time (previously write-only) to distinguish a true
      duplicate (identical transcript text under two event_ids → error `duplicate_event`) from a
      same-ticker-same-date conflict with differing text (→ warning
      `duplicate_ticker_date_conflicting_content`). Unknown-ticker check reads
      `data/raw/nasdaq100_constituents.csv` (path already declared in `settings.py`, previously
      unfulfilled) if present, else skips with an `info`-level `ticker_universe_unavailable` issue
      rather than erroring. That CSV is now materialized (~87 tickers) but was assembled from a mix
      of partially-unreliable auto-fetches and prior knowledge — flagged to the user as an
      approximate snapshot needing spot-checking, not authoritative (Nasdaq-100 membership changes
      quarterly). It lives in `data/raw/`, which is gitignored, consistent with this project's
      existing "local data isn't committed" convention.
- Realistic time cost: ~8-15 hours of hands-on work spread out (harvesting, rate-limited fetch runs,
  manual QC on quality-check failures) — say this honestly, it's not a single sitting.

## Phase 3 — Explainability layer: `explain.py` (new module, the centerpiece of the novice-facing goal)

Entry point: `build_signal_explanation(event_id, db_path=None, evidence_limit=3) -> SignalExplanation`.

```python
@dataclass(frozen=True)
class EvidenceExcerpt:
    section_type: str
    text: str
    sentiment_label: str        # bucketed positive/negative/neutral, never raw floats

@dataclass(frozen=True)
class ReasonCard:
    theme: str                  # one of the 9 keyword topics, or "overall_tone" / "qa_vs_prepared_gap"
    direction: str               # supports_bullish | supports_bearish | mixed
    strength: str                 # weak | moderate | strong (bucketed)
    plain_language: str            # hand-written template text
    matched_keywords: list[str]
    evidence_excerpts: list[EvidenceExcerpt]

@dataclass(frozen=True)
class SignalExplanation:
    event_id: str; ticker: str; company_name: str; earnings_date: date
    signal: str; confidence_label: str            # Low/Moderate/High, bucketed
    data_maturity_label: str                        # e.g. "Rule-based read, not a trained prediction."
    top_reasons: list[ReasonCard]                       # ranked, top 3-5
    lm_word_counts: dict[str, int]
    tone_shift_notes: list[str]
    disclaimer: str                                           # fixed constant, always populated
```

- [x] **FinBERT evidence:** use `get_finbert_evidence(db_path, event_id=event_id, limit=evidence_limit)`
      (`finbert_sentiment.py`) directly — it already returns top positive/negative excerpts with
      section provenance. Implemented as a fallback pool: keyword-matched excerpts (below) are tried
      first for each `ReasonCard`; when a ranked topic has no literal keyword hit in the transcript
      text, the strongest same-signed FinBERT excerpt for the event fills in instead, so every
      surfaced reason still has *some* quoted evidence.
- [x] **Keyword-topic excerpts:** `keyword_topic_hits` stores counts/rates but no source text, and its
      `section_group="full_transcript"` doesn't map 1:1 to a `transcript_sections` row. Added
      `find_keyword_excerpt(con, event_id, section_type, keyword, context_words=25)` in `explain.py`
      doing a targeted substring search (reusing `topic_keywords._keyword_pattern`) over
      `transcript_sections.text` for the four leaf section types, called only when building a
      `ReasonCard`.
- [x] **Topic ranking:** for each of the 9 topics, compute signed contribution =
      `full_transcript.{topic}.finbert_sentiment_mean × full_transcript.{topic}.rate` (ranking uses
      the `full_transcript` section group, matching how `_rule_score` already reads these features);
      rank by `|contribution|`, take top 3-5 (falls back to the top 3 by rank if every contribution is
      exactly zero, e.g. a very short call). Each `ReasonCard`'s `strength` bucket uses
      `|finbert_sentiment_mean|` directly rather than the contribution product — contribution is
      naturally tiny (sentiment × a keyword rate that's usually well under 1%), so bucketing on it
      would make every card read "weak"; contribution is used only for ranking which topics matter.
      `TOPIC_PLAIN_LANGUAGE_TEMPLATES: dict[topic, dict[direction, str]]` (27 short strings) is in
      `explain.py`.
- [x] **Overall-tone agreement check:** compare `finbert_v1:full_transcript.sentiment_score_mean`
      against `lm_dictionary_v1:full_transcript.net_positive_rate`. If both agree in direction, say so
      explicitly and don't cap confidence; if they disagree, add an explicit uncertainty note and cap
      `confidence_label` at "Moderate" regardless of raw score.
- [x] **Tone-shift notes** from existing `finbert_v1:prepared_vs_qa_sentiment_gap` /
      `qa_negative_minus_prepared_negative` features — templated into one or two plain sentences
      (only emitted above a small magnitude threshold so noise doesn't get reported as signal).
- [x] **`lm_word_counts`** straight from `lm_dictionary_v1` features — the most literal, transparent
      signal.
- [x] **Bucketing, never raw floats as primary framing:** `strength` at `|v|<0.1` weak / `0.1-0.3`
      moderate / `>0.3` strong; `confidence_label` from `EventSignal.confidence` at `<0.45` Low /
      `0.45-0.65` Moderate / `>0.65` High. Still uncalibrated against real outcomes (recalibrate
      empirically once Phase 2's grown dataset has enough realized outcomes to check against).
- [x] **Disclaimer, fixed constant, always attached** — `explain.DISCLAIMER`, matches the text below
      verbatim.

`SignalExplanation` is the direct response model for `GET /events/{event_id}/explanation`.
Implemented in `src/earnings_signal/explain.py`, entry point `build_signal_explanation(event_id,
db_path=None, evidence_limit=3)`. Primary signal is read from `signal_outputs`, preferring any
`model_name` containing `"rule"` (matches Phase 1's "rule baseline stays primary" decision) over the
most recently generated row otherwise. Wired into the CLI as `earnings-signal explain-event
--event-id ...`. Tests in `tests/test_explain.py` (3 passing); manually verified end-to-end against
the real grown dataset (`data/stage2_review/stage2_review.duckdb`, `AAPL-2022-Q4-2022-10-27`) after
backfilling LM/FinBERT/topic features for the Phase 2 harvest — output reads coherently (mixed
bullish/bearish reason cards with quoted transcript evidence, tone-agreement note, LM word counts,
disclaimer).

## Phase 4 — API layer (`api/` package, FastAPI)

```
api/
  main.py            # app factory, CORS, lifespan (predictor warmup, writer-thread startup)
  deps.py            # read-only DuckDB connection dependency
  write_worker.py    # single background write queue/thread
  routers/
    events.py         # GET /events, /events/{id}, /events/{id}/evidence, /events/{id}/explanation
    submit.py          # POST /submissions, GET /submissions/{event_id}/status
    replay.py           # GET /replay/candidates, GET /replay/stream (SSE)
    models.py             # GET /models/backtest, /models/compare, /models/ablation, /models/walk-forward
    pipeline.py              # GET /pipeline/status
```

**Status: done — read-only routers, then the write path (submit/replay-stream/write-worker), built
and verified in that order deliberately.**

- [x] Routers call existing dataclass-returning functions directly (`run_signal_backtest`,
      `compare_backtest_strategies`, `list_replay_candidates`, `get_finbert_evidence`,
      `run_ablation_study`, `run_walk_forward_validation`, `inspect_pipeline_statuses`,
      `build_signal_explanation`) — no hand-written Pydantic mirrors needed: FastAPI/Pydantic v2
      accept plain `@dataclass(frozen=True)` classes directly as `response_model`, so the existing
      dataclasses (`BacktestResult`, `SignalExplanation`, `PipelineStatusRow`, `ReplayCandidate`,
      `FinBertEvidenceRow`, ...) are reused as-is. Added `events.py` (`GET /events` with optional
      `ticker`/`limit`/`offset`, `GET /events/{id}`, `GET /events/{id}/evidence`,
      `GET /events/{id}/explanation`), `models.py` (`GET /models/backtest`, `/compare`, `/ablation`,
      `/walk-forward`), `pipeline.py` (`GET /pipeline/status`), and `replay.py`
      (`GET /replay/candidates` only — `/replay/stream` is write-path, below). `GET /events` and
      `GET /events/{id}` needed small new query logic (no prior "list events" function existed) —
      that's genuinely new, not a reimplementation of pipeline logic. Insufficient-data `ValueError`s
      from `run_ablation_study`/`run_walk_forward_validation` are caught and returned as `422`
      instead of an unhandled `500`. `fastapi`/`uvicorn` added under a new `[project.optional-dependencies].api`
      extra (`pip install -e ".[api]"`), `httpx` added to `dev` for `TestClient`. Tests in
      `tests/test_api.py` (15 passing, using `app.dependency_overrides` on `get_db_path` to point at
      a seeded temp db — no real server/port needed).
**Status: write path done.** `api/write_worker.py` adds `WriteWorker`, a single background thread
draining a `queue.Queue`; `get_write_worker()` is a process-wide singleton, started/stopped via the
app's `lifespan` in `main.py` (and lazily auto-started on first `enqueue()` too, so tests don't need
the lifespan to fire). `routers/submit.py` adds `POST /submissions` (validates input synchronously via
`live_pipeline._validate_submission` — pure logic, no DB — so bad input gets an immediate `400`
instead of a `202` that silently fails later; enqueues `submit_transcript_text` fire-and-forget;
returns the deterministically-computed `event_id` immediately) and
`GET /submissions/{event_id}/status` (wraps a new `get_submission_status(event_id, db_path)` added to
`live_pipeline.py`). `routers/replay.py` adds `GET /replay/stream`: bridges `run_replay`'s
`progress_callback` into a `queue.Queue`, runs `run_replay` via the write-worker, and the route
handler drains that queue as `event: step` / `event: done` / `event: error` SSE frames
(`dataclasses.asdict` + `json.dumps(..., default=str)` for the `date` fields). Tests in
`tests/test_api.py` (20 total now) cover both, including polling a submission to `waiting_for_outcome`
and asserting the SSE stream's raw text contains the expected event names.

- [x] **Streaming replay: Server-Sent Events, not websockets.** Implemented as described above.
- [x] **DuckDB concurrency — investigated and fixed for real, not just designed on paper:**
  - Run Uvicorn with exactly **one worker process** (`--workers 1`) — unchanged guidance, still
    correct (DuckDB allows only one *OS process* to hold a read-write handle on a file).
  - One dedicated background thread (`WriteWorker`) owns all writes, draining a queue serially —
    unchanged, this is what actually prevents write-write conflicts.
  - **Corrected finding, verified by direct experiment, not assumption:** the original plan for GET
    routes ("open a fresh `duckdb.connect(db_path, read_only=True)` per request") turned out to be
    wrong for a *single-process* deployment. DuckDB requires every connection to a given file *within
    one process* to share the same `read_only` mode — mixing `read_only=True` and `read_only=False`
    connections to the same file in one process raises `ConnectionException: ... different
    configuration than existing connections` outright. Since the write-worker thread needs a
    read-write connection, every other connection in the process (including GET routes) must also be
    plain read-write. This is safe: GET routes only ever run `SELECT`, and the single write-worker
    thread already prevents write-write conflicts, so there's no actual concurrency hazard — DuckDB
    just won't let you *open* mixed-mode connections to begin with. Reverted `api/deps.py`'s
    `get_read_only_connection` to plain `get_connection` (no `read_only=True`), with the full
    reasoning + verification note left in its docstring so this doesn't get "fixed" back by mistake
    later.
  - **Second finding, also verified directly:** even same-mode connections can transiently fail to
    *open* (`IOException: ... being used by another process`) under real concurrent load — reproduced
    reliably when running the full test suite (write-worker mid-job + a concurrent status poll) but
    never in isolated two-thread repros, so it's a genuine timing-sensitive contention window, not a
    hard architectural conflict. Fixed with a short bounded retry (8 attempts, 50ms backoff) *inside*
    `db.py:connect()` itself, rather than at each call site — this was deliberately placed at the
    lowest level so it protects every caller transparently (including the write-worker's own internal
    `connect()` calls mid-pipeline) without changing any function's existing failure semantics
    (important: retrying *inside* `process_submitted_event`'s outer try/except would have risked a
    transient contention blip getting recorded as a genuine `STATUS_FAILED` before a retry could
    succeed). An API-layer-only retry wrapper was tried first and proved insufficient — it only
    protected the GET side of the race, not the write-worker's own connect() calls — so it was
    removed in favor of this single fix.
  - [x] GET endpoints open their own connection per request via a FastAPI dependency
        (`api/deps.py: get_connection`, used by `events.py`'s list/detail queries); routes that just
        wrap an existing function let that function manage its own connection, matching how the CLI
        already calls them.
  - [x] POST endpoints never touch DuckDB in the request handler except for the synchronous
        pre-enqueue input validation (which is pure Python, no DB) — they enqueue a job and return
        `202` with a pollable status, or hand back an SSE stream.

## Phase 5 — Deployment

- [ ] **Decision: bake a pre-built, read-mostly DuckDB file into the container image; rebuild via a
      periodic/manual pipeline run + redeploy; treat live-submitted/replay writes as best-effort and
      ephemeral across container restarts.** Free tiers (Render free web service, Fly.io free
      allowance) either lack persistent volumes or gate them behind paid plans. The product's real
      value — historical corpus, backtest results, ablation studies — is read-mostly, a perfect fit
      for "baked into the image." Live submissions resetting on redeploy is honest and acceptable for
      a portfolio tool.
- [ ] Dockerfile: slim Python base, `pip install -e ".[finbert]"` pinned to a CPU-only torch wheel; a
      build stage runs the full historical pipeline (ingest → features → outcomes → walk-forward) to
      produce `data/earnings_signal.duckdb` baked into the final image layer.
- [ ] Document in the README that live submissions/replays reset on redeploy — deliberate, not a bug.
- [ ] Because replay now copies precomputed features (Phase 1), the always-on demo path needs no
      torch/transformers load; only "submit a brand-new transcript" does, lazy-loaded on first use.
      Add an `ENABLE_LIVE_FINBERT` env flag as a graceful-degradation switch if free-tier memory is
      too tight for torch at runtime.
- [ ] Host: Render free web service (document cold-start after inactivity) or Fly.io free allowance.

## Phase 6 — Frontend (React/Next.js) — six pages, no auth, no multi-user state

**Status: done.** All six pages built in `frontend/` (Next.js App Router, Tailwind, design tokens
from `frontend/design-system/earnings-signal/MASTER.md`). Verified against a real running backend:
typechecked (`tsc --noEmit`) and linted clean, and manually driven end-to-end in a browser — ran a
full replay of a real NVDA transcript through all 7 SSE pipeline steps (including a cold FinBERT
load) to a generated signal, followed the link to its Event Detail page and confirmed reason cards
render with real quoted transcript excerpts, and confirmed Backtest/Methodology render correct
empty states (zeroed metrics, "not enough labeled events yet") against a database with no realized
outcomes. Server-side data fetching uses `frontend/src/lib/api.ts`; TS types mirroring the FastAPI
dataclasses live in `frontend/src/lib/{eventTypes,backtestTypes,replayTypes}.ts`.

- [x] **Home** — pitch + disclaimer banner + headline stat from `GET /models/backtest`.
- [x] **Live Submission** — form → `POST /submissions` → poll status → link to Event Detail.
- [x] **Event Detail** (centerpiece) — `GET /events/{id}` + `/events/{id}/explanation`, rendering
      `ReasonCard`s, evidence excerpts, LM word counts, disclaimer, realized outcome if available.
      `frontend/src/app/events/[id]/page.tsx`.
- [x] **Replay Mode** — candidate dropdown → SSE stream (browser `EventSource`) rendered as a live
      step timeline, ending in the historical outcome reveal. `frontend/src/app/replay/page.tsx` +
      `frontend/src/components/ReplayRunner.tsx`.
- [x] **Historical Performance / Backtest Dashboard** — `GET /models/compare` (win rate, Sharpe,
      drawdown, cumulative-return chart) vs. random/naive-long/stress baselines, with a prominent
      "backtested research performance, not a live track record" disclaimer. Hand-rolled SVG charts
      per the `dataviz` skill (single axis, fixed categorical color order, direct labels — no
      external charting library needed for 1-4 series). `frontend/src/app/backtest/page.tsx`.
- [x] **Methodology / Ablation page** — `GET /models/ablation` comparison table + static pipeline
      write-up (sourced from `docs/methodology.md`) + small-sample-size caveat, front and center.
      `frontend/src/app/methodology/page.tsx`.
- Explicitly out of scope, confirmed still unbuilt: accounts, watchlists, real-time price streaming,
  mobile app.
- [ ] Not done this pass: driving the *actual* golden path end-to-end against the real product
      database (`data/earnings_signal.duckdb`) rather than the larger `stage2_review.duckdb` test
      copy used for verification — that database currently has 0 labeled events (Phase 2 status,
      unchanged), so Backtest/Methodology will show empty states there until Phase 2 continues.

## Suggested ordering

Critical path: bug fixes/model-serving → API core (reads) → write path + replay SSE → frontend Event
Detail/Replay → deployment. Parallelizable at any time: data scale-up (Phase 2), Backtest Dashboard +
Methodology pages (buildable once their GET endpoints exist). Rough original estimate was 4-6 weeks
of solo effort if done sequentially at a steady pace — treat that as a sizing signal, not a deadline.

## Resume-story framing

| Work item | One-line resume/interview claim |
|---|---|
| FinBERT live-pipeline fix + replay feature reuse | Diagnosed and fixed a train/serve skew bug in a live ML pipeline; redesigned the demo path to reuse precomputed features instead of re-running transformer inference |
| Model-serving fix | Built model artifact serialization/deserialization and single-event scoring with consistent train/serve imputation |
| Data scale-up + validation | Grew a research dataset ~5-10x via semi-automated web-sourcing tooling and added data-quality/dedup validation |
| `explain.py` | Built an explainability layer translating model internals into ranked, evidence-backed, plain-language output for a non-expert audience with explicit confidence framing and risk disclaimers |
| API layer | Designed a concurrency-safe REST/streaming API over an embedded single-writer analytical database using a single background write-worker |
| SSE replay | Implemented real-time streaming of a multi-step ML pipeline's progress to a web frontend |
| Deployment | Containerized and deployed a full-stack ML product to public cloud infrastructure on a free-tier budget with a deliberate read-mostly embedded-database architecture |
| Frontend | Built a React/Next.js frontend including data visualization for backtested model performance |
| Overall | Designed, built, and deployed an end-to-end ML product — data pipeline → model → explainability → API → frontend → cloud — solo |

## Verification checkpoints

- [x] After Phase 1: `pytest` full suite green (51 passed); `submit_transcript_text(...)` produces
      `finbert_v1` rows in `model_features`; tests confirm `logistic_regression_v1_all` and
      `live_rule_baseline_v1` rows coexist in `signal_outputs` for the same `event_id` (proves the PK
      fix works). Full CLI `run-backtest --model-name ...` check against the real product database is
      still blocked — the real `data/earnings_signal.duckdb` has 0 labeled events (Phase 2 not started
      yet), so there's nothing to backtest there yet; verified instead against synthetic fixtures.
- [x] After Phase 4: `pytest tests/test_api.py` covers every route including a full submit→poll
      cycle and the SSE stream's raw event text (`event: step`/`event: done`); full suite green
      (83 passed) across several repeated runs after the connection-retry fix, where it had been
      intermittently flaky before. Manual `curl -N` against a running `uvicorn` process not done yet
      (no deployed/long-running instance exists this pass) — flagged as a gap, not silently skipped.
- [x] After Phase 6: drove the full golden path locally against a real running backend — ran a
      replay (real transcript → live pipeline steps, not mocked) through to a generated signal,
      followed it to Event Detail, and loaded Backtest/Methodology. Not yet done: the same walk
      starting from `POST /submissions` (Live Submission form) rather than replay, and a check
      against the real `data/earnings_signal.duckdb` once Phase 2 gives it labeled events.
- [ ] After Phase 5 deploy: hit the public URL, confirm cold-start is acceptable, confirm a fresh
      container has the baked historical dataset and replay works without any live FinBERT load.
