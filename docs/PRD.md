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

- [ ] Add `ingest_price_history_batch(tickers, start, end, db_path, provider="yfinance")` to
      `ingest_prices.py`, wrapping the existing single-ticker `ingest_price_history` in a per-ticker
      try/except loop with retry/backoff (yfinance is flaky over batches).
- [ ] Add `discover_motley_fool_transcript_urls(ticker) -> list[{date, url}]` to semi-automate
      collecting more source URLs (vs. hand-copying every one) — don't build a second scraper this
      phase, `fetch_transcript_text` in `review_transcripts.py` already generalizes across tickers.
- [ ] Append harvested rows to `config/stage2_review_sources.csv` (currently 20 rows / 8 tickers)
      across ~30-40 more Nasdaq-100 tickers × ~8-12 quarters back, then re-run the existing
      `run_stage2_review` pipeline unmodified.
- [ ] Add duplicate `(ticker, earnings_date)` and unknown-ticker checks to `validate_stage1_data` —
      `text_sha256` is already stored on ingest but currently unused for dedup.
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

- [ ] **FinBERT evidence:** use `get_finbert_evidence(db_path, event_id=event_id, limit=evidence_limit)`
      (`finbert_sentiment.py`) directly — it already returns top positive/negative excerpts with
      section provenance.
- [ ] **Keyword-topic excerpts:** `keyword_topic_hits` stores counts/rates but no source text, and its
      `section_group="full_transcript"` doesn't map 1:1 to a `transcript_sections` row. Add
      `find_keyword_excerpt(con, event_id, section_type, keyword, context_words=25)` doing a targeted
      substring search over `transcript_sections.text` for leaf section types, called only when
      building a `ReasonCard`.
- [ ] **Topic ranking:** for each of the 9 topics (guidance, headwinds, demand, pricing, margins,
      inventory, restructuring, ai, macro), compute signed contribution =
      `{section}.{topic}.finbert_sentiment_mean × {section}.{topic}.rate` (both already computed in
      `topic_keywords.py`); rank by `|contribution|`, take top 3-5. Generate each `ReasonCard` from a
      hand-written `TOPIC_PLAIN_LANGUAGE_TEMPLATES: dict[topic, dict[direction, str]]` (9 topics × 3
      directions = 27 short strings) — finite and auditable, not generative text.
- [ ] **Overall-tone agreement check:** compare `finbert_v1:full_transcript.sentiment_score_mean`
      against `lm_dictionary_v1:full_transcript.net_positive_rate`. If both agree in direction, say so
      explicitly and don't cap confidence; if they disagree, add an explicit uncertainty note and cap
      `confidence_label` at "Moderate" regardless of raw score.
- [ ] **Tone-shift notes** from existing `finbert_v1:prepared_vs_qa_sentiment_gap` /
      `qa_negative_minus_prepared_negative` features — template into one or two plain sentences.
- [ ] **`lm_word_counts`** straight from `lm_dictionary_v1` features — the most literal, transparent
      signal.
- [ ] **Bucketing, never raw floats as primary framing:** `strength` at `|v|<0.1` weak / `0.1-0.3`
      moderate / `>0.3` strong; `confidence_label` from `EventSignal.confidence` at roughly `<0.45`
      Low / `0.45-0.65` Moderate / `>0.65` High for a 3-class problem (random ≈ 0.33) — recalibrate
      empirically once more data lands.
- [ ] **Disclaimer, fixed constant, always attached:**
      > "This is not financial advice. This tool analyzes the language used in an earnings call and
      > compares it to what happened after similar calls historically. It does not know the future,
      > does not account for your personal financial situation, and can be wrong — sometimes
      > confidently wrong. Please do your own research and consult a licensed financial advisor
      > before making investment decisions."

`SignalExplanation` is the direct response model for `GET /events/{event_id}/explanation`.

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

- [ ] Routers call existing dataclass-returning functions directly (`run_signal_backtest`,
      `compare_backtest_strategies`, `list_replay_candidates`, `get_finbert_evidence`,
      `run_ablation_study`, `inspect_pipeline_statuses`, `build_signal_explanation`) — add thin
      Pydantic response models mirroring the dataclass fields, don't reimplement logic.
- [ ] **Streaming replay: Server-Sent Events, not websockets.** One-directional, works over plain
      HTTP, browser `EventSource` auto-reconnects for free. `run_replay`'s existing
      `progress_callback` parameter (`replay.py`) is the hook — bridge it into a `queue.Queue`, run
      `run_replay` on the write-worker thread, drain into `data: {...}\n\n` SSE frames, finish with a
      `done` event carrying the full `ReplayResult`.
- [ ] **DuckDB concurrency (hard constraint, document prominently):**
  - Run Uvicorn with exactly **one worker process** (`--workers 1`) — DuckDB allows only one process
    to hold a read-write handle on a file at a time.
  - One dedicated background thread owns the single read-write connection, draining a `queue.Queue`
    of write jobs serially — this also naturally rate-limits FinBERT calls so they never overlap.
  - GET endpoints open a fresh `duckdb.connect(db_path, read_only=True)` per request via a FastAPI
    dependency.
  - POST endpoints never touch DuckDB in the request handler — they enqueue a job and return `202`
    with a pollable status, or hand back an SSE stream.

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

- [ ] **Home** — pitch + disclaimer banner + headline stat from `GET /models/backtest`.
- [ ] **Live Submission** — form → `POST /submissions` → poll status → link to Event Detail.
- [ ] **Event Detail** (centerpiece) — `GET /events/{id}` + `/events/{id}/explanation`, rendering
      `ReasonCard`s, evidence excerpts, LM word counts, disclaimer, realized outcome if available.
- [ ] **Replay Mode** — candidate dropdown → SSE stream rendered as a live step timeline, ending in
      the historical outcome reveal. The interview-demo centerpiece.
- [ ] **Historical Performance / Backtest Dashboard** — `GET /models/backtest` + `/models/compare`
      (Sharpe, win rate, drawdown, cumulative-return chart) vs. random/naive-long/stress baselines,
      with a prominent "backtested research performance, not a live track record" disclaimer. Use the
      `dataviz` skill for the charts.
- [ ] **Methodology / Ablation page** — `GET /models/ablation` comparison table + static pipeline
      write-up + small-sample-size caveat, front and center.
- Explicitly out of scope: accounts, watchlists, real-time price streaming, mobile app.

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
- [ ] After Phase 4: hit each API route with curl/httpie against a `--db` test file; confirm SSE
      replay stream emits all expected step events ending in `done` via `curl -N`.
- [ ] After Phase 6: drive the full golden path locally (submit → event detail → replay → backtest
      dashboard) per the `verify` skill before deploying.
- [ ] After Phase 5 deploy: hit the public URL, confirm cold-start is acceptable, confirm a fresh
      container has the baked historical dataset and replay works without any live FinBERT load.
