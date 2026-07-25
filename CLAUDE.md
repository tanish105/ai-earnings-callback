# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Analyzes Nasdaq-100 earnings-call transcripts, derives NLP/sentiment/topic features, and generates
bullish/bearish/neutral trading signals evaluated against 3-day abnormal returns vs. `QQQ`. The
project builds through numbered stages (see `roadmap.md`); each stage has a corresponding doc in
`docs/stageN_*.md`, a CLI subcommand set, and a `tests/test_stageN_*.py` file. Current work is on
Stage 10 (replay mode); Stages 11-13 (API/frontend/deployment) are not yet built.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

Optional extras: `pip install -e ".[finbert]"` (torch/transformers for Stage 4), `pip install -e ".[tree]"` (xgboost).

## Commands

Run all tests:

```bash
pytest
```

Run a single stage's tests:

```bash
pytest tests/test_stage7_modeling.py
```

Run a single test:

```bash
pytest tests/test_stage7_modeling.py::test_walk_forward_validation_aggregates_predictions -v
```

Lint:

```bash
ruff check .
```

The package installs a `earnings-signal` CLI entry point (`src/earnings_signal/cli.py`). Every
pipeline stage is a subcommand, e.g. `earnings-signal init-db`, `earnings-signal ingest-transcripts data/raw/transcripts.csv`,
`earnings-signal compute-lm-sentiment`, `earnings-signal run-replay --ticker AAPL --date 2024-01-01`.
Run `earnings-signal <command> --help` or read `cli.py` for full argument lists — it's the most
current source of truth for available operations. All subcommands accept a top-level `--db <path>`
to point at an alternate DuckDB file, which is how tests isolate state.

## Architecture

**Storage:** Single-file DuckDB database (default `data/earnings_signal.duckdb`, gitignored). Schema
lives entirely in `db.py` as one `SCHEMA_SQL` string plus an `_apply_migrations` function that adds
columns/tables idempotently — there is no separate migration framework. When changing the schema,
edit `SCHEMA_SQL` for fresh installs *and* add a matching migration branch so existing databases
upgrade cleanly.

**Pipeline stages as modules**, each owning one or more tables and one feature_set namespace:

- `ingest_transcripts.py` / `ingest_prices.py` — Stage 1 raw data intake (`companies`, `earnings_events`, `transcripts`, `price_history`).
- `preprocess_transcripts.py` — Stage 2 cleans raw transcript text into `transcript_sections` (prepared_remarks, q_and_a, analyst_question, management_answer). Parser is heuristic; `docs/stage2_manual_review.md` documents known-good/edge cases.
- `sentiment_baseline.py` — Stage 3 Loughran-McDonald dictionary features, `model_features.feature_set = 'lm_dictionary_v1'`.
- `finbert_sentiment.py` — Stage 4 transformer sentiment (optional `[finbert]` extra), `feature_set = 'finbert_v1'`, chunk-level detail in `finbert_chunk_scores`.
- `topic_keywords.py` — Stage 5 deterministic finance keyword/topic features, `feature_set = 'keyword_topics_v1'`, detail in `keyword_topic_hits`.
- `outcomes.py` — Stage 6 computes `realized_outcomes` (3-trading-day abnormal return vs. benchmark, bullish/bearish/neutral label with a neutral-band threshold).
- `modeling.py` — Stage 7 trains/evaluates signal models (`rule`, `logistic`, `xgboost`) over `FEATURE_GROUPS` combinations of the three feature_sets, with chronological split and walk-forward validation. Writes `signal_outputs`.
- `backtest.py` — Stage 8 converts `signal_outputs` into a simulated long/short portfolio with transaction costs, comparing against random/naive baselines.
- `live_pipeline.py` — Stage 9 user-submission flow (`submit_transcript_file`/`submit_transcript_text` → `process_submitted_event`). Drives preprocessing, LM + topic features, and a **rule-based** signal (not the trained ML model) through `pipeline_status`/`pipeline_step_logs` state machine (`submitted` → `transcript_available` → `processed` → `signal_generated` → `waiting_for_outcome` → `outcome_evaluated`, or `failed`).
- `replay.py` — Stage 10 reuses `live_pipeline.process_submitted_event` against a copy of a historical event (prefixed `REPLAY-<run_id>-<source_event_id>`), replaying it step-by-step with optional `--delay-seconds` for demo pacing, then reveals the already-known `realized_outcomes` row.

**IDs (`ids.py`):** event_id is deterministic — `normalize_ticker` uppercases/strips/`.`→`-`, and
`make_event_id` builds `TICKER-YYYYMMDD` (or `TICKER-FY-QN-DATE` when fiscal year/quarter given).
Ingestion is idempotent via `INSERT OR REPLACE` keyed on this id, not append-only.

**Leakage discipline:** `config/research_settings.yaml` and `settings.py` codify the target
definition (3-day abnormal return, `T0_close_to_T_plus_3_close`, 50bps neutral band vs. QQQ) and the
validation policy (`chronological_walk_forward`, no random train/test split — this is asserted in
tests, not just convention). Any change to feature computation must not read data beyond the
transcript-available timestamp.

**Config vs. code:** `config.py` holds filesystem paths (`PROJECT_ROOT`, `data/` subdirs, DB path);
`settings.py` / `config/research_settings.yaml` hold research parameters (universe, benchmark,
target window, thresholds) — keep these two in sync if either changes.

## Data layout

`data/` is entirely gitignored (including `*.duckdb`). Reference inputs that ship with the repo live
in `config/` instead (`config/loughran_mcdonald_seed.csv` dev sentiment lexicon fallback,
`config/stage2_review_sources.csv`, `config/research_settings.yaml`). The full Loughran-McDonald
master dictionary and the Nasdaq-100 constituent list are expected at `data/raw/...` but are not
committed — code falls back to the seed lexicon when the full dictionary is absent.

## Tests

Tests use real (temporary) DuckDB files rather than mocks — each test typically calls `init_db` on a
`tmp_path`-scoped `.duckdb` file and exercises the module functions against it end to end. Follow
that pattern for new tests rather than mocking `duckdb`/`connect`.
