# AI Earnings Call Signal System

This project analyzes earnings-call reports/transcripts, generates directional bullish / bearish / neutral signals, and evaluates those signals against 3-day abnormal stock returns.

## Stage 1: Historical Data Ingestion

Stage 1 sets up the local data layer and ingestion commands:

- DuckDB database schema for companies, events, transcripts, prices, features, signals, and outcomes.
- CSV-based transcript/event ingestion for reproducible local development.
- yfinance-based daily OHLCV price ingestion.
- Validation checks for transcript/event/price completeness.

## Project Defaults

- V1 ticker universe: Nasdaq-100
- V1 universe source: `https://en.wikipedia.org/wiki/Nasdaq-100`
- V1 materialized universe file: `data/raw/nasdaq100_constituents.csv`
- Research settings: `config/research_settings.yaml`
- Methodology notes: `docs/methodology.md`
- Project brief: `docs/project_brief.md`
- Next-phase PRD (full-stack product + explainability layer): `docs/PRD.md`
- Target variable: 3-day abnormal return versus `QQQ`
- Default transcript input: user-supplied CSV now, paste/upload workflow later
- Default price source: `yfinance`

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

## CLI

Initialize the database:

```bash
earnings-signal init-db
```

Ingest transcripts/events from CSV:

```bash
earnings-signal ingest-transcripts data/raw/transcripts.csv
```

Fetch prices for one ticker:

```bash
earnings-signal ingest-prices AAPL --start 2024-01-01 --end 2024-12-31
```

Validate Stage 1 data:

```bash
earnings-signal validate
```

Compute Loughran-McDonald dictionary sentiment features:

```bash
earnings-signal compute-lm-sentiment
```

Inspect the most positive and most negative events:

```bash
earnings-signal inspect-lm-sentiment --limit 5
```

Compute FinBERT transformer sentiment features:

```bash
pip install -e ".[finbert]"
earnings-signal compute-finbert-sentiment
```

Compare dictionary sentiment against FinBERT sentiment:

```bash
earnings-signal compare-sentiment-baselines --limit 10
```

Show the strongest positive and negative FinBERT excerpts for a scored event:

```bash
earnings-signal show-finbert-evidence --ticker AMZN --limit 3 --backfill-text
```

Compute topic and keyword features:

```bash
earnings-signal compute-topic-keywords
```

Inspect top events for a topic:

```bash
earnings-signal inspect-topic-features --topic ai --limit 5
```

Clean and segment ingested transcripts:

```bash
earnings-signal preprocess-transcripts
```

## Transcript CSV Format

Required columns:

- `ticker`
- `company_name`
- `earnings_date`
- `transcript_source`
- `transcript_text`

Optional columns:

- `fiscal_year`
- `fiscal_quarter`
- `transcript_available_at`
- `source_url`

## Transcript Preprocessing

Stage 2 keeps raw transcript text in `transcripts` and writes cleaned, structured text to `transcript_sections`.

The first preprocessing pass detects:

- `prepared_remarks`
- `q_and_a`
- `management_remarks`
- `analyst_question`
- `management_answer`

The parser is intentionally heuristic in v1. Real transcripts vary heavily by source, so `docs/stage2_manual_review.md` and `tests/fixtures/sample_earnings_transcript.txt` provide the first known-good review case.

Run the 20-source Stage 2 review:

```bash
earnings-signal --db data/stage2_review/stage2_review.duckdb review-stage2-transcripts
```

This writes downloaded transcript text and the review report under ignored local `data/` paths.

## Financial Sentiment Baselines

Stage 3 writes dictionary-based baseline features into `model_features` using `feature_set = lm_dictionary_v1`.

The code supports the official Loughran-McDonald Master Dictionary CSV at:

```text
data/raw/Loughran-McDonald_MasterDictionary_1993-2025.csv
```

If that file is not present, the command falls back to the small development seed lexicon at `config/loughran_mcdonald_seed.csv`.

See `docs/stage3_sentiment_baselines.md` for details.

## FinBERT Sentiment

Stage 4 writes transformer sentiment features into `model_features` using `feature_set = finbert_v1`.

It also stores chunk-level probabilities in `finbert_chunk_scores`.
The `show-finbert-evidence` command uses those chunk scores to print the transcript excerpts that most strongly drove positive and negative FinBERT sentiment.

FinBERT dependencies are optional because model inference requires larger packages and model weights. See `docs/stage4_finbert_sentiment.md`.

## Topic and Keyword Features

Stage 5 writes deterministic finance topic features into `model_features` using `feature_set = keyword_topics_v1`.

It also stores detailed keyword hits in `keyword_topic_hits`.

See `docs/stage5_topic_keywords.md`.
