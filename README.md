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
