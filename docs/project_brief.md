# Project Brief

## One-Sentence Pitch

This project analyzes earnings-call reports/transcripts, generates bullish / bearish / neutral signals from management language, and evaluates whether those signals predict 3-day abnormal stock returns.

## Final Product

The final product is a working research-and-demo application with two modes:

- **Live analysis submission:** a user uploads or pastes a new earnings-call report/transcript, enters event metadata, and receives an immediate directional signal with supporting evidence.
- **Replay mode:** a user selects a historical earnings event and watches the same pipeline run step by step so the project can be demoed reliably at any time.

## V1 Scope

The first version uses the Nasdaq-100 universe. This is intentionally smaller than the S&P 500 so the project can prioritize data quality, methodology, and demo polish while still covering highly liquid, well-known companies.

Default v1 universe source: `https://en.wikipedia.org/wiki/Nasdaq-100`

Default materialized universe file: `data/raw/nasdaq100_constituents.csv`

Default benchmark: `QQQ`

Default price provider: `yfinance`

Default transcript input: user-supplied CSV or pasted/uploaded transcript text.

Default transcript acquisition approach: manually export/copy transcripts from reliable human-facing sources for v1, then add a paid transcript API only if the project needs automated historical scale.

## Why This Is Recruiter-Relevant

This is not just a sentiment classifier. The important question is whether language-derived signals predict abnormal stock movement after controlling for broader market movement.

The project demonstrates:

- domain-specific NLP,
- financial event-study methodology,
- leakage-aware ML validation,
- data engineering,
- productization of an ML pipeline,
- honest evaluation through backtesting and ablations.

## 60-Second Explanation

I built a system that takes earnings-call transcripts for Nasdaq-100 companies, separates and analyzes management language, generates a bullish, bearish, or neutral signal, and then checks whether that signal predicted the stock's 3-day abnormal return relative to QQQ. The project includes historical ingestion for research, a user-submitted live analysis flow for demos, and replay mode so the full pipeline can be shown even when no company is currently reporting earnings.
