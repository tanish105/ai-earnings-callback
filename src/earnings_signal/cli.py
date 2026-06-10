from __future__ import annotations

import argparse
import logging
from pathlib import Path

from earnings_signal.config import DB_PATH
from earnings_signal.db import init_db
from earnings_signal.ingest_prices import ingest_price_history
from earnings_signal.ingest_transcripts import ingest_transcript_csv
from earnings_signal.preprocess_transcripts import preprocess_all_transcripts
from earnings_signal.review_transcripts import run_stage2_review
from earnings_signal.sentiment_baseline import (
    compute_lm_sentiment_features,
    inspect_lm_sentiment_distribution,
)
from earnings_signal.validation import validate_stage1_data


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(prog="earnings-signal")
    parser.add_argument("--db", default=str(DB_PATH), help="Path to DuckDB database file.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("init-db", help="Create or update local database schema.")

    transcripts = subparsers.add_parser("ingest-transcripts", help="Ingest transcript/event CSV.")
    transcripts.add_argument("csv_path", help="Path to transcript CSV.")

    prices = subparsers.add_parser("ingest-prices", help="Fetch and ingest daily prices.")
    prices.add_argument("ticker", help="Ticker symbol.")
    prices.add_argument("--start", required=True, help="Start date, inclusive. Example: 2024-01-01")
    prices.add_argument("--end", required=True, help="End date, exclusive. Example: 2024-12-31")

    subparsers.add_parser(
        "preprocess-transcripts",
        help="Clean and segment raw transcripts into transcript_sections.",
    )

    stage2_review = subparsers.add_parser(
        "review-stage2-transcripts",
        help="Fetch 20 real transcript review sources and generate a Stage 2 quality report.",
    )
    stage2_review.add_argument(
        "--sources",
        default="config/stage2_review_sources.csv",
        help="CSV of transcript source URLs and event metadata.",
    )

    sentiment = subparsers.add_parser(
        "compute-lm-sentiment",
        help="Compute Loughran-McDonald dictionary sentiment baseline features.",
    )
    sentiment.add_argument(
        "--dictionary",
        default=None,
        help=(
            "Optional path to the full Loughran-McDonald master dictionary CSV. "
            "Defaults to data/raw/Loughran-McDonald_MasterDictionary_1993-2025.csv, "
            "then falls back to config/loughran_mcdonald_seed.csv."
        ),
    )

    inspect_sentiment = subparsers.add_parser(
        "inspect-lm-sentiment",
        help="Print most positive and most negative LM sentiment baseline events.",
    )
    inspect_sentiment.add_argument(
        "--feature",
        default="full_transcript.net_positive_rate",
        help="Feature name to rank by.",
    )
    inspect_sentiment.add_argument("--limit", type=int, default=5, help="Rows per side.")

    subparsers.add_parser("validate", help="Run Stage 1 data validation checks.")

    args = parser.parse_args()
    db_path = Path(args.db)

    if args.command == "init-db":
        init_db(db_path)
        print(f"Initialized database: {db_path}")
    elif args.command == "ingest-transcripts":
        result = ingest_transcript_csv(args.csv_path, db_path)
        print(
            "Ingested transcripts: "
            f"rows={result.rows_read}, events={result.events_upserted}, "
            f"transcripts={result.transcripts_upserted}"
        )
    elif args.command == "ingest-prices":
        result = ingest_price_history(args.ticker, args.start, args.end, db_path)
        print(
            "Ingested prices: "
            f"ticker={result.ticker}, rows={result.rows_upserted}, "
            f"start={result.start}, end={result.end}, provider={result.provider}"
        )
    elif args.command == "preprocess-transcripts":
        result = preprocess_all_transcripts(db_path)
        print(
            "Preprocessed transcripts: "
            f"transcripts={result.transcripts_processed}, sections={result.sections_written}, "
            f"warnings={len(result.warnings)}"
        )
        for warning in result.warnings:
            print(f"WARNING {warning}")
    elif args.command == "review-stage2-transcripts":
        result = run_stage2_review(db_path=db_path, sources_path=args.sources)
        print(
            "Stage 2 transcript review completed: "
            f"sources={result.source_count}, reviewed={result.reviewed_count}, "
            f"passed={result.pass_count}, report={result.review_csv}"
        )
    elif args.command == "compute-lm-sentiment":
        result = compute_lm_sentiment_features(db_path=db_path, dictionary_path=args.dictionary)
        print(
            "Computed LM sentiment features: "
            f"events={result.events_scored}, features={result.features_written}, "
            f"lexicon={result.lexicon_path}, lexicon_words={result.lexicon_word_count}"
        )
    elif args.command == "inspect-lm-sentiment":
        positive_rows, negative_rows = inspect_lm_sentiment_distribution(
            db_path=db_path,
            feature_name=args.feature,
            limit=args.limit,
        )
        print(f"Most positive by {args.feature}:")
        for row in positive_rows:
            print(
                f"{row.ticker} {row.earnings_date} {row.feature_value:.6f} "
                f"{row.event_id}"
            )
        print(f"Most negative by {args.feature}:")
        for row in negative_rows:
            print(
                f"{row.ticker} {row.earnings_date} {row.feature_value:.6f} "
                f"{row.event_id}"
            )
    elif args.command == "validate":
        report = validate_stage1_data(db_path)
        if not report.issues:
            print("Validation passed: no issues found.")
            return
        for issue in report.issues:
            print(f"{issue.severity.upper()} {issue.code}: {issue.message}")
        raise SystemExit(0 if report.ok else 1)


if __name__ == "__main__":
    main()
