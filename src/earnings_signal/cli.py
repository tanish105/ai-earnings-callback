from __future__ import annotations

import argparse
import logging
from pathlib import Path

from earnings_signal.config import DB_PATH
from earnings_signal.db import init_db
from earnings_signal.finbert_sentiment import (
    backfill_finbert_chunk_text,
    compare_finbert_to_lm_baseline,
    compute_finbert_sentiment_features,
    get_finbert_evidence,
)
from earnings_signal.ingest_prices import ingest_price_history
from earnings_signal.ingest_transcripts import ingest_transcript_csv
from earnings_signal.preprocess_transcripts import preprocess_all_transcripts
from earnings_signal.review_transcripts import run_stage2_review
from earnings_signal.sentiment_baseline import (
    compute_lm_sentiment_features,
    inspect_lm_sentiment_distribution,
)
from earnings_signal.validation import validate_stage1_data


def _format_evidence_row(row) -> str:
    text = " ".join(row.chunk_text.split())
    if len(text) > 500:
        text = f"{text[:497]}..."
    return (
        f"{row.ticker} {row.earnings_date} {row.section_type} "
        f"sentiment={row.sentiment_score:.4f} "
        f"pos={row.positive_score:.4f} neg={row.negative_score:.4f} "
        f"neu={row.neutral_score:.4f}\n{text}\n"
    )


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

    finbert = subparsers.add_parser(
        "compute-finbert-sentiment",
        help="Compute FinBERT transformer sentiment features from transcript sections.",
    )
    finbert.add_argument("--model", default="ProsusAI/finbert", help="Hugging Face model ID.")
    finbert.add_argument("--batch-size", type=int, default=16, help="Inference batch size.")
    finbert.add_argument(
        "--max-chunk-words",
        type=int,
        default=160,
        help="Maximum words per text chunk before FinBERT inference.",
    )
    finbert.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip events that already have finbert_v1 features.",
    )

    compare_sentiment = subparsers.add_parser(
        "compare-sentiment-baselines",
        help="Compare full-transcript FinBERT sentiment against LM dictionary sentiment.",
    )
    compare_sentiment.add_argument("--limit", type=int, default=10, help="Rows to print.")

    evidence = subparsers.add_parser(
        "show-finbert-evidence",
        help="Show top positive and negative FinBERT transcript excerpts for an event.",
    )
    evidence_group = evidence.add_mutually_exclusive_group(required=True)
    evidence_group.add_argument("--event-id", help="Exact earnings event_id.")
    evidence_group.add_argument("--ticker", help="Use the latest scored event for this ticker.")
    evidence.add_argument("--limit", type=int, default=3, help="Excerpts per side.")
    evidence.add_argument("--model", default="ProsusAI/finbert", help="Model name to inspect.")
    evidence.add_argument(
        "--backfill-text",
        action="store_true",
        help="Backfill chunk_text for older FinBERT scores before showing evidence.",
    )
    evidence.add_argument(
        "--max-chunk-words",
        type=int,
        default=120,
        help="Chunk size used when backfilling text for old scores.",
    )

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
    elif args.command == "compute-finbert-sentiment":
        result = compute_finbert_sentiment_features(
            db_path=db_path,
            model_name=args.model,
            batch_size=args.batch_size,
            max_chunk_words=args.max_chunk_words,
            skip_existing=args.skip_existing,
        )
        print(
            "Computed FinBERT sentiment features: "
            f"events={result.events_scored}, chunks={result.chunks_scored}, "
            f"features={result.features_written}, model={result.model_name}"
        )
    elif args.command == "compare-sentiment-baselines":
        rows = compare_finbert_to_lm_baseline(db_path=db_path, limit=args.limit)
        print("Largest FinBERT vs LM full-transcript sentiment differences:")
        for row in rows:
            print(
                f"{row.ticker} {row.earnings_date} "
                f"lm={row.lm_net_positive_rate:.6f} "
                f"finbert={row.finbert_sentiment_score_mean:.6f} "
                f"diff={row.difference:.6f} {row.event_id}"
            )
    elif args.command == "show-finbert-evidence":
        if args.backfill_text:
            updated = backfill_finbert_chunk_text(
                db_path=db_path,
                model_name=args.model,
                max_chunk_words=args.max_chunk_words,
            )
            print(f"Backfilled chunk text rows: {updated}")

        positive_rows, negative_rows = get_finbert_evidence(
            db_path=db_path,
            event_id=args.event_id,
            ticker=args.ticker,
            limit=args.limit,
            model_name=args.model,
        )
        print("Top positive FinBERT excerpts:")
        for row in positive_rows:
            print(_format_evidence_row(row))
        print("Top negative FinBERT excerpts:")
        for row in negative_rows:
            print(_format_evidence_row(row))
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
