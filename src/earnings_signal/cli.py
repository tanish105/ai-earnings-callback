from __future__ import annotations

import argparse
import logging
from pathlib import Path

from earnings_signal.backtest import (
    compare_backtest_strategies,
    format_backtest_result,
    run_signal_backtest,
)
from earnings_signal.config import DB_PATH
from earnings_signal.db import init_db
from earnings_signal.explain import build_signal_explanation
from earnings_signal.finbert_sentiment import (
    backfill_finbert_chunk_text,
    compare_finbert_to_lm_baseline,
    compute_finbert_sentiment_features,
    get_finbert_evidence,
)
from earnings_signal.ingest_prices import ingest_price_history
from earnings_signal.ingest_transcripts import ingest_transcript_csv
from earnings_signal.live_pipeline import (
    evaluate_pending_outcomes,
    inspect_pipeline_statuses,
    process_submitted_event,
    submit_transcript_file,
)
from earnings_signal.modeling import (
    evaluate_rule_baseline,
    format_evaluation,
    run_ablation_study,
    run_walk_forward_validation,
    train_logistic_regression,
    train_xgboost_classifier,
)
from earnings_signal.outcomes import compute_realized_outcomes, inspect_realized_outcomes
from earnings_signal.preprocess_transcripts import preprocess_all_transcripts
from earnings_signal.replay import list_replay_candidates, run_replay
from earnings_signal.review_transcripts import run_stage2_review
from earnings_signal.sentiment_baseline import (
    compute_lm_sentiment_features,
    inspect_lm_sentiment_distribution,
)
from earnings_signal.topic_keywords import compute_topic_keyword_features, inspect_topic_features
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

    subparsers.add_parser(
        "compute-topic-keywords",
        help="Compute deterministic finance keyword/topic features.",
    )

    inspect_topics = subparsers.add_parser(
        "inspect-topic-features",
        help="Show events with the highest keyword/topic feature values.",
    )
    inspect_topics.add_argument("--topic", default="ai", help="Topic name, e.g. ai or margins.")
    inspect_topics.add_argument(
        "--section",
        default="full_transcript",
        help="Section group, e.g. full_transcript, q_and_a, management_answer.",
    )
    inspect_topics.add_argument("--metric", default="rate", help="Metric: count, rate, share.")
    inspect_topics.add_argument("--limit", type=int, default=10, help="Rows to print.")

    outcomes = subparsers.add_parser(
        "compute-outcomes",
        help="Compute 3-trading-day abnormal return labels for historical events.",
    )
    outcomes.add_argument("--benchmark", default="QQQ", help="Market benchmark ticker.")
    outcomes.add_argument(
        "--threshold",
        type=float,
        default=0.005,
        help="Neutral-band threshold. Default 0.005 means +/- 50 bps.",
    )
    outcomes.add_argument(
        "--horizon",
        type=int,
        default=3,
        help="Trading-day horizon from event close. Default: 3.",
    )
    outcomes.add_argument("--provider", default="yfinance", help="Price data provider name.")

    inspect_outcomes = subparsers.add_parser(
        "inspect-outcomes",
        help="Show computed abnormal return outcomes with largest absolute moves.",
    )
    inspect_outcomes.add_argument("--limit", type=int, default=10, help="Rows to print.")

    train_model = subparsers.add_parser(
        "train-signal-model",
        help="Train and evaluate a Stage 7 signal model with chronological split.",
    )
    train_model.add_argument(
        "--model",
        choices=["rule", "logistic", "xgboost"],
        default="logistic",
        help="Model type to train or evaluate.",
    )
    train_model.add_argument(
        "--feature-group",
        choices=["lm", "finbert", "topics", "lm_finbert", "all"],
        default="all",
        help="Feature family used for training.",
    )
    train_model.add_argument(
        "--train-fraction",
        type=float,
        default=0.7,
        help="Chronological fraction used for training.",
    )
    train_model.add_argument(
        "--write-predictions",
        action="store_true",
        help="Write test-set predictions to signal_outputs.",
    )
    train_model.add_argument(
        "--artifact-dir",
        default=None,
        help="Optional directory for trained model pickle and metadata JSON.",
    )

    ablation = subparsers.add_parser(
        "run-ablation-study",
        help="Compare LM, FinBERT, topic, combined, and all feature groups.",
    )
    ablation.add_argument(
        "--model",
        choices=["rule", "logistic", "xgboost"],
        default="logistic",
        help="Model type to use for the ablation.",
    )
    ablation.add_argument(
        "--train-fraction",
        type=float,
        default=0.7,
        help="Chronological fraction used for training.",
    )

    walk_forward = subparsers.add_parser(
        "run-walk-forward-validation",
        help="Run fixed-event walk-forward validation for a Stage 7 signal model.",
    )
    walk_forward.add_argument(
        "--model",
        choices=["rule", "logistic", "xgboost"],
        default="logistic",
        help="Model type to validate.",
    )
    walk_forward.add_argument(
        "--feature-group",
        choices=["lm", "finbert", "topics", "lm_finbert", "all"],
        default="all",
        help="Feature family used for validation.",
    )
    walk_forward.add_argument(
        "--min-train-events",
        type=int,
        default=75,
        help="Initial number of chronological events used for training.",
    )
    walk_forward.add_argument(
        "--step-size",
        type=int,
        default=20,
        help="Number of future events predicted before expanding the training window.",
    )
    walk_forward.add_argument(
        "--write-predictions",
        action="store_true",
        help="Write all walk-forward predictions to signal_outputs.",
    )

    backtest = subparsers.add_parser(
        "run-backtest",
        help="Run an equal-weight event-driven portfolio backtest from signal_outputs.",
    )
    backtest.add_argument(
        "--model-name",
        default=None,
        help="Optional signal_outputs.model_name filter. Defaults to all current signal outputs.",
    )
    backtest.add_argument(
        "--transaction-cost-bps",
        type=float,
        default=10.0,
        help="Round-trip transaction cost per trade in basis points.",
    )
    backtest.add_argument(
        "--long-only",
        action="store_true",
        help="Skip bearish signals instead of shorting them.",
    )
    backtest.add_argument(
        "--min-confidence",
        type=float,
        default=0.0,
        help="Skip signals below this confidence value.",
    )
    backtest.add_argument(
        "--allow-overlap",
        action="store_true",
        help="Allow overlapping positions in the same ticker.",
    )

    compare_backtest = subparsers.add_parser(
        "compare-backtests",
        help="Compare signal strategy against random, naive long, and outlier-stressed variants.",
    )
    compare_backtest.add_argument("--model-name", default=None, help="Optional model name filter.")
    compare_backtest.add_argument(
        "--transaction-cost-bps",
        type=float,
        default=10.0,
        help="Round-trip transaction cost per trade in basis points.",
    )
    compare_backtest.add_argument(
        "--long-only",
        action="store_true",
        help="Skip bearish signals instead of shorting them.",
    )
    compare_backtest.add_argument("--min-confidence", type=float, default=0.0)
    compare_backtest.add_argument("--allow-overlap", action="store_true")
    compare_backtest.add_argument("--random-seed", type=int, default=42)
    compare_backtest.add_argument("--stress-remove-top-n", type=int, default=1)

    submit_live = subparsers.add_parser(
        "submit-transcript",
        help="Submit a user-provided earnings transcript and optionally run the live pipeline.",
    )
    submit_live.add_argument(
        "input_file",
        nargs="?",
        help="Path to transcript/report file. Supports .txt and text-based .pdf files.",
    )
    submit_live.add_argument("--ticker", required=True, help="Ticker symbol.")
    submit_live.add_argument("--company-name", "--company", required=True, help="Company name.")
    submit_live.add_argument(
        "--earnings-date",
        "--date",
        required=True,
        help="Earnings date, YYYY-MM-DD.",
    )
    submit_live.add_argument(
        "--transcript-file",
        "--file",
        default=None,
        help="Path to transcript/report file. Supports .txt and text-based .pdf files.",
    )
    submit_live.add_argument(
        "--transcript-source",
        "--source",
        default="user_upload",
        help="Source label for the submitted transcript.",
    )
    submit_live.add_argument(
        "--source-url",
        "--url",
        default=None,
        help="Optional transcript source URL.",
    )
    submit_live.add_argument("--fiscal-year", type=int, default=None)
    submit_live.add_argument("--fiscal-quarter", type=int, default=None)
    submit_live.add_argument(
        "--no-run-pipeline",
        action="store_true",
        help="Only save the submission; do not process it immediately.",
    )

    process_live = subparsers.add_parser(
        "process-submission",
        help="Run the live processing pipeline for an already submitted event.",
    )
    process_live.add_argument("--event-id", required=True)

    inspect_live = subparsers.add_parser(
        "inspect-submissions",
        help="Show submitted transcript pipeline statuses.",
    )
    inspect_live.add_argument("--limit", type=int, default=20)

    pending_outcomes = subparsers.add_parser(
        "evaluate-pending-outcomes",
        help="Try to evaluate pending submitted signals once price data is available.",
    )
    pending_outcomes.add_argument("--benchmark", default="QQQ")

    replay_list = subparsers.add_parser(
        "list-replay-events",
        help="List historical transcript events that can be replayed.",
    )
    replay_list.add_argument("--ticker", default=None, help="Optional ticker filter.")
    replay_list.add_argument("--limit", type=int, default=20)

    replay = subparsers.add_parser(
        "run-replay",
        help="Replay a historical earnings event through the live pipeline.",
    )
    replay_group = replay.add_mutually_exclusive_group(required=True)
    replay_group.add_argument("--event-id", help="Historical source event_id to replay.")
    replay_group.add_argument("--ticker", help="Ticker to replay; requires --earnings-date.")
    replay.add_argument("--earnings-date", "--date", default=None, help="Earnings date, YYYY-MM-DD.")
    replay.add_argument(
        "--delay-seconds",
        type=float,
        default=0.0,
        help="Optional delay between printed replay steps for demo pacing.",
    )

    explain = subparsers.add_parser(
        "explain-event",
        help="Show a plain-language, evidence-backed explanation for a scored event.",
    )
    explain.add_argument("--event-id", required=True, help="Earnings event_id to explain.")
    explain.add_argument("--evidence-limit", type=int, default=3, help="Excerpts per reason card.")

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
    elif args.command == "compute-topic-keywords":
        result = compute_topic_keyword_features(db_path=db_path)
        print(
            "Computed topic keyword features: "
            f"events={result.events_scored}, features={result.features_written}, "
            f"keyword_hits={result.hits_written}"
        )
    elif args.command == "inspect-topic-features":
        rows = inspect_topic_features(
            db_path=db_path,
            topic=args.topic,
            section_group=args.section,
            metric=args.metric,
            limit=args.limit,
        )
        print(f"Top events for {args.section}.{args.topic}.{args.metric}:")
        for row in rows:
            print(
                f"{row.ticker} {row.earnings_date} {row.feature_value:.6f} "
                f"{row.event_id}"
            )
    elif args.command == "compute-outcomes":
        result = compute_realized_outcomes(
            db_path=db_path,
            benchmark_ticker=args.benchmark,
            label_threshold=args.threshold,
            trading_day_horizon=args.horizon,
            price_provider=args.provider,
        )
        print(
            "Computed realized outcomes: "
            f"events={result.events_evaluated}, outcomes={result.outcomes_written}, "
            f"missing_stock_prices={result.skipped_missing_stock_prices}, "
            f"missing_benchmark_prices={result.skipped_missing_benchmark_prices}, "
            f"window={result.target_window}, benchmark={result.benchmark_ticker}, "
            f"threshold={result.label_threshold}"
        )
    elif args.command == "inspect-outcomes":
        rows = inspect_realized_outcomes(db_path=db_path, limit=args.limit)
        print("Largest realized abnormal returns:")
        for row in rows:
            print(
                f"{row.ticker} {row.earnings_date} "
                f"{row.event_price_date}->{row.outcome_price_date} "
                f"stock={row.stock_return:.6f} market={row.market_return:.6f} "
                f"abnormal={row.abnormal_return:.6f} label={row.label} "
                f"{row.event_id}"
            )
    elif args.command == "train-signal-model":
        if args.model == "rule":
            evaluation = evaluate_rule_baseline(
                db_path=db_path,
                feature_group=args.feature_group,
                train_fraction=args.train_fraction,
                write_predictions=args.write_predictions,
            )
        elif args.model == "logistic":
            evaluation = train_logistic_regression(
                db_path=db_path,
                feature_group=args.feature_group,
                train_fraction=args.train_fraction,
                write_predictions=args.write_predictions,
                artifact_dir=args.artifact_dir,
            )
        elif args.model == "xgboost":
            evaluation = train_xgboost_classifier(
                db_path=db_path,
                feature_group=args.feature_group,
                train_fraction=args.train_fraction,
                write_predictions=args.write_predictions,
                artifact_dir=args.artifact_dir,
            )
        else:
            raise ValueError(f"Unknown model: {args.model}")
        print(format_evaluation(evaluation))
        if evaluation.average_abnormal_return_by_signal:
            print(f"Average abnormal return by signal: {evaluation.average_abnormal_return_by_signal}")
        if evaluation.confusion_matrix:
            print(f"Confusion matrix: {evaluation.confusion_matrix}")
    elif args.command == "run-ablation-study":
        result = run_ablation_study(
            db_path=db_path,
            model_type=args.model,
            train_fraction=args.train_fraction,
        )
        print(f"Ablation study model={args.model}:")
        for evaluation in result.evaluations:
            print(format_evaluation(evaluation))
    elif args.command == "run-walk-forward-validation":
        result = run_walk_forward_validation(
            db_path=db_path,
            model_type=args.model,
            feature_group=args.feature_group,
            min_train_events=args.min_train_events,
            step_size=args.step_size,
            write_predictions=args.write_predictions,
        )
        print(
            "Walk-forward validation: "
            f"model={args.model}, feature_group={args.feature_group}, "
            f"min_train_events={result.min_train_events}, step_size={result.step_size}, "
            f"folds={result.fold_count}"
        )
        print(format_evaluation(result.evaluation))
        for fold_index, evaluation in enumerate(result.fold_evaluations, start=1):
            print(f"Fold {fold_index}: {format_evaluation(evaluation)}")
    elif args.command == "run-backtest":
        result = run_signal_backtest(
            db_path=db_path,
            model_name=args.model_name,
            transaction_cost_bps=args.transaction_cost_bps,
            allow_shorts=not args.long_only,
            min_confidence=args.min_confidence,
            avoid_overlapping_positions=not args.allow_overlap,
        )
        print(format_backtest_result(result))
    elif args.command == "compare-backtests":
        result = compare_backtest_strategies(
            db_path=db_path,
            model_name=args.model_name,
            transaction_cost_bps=args.transaction_cost_bps,
            allow_shorts=not args.long_only,
            min_confidence=args.min_confidence,
            avoid_overlapping_positions=not args.allow_overlap,
            random_seed=args.random_seed,
            stress_remove_top_n=args.stress_remove_top_n,
        )
        print(format_backtest_result(result.signal_strategy))
        print(format_backtest_result(result.random_strategy))
        print(format_backtest_result(result.naive_long_strategy))
        print(format_backtest_result(result.stress_without_top_outliers))
    elif args.command == "submit-transcript":
        transcript_file = args.transcript_file or args.input_file
        if not transcript_file:
            raise SystemExit(
                "submit-transcript requires a file path. Example: "
                "earnings-signal submit-transcript data/raw/demo.pdf --ticker GOOGL "
                '--company "Alphabet Inc." --date 2026-04-29'
            )
        result = submit_transcript_file(
            transcript_path=transcript_file,
            ticker=args.ticker,
            company_name=args.company_name,
            earnings_date=args.earnings_date,
            db_path=db_path,
            transcript_source=args.transcript_source,
            source_url=args.source_url,
            fiscal_year=args.fiscal_year,
            fiscal_quarter=args.fiscal_quarter,
            run_pipeline=not args.no_run_pipeline,
        )
        print(
            "Submitted transcript: "
            f"event_id={result.event_id}, ticker={result.ticker}, status={result.status}, "
            f"signal={result.signal}, confidence={result.confidence}, "
            f"warnings={len(result.warnings)}"
        )
        for warning in result.warnings:
            print(f"WARNING {warning}")
    elif args.command == "process-submission":
        result = process_submitted_event(event_id=args.event_id, db_path=db_path)
        print(
            "Processed submission: "
            f"event_id={result.event_id}, ticker={result.ticker}, status={result.status}, "
            f"signal={result.signal}, confidence={result.confidence}, "
            f"warnings={len(result.warnings)}"
        )
        for warning in result.warnings:
            print(f"WARNING {warning}")
    elif args.command == "inspect-submissions":
        rows = inspect_pipeline_statuses(db_path=db_path, limit=args.limit)
        print("Submitted transcript statuses:")
        for row in rows:
            print(
                f"{row.ticker} {row.earnings_date} status={row.status} "
                f"last_step={row.last_step} signal={row.signal} "
                f"confidence={row.confidence} outcome_check_after={row.outcome_check_after} "
                f"{row.event_id}"
            )
            if row.error_message:
                print(f"ERROR {row.error_message}")
    elif args.command == "evaluate-pending-outcomes":
        updated = evaluate_pending_outcomes(db_path=db_path, benchmark_ticker=args.benchmark)
        print(f"Pending outcomes evaluated: {updated}")
    elif args.command == "list-replay-events":
        rows = list_replay_candidates(db_path=db_path, ticker=args.ticker, limit=args.limit)
        print("Replayable events:")
        for row in rows:
            print(
                f"{row.ticker} {row.earnings_date} "
                f"outcome={row.has_outcome} transcript={row.has_transcript} "
                f"{row.event_id} {row.company_name}"
            )
    elif args.command == "run-replay":
        if args.ticker and not args.earnings_date:
            raise SystemExit("run-replay with --ticker requires --earnings-date/--date")

        def print_step(step) -> None:
            print(f"REPLAY {step.step_name}: {step.message}")

        result = run_replay(
            db_path=db_path,
            event_id=args.event_id,
            ticker=args.ticker,
            earnings_date=args.earnings_date,
            delay_seconds=args.delay_seconds,
            progress_callback=print_step,
        )
        print(
            "Replay completed: "
            f"run_id={result.replay_run_id}, source_event_id={result.source_event_id}, "
            f"replay_event_id={result.replay_event_id}, ticker={result.ticker}, "
            f"earnings_date={result.earnings_date}, signal={result.signal}, "
            f"confidence={result.confidence}, abnormal_return={result.abnormal_return}, "
            f"outcome_label={result.outcome_label}"
        )
    elif args.command == "explain-event":
        explanation = build_signal_explanation(
            args.event_id,
            db_path=db_path,
            evidence_limit=args.evidence_limit,
        )
        print(
            f"{explanation.ticker} {explanation.company_name} {explanation.earnings_date} "
            f"signal={explanation.signal} confidence={explanation.confidence_label} "
            f"({explanation.data_maturity_label})"
        )
        print("Top reasons:")
        for reason in explanation.top_reasons:
            keywords = ", ".join(reason.matched_keywords) or "no direct keyword match"
            print(
                f"  [{reason.theme}] {reason.direction} ({reason.strength}): "
                f"{reason.plain_language} (keywords: {keywords})"
            )
            for excerpt in reason.evidence_excerpts:
                print(f"      {excerpt.section_type} [{excerpt.sentiment_label}]: {excerpt.text}")
        if explanation.tone_shift_notes:
            print("Tone notes:")
            for note in explanation.tone_shift_notes:
                print(f"  - {note}")
        print(f"LM word counts: {explanation.lm_word_counts}")
        print(explanation.disclaimer)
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
