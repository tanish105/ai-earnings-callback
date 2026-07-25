from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from earnings_signal.db import connect, init_db
from earnings_signal.finbert_sentiment import (
    DEFAULT_FINBERT_MODEL,
    PredictionFn,
    build_hf_finbert_predictor,
    compute_finbert_sentiment_features,
)
from earnings_signal.ids import make_event_id, normalize_ticker
from earnings_signal.modeling import (
    PRIMARY_SIGNAL_SUBQUERY_SQL,
    EventSignal,
    score_event_with_rule_baseline,
    score_event_with_trained_model,
)
from earnings_signal.outcomes import compute_realized_outcomes
from earnings_signal.preprocess_transcripts import quality_check_sections, segment_transcript
from earnings_signal.sentiment_baseline import compute_lm_sentiment_features
from earnings_signal.topic_keywords import compute_topic_keyword_features


logger = logging.getLogger(__name__)

_finbert_predictor_cache: PredictionFn | None = None


def _get_cached_finbert_predictor() -> PredictionFn:
    global _finbert_predictor_cache
    if _finbert_predictor_cache is None:
        _finbert_predictor_cache = build_hf_finbert_predictor(model_name=DEFAULT_FINBERT_MODEL)
    return _finbert_predictor_cache

TRAINED_MODEL_ARTIFACT_DIR = "models"
TRAINED_MODEL_NAME = "logistic_regression_v1"
TRAINED_MODEL_FEATURE_GROUP = "all"

STATUS_SUBMITTED = "submitted"
STATUS_TRANSCRIPT_AVAILABLE = "transcript_available"
STATUS_PROCESSED = "processed"
STATUS_SIGNAL_GENERATED = "signal_generated"
STATUS_WAITING_FOR_OUTCOME = "waiting_for_outcome"
STATUS_OUTCOME_EVALUATED = "outcome_evaluated"
STATUS_FAILED = "failed"


@dataclass(frozen=True)
class LiveSubmissionResult:
    event_id: str
    ticker: str
    status: str
    signal: str | None
    confidence: float | None
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class PipelineStatusRow:
    event_id: str
    ticker: str
    company_name: str
    earnings_date: date
    status: str
    last_step: str | None
    signal: str | None
    confidence: float | None
    error_message: str | None
    outcome_check_after: date | None


def submit_transcript_file(
    transcript_path: str | Path,
    ticker: str,
    company_name: str,
    earnings_date: str | date,
    db_path: str | Path | None = None,
    transcript_source: str = "user_upload",
    source_url: str | None = None,
    fiscal_year: int | None = None,
    fiscal_quarter: int | None = None,
    run_pipeline: bool = True,
) -> LiveSubmissionResult:
    path = Path(transcript_path)
    if not path.exists():
        raise FileNotFoundError(f"Transcript file not found: {path}")
    transcript_text = extract_submission_text(path)
    return submit_transcript_text(
        transcript_text=transcript_text,
        ticker=ticker,
        company_name=company_name,
        earnings_date=earnings_date,
        db_path=db_path,
        transcript_source=transcript_source,
        source_url=source_url,
        fiscal_year=fiscal_year,
        fiscal_quarter=fiscal_quarter,
        run_pipeline=run_pipeline,
    )


def extract_submission_text(path: str | Path) -> str:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return extract_pdf_text(path)
    return path.read_text(encoding="utf-8")


def extract_pdf_text(path: str | Path) -> str:
    from pypdf import PdfReader

    path = Path(path)
    reader = PdfReader(str(path))
    page_texts = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            page_texts.append(page_text.strip())

    extracted = "\n\n".join(page_texts).strip()
    if not extracted:
        raise ValueError(
            f"No extractable text found in PDF: {path}. "
            "This may be a scanned or image-only PDF."
        )
    return extracted


def submit_transcript_text(
    transcript_text: str,
    ticker: str,
    company_name: str,
    earnings_date: str | date,
    db_path: str | Path | None = None,
    transcript_source: str = "user_upload",
    source_url: str | None = None,
    fiscal_year: int | None = None,
    fiscal_quarter: int | None = None,
    run_pipeline: bool = True,
) -> LiveSubmissionResult:
    normalized_ticker = normalize_ticker(ticker)
    clean_company_name = company_name.strip()
    clean_source = transcript_source.strip()
    clean_text = transcript_text.strip()
    event_date = _parse_date(earnings_date)
    event_id = make_event_id(normalized_ticker, event_date, fiscal_year, fiscal_quarter)

    _validate_submission(
        ticker=normalized_ticker,
        company_name=clean_company_name,
        earnings_date=event_date,
        transcript_source=clean_source,
        transcript_text=clean_text,
    )

    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    with con:
        con.execute(
            """
            INSERT OR REPLACE INTO companies (ticker, company_name, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            """,
            [normalized_ticker, clean_company_name],
        )
        con.execute(
            """
            INSERT OR REPLACE INTO earnings_events (
                event_id, ticker, company_name, earnings_date, fiscal_year, fiscal_quarter,
                transcript_source, transcript_available_at, source_url, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, ?, CURRENT_TIMESTAMP)
            """,
            [
                event_id,
                normalized_ticker,
                clean_company_name,
                event_date,
                fiscal_year,
                fiscal_quarter,
                clean_source,
                source_url,
            ],
        )
        con.execute(
            """
            INSERT OR REPLACE INTO transcripts (
                event_id, ticker, raw_text, transcript_source, source_url, text_sha256
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                event_id,
                normalized_ticker,
                clean_text,
                clean_source,
                source_url,
                _sha256_text(clean_text),
            ],
        )
        _set_status(
            con,
            event_id=event_id,
            status=STATUS_SUBMITTED,
            last_step="submit_transcript",
            outcome_check_after=_default_outcome_check_after(event_date),
        )
        _log_step(con, event_id, "submit_transcript", STATUS_SUBMITTED, "User transcript saved.")
        _set_status(
            con,
            event_id=event_id,
            status=STATUS_TRANSCRIPT_AVAILABLE,
            last_step="transcript_available",
        )
        _log_step(
            con,
            event_id,
            "transcript_available",
            STATUS_TRANSCRIPT_AVAILABLE,
            "Transcript is available for processing.",
        )

    if not run_pipeline:
        return LiveSubmissionResult(
            event_id=event_id,
            ticker=normalized_ticker,
            status=STATUS_TRANSCRIPT_AVAILABLE,
            signal=None,
            confidence=None,
            warnings=(),
        )

    return process_submitted_event(event_id=event_id, db_path=db_path)


def process_submitted_event(
    event_id: str,
    db_path: str | Path | None = None,
    finbert_predictor: PredictionFn | None = None,
    trained_model_artifact_dir: str | Path = TRAINED_MODEL_ARTIFACT_DIR,
    trained_model_name: str = TRAINED_MODEL_NAME,
    trained_model_feature_group: str = TRAINED_MODEL_FEATURE_GROUP,
) -> LiveSubmissionResult:
    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    signal: EventSignal | None = None
    warnings: tuple[str, ...] = ()

    try:
        with con:
            row = con.execute(
                """
                SELECT e.ticker, t.raw_text
                FROM earnings_events e
                JOIN transcripts t USING (event_id)
                WHERE e.event_id = ?
                """,
                [event_id],
            ).fetchone()
            if row is None:
                raise ValueError(f"No submitted transcript found for event_id={event_id}")
            ticker, raw_text = row

            warnings = _preprocess_event(con, event_id, raw_text)
            _set_status(con, event_id=event_id, status=STATUS_PROCESSED, last_step="preprocess")
            _log_step(con, event_id, "preprocess", STATUS_PROCESSED, "Transcript cleaned.")

        compute_lm_sentiment_features(db_path=db_path)
        _log_pipeline_step(db_path, event_id, "lm_sentiment", STATUS_PROCESSED, "LM features written.")
        compute_topic_keyword_features(db_path=db_path)
        _log_pipeline_step(
            db_path,
            event_id,
            "topic_keywords",
            STATUS_PROCESSED,
            "Topic keyword features written.",
        )
        try:
            predictor = finbert_predictor or _get_cached_finbert_predictor()
            compute_finbert_sentiment_features(
                db_path=db_path,
                predictor=predictor,
                skip_existing=True,
            )
            _log_pipeline_step(
                db_path,
                event_id,
                "finbert_sentiment",
                STATUS_PROCESSED,
                "FinBERT features written.",
            )
        except RuntimeError as exc:
            warnings = (*warnings, f"{event_id}:finbert_unavailable:{exc}")
            _log_pipeline_step(
                db_path,
                event_id,
                "finbert_sentiment",
                STATUS_PROCESSED,
                f"FinBERT sentiment skipped: {exc}",
            )
        signal = score_event_with_rule_baseline(event_id=event_id, db_path=db_path)

        artifact_path = (
            Path(trained_model_artifact_dir)
            / f"{trained_model_name}_{trained_model_feature_group}.pkl"
        )
        if artifact_path.exists():
            try:
                score_event_with_trained_model(
                    event_id=event_id,
                    db_path=db_path,
                    artifact_dir=trained_model_artifact_dir,
                    model_name=trained_model_name,
                    feature_group=trained_model_feature_group,
                )
                _log_pipeline_step(
                    db_path,
                    event_id,
                    "trained_model_signal",
                    STATUS_PROCESSED,
                    "Trained-model signal written.",
                )
            except Exception as exc:  # secondary signal: never let it fail the submission
                warnings = (*warnings, f"{event_id}:trained_model_unavailable:{exc}")
                _log_pipeline_step(
                    db_path,
                    event_id,
                    "trained_model_signal",
                    STATUS_PROCESSED,
                    f"Trained-model signal skipped: {exc}",
                )

        con = connect(db_path) if db_path else connect()
        with con:
            _set_status(
                con,
                event_id=event_id,
                status=STATUS_SIGNAL_GENERATED,
                last_step="signal_generated",
            )
            _log_step(
                con,
                event_id,
                "signal_generated",
                STATUS_SIGNAL_GENERATED,
                f"Generated {signal.signal} signal.",
            )
            _set_status(
                con,
                event_id=event_id,
                status=STATUS_WAITING_FOR_OUTCOME,
                last_step="waiting_for_outcome",
            )
            _log_step(
                con,
                event_id,
                "waiting_for_outcome",
                STATUS_WAITING_FOR_OUTCOME,
                "Signal is pending 3-trading-day outcome evaluation.",
            )

        return LiveSubmissionResult(
            event_id=event_id,
            ticker=ticker,
            status=STATUS_WAITING_FOR_OUTCOME,
            signal=signal.signal,
            confidence=signal.confidence,
            warnings=warnings,
        )
    except Exception as exc:
        logger.exception("Live submission processing failed for %s", event_id)
        con = connect(db_path) if db_path else connect()
        with con:
            _set_status(
                con,
                event_id=event_id,
                status=STATUS_FAILED,
                last_step="failed",
                error_message=str(exc),
            )
            _log_step(con, event_id, "failed", STATUS_FAILED, str(exc))
        raise


def evaluate_pending_outcomes(
    db_path: str | Path | None = None,
    benchmark_ticker: str = "QQQ",
) -> int:
    compute_realized_outcomes(db_path=db_path, benchmark_ticker=benchmark_ticker)
    con = connect(db_path) if db_path else connect()
    updated = 0
    with con:
        rows = con.execute(
            """
            SELECT ps.event_id
            FROM pipeline_status ps
            JOIN realized_outcomes ro USING (event_id)
            WHERE ps.status = ?
              AND ro.abnormal_return IS NOT NULL
            """,
            [STATUS_WAITING_FOR_OUTCOME],
        ).fetchall()
        for (event_id,) in rows:
            _set_status(
                con,
                event_id=event_id,
                status=STATUS_OUTCOME_EVALUATED,
                last_step="outcome_evaluated",
            )
            _log_step(
                con,
                event_id,
                "outcome_evaluated",
                STATUS_OUTCOME_EVALUATED,
                "3-trading-day realized outcome is available.",
            )
            updated += 1
    return updated


def inspect_pipeline_statuses(
    db_path: str | Path | None = None,
    limit: int = 20,
) -> list[PipelineStatusRow]:
    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    with con:
        rows = con.execute(
            f"""
            SELECT
                ps.event_id,
                e.ticker,
                e.company_name,
                e.earnings_date,
                ps.status,
                ps.last_step,
                s.signal,
                s.confidence,
                ps.error_message,
                ps.outcome_check_after
            FROM pipeline_status ps
            JOIN earnings_events e USING (event_id)
            LEFT JOIN ({PRIMARY_SIGNAL_SUBQUERY_SQL}) s USING (event_id)
            ORDER BY ps.updated_at DESC
            LIMIT ?
            """,
            [limit],
        ).fetchall()

    return [_pipeline_status_row_from_row(row) for row in rows]


def get_submission_status(
    event_id: str,
    db_path: str | Path | None = None,
) -> PipelineStatusRow | None:
    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    with con:
        row = con.execute(
            f"""
            SELECT
                ps.event_id,
                e.ticker,
                e.company_name,
                e.earnings_date,
                ps.status,
                ps.last_step,
                s.signal,
                s.confidence,
                ps.error_message,
                ps.outcome_check_after
            FROM pipeline_status ps
            JOIN earnings_events e USING (event_id)
            LEFT JOIN ({PRIMARY_SIGNAL_SUBQUERY_SQL}) s USING (event_id)
            WHERE ps.event_id = ?
            """,
            [event_id],
        ).fetchone()

    return _pipeline_status_row_from_row(row) if row is not None else None


def _pipeline_status_row_from_row(row) -> PipelineStatusRow:
    return PipelineStatusRow(
        event_id=row[0],
        ticker=row[1],
        company_name=row[2],
        earnings_date=row[3],
        status=row[4],
        last_step=row[5],
        signal=row[6],
        confidence=row[7],
        error_message=row[8],
        outcome_check_after=row[9],
    )


def _preprocess_event(con, event_id: str, raw_text: str) -> tuple[str, ...]:
    sections = segment_transcript(raw_text)
    report = quality_check_sections(sections)
    con.execute("DELETE FROM transcript_sections WHERE event_id = ?", [event_id])
    for section in sections:
        quality_flags = ",".join(section.quality_flags) if section.quality_flags else None
        con.execute(
            """
            INSERT INTO transcript_sections (
                event_id, section_type, sequence, speaker, text, word_count,
                char_count, quality_flags
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                event_id,
                section.section_type,
                section.sequence,
                section.speaker,
                section.text,
                section.word_count,
                section.char_count,
                quality_flags,
            ],
        )
    return tuple(f"{event_id}:{warning}" for warning in report.warnings)


def _validate_submission(
    ticker: str,
    company_name: str,
    earnings_date: date,
    transcript_source: str,
    transcript_text: str,
) -> None:
    if not ticker:
        raise ValueError("ticker is required")
    if not company_name:
        raise ValueError("company_name is required")
    if earnings_date > datetime.now().date() + timedelta(days=370):
        raise ValueError("earnings_date is implausibly far in the future")
    if not transcript_source:
        raise ValueError("transcript_source is required")
    if len(transcript_text.split()) < 50:
        raise ValueError("transcript_text must contain at least 50 words")


def _set_status(
    con,
    event_id: str,
    status: str,
    last_step: str | None = None,
    error_message: str | None = None,
    outcome_check_after: date | None = None,
) -> None:
    con.execute(
        """
        INSERT INTO pipeline_status (
            event_id, status, last_step, error_message, outcome_check_after, updated_at
        )
        VALUES (?, ?, ?, ?, ?, now())
        ON CONFLICT (event_id) DO UPDATE SET
            status = excluded.status,
            last_step = excluded.last_step,
            error_message = excluded.error_message,
            outcome_check_after = COALESCE(excluded.outcome_check_after, pipeline_status.outcome_check_after),
            updated_at = now()
        """,
        [event_id, status, last_step, error_message, outcome_check_after],
    )


def _log_pipeline_step(
    db_path: str | Path | None,
    event_id: str,
    step_name: str,
    status: str,
    message: str | None = None,
) -> None:
    con = connect(db_path) if db_path else connect()
    with con:
        _log_step(con, event_id, step_name, status, message)


def _log_step(
    con,
    event_id: str,
    step_name: str,
    status: str,
    message: str | None = None,
) -> None:
    logger.info("Pipeline step: event_id=%s step=%s status=%s", event_id, step_name, status)
    con.execute(
        """
        INSERT INTO pipeline_step_logs (event_id, step_name, status, message)
        VALUES (?, ?, ?, ?)
        """,
        [event_id, step_name, status, message],
    )


def _parse_date(value: str | date) -> date:
    if isinstance(value, date):
        return value
    return pd.to_datetime(value).date()


def _default_outcome_check_after(earnings_date: date) -> date:
    return earnings_date + timedelta(days=7)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
