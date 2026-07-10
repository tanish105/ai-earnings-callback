from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable

import pandas as pd

from earnings_signal.db import connect, init_db
from earnings_signal.ids import normalize_ticker
from earnings_signal.live_pipeline import (
    STATUS_OUTCOME_EVALUATED,
    STATUS_SUBMITTED,
    STATUS_TRANSCRIPT_AVAILABLE,
    _log_step,
    _set_status,
    process_submitted_event,
)


REPLAY_MODEL_PREFIX = "REPLAY"


@dataclass(frozen=True)
class ReplayProgressStep:
    step_name: str
    status: str
    message: str


@dataclass(frozen=True)
class ReplayResult:
    replay_run_id: str
    source_event_id: str
    replay_event_id: str
    ticker: str
    earnings_date: date
    signal: str | None
    confidence: float | None
    abnormal_return: float | None
    outcome_label: str | None
    progress: list[ReplayProgressStep] = field(default_factory=list)


@dataclass(frozen=True)
class ReplayCandidate:
    event_id: str
    ticker: str
    company_name: str
    earnings_date: date
    has_outcome: bool
    has_transcript: bool


def list_replay_candidates(
    db_path: str | Path | None = None,
    ticker: str | None = None,
    limit: int = 20,
) -> list[ReplayCandidate]:
    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    params: list[object] = []
    ticker_filter = ""
    if ticker:
        ticker_filter = "AND e.ticker = ?"
        params.append(normalize_ticker(ticker))
    params.append(limit)

    with con:
        rows = con.execute(
            f"""
            SELECT
                e.event_id,
                e.ticker,
                e.company_name,
                e.earnings_date,
                ro.event_id IS NOT NULL AS has_outcome,
                t.event_id IS NOT NULL AS has_transcript
            FROM earnings_events e
            LEFT JOIN realized_outcomes ro USING (event_id)
            LEFT JOIN transcripts t USING (event_id)
            WHERE t.event_id IS NOT NULL
              {ticker_filter}
            ORDER BY e.earnings_date DESC, e.ticker
            LIMIT ?
            """,
            params,
        ).fetchall()

    return [
        ReplayCandidate(
            event_id=row[0],
            ticker=row[1],
            company_name=row[2],
            earnings_date=row[3],
            has_outcome=bool(row[4]),
            has_transcript=bool(row[5]),
        )
        for row in rows
    ]


def run_replay(
    db_path: str | Path | None = None,
    event_id: str | None = None,
    ticker: str | None = None,
    earnings_date: str | date | None = None,
    delay_seconds: float = 0.0,
    progress_callback: Callable[[ReplayProgressStep], None] | None = None,
) -> ReplayResult:
    if not event_id and not (ticker and earnings_date):
        raise ValueError("Provide either event_id or both ticker and earnings_date")

    init_db(db_path) if db_path else init_db()
    source = _resolve_source_event(db_path, event_id, ticker, earnings_date)
    replay_run_id = f"replay-{uuid.uuid4().hex[:12]}"
    replay_event_id = f"{REPLAY_MODEL_PREFIX}-{replay_run_id}-{source['event_id']}"
    progress: list[ReplayProgressStep] = []

    def emit(step_name: str, status: str, message: str) -> None:
        step = ReplayProgressStep(step_name=step_name, status=status, message=message)
        progress.append(step)
        if progress_callback:
            progress_callback(step)
        if delay_seconds > 0:
            time.sleep(delay_seconds)

    _create_replay_event(db_path, source, replay_run_id, replay_event_id)
    emit("event_detected", "replay", f"Replay selected {source['ticker']} {source['earnings_date']}.")
    emit("transcript_ingested", "replay", "Historical transcript copied into replay event.")

    submission = process_submitted_event(event_id=replay_event_id, db_path=db_path)
    emit("transcript_cleaned", "replay", "Transcript cleaned and segmented.")
    emit("sentiment_scored", "replay", "Financial sentiment features computed.")
    emit("topics_extracted", "replay", "Keyword topic features computed.")
    emit(
        "signal_generated",
        "replay",
        f"Generated {submission.signal} signal with confidence {submission.confidence:.4f}.",
    )

    abnormal_return, outcome_label = _reveal_replay_outcome(
        db_path=db_path,
        source_event_id=source["event_id"],
        replay_event_id=replay_event_id,
    )
    if abnormal_return is None:
        emit("outcome_revealed", "replay", "No realized outcome is available for this event yet.")
    else:
        emit(
            "outcome_revealed",
            "replay",
            f"Realized abnormal return was {abnormal_return:.4f}; label={outcome_label}.",
        )

    _complete_replay_run(db_path, replay_run_id, "completed")
    return ReplayResult(
        replay_run_id=replay_run_id,
        source_event_id=source["event_id"],
        replay_event_id=replay_event_id,
        ticker=source["ticker"],
        earnings_date=source["earnings_date"],
        signal=submission.signal,
        confidence=submission.confidence,
        abnormal_return=abnormal_return,
        outcome_label=outcome_label,
        progress=progress,
    )


def _resolve_source_event(
    db_path: str | Path | None,
    event_id: str | None,
    ticker: str | None,
    earnings_date: str | date | None,
) -> dict[str, object]:
    con = connect(db_path) if db_path else connect()
    with con:
        if event_id:
            row = con.execute(
                """
                SELECT e.event_id, e.ticker, e.company_name, e.earnings_date, t.raw_text,
                       e.fiscal_year, e.fiscal_quarter, e.transcript_source, e.source_url
                FROM earnings_events e
                JOIN transcripts t USING (event_id)
                WHERE e.event_id = ?
                """,
                [event_id],
            ).fetchone()
        else:
            row = con.execute(
                """
                SELECT e.event_id, e.ticker, e.company_name, e.earnings_date, t.raw_text,
                       e.fiscal_year, e.fiscal_quarter, e.transcript_source, e.source_url
                FROM earnings_events e
                JOIN transcripts t USING (event_id)
                WHERE e.ticker = ? AND e.earnings_date = ?
                ORDER BY e.event_id
                LIMIT 1
                """,
                [normalize_ticker(ticker or ""), _parse_date(earnings_date)],
            ).fetchone()

    if row is None:
        raise ValueError("No replayable event found with matching transcript")
    return {
        "event_id": row[0],
        "ticker": row[1],
        "company_name": row[2],
        "earnings_date": row[3],
        "raw_text": row[4],
        "fiscal_year": row[5],
        "fiscal_quarter": row[6],
        "transcript_source": row[7],
        "source_url": row[8],
    }


def _create_replay_event(
    db_path: str | Path | None,
    source: dict[str, object],
    replay_run_id: str,
    replay_event_id: str,
) -> None:
    con = connect(db_path) if db_path else connect()
    with con:
        con.execute(
            """
            INSERT OR REPLACE INTO earnings_events (
                event_id, ticker, company_name, earnings_date, fiscal_year, fiscal_quarter,
                transcript_source, transcript_available_at, source_url, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, ?, CURRENT_TIMESTAMP)
            """,
            [
                replay_event_id,
                source["ticker"],
                source["company_name"],
                source["earnings_date"],
                source["fiscal_year"],
                source["fiscal_quarter"],
                f"replay:{source['transcript_source'] or 'historical'}",
                source["source_url"],
            ],
        )
        con.execute(
            """
            INSERT OR REPLACE INTO transcripts (
                event_id, ticker, raw_text, transcript_source, source_url, text_sha256
            )
            SELECT ?, ticker, raw_text, ?, source_url, text_sha256
            FROM transcripts
            WHERE event_id = ?
            """,
            [replay_event_id, "replay", source["event_id"]],
        )
        con.execute(
            """
            INSERT OR REPLACE INTO model_features (
                event_id, feature_set, feature_name, feature_value
            )
            SELECT ?, feature_set, feature_name, feature_value
            FROM model_features
            WHERE event_id = ? AND feature_set = 'finbert_v1'
            """,
            [replay_event_id, source["event_id"]],
        )
        con.execute(
            """
            INSERT OR REPLACE INTO finbert_chunk_scores (
                event_id, section_type, section_sequence, chunk_index, model_name,
                positive_score, negative_score, neutral_score, sentiment_score, word_count,
                chunk_text
            )
            SELECT ?, section_type, section_sequence, chunk_index, model_name,
                positive_score, negative_score, neutral_score, sentiment_score, word_count,
                chunk_text
            FROM finbert_chunk_scores
            WHERE event_id = ?
            """,
            [replay_event_id, source["event_id"]],
        )
        _set_status(
            con,
            event_id=replay_event_id,
            status=STATUS_SUBMITTED,
            last_step="replay_event_detected",
            outcome_check_after=source["earnings_date"],
        )
        _log_step(
            con,
            replay_event_id,
            "replay_event_detected",
            "replay",
            f"Replay copied from source event {source['event_id']}.",
        )
        _set_status(
            con,
            event_id=replay_event_id,
            status=STATUS_TRANSCRIPT_AVAILABLE,
            last_step="replay_transcript_ingested",
        )
        _log_step(
            con,
            replay_event_id,
            "replay_transcript_ingested",
            "replay",
            "Historical transcript copied for replay mode.",
        )
        con.execute(
            """
            INSERT OR REPLACE INTO replay_runs (
                replay_run_id, source_event_id, replay_event_id, ticker, earnings_date, status
            )
            VALUES (?, ?, ?, ?, ?, 'running')
            """,
            [
                replay_run_id,
                source["event_id"],
                replay_event_id,
                source["ticker"],
                source["earnings_date"],
            ],
        )


def _reveal_replay_outcome(
    db_path: str | Path | None,
    source_event_id: str,
    replay_event_id: str,
) -> tuple[float | None, str | None]:
    con = connect(db_path) if db_path else connect()
    with con:
        row = con.execute(
            """
            SELECT
                target_window,
                benchmark_ticker,
                event_price_date,
                outcome_price_date,
                stock_start_price,
                stock_end_price,
                benchmark_start_price,
                benchmark_end_price,
                stock_return,
                market_return,
                abnormal_return,
                label,
                label_threshold,
                price_provider
            FROM realized_outcomes
            WHERE event_id = ?
            """,
            [source_event_id],
        ).fetchone()
        if row is None:
            return None, None
        con.execute(
            """
            INSERT OR REPLACE INTO realized_outcomes (
                event_id,
                target_window,
                benchmark_ticker,
                event_price_date,
                outcome_price_date,
                stock_start_price,
                stock_end_price,
                benchmark_start_price,
                benchmark_end_price,
                stock_return,
                market_return,
                abnormal_return,
                label,
                label_threshold,
                price_provider,
                evaluated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """,
            [replay_event_id, *row],
        )
        _set_status(
            con,
            event_id=replay_event_id,
            status=STATUS_OUTCOME_EVALUATED,
            last_step="replay_outcome_revealed",
        )
        _log_step(
            con,
            replay_event_id,
            "replay_outcome_revealed",
            "replay",
            f"Copied realized outcome from source event {source_event_id}.",
        )
        return float(row[10]), row[11]


def _complete_replay_run(
    db_path: str | Path | None,
    replay_run_id: str,
    status: str,
) -> None:
    con = connect(db_path) if db_path else connect()
    with con:
        con.execute(
            """
            UPDATE replay_runs
            SET status = ?, completed_at = CURRENT_TIMESTAMP
            WHERE replay_run_id = ?
            """,
            [status, replay_run_id],
        )


def _parse_date(value: str | date | None) -> date:
    if isinstance(value, date):
        return value
    return pd.to_datetime(value).date()
