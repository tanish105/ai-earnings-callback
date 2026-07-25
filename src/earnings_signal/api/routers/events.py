from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import duckdb
from fastapi import APIRouter, Depends, HTTPException, Query

from earnings_signal.api.deps import get_connection, get_db_path
from earnings_signal.explain import (
    SignalExplanation,
    _select_primary_signal,
    build_signal_explanation,
)
from earnings_signal.finbert_sentiment import DEFAULT_FINBERT_MODEL, FinBertEvidenceRow, get_finbert_evidence
from earnings_signal.modeling import PRIMARY_SIGNAL_SUBQUERY_SQL

router = APIRouter()


@dataclass(frozen=True)
class EventSummary:
    event_id: str
    ticker: str
    company_name: str
    earnings_date: date
    has_transcript: bool
    signal: str | None
    confidence: float | None


@dataclass(frozen=True)
class EventDetail:
    event_id: str
    ticker: str
    company_name: str
    earnings_date: date
    fiscal_year: int | None
    fiscal_quarter: int | None
    transcript_source: str | None
    source_url: str | None
    has_transcript: bool
    signal: str | None
    confidence: float | None
    model_name: str | None
    abnormal_return: float | None
    outcome_label: str | None


@dataclass(frozen=True)
class EventEvidence:
    positive: list[FinBertEvidenceRow]
    negative: list[FinBertEvidenceRow]


@router.get("", response_model=list[EventSummary])
def list_events(
    ticker: str | None = Query(default=None, description="Optional ticker filter."),
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    con: duckdb.DuckDBPyConnection = Depends(get_connection),
) -> list[EventSummary]:
    rows = con.execute(
        f"""
        SELECT
            e.event_id,
            e.ticker,
            e.company_name,
            e.earnings_date,
            t.event_id IS NOT NULL AS has_transcript,
            s.signal,
            s.confidence
        FROM earnings_events e
        LEFT JOIN transcripts t USING (event_id)
        LEFT JOIN ({PRIMARY_SIGNAL_SUBQUERY_SQL}) s USING (event_id)
        WHERE (? IS NULL OR e.ticker = ?)
        ORDER BY e.earnings_date DESC, e.ticker
        LIMIT ? OFFSET ?
        """,
        [ticker, ticker, limit, offset],
    ).fetchall()

    return [
        EventSummary(
            event_id=event_id,
            ticker=ticker_value,
            company_name=company_name,
            earnings_date=earnings_date,
            has_transcript=bool(has_transcript),
            signal=signal,
            confidence=confidence,
        )
        for (
            event_id,
            ticker_value,
            company_name,
            earnings_date,
            has_transcript,
            signal,
            confidence,
        ) in rows
    ]


@router.get("/{event_id}", response_model=EventDetail)
def get_event(
    event_id: str,
    con: duckdb.DuckDBPyConnection = Depends(get_connection),
) -> EventDetail:
    row = con.execute(
        """
        SELECT
            e.event_id,
            e.ticker,
            e.company_name,
            e.earnings_date,
            e.fiscal_year,
            e.fiscal_quarter,
            e.transcript_source,
            e.source_url,
            t.event_id IS NOT NULL AS has_transcript,
            ro.abnormal_return,
            ro.label
        FROM earnings_events e
        LEFT JOIN transcripts t USING (event_id)
        LEFT JOIN realized_outcomes ro USING (event_id)
        WHERE e.event_id = ?
        """,
        [event_id],
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Unknown event_id: {event_id}")

    (
        event_id_value,
        ticker,
        company_name,
        earnings_date,
        fiscal_year,
        fiscal_quarter,
        transcript_source,
        source_url,
        has_transcript,
        abnormal_return,
        outcome_label,
    ) = row

    primary_signal = _select_primary_signal(con, event_id)
    model_name, signal, confidence = primary_signal if primary_signal else (None, None, None)

    return EventDetail(
        event_id=event_id_value,
        ticker=ticker,
        company_name=company_name,
        earnings_date=earnings_date,
        fiscal_year=fiscal_year,
        fiscal_quarter=fiscal_quarter,
        transcript_source=transcript_source,
        source_url=source_url,
        has_transcript=bool(has_transcript),
        signal=signal,
        confidence=confidence,
        model_name=model_name,
        abnormal_return=abnormal_return,
        outcome_label=outcome_label,
    )


@router.get("/{event_id}/evidence", response_model=EventEvidence)
def get_event_evidence(
    event_id: str,
    limit: int = Query(default=3, ge=1, le=20),
    db_path=Depends(get_db_path),
) -> EventEvidence:
    positive, negative = get_finbert_evidence(
        db_path=db_path,
        event_id=event_id,
        limit=limit,
        model_name=DEFAULT_FINBERT_MODEL,
    )
    if not positive and not negative:
        raise HTTPException(
            status_code=404,
            detail=f"No FinBERT evidence found for event_id: {event_id}",
        )
    return EventEvidence(positive=positive, negative=negative)


@router.get("/{event_id}/explanation", response_model=SignalExplanation)
def get_event_explanation(
    event_id: str,
    evidence_limit: int = Query(default=3, ge=1, le=10),
    db_path=Depends(get_db_path),
) -> SignalExplanation:
    try:
        return build_signal_explanation(event_id, db_path=db_path, evidence_limit=evidence_limit)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
