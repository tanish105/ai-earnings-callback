from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from earnings_signal.api.deps import get_db_path
from earnings_signal.api.write_worker import WriteWorker, get_write_worker
from earnings_signal.ids import make_event_id, normalize_ticker
from earnings_signal.live_pipeline import (
    PipelineStatusRow,
    _validate_submission,
    get_submission_status,
    submit_transcript_text,
)

router = APIRouter()


class SubmissionRequest(BaseModel):
    ticker: str
    company_name: str
    earnings_date: date
    transcript_text: str = Field(min_length=1)
    transcript_source: str = "user_upload"
    source_url: str | None = None
    fiscal_year: int | None = None
    fiscal_quarter: int | None = None


@dataclass(frozen=True)
class SubmissionAccepted:
    event_id: str
    status: str = "accepted"


@router.post("", response_model=SubmissionAccepted, status_code=202)
def create_submission(
    payload: SubmissionRequest,
    db_path=Depends(get_db_path),
    worker: WriteWorker = Depends(get_write_worker),
) -> SubmissionAccepted:
    normalized_ticker = normalize_ticker(payload.ticker)
    clean_company_name = payload.company_name.strip()
    clean_source = payload.transcript_source.strip()
    clean_text = payload.transcript_text.strip()

    # Pure validation, no DB access - runs synchronously so bad input gets an immediate 400 instead
    # of a 202 whose failure only shows up later when polling status. All actual DB work stays on
    # the write-worker thread per the single-writer constraint.
    try:
        _validate_submission(
            ticker=normalized_ticker,
            company_name=clean_company_name,
            earnings_date=payload.earnings_date,
            transcript_source=clean_source,
            transcript_text=clean_text,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    event_id = make_event_id(
        normalized_ticker,
        payload.earnings_date,
        payload.fiscal_year,
        payload.fiscal_quarter,
    )

    worker.enqueue(
        submit_transcript_text,
        transcript_text=payload.transcript_text,
        ticker=payload.ticker,
        company_name=payload.company_name,
        earnings_date=payload.earnings_date,
        db_path=db_path,
        transcript_source=payload.transcript_source,
        source_url=payload.source_url,
        fiscal_year=payload.fiscal_year,
        fiscal_quarter=payload.fiscal_quarter,
    )

    return SubmissionAccepted(event_id=event_id)


@router.get("/{event_id}/status", response_model=PipelineStatusRow)
def get_submission_status_route(event_id: str, db_path=Depends(get_db_path)) -> PipelineStatusRow:
    if not Path(db_path).exists():
        raise HTTPException(status_code=404, detail=f"Unknown event_id: {event_id}")
    row = get_submission_status(event_id, db_path=db_path)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Unknown event_id: {event_id}")
    return row
