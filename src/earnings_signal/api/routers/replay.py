from __future__ import annotations

import dataclasses
import json
import queue as queue_module

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

from earnings_signal.api.deps import get_db_path
from earnings_signal.api.write_worker import WriteWorker, get_write_worker
from earnings_signal.replay import ReplayCandidate, ReplayProgressStep, list_replay_candidates, run_replay

router = APIRouter()

_SENTINEL = object()


@router.get("/candidates", response_model=list[ReplayCandidate])
def get_replay_candidates(
    ticker: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=200),
    db_path=Depends(get_db_path),
) -> list[ReplayCandidate]:
    return list_replay_candidates(db_path=db_path, ticker=ticker, limit=limit)


@router.get("/stream")
def stream_replay(
    event_id: str | None = Query(default=None, description="Historical source event_id to replay."),
    ticker: str | None = Query(default=None, description="Ticker; requires earnings_date."),
    earnings_date: str | None = Query(default=None, description="Earnings date, YYYY-MM-DD."),
    delay_seconds: float = Query(default=0.0, ge=0.0, le=10.0),
    db_path=Depends(get_db_path),
    worker: WriteWorker = Depends(get_write_worker),
) -> StreamingResponse:
    if not event_id and not (ticker and earnings_date):
        raise HTTPException(
            status_code=400,
            detail="Provide either event_id or both ticker and earnings_date",
        )

    step_queue: queue_module.Queue = queue_module.Queue()

    def progress_callback(step: ReplayProgressStep) -> None:
        step_queue.put(("step", step))

    def run_job() -> None:
        try:
            result = run_replay(
                db_path=db_path,
                event_id=event_id,
                ticker=ticker,
                earnings_date=earnings_date,
                delay_seconds=delay_seconds,
                progress_callback=progress_callback,
            )
            step_queue.put(("done", result))
        except Exception as exc:
            # The HTTP response has already started streaming by the time a replay can fail, so
            # this surfaces as an `error` SSE event rather than an HTTP error status.
            step_queue.put(("error", str(exc)))
        finally:
            step_queue.put((_SENTINEL, None))

    worker.enqueue(run_job)

    def event_stream():
        while True:
            kind, payload = step_queue.get()
            if kind is _SENTINEL:
                break
            if kind == "error":
                yield f"event: error\ndata: {json.dumps({'detail': payload})}\n\n"
            else:
                data = json.dumps(dataclasses.asdict(payload), default=str)
                yield f"event: {kind}\ndata: {data}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
