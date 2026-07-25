from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, Query

from earnings_signal.api.deps import get_db_path
from earnings_signal.live_pipeline import PipelineStatusRow, inspect_pipeline_statuses

router = APIRouter()


@router.get("/status", response_model=list[PipelineStatusRow])
def get_pipeline_status(
    limit: int = Query(default=20, ge=1, le=200),
    db_path=Depends(get_db_path),
) -> list[PipelineStatusRow]:
    if not Path(db_path).exists():
        return []
    return inspect_pipeline_statuses(db_path=db_path, limit=limit)
