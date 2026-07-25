from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from earnings_signal.api.routers import events, models, pipeline, replay, submit
from earnings_signal.api.write_worker import get_write_worker


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        get_write_worker().start()
        yield
        get_write_worker().stop()

    app = FastAPI(
        title="AI Earnings Callback API",
        description=(
            "Read/write API over the earnings-signal DuckDB research database. "
            "Run with a single worker process: `uvicorn earnings_signal.api.main:app --workers 1`. "
            "See docs/PRD.md Phase 4 for the DuckDB single-writer concurrency constraints this "
            "API is designed around: all writes (submissions, replay) go through one background "
            "write-worker thread; GET endpoints read via their own read-only connections."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(events.router, prefix="/events", tags=["events"])
    app.include_router(models.router, prefix="/models", tags=["models"])
    app.include_router(pipeline.router, prefix="/pipeline", tags=["pipeline"])
    app.include_router(replay.router, prefix="/replay", tags=["replay"])
    app.include_router(submit.router, prefix="/submissions", tags=["submissions"])

    @app.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
