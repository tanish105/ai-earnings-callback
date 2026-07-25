from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


class WriteWorker:
    """Serializes all DuckDB write operations through a single background thread.

    DuckDB allows only one process/connection to hold a read-write handle on a database file at a
    time. Rather than coordinate locking across request-handling threads, every write-triggering
    call (submit-transcript processing, replay) is enqueued here and executed one at a time on a
    single dedicated thread - this also naturally rate-limits FinBERT inference so calls never
    overlap. GET endpoints don't go through this worker; they use their own read-only connections.
    """

    def __init__(self) -> None:
        self._queue: queue.Queue[tuple[Callable[..., Any], tuple, dict] | None] = queue.Queue()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True, name="write-worker")
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        if self._thread is None:
            return
        self._queue.put(None)
        self._thread.join(timeout=timeout)
        self._thread = None

    def enqueue(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """Fire-and-forget: queue a job for the write thread and return immediately.

        Errors are logged here as a safety net, but the pipeline functions this wraps
        (submit_transcript_text -> process_submitted_event, run_replay) already record failures into
        pipeline_status/replay_runs themselves, so callers should poll those tables rather than rely
        on this method surfacing exceptions.
        """
        self.start()
        self._queue.put((fn, args, kwargs))

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            fn, args, kwargs = item
            try:
                fn(*args, **kwargs)
            except Exception:
                logger.exception("Write-worker job failed: %s", getattr(fn, "__name__", fn))


_worker: WriteWorker | None = None


def get_write_worker() -> WriteWorker:
    global _worker
    if _worker is None:
        _worker = WriteWorker()
    return _worker
