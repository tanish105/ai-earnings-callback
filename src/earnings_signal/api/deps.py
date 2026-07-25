from __future__ import annotations

from pathlib import Path
from typing import Iterator

import duckdb
from fastapi import Depends, HTTPException

from earnings_signal.config import DB_PATH


def get_db_path() -> Path:
    return DB_PATH


def get_connection(
    db_path: Path = Depends(get_db_path),
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Open a connection for a GET route's own SELECT-only queries.

    Not opened read_only=True: DuckDB requires every connection to a given file within one process
    to share the same read_only mode, and this API's write-worker thread holds a plain read-write
    connection open whenever a submission or replay is in flight - a read-only connection attempted
    concurrently from a different thread raises `ConnectionException: ... different configuration
    than existing connections` (verified directly, not assumed). Concurrency safety instead comes
    from (a) all mutations funneling through the single write-worker thread, so there is never a
    write-write conflict, and (b) this connection only ever running SELECT statements.
    """
    if not Path(db_path).exists():
        raise HTTPException(status_code=503, detail=f"Database not initialized: {db_path}")
    con = duckdb.connect(str(db_path))
    try:
        yield con
    finally:
        con.close()
