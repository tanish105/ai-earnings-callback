from __future__ import annotations

import time
from pathlib import Path

import duckdb

from earnings_signal.config import DB_PATH, ensure_data_dirs

# Multiple connections to the same file, even across threads within one process, are fine once
# open - verified directly - but opening a *new* connection can transiently collide with another
# connection that is mid-open/mid-DDL at that exact instant, especially under concurrent load (this
# surfaced once the API's write-worker thread introduced a real concurrent writer; see
# docs/PRD.md Phase 4 for what was tried and ruled out). A short bounded retry clears it.
_CONNECT_RETRY_ATTEMPTS = 8
_CONNECT_RETRY_DELAY_SECONDS = 0.05


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS companies (
    ticker VARCHAR PRIMARY KEY,
    company_name VARCHAR NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS earnings_events (
    event_id VARCHAR PRIMARY KEY,
    ticker VARCHAR NOT NULL,
    company_name VARCHAR NOT NULL,
    earnings_date DATE NOT NULL,
    fiscal_year INTEGER,
    fiscal_quarter INTEGER,
    transcript_source VARCHAR,
    transcript_available_at TIMESTAMP,
    source_url VARCHAR,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS transcripts (
    event_id VARCHAR PRIMARY KEY,
    ticker VARCHAR NOT NULL,
    raw_text VARCHAR NOT NULL,
    transcript_source VARCHAR NOT NULL,
    source_url VARCHAR,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    text_sha256 VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS transcript_sections (
    event_id VARCHAR NOT NULL,
    section_type VARCHAR NOT NULL,
    sequence INTEGER NOT NULL,
    speaker VARCHAR,
    text VARCHAR NOT NULL,
    word_count INTEGER NOT NULL,
    char_count INTEGER NOT NULL,
    quality_flags VARCHAR,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (event_id, section_type, sequence)
);

CREATE TABLE IF NOT EXISTS price_history (
    ticker VARCHAR NOT NULL,
    price_date DATE NOT NULL,
    open DOUBLE,
    high DOUBLE,
    low DOUBLE,
    close DOUBLE,
    adj_close DOUBLE,
    volume BIGINT,
    provider VARCHAR NOT NULL,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (ticker, price_date, provider)
);

CREATE TABLE IF NOT EXISTS model_features (
    event_id VARCHAR NOT NULL,
    feature_set VARCHAR NOT NULL,
    feature_name VARCHAR NOT NULL,
    feature_value DOUBLE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (event_id, feature_set, feature_name)
);

CREATE TABLE IF NOT EXISTS finbert_chunk_scores (
    event_id VARCHAR NOT NULL,
    section_type VARCHAR NOT NULL,
    section_sequence INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    model_name VARCHAR NOT NULL,
    positive_score DOUBLE NOT NULL,
    negative_score DOUBLE NOT NULL,
    neutral_score DOUBLE NOT NULL,
    sentiment_score DOUBLE NOT NULL,
    word_count INTEGER NOT NULL,
    chunk_text VARCHAR,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (event_id, section_type, section_sequence, chunk_index, model_name)
);

CREATE TABLE IF NOT EXISTS keyword_topic_hits (
    event_id VARCHAR NOT NULL,
    section_group VARCHAR NOT NULL,
    topic VARCHAR NOT NULL,
    keyword VARCHAR NOT NULL,
    keyword_count INTEGER NOT NULL,
    keyword_rate DOUBLE NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (event_id, section_group, topic, keyword)
);

CREATE TABLE IF NOT EXISTS signal_outputs (
    event_id VARCHAR NOT NULL,
    model_name VARCHAR NOT NULL,
    signal VARCHAR NOT NULL,
    confidence DOUBLE,
    generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (event_id, model_name)
);

CREATE TABLE IF NOT EXISTS realized_outcomes (
    event_id VARCHAR PRIMARY KEY,
    target_window VARCHAR NOT NULL,
    benchmark_ticker VARCHAR,
    event_price_date DATE,
    outcome_price_date DATE,
    stock_start_price DOUBLE,
    stock_end_price DOUBLE,
    benchmark_start_price DOUBLE,
    benchmark_end_price DOUBLE,
    stock_return DOUBLE,
    market_return DOUBLE,
    abnormal_return DOUBLE,
    label VARCHAR,
    label_threshold DOUBLE,
    price_provider VARCHAR,
    evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS pipeline_status (
    event_id VARCHAR PRIMARY KEY,
    status VARCHAR NOT NULL,
    last_step VARCHAR,
    error_message VARCHAR,
    submitted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    outcome_check_after DATE
);

CREATE TABLE IF NOT EXISTS pipeline_step_logs (
    event_id VARCHAR NOT NULL,
    step_name VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    message VARCHAR,
    logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS replay_runs (
    replay_run_id VARCHAR PRIMARY KEY,
    source_event_id VARCHAR NOT NULL,
    replay_event_id VARCHAR NOT NULL,
    ticker VARCHAR NOT NULL,
    earnings_date DATE NOT NULL,
    status VARCHAR NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP
);
"""


def connect(db_path: str | Path = DB_PATH, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    ensure_data_dirs()
    last_exc: duckdb.IOException | None = None
    for attempt in range(_CONNECT_RETRY_ATTEMPTS):
        try:
            return duckdb.connect(str(db_path), read_only=read_only)
        except duckdb.IOException as exc:
            last_exc = exc
            if attempt < _CONNECT_RETRY_ATTEMPTS - 1:
                time.sleep(_CONNECT_RETRY_DELAY_SECONDS)
    assert last_exc is not None
    raise last_exc


def init_db(db_path: str | Path = DB_PATH) -> None:
    with connect(db_path) as con:
        con.execute(SCHEMA_SQL)
        _apply_migrations(con)


def _apply_migrations(con: duckdb.DuckDBPyConnection) -> None:
    columns = {
        row[1]
        for row in con.execute("PRAGMA table_info('finbert_chunk_scores')").fetchall()
    }
    if "chunk_text" not in columns:
        con.execute("ALTER TABLE finbert_chunk_scores ADD COLUMN chunk_text VARCHAR")

    outcome_columns = {
        row[1]
        for row in con.execute("PRAGMA table_info('realized_outcomes')").fetchall()
    }
    migrations = {
        "benchmark_ticker": "ALTER TABLE realized_outcomes ADD COLUMN benchmark_ticker VARCHAR",
        "event_price_date": "ALTER TABLE realized_outcomes ADD COLUMN event_price_date DATE",
        "outcome_price_date": "ALTER TABLE realized_outcomes ADD COLUMN outcome_price_date DATE",
        "stock_start_price": "ALTER TABLE realized_outcomes ADD COLUMN stock_start_price DOUBLE",
        "stock_end_price": "ALTER TABLE realized_outcomes ADD COLUMN stock_end_price DOUBLE",
        "benchmark_start_price": "ALTER TABLE realized_outcomes ADD COLUMN benchmark_start_price DOUBLE",
        "benchmark_end_price": "ALTER TABLE realized_outcomes ADD COLUMN benchmark_end_price DOUBLE",
        "label_threshold": "ALTER TABLE realized_outcomes ADD COLUMN label_threshold DOUBLE",
        "price_provider": "ALTER TABLE realized_outcomes ADD COLUMN price_provider VARCHAR",
    }
    for column, statement in migrations.items():
        if column not in outcome_columns:
            con.execute(statement)

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS pipeline_status (
            event_id VARCHAR PRIMARY KEY,
            status VARCHAR NOT NULL,
            last_step VARCHAR,
            error_message VARCHAR,
            submitted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            outcome_check_after DATE
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS pipeline_step_logs (
            event_id VARCHAR NOT NULL,
            step_name VARCHAR NOT NULL,
            status VARCHAR NOT NULL,
            message VARCHAR,
            logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS replay_runs (
            replay_run_id VARCHAR PRIMARY KEY,
            source_event_id VARCHAR NOT NULL,
            replay_event_id VARCHAR NOT NULL,
            ticker VARCHAR NOT NULL,
            earnings_date DATE NOT NULL,
            status VARCHAR NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            completed_at TIMESTAMP
        )
        """
    )

    signal_outputs_pk_columns = [
        row[1]
        for row in con.execute("PRAGMA table_info('signal_outputs')").fetchall()
        if row[5] > 0
    ]
    if signal_outputs_pk_columns == ["event_id"]:
        con.execute("ALTER TABLE signal_outputs RENAME TO signal_outputs_old")
        con.execute(
            """
            CREATE TABLE signal_outputs (
                event_id VARCHAR NOT NULL,
                model_name VARCHAR NOT NULL,
                signal VARCHAR NOT NULL,
                confidence DOUBLE,
                generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (event_id, model_name)
            )
            """
        )
        con.execute(
            """
            INSERT INTO signal_outputs (event_id, model_name, signal, confidence, generated_at)
            SELECT event_id, model_name, signal, confidence, generated_at FROM signal_outputs_old
            """
        )
        con.execute("DROP TABLE signal_outputs_old")
