from __future__ import annotations

from pathlib import Path

import duckdb

from earnings_signal.config import DB_PATH, ensure_data_dirs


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

CREATE TABLE IF NOT EXISTS signal_outputs (
    event_id VARCHAR PRIMARY KEY,
    model_name VARCHAR NOT NULL,
    signal VARCHAR NOT NULL,
    confidence DOUBLE,
    generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS realized_outcomes (
    event_id VARCHAR PRIMARY KEY,
    target_window VARCHAR NOT NULL,
    stock_return DOUBLE,
    market_return DOUBLE,
    abnormal_return DOUBLE,
    label VARCHAR,
    evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


def connect(db_path: str | Path = DB_PATH) -> duckdb.DuckDBPyConnection:
    ensure_data_dirs()
    return duckdb.connect(str(db_path))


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
