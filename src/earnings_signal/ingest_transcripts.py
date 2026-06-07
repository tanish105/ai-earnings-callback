from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from earnings_signal.db import connect, init_db
from earnings_signal.ids import make_event_id, normalize_ticker


REQUIRED_COLUMNS = {
    "ticker",
    "company_name",
    "earnings_date",
    "transcript_source",
    "transcript_text",
}

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TranscriptIngestionResult:
    rows_read: int
    events_upserted: int
    transcripts_upserted: int


def _clean_optional_int(value: object) -> int | None:
    if pd.isna(value) or value == "":
        return None
    return int(value)


def _clean_optional_str(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ingest_transcript_csv(csv_path: str | Path, db_path: str | Path | None = None) -> TranscriptIngestionResult:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Transcript CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        logger.error("Transcript CSV missing required columns: %s", sorted(missing))
        raise ValueError(f"Transcript CSV missing required columns: {sorted(missing)}")

    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    events_upserted = 0
    transcripts_upserted = 0

    with con:
        for _, row in df.iterrows():
            ticker = normalize_ticker(str(row["ticker"]))
            company_name = str(row["company_name"]).strip()
            earnings_date = pd.to_datetime(row["earnings_date"]).date()
            fiscal_year = _clean_optional_int(row.get("fiscal_year"))
            fiscal_quarter = _clean_optional_int(row.get("fiscal_quarter"))
            transcript_source = str(row["transcript_source"]).strip()
            transcript_text = str(row["transcript_text"]).strip()
            transcript_available_at = _clean_optional_str(row.get("transcript_available_at"))
            source_url = _clean_optional_str(row.get("source_url"))

            if not company_name:
                logger.error("Missing company_name for ticker %s", ticker)
                raise ValueError(f"Missing company_name for ticker {ticker}")
            if not transcript_source:
                logger.error("Missing transcript_source for ticker %s", ticker)
                raise ValueError(f"Missing transcript_source for ticker {ticker}")
            if len(transcript_text) < 100:
                logger.error("Transcript text is too short for %s on %s", ticker, earnings_date)
                raise ValueError(f"Transcript text is too short for {ticker} on {earnings_date}")

            event_id = make_event_id(ticker, earnings_date, fiscal_year, fiscal_quarter)

            con.execute(
                """
                INSERT OR REPLACE INTO companies (ticker, company_name, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                """,
                [ticker, company_name],
            )
            con.execute(
                """
                INSERT OR REPLACE INTO earnings_events (
                    event_id, ticker, company_name, earnings_date, fiscal_year, fiscal_quarter,
                    transcript_source, transcript_available_at, source_url, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, CAST(? AS TIMESTAMP), ?, CURRENT_TIMESTAMP)
                """,
                [
                    event_id,
                    ticker,
                    company_name,
                    earnings_date,
                    fiscal_year,
                    fiscal_quarter,
                    transcript_source,
                    transcript_available_at,
                    source_url,
                ],
            )
            events_upserted += 1

            con.execute(
                """
                INSERT OR REPLACE INTO transcripts (
                    event_id, ticker, raw_text, transcript_source, source_url, text_sha256
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    event_id,
                    ticker,
                    transcript_text,
                    transcript_source,
                    source_url,
                    _sha256_text(transcript_text),
                ],
            )
            transcripts_upserted += 1

    result = TranscriptIngestionResult(
        rows_read=len(df),
        events_upserted=events_upserted,
        transcripts_upserted=transcripts_upserted,
    )
    logger.info(
        "Transcript ingestion completed: rows=%s events=%s transcripts=%s",
        result.rows_read,
        result.events_upserted,
        result.transcripts_upserted,
    )
    return result
