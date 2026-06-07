from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

from earnings_signal.db import connect, init_db
from earnings_signal.ids import normalize_ticker

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PriceIngestionResult:
    ticker: str
    rows_upserted: int
    start: str
    end: str
    provider: str = "yfinance"


def fetch_price_history(ticker: str, start: str | date, end: str | date) -> pd.DataFrame:
    normalized = normalize_ticker(ticker)
    data = yf.Ticker(normalized).history(
        start=str(start),
        end=str(end),
        interval="1d",
        auto_adjust=False,
        actions=False,
        raise_errors=True,
    )
    if data.empty:
        logger.error("No price data returned for %s from %s to %s", normalized, start, end)
        raise ValueError(f"No price data returned for {normalized} from {start} to {end}")

    data = data.reset_index()
    data.columns = [str(col).lower().replace(" ", "_") for col in data.columns]
    if "date" not in data.columns:
        logger.error("Price data for %s did not include a date column", normalized)
        raise ValueError(f"Price data for {normalized} did not include a date column")
    return data


def ingest_price_history(
    ticker: str,
    start: str | date,
    end: str | date,
    db_path: str | Path | None = None,
    provider: str = "yfinance",
) -> PriceIngestionResult:
    normalized = normalize_ticker(ticker)
    prices = fetch_price_history(normalized, start, end)

    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    rows_upserted = 0

    with con:
        for _, row in prices.iterrows():
            price_date = pd.to_datetime(row["date"]).date()
            con.execute(
                """
                INSERT OR REPLACE INTO price_history (
                    ticker, price_date, open, high, low, close, adj_close, volume, provider
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    normalized,
                    price_date,
                    _optional_float(row.get("open")),
                    _optional_float(row.get("high")),
                    _optional_float(row.get("low")),
                    _optional_float(row.get("close")),
                    _optional_float(row.get("adj_close")),
                    _optional_int(row.get("volume")),
                    provider,
                ],
            )
            rows_upserted += 1

    result = PriceIngestionResult(
        ticker=normalized,
        rows_upserted=rows_upserted,
        start=str(start),
        end=str(end),
        provider=provider,
    )
    logger.info(
        "Price ingestion completed: ticker=%s rows=%s start=%s end=%s provider=%s",
        result.ticker,
        result.rows_upserted,
        result.start,
        result.end,
        result.provider,
    )
    return result


def _optional_float(value: object) -> float | None:
    if pd.isna(value):
        return None
    return float(value)


def _optional_int(value: object) -> int | None:
    if pd.isna(value):
        return None
    return int(value)
