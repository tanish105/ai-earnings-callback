from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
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


@dataclass(frozen=True)
class BatchPriceIngestionResult:
    succeeded: list[PriceIngestionResult] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)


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


def ingest_price_history_batch(
    tickers: Sequence[str],
    start: str | date,
    end: str | date,
    db_path: str | Path | None = None,
    provider: str = "yfinance",
    max_retries: int = 3,
    retry_backoff_seconds: float = 2.0,
) -> BatchPriceIngestionResult:
    succeeded: list[PriceIngestionResult] = []
    failed: dict[str, str] = {}

    for ticker in tickers:
        normalized = normalize_ticker(ticker)
        last_error: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                result = ingest_price_history(
                    normalized, start, end, db_path=db_path, provider=provider
                )
                succeeded.append(result)
                last_error = None
                break
            except Exception as exc:  # yfinance is flaky over batches: rate limits, timeouts,
                last_error = exc      # delisted/renamed tickers, transient empty responses
                logger.warning(
                    "Price ingestion failed for %s (attempt %s/%s): %s",
                    normalized,
                    attempt,
                    max_retries,
                    exc,
                )
                if attempt < max_retries:
                    time.sleep(retry_backoff_seconds * attempt)
        if last_error is not None:
            failed[normalized] = str(last_error)

    return BatchPriceIngestionResult(succeeded=succeeded, failed=failed)


def _optional_float(value: object) -> float | None:
    if pd.isna(value):
        return None
    return float(value)


def _optional_int(value: object) -> int | None:
    if pd.isna(value):
        return None
    return int(value)
