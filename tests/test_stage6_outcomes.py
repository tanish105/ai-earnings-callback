from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import pytest

from earnings_signal.db import init_db
from earnings_signal.outcomes import (
    TARGET_WINDOW,
    compute_realized_outcomes,
    inspect_realized_outcomes,
    label_from_abnormal_return,
)


def test_label_from_abnormal_return_uses_neutral_band() -> None:
    assert label_from_abnormal_return(0.006, 0.005) == "bullish"
    assert label_from_abnormal_return(-0.006, 0.005) == "bearish"
    assert label_from_abnormal_return(0.005, 0.005) == "neutral"
    assert label_from_abnormal_return(-0.005, 0.005) == "neutral"
    assert label_from_abnormal_return(0.0, 0.005) == "neutral"


def test_compute_realized_outcomes_writes_abnormal_return_label_and_parameters(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "test.duckdb"
    init_db(db_path)
    with duckdb.connect(str(db_path)) as con:
        _insert_event(con, "AAPL-2024-01-02", "AAPL", "Apple Inc.", date(2024, 1, 2))
        _insert_price_series(
            con,
            "AAPL",
            [
                (date(2024, 1, 2), 100.0),
                (date(2024, 1, 3), 101.0),
                (date(2024, 1, 4), 102.0),
                (date(2024, 1, 5), 106.0),
            ],
        )
        _insert_price_series(
            con,
            "QQQ",
            [
                (date(2024, 1, 2), 200.0),
                (date(2024, 1, 3), 201.0),
                (date(2024, 1, 4), 202.0),
                (date(2024, 1, 5), 204.0),
            ],
        )

    result = compute_realized_outcomes(db_path=db_path, label_threshold=0.005)

    assert result.events_evaluated == 1
    assert result.outcomes_written == 1
    assert result.skipped_missing_stock_prices == 0
    assert result.skipped_missing_benchmark_prices == 0

    with duckdb.connect(str(db_path)) as con:
        row = con.execute(
            """
            SELECT
                target_window,
                benchmark_ticker,
                event_price_date,
                outcome_price_date,
                stock_start_price,
                stock_end_price,
                benchmark_start_price,
                benchmark_end_price,
                stock_return,
                market_return,
                abnormal_return,
                label,
                label_threshold,
                price_provider
            FROM realized_outcomes
            WHERE event_id = 'AAPL-2024-01-02'
            """
        ).fetchone()

    assert row[0] == TARGET_WINDOW
    assert row[1] == "QQQ"
    assert row[2] == date(2024, 1, 2)
    assert row[3] == date(2024, 1, 5)
    assert row[4] == 100.0
    assert row[5] == 106.0
    assert row[6] == 200.0
    assert row[7] == 204.0
    assert row[8] == pytest.approx(0.06)
    assert row[9] == pytest.approx(0.02)
    assert row[10] == pytest.approx(0.04)
    assert row[11] == "bullish"
    assert row[12] == 0.005
    assert row[13] == "yfinance"


def test_compute_realized_outcomes_uses_next_available_trading_day_for_weekend_event(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "test.duckdb"
    init_db(db_path)
    with duckdb.connect(str(db_path)) as con:
        _insert_event(con, "MSFT-2024-01-06", "MSFT", "Microsoft", date(2024, 1, 6))
        _insert_price_series(
            con,
            "MSFT",
            [
                (date(2024, 1, 8), 100.0),
                (date(2024, 1, 9), 99.0),
                (date(2024, 1, 10), 98.0),
                (date(2024, 1, 11), 97.0),
            ],
        )
        _insert_price_series(
            con,
            "QQQ",
            [
                (date(2024, 1, 8), 100.0),
                (date(2024, 1, 9), 100.0),
                (date(2024, 1, 10), 100.0),
                (date(2024, 1, 11), 100.0),
            ],
        )

    result = compute_realized_outcomes(db_path=db_path)

    assert result.outcomes_written == 1
    rows = inspect_realized_outcomes(db_path=db_path, limit=1)
    assert rows[0].event_price_date == date(2024, 1, 8)
    assert rows[0].outcome_price_date == date(2024, 1, 11)
    assert rows[0].label == "bearish"


def test_compute_realized_outcomes_skips_events_without_matching_benchmark_dates(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "test.duckdb"
    init_db(db_path)
    with duckdb.connect(str(db_path)) as con:
        _insert_event(con, "NVDA-2024-01-02", "NVDA", "NVIDIA", date(2024, 1, 2))
        _insert_price_series(
            con,
            "NVDA",
            [
                (date(2024, 1, 2), 100.0),
                (date(2024, 1, 3), 101.0),
                (date(2024, 1, 4), 102.0),
                (date(2024, 1, 5), 103.0),
            ],
        )
        _insert_price_series(
            con,
            "QQQ",
            [
                (date(2024, 1, 2), 100.0),
                (date(2024, 1, 3), 100.0),
                (date(2024, 1, 4), 100.0),
            ],
        )

    result = compute_realized_outcomes(db_path=db_path)

    assert result.events_evaluated == 1
    assert result.outcomes_written == 0
    assert result.skipped_missing_benchmark_prices == 1


def _insert_event(
    con: duckdb.DuckDBPyConnection,
    event_id: str,
    ticker: str,
    company_name: str,
    earnings_date: date,
) -> None:
    con.execute(
        """
        INSERT INTO earnings_events (
            event_id, ticker, company_name, earnings_date, transcript_source
        )
        VALUES (?, ?, ?, ?, 'fixture')
        """,
        [event_id, ticker, company_name, earnings_date],
    )


def _insert_price_series(
    con: duckdb.DuckDBPyConnection,
    ticker: str,
    rows: list[tuple[date, float]],
) -> None:
    for price_date, price in rows:
        con.execute(
            """
            INSERT INTO price_history (
                ticker, price_date, open, high, low, close, adj_close, volume, provider
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'yfinance')
            """,
            [ticker, price_date, price, price, price, price, price, 1000],
        )
