from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from earnings_signal.db import connect, init_db
from earnings_signal.ids import normalize_ticker


TARGET_WINDOW = "t0_close_to_t3_close"
DEFAULT_BENCHMARK = "QQQ"
DEFAULT_LABEL_THRESHOLD = 0.005
DEFAULT_PRICE_PROVIDER = "yfinance"


@dataclass(frozen=True)
class OutcomeComputationResult:
    events_evaluated: int
    outcomes_written: int
    skipped_missing_stock_prices: int
    skipped_missing_benchmark_prices: int
    target_window: str
    benchmark_ticker: str
    label_threshold: float


@dataclass(frozen=True)
class OutcomeInspectionRow:
    ticker: str
    earnings_date: date
    event_id: str
    event_price_date: date
    outcome_price_date: date
    stock_return: float
    market_return: float
    abnormal_return: float
    label: str


def compute_realized_outcomes(
    db_path: str | Path | None = None,
    benchmark_ticker: str = DEFAULT_BENCHMARK,
    label_threshold: float = DEFAULT_LABEL_THRESHOLD,
    trading_day_horizon: int = 3,
    price_provider: str = DEFAULT_PRICE_PROVIDER,
) -> OutcomeComputationResult:
    if trading_day_horizon < 1:
        raise ValueError("trading_day_horizon must be at least 1")
    if label_threshold < 0:
        raise ValueError("label_threshold must be non-negative")

    normalized_benchmark = normalize_ticker(benchmark_ticker)
    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()

    events_evaluated = 0
    outcomes_written = 0
    skipped_missing_stock_prices = 0
    skipped_missing_benchmark_prices = 0

    with con:
        events = con.execute(
            """
            SELECT event_id, ticker, earnings_date
            FROM earnings_events
            ORDER BY earnings_date, ticker, event_id
            """
        ).fetchall()

        for event_id, ticker, earnings_date in events:
            events_evaluated += 1
            stock_window = _get_price_window(
                con=con,
                ticker=ticker,
                event_date=earnings_date,
                trading_day_horizon=trading_day_horizon,
                provider=price_provider,
            )
            if stock_window is None:
                skipped_missing_stock_prices += 1
                continue

            benchmark_window = _get_prices_for_dates(
                con=con,
                ticker=normalized_benchmark,
                start_date=stock_window.start_date,
                end_date=stock_window.end_date,
                provider=price_provider,
            )
            if benchmark_window is None:
                skipped_missing_benchmark_prices += 1
                continue

            stock_return = _simple_return(stock_window.start_price, stock_window.end_price)
            market_return = _simple_return(
                benchmark_window.start_price,
                benchmark_window.end_price,
            )
            abnormal_return = stock_return - market_return
            label = label_from_abnormal_return(abnormal_return, label_threshold)

            con.execute(
                """
                INSERT OR REPLACE INTO realized_outcomes (
                    event_id,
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
                    price_provider,
                    evaluated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                [
                    event_id,
                    TARGET_WINDOW,
                    normalized_benchmark,
                    stock_window.start_date,
                    stock_window.end_date,
                    stock_window.start_price,
                    stock_window.end_price,
                    benchmark_window.start_price,
                    benchmark_window.end_price,
                    stock_return,
                    market_return,
                    abnormal_return,
                    label,
                    label_threshold,
                    price_provider,
                ],
            )
            outcomes_written += 1

    return OutcomeComputationResult(
        events_evaluated=events_evaluated,
        outcomes_written=outcomes_written,
        skipped_missing_stock_prices=skipped_missing_stock_prices,
        skipped_missing_benchmark_prices=skipped_missing_benchmark_prices,
        target_window=TARGET_WINDOW,
        benchmark_ticker=normalized_benchmark,
        label_threshold=label_threshold,
    )


def inspect_realized_outcomes(
    db_path: str | Path | None = None,
    limit: int = 10,
) -> list[OutcomeInspectionRow]:
    con = connect(db_path) if db_path else connect()
    with con:
        rows = con.execute(
            """
            SELECT
                e.ticker,
                e.earnings_date,
                o.event_id,
                o.event_price_date,
                o.outcome_price_date,
                o.stock_return,
                o.market_return,
                o.abnormal_return,
                o.label
            FROM realized_outcomes o
            JOIN earnings_events e USING (event_id)
            ORDER BY ABS(o.abnormal_return) DESC, e.earnings_date DESC
            LIMIT ?
            """,
            [limit],
        ).fetchall()

    return [
        OutcomeInspectionRow(
            ticker=row[0],
            earnings_date=row[1],
            event_id=row[2],
            event_price_date=row[3],
            outcome_price_date=row[4],
            stock_return=row[5],
            market_return=row[6],
            abnormal_return=row[7],
            label=row[8],
        )
        for row in rows
    ]


@dataclass(frozen=True)
class _PriceWindow:
    start_date: date
    end_date: date
    start_price: float
    end_price: float


def _get_price_window(
    con,
    ticker: str,
    event_date: date,
    trading_day_horizon: int,
    provider: str,
) -> _PriceWindow | None:
    normalized = normalize_ticker(ticker)
    rows = con.execute(
        """
        SELECT price_date, COALESCE(adj_close, close) AS price
        FROM price_history
        WHERE ticker = ?
          AND provider = ?
          AND price_date >= ?
          AND COALESCE(adj_close, close) IS NOT NULL
        ORDER BY price_date
        LIMIT ?
        """,
        [normalized, provider, event_date, trading_day_horizon + 1],
    ).fetchall()
    if len(rows) <= trading_day_horizon:
        return None

    start = rows[0]
    end = rows[trading_day_horizon]
    return _PriceWindow(
        start_date=start[0],
        end_date=end[0],
        start_price=float(start[1]),
        end_price=float(end[1]),
    )


def _get_prices_for_dates(
    con,
    ticker: str,
    start_date: date,
    end_date: date,
    provider: str,
) -> _PriceWindow | None:
    normalized = normalize_ticker(ticker)
    rows = dict(
        con.execute(
            """
            SELECT price_date, COALESCE(adj_close, close) AS price
            FROM price_history
            WHERE ticker = ?
              AND provider = ?
              AND price_date IN (?, ?)
              AND COALESCE(adj_close, close) IS NOT NULL
            """,
            [normalized, provider, start_date, end_date],
        ).fetchall()
    )
    if start_date not in rows or end_date not in rows:
        return None
    return _PriceWindow(
        start_date=start_date,
        end_date=end_date,
        start_price=float(rows[start_date]),
        end_price=float(rows[end_date]),
    )


def _simple_return(start_price: float, end_price: float) -> float:
    if start_price <= 0:
        raise ValueError("start_price must be positive")
    return (end_price / start_price) - 1.0


def label_from_abnormal_return(
    abnormal_return: float,
    label_threshold: float = DEFAULT_LABEL_THRESHOLD,
) -> str:
    if abnormal_return > label_threshold:
        return "bullish"
    if abnormal_return < -label_threshold:
        return "bearish"
    return "neutral"
