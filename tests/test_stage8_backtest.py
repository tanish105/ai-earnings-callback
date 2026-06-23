from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import pytest

from earnings_signal.backtest import (
    compare_backtest_strategies,
    remove_top_outlier_trades,
    run_signal_backtest,
)
from earnings_signal.db import init_db


def test_signal_backtest_converts_signals_to_long_short_trades_with_costs(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _seed_backtest_fixture(db_path)

    result = run_signal_backtest(
        db_path=db_path,
        model_name="fixture_model",
        transaction_cost_bps=10.0,
    )

    assert result.metrics.trade_count == 3
    assert result.metrics.skipped_count == 1
    assert result.metrics.turnover == 3
    assert result.metrics.win_rate == pytest.approx(2 / 3)
    assert result.metrics.average_trade_return == pytest.approx((0.049 + 0.029 - 0.021) / 3)
    assert result.metrics.cumulative_return == pytest.approx((1.049 * 1.029 * 0.979) - 1)
    assert result.metrics.max_drawdown == pytest.approx(-0.021)


def test_backtest_can_skip_bearish_signals_for_long_only_mode(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _seed_backtest_fixture(db_path)

    result = run_signal_backtest(
        db_path=db_path,
        model_name="fixture_model",
        transaction_cost_bps=10.0,
        allow_shorts=False,
    )

    assert result.metrics.trade_count == 2
    skipped_reasons = [trade.skipped_reason for trade in result.trades if trade.skipped_reason]
    assert skipped_reasons.count("neutral_or_disabled_signal") == 2


def test_backtest_skips_overlapping_positions_in_same_ticker(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _seed_overlap_fixture(db_path)

    result = run_signal_backtest(db_path=db_path, model_name="fixture_model")

    assert result.metrics.trade_count == 1
    assert result.metrics.skipped_count == 1
    assert result.trades[1].skipped_reason == "overlapping_position"


def test_backtest_comparison_includes_random_naive_and_outlier_stress(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _seed_backtest_fixture(db_path)

    result = compare_backtest_strategies(
        db_path=db_path,
        model_name="fixture_model",
        transaction_cost_bps=10.0,
        random_seed=1,
        stress_remove_top_n=1,
    )

    assert result.signal_strategy.strategy_name == "signal_strategy"
    assert result.random_strategy.strategy_name == "random_strategy"
    assert result.naive_long_strategy.strategy_name == "naive_long_all_events"
    assert result.stress_without_top_outliers.metrics.trade_count == 2


def test_remove_top_outlier_trades_removes_best_active_trade(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _seed_backtest_fixture(db_path)
    result = run_signal_backtest(db_path=db_path, model_name="fixture_model")

    stressed = remove_top_outlier_trades(result.trades, top_n=1)

    active_returns = [trade.trade_return for trade in stressed if trade.skipped_reason is None]
    assert max(active_returns) == pytest.approx(0.029)


def _seed_backtest_fixture(db_path: Path) -> None:
    init_db(db_path)
    rows = [
        ("E1", "AAA", date(2024, 1, 1), date(2024, 1, 1), date(2024, 1, 4), "bullish", 0.9, 0.05),
        ("E2", "BBB", date(2024, 1, 2), date(2024, 1, 2), date(2024, 1, 5), "bearish", 0.8, -0.03),
        ("E3", "CCC", date(2024, 1, 3), date(2024, 1, 3), date(2024, 1, 6), "neutral", 0.5, 0.02),
        ("E4", "DDD", date(2024, 1, 4), date(2024, 1, 4), date(2024, 1, 7), "bullish", 0.7, -0.02),
    ]
    with duckdb.connect(str(db_path)) as con:
        for row in rows:
            _insert_backtest_event(con, *row)


def _seed_overlap_fixture(db_path: Path) -> None:
    init_db(db_path)
    rows = [
        ("E1", "AAA", date(2024, 1, 1), date(2024, 1, 1), date(2024, 1, 5), "bullish", 0.9, 0.05),
        ("E2", "AAA", date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 8), "bullish", 0.9, 0.03),
    ]
    with duckdb.connect(str(db_path)) as con:
        for row in rows:
            _insert_backtest_event(con, *row)


def _insert_backtest_event(
    con: duckdb.DuckDBPyConnection,
    event_id: str,
    ticker: str,
    earnings_date: date,
    entry_date: date,
    exit_date: date,
    signal: str,
    confidence: float,
    stock_return: float,
) -> None:
    con.execute(
        """
        INSERT INTO earnings_events (
            event_id, ticker, company_name, earnings_date, transcript_source
        )
        VALUES (?, ?, ?, ?, 'fixture')
        """,
        [event_id, ticker, f"{ticker} Inc.", earnings_date],
    )
    con.execute(
        """
        INSERT INTO realized_outcomes (
            event_id,
            target_window,
            event_price_date,
            outcome_price_date,
            stock_return,
            abnormal_return,
            label
        )
        VALUES (?, 'fixture_window', ?, ?, ?, ?, 'fixture')
        """,
        [event_id, entry_date, exit_date, stock_return, stock_return],
    )
    con.execute(
        """
        INSERT INTO signal_outputs (
            event_id, model_name, signal, confidence
        )
        VALUES (?, 'fixture_model', ?, ?)
        """,
        [event_id, signal, confidence],
    )
