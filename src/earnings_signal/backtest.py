from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from earnings_signal.db import connect, init_db


DEFAULT_TRANSACTION_COST_BPS = 10.0


@dataclass(frozen=True)
class BacktestTrade:
    event_id: str
    ticker: str
    earnings_date: date
    entry_date: date
    exit_date: date
    signal: str
    side: int
    confidence: float | None
    stock_return: float
    abnormal_return: float
    transaction_cost: float
    trade_return: float
    skipped_reason: str | None = None


@dataclass(frozen=True)
class BacktestMetrics:
    trade_count: int
    skipped_count: int
    cumulative_return: float
    sharpe_ratio: float | None
    max_drawdown: float
    win_rate: float
    average_win: float | None
    average_loss: float | None
    average_trade_return: float | None
    turnover: int
    average_abnormal_return: float | None


@dataclass(frozen=True)
class BacktestResult:
    model_name: str
    strategy_name: str
    transaction_cost_bps: float
    allow_shorts: bool
    metrics: BacktestMetrics
    trades: list[BacktestTrade] = field(default_factory=list)
    period_returns: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class BacktestComparison:
    signal_strategy: BacktestResult
    random_strategy: BacktestResult
    naive_long_strategy: BacktestResult
    stress_without_top_outliers: BacktestResult


def run_signal_backtest(
    db_path: str | Path | None = None,
    model_name: str | None = None,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    allow_shorts: bool = True,
    min_confidence: float = 0.0,
    avoid_overlapping_positions: bool = True,
) -> BacktestResult:
    events = _load_backtest_events(db_path=db_path, model_name=model_name)
    trades = build_signal_trades(
        events=events,
        transaction_cost_bps=transaction_cost_bps,
        allow_shorts=allow_shorts,
        min_confidence=min_confidence,
        avoid_overlapping_positions=avoid_overlapping_positions,
    )
    return _build_result(
        trades=trades,
        model_name=model_name or "all_signal_outputs",
        strategy_name="signal_strategy",
        transaction_cost_bps=transaction_cost_bps,
        allow_shorts=allow_shorts,
    )


def compare_backtest_strategies(
    db_path: str | Path | None = None,
    model_name: str | None = None,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    allow_shorts: bool = True,
    min_confidence: float = 0.0,
    avoid_overlapping_positions: bool = True,
    random_seed: int = 42,
    stress_remove_top_n: int = 1,
) -> BacktestComparison:
    events = _load_backtest_events(db_path=db_path, model_name=model_name)
    signal_trades = build_signal_trades(
        events=events,
        transaction_cost_bps=transaction_cost_bps,
        allow_shorts=allow_shorts,
        min_confidence=min_confidence,
        avoid_overlapping_positions=avoid_overlapping_positions,
    )
    random_trades = build_random_trades(
        events=events,
        transaction_cost_bps=transaction_cost_bps,
        allow_shorts=allow_shorts,
        min_confidence=min_confidence,
        avoid_overlapping_positions=avoid_overlapping_positions,
        random_seed=random_seed,
    )
    naive_trades = build_naive_long_trades(
        events=events,
        transaction_cost_bps=transaction_cost_bps,
        avoid_overlapping_positions=avoid_overlapping_positions,
    )
    stressed_trades = remove_top_outlier_trades(signal_trades, top_n=stress_remove_top_n)

    resolved_model_name = model_name or "all_signal_outputs"
    return BacktestComparison(
        signal_strategy=_build_result(
            trades=signal_trades,
            model_name=resolved_model_name,
            strategy_name="signal_strategy",
            transaction_cost_bps=transaction_cost_bps,
            allow_shorts=allow_shorts,
        ),
        random_strategy=_build_result(
            trades=random_trades,
            model_name=resolved_model_name,
            strategy_name="random_strategy",
            transaction_cost_bps=transaction_cost_bps,
            allow_shorts=allow_shorts,
        ),
        naive_long_strategy=_build_result(
            trades=naive_trades,
            model_name=resolved_model_name,
            strategy_name="naive_long_all_events",
            transaction_cost_bps=transaction_cost_bps,
            allow_shorts=False,
        ),
        stress_without_top_outliers=_build_result(
            trades=stressed_trades,
            model_name=resolved_model_name,
            strategy_name=f"signal_strategy_without_top_{stress_remove_top_n}_outliers",
            transaction_cost_bps=transaction_cost_bps,
            allow_shorts=allow_shorts,
        ),
    )


def build_signal_trades(
    events: pd.DataFrame,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    allow_shorts: bool = True,
    min_confidence: float = 0.0,
    avoid_overlapping_positions: bool = True,
) -> list[BacktestTrade]:
    return _build_trades_from_events(
        events=events,
        signal_provider=lambda row: str(row["signal"]),
        transaction_cost_bps=transaction_cost_bps,
        allow_shorts=allow_shorts,
        min_confidence=min_confidence,
        avoid_overlapping_positions=avoid_overlapping_positions,
    )


def build_random_trades(
    events: pd.DataFrame,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    allow_shorts: bool = True,
    min_confidence: float = 0.0,
    avoid_overlapping_positions: bool = True,
    random_seed: int = 42,
) -> list[BacktestTrade]:
    rng = random.Random(random_seed)
    choices = ["bearish", "neutral", "bullish"] if allow_shorts else ["neutral", "bullish"]
    random_signals = {event_id: rng.choice(choices) for event_id in events["event_id"].tolist()}
    return _build_trades_from_events(
        events=events,
        signal_provider=lambda row: random_signals[str(row["event_id"])],
        transaction_cost_bps=transaction_cost_bps,
        allow_shorts=allow_shorts,
        min_confidence=min_confidence,
        avoid_overlapping_positions=avoid_overlapping_positions,
    )


def build_naive_long_trades(
    events: pd.DataFrame,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    avoid_overlapping_positions: bool = True,
) -> list[BacktestTrade]:
    return _build_trades_from_events(
        events=events,
        signal_provider=lambda _row: "bullish",
        transaction_cost_bps=transaction_cost_bps,
        allow_shorts=False,
        min_confidence=0.0,
        avoid_overlapping_positions=avoid_overlapping_positions,
    )


def remove_top_outlier_trades(
    trades: list[BacktestTrade],
    top_n: int = 1,
) -> list[BacktestTrade]:
    if top_n <= 0:
        return trades
    active = [trade for trade in trades if trade.skipped_reason is None]
    outlier_ids = {
        trade.event_id
        for trade in sorted(active, key=lambda trade: trade.trade_return, reverse=True)[:top_n]
    }
    return [trade for trade in trades if trade.event_id not in outlier_ids]


def format_backtest_result(result: BacktestResult) -> str:
    metrics = result.metrics
    return (
        f"{result.strategy_name} [{result.model_name}] "
        f"trades={metrics.trade_count} skipped={metrics.skipped_count} "
        f"cum_return={metrics.cumulative_return:.4f} "
        f"sharpe={_format_optional_float(metrics.sharpe_ratio)} "
        f"max_drawdown={metrics.max_drawdown:.4f} "
        f"win_rate={metrics.win_rate:.4f} "
        f"avg_trade={_format_optional_float(metrics.average_trade_return)} "
        f"avg_abnormal={_format_optional_float(metrics.average_abnormal_return)} "
        f"turnover={metrics.turnover}"
    )


def _load_backtest_events(
    db_path: str | Path | None = None,
    model_name: str | None = None,
) -> pd.DataFrame:
    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    where_model = "AND s.model_name = ?" if model_name else ""
    params = [model_name] if model_name else []
    with con:
        frame = con.execute(
            f"""
            SELECT
                s.event_id,
                s.model_name,
                s.signal,
                s.confidence,
                e.ticker,
                e.earnings_date,
                o.event_price_date,
                o.outcome_price_date,
                o.stock_return,
                o.abnormal_return
            FROM signal_outputs s
            JOIN earnings_events e USING (event_id)
            JOIN realized_outcomes o USING (event_id)
            WHERE o.stock_return IS NOT NULL
              AND o.abnormal_return IS NOT NULL
              AND o.event_price_date IS NOT NULL
              AND o.outcome_price_date IS NOT NULL
              {where_model}
            ORDER BY o.event_price_date, e.ticker, s.event_id
            """,
            params,
        ).df()
    return frame


def _build_trades_from_events(
    events: pd.DataFrame,
    signal_provider,
    transaction_cost_bps: float,
    allow_shorts: bool,
    min_confidence: float,
    avoid_overlapping_positions: bool,
) -> list[BacktestTrade]:
    if transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps must be non-negative")
    if min_confidence < 0:
        raise ValueError("min_confidence must be non-negative")

    last_exit_by_ticker: dict[str, date] = {}
    trades: list[BacktestTrade] = []
    transaction_cost = transaction_cost_bps / 10_000.0

    for _, row in events.sort_values(["event_price_date", "ticker", "event_id"]).iterrows():
        signal = signal_provider(row)
        side = _side_from_signal(signal, allow_shorts)
        confidence = _optional_float(row.get("confidence"))
        entry_date = row["event_price_date"]
        exit_date = row["outcome_price_date"]
        skipped_reason = None

        if side == 0:
            skipped_reason = "neutral_or_disabled_signal"
        elif confidence is not None and confidence < min_confidence:
            skipped_reason = "below_min_confidence"
        elif (
            avoid_overlapping_positions
            and row["ticker"] in last_exit_by_ticker
            and entry_date <= last_exit_by_ticker[row["ticker"]]
        ):
            skipped_reason = "overlapping_position"

        stock_return = float(row["stock_return"])
        abnormal_return = float(row["abnormal_return"])
        trade_return = 0.0 if skipped_reason else (side * stock_return) - transaction_cost
        if skipped_reason is None:
            last_exit_by_ticker[str(row["ticker"])] = exit_date

        trades.append(
            BacktestTrade(
                event_id=str(row["event_id"]),
                ticker=str(row["ticker"]),
                earnings_date=row["earnings_date"],
                entry_date=entry_date,
                exit_date=exit_date,
                signal=signal,
                side=side,
                confidence=confidence,
                stock_return=stock_return,
                abnormal_return=abnormal_return,
                transaction_cost=transaction_cost,
                trade_return=trade_return,
                skipped_reason=skipped_reason,
            )
        )

    return trades


def _side_from_signal(signal: str, allow_shorts: bool) -> int:
    normalized = signal.strip().lower()
    if normalized == "bullish":
        return 1
    if normalized == "bearish" and allow_shorts:
        return -1
    return 0


def _build_result(
    trades: list[BacktestTrade],
    model_name: str,
    strategy_name: str,
    transaction_cost_bps: float,
    allow_shorts: bool,
) -> BacktestResult:
    period_returns = _compute_period_returns(trades)
    return BacktestResult(
        model_name=model_name,
        strategy_name=strategy_name,
        transaction_cost_bps=transaction_cost_bps,
        allow_shorts=allow_shorts,
        metrics=_compute_metrics(trades, period_returns),
        trades=trades,
        period_returns=period_returns,
    )


def _compute_period_returns(trades: list[BacktestTrade]) -> list[dict[str, Any]]:
    active = [trade for trade in trades if trade.skipped_reason is None]
    if not active:
        return []
    frame = pd.DataFrame(
        {
            "entry_date": [trade.entry_date for trade in active],
            "trade_return": [trade.trade_return for trade in active],
        }
    )
    grouped = frame.groupby("entry_date")["trade_return"].agg(["mean", "count"]).reset_index()
    return [
        {
            "period_date": row["entry_date"],
            "period_return": float(row["mean"]),
            "trade_count": int(row["count"]),
        }
        for _, row in grouped.iterrows()
    ]


def _compute_metrics(
    trades: list[BacktestTrade],
    period_returns: list[dict[str, Any]],
) -> BacktestMetrics:
    active = [trade for trade in trades if trade.skipped_reason is None]
    skipped_count = len(trades) - len(active)
    if not active:
        return BacktestMetrics(
            trade_count=0,
            skipped_count=skipped_count,
            cumulative_return=0.0,
            sharpe_ratio=None,
            max_drawdown=0.0,
            win_rate=0.0,
            average_win=None,
            average_loss=None,
            average_trade_return=None,
            turnover=0,
            average_abnormal_return=None,
        )

    trade_returns = [trade.trade_return for trade in active]
    wins = [value for value in trade_returns if value > 0]
    losses = [value for value in trade_returns if value < 0]
    period_values = [row["period_return"] for row in period_returns]

    return BacktestMetrics(
        trade_count=len(active),
        skipped_count=skipped_count,
        cumulative_return=_cumulative_return(period_values),
        sharpe_ratio=_sharpe_ratio(period_values),
        max_drawdown=_max_drawdown(period_values),
        win_rate=len(wins) / len(active),
        average_win=_mean(wins),
        average_loss=_mean(losses),
        average_trade_return=_mean(trade_returns),
        turnover=len(active),
        average_abnormal_return=_mean([trade.side * trade.abnormal_return for trade in active]),
    )


def _cumulative_return(period_returns: list[float]) -> float:
    equity = 1.0
    for value in period_returns:
        equity *= 1.0 + value
    return equity - 1.0


def _sharpe_ratio(period_returns: list[float]) -> float | None:
    if len(period_returns) < 2:
        return None
    mean_return = _mean(period_returns)
    variance = sum((value - mean_return) ** 2 for value in period_returns) / (len(period_returns) - 1)
    std = math.sqrt(variance)
    if std == 0:
        return None
    return (mean_return / std) * math.sqrt(len(period_returns))


def _max_drawdown(period_returns: list[float]) -> float:
    equity = 1.0
    peak = 1.0
    max_drawdown = 0.0
    for value in period_returns:
        equity *= 1.0 + value
        peak = max(peak, equity)
        drawdown = (equity / peak) - 1.0
        max_drawdown = min(max_drawdown, drawdown)
    return max_drawdown


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _format_optional_float(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"
