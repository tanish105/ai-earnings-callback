# Stage 8: Backtesting and Portfolio Simulation

Stage 8 converts model signals into a simple event-driven trading simulation.

## Strategy Rules

The v1 backtest uses `signal_outputs` joined to `realized_outcomes`.

Default behavior:

- `bullish` -> long the stock for the Stage 6 event window
- `bearish` -> short the stock for the Stage 6 event window
- `neutral` -> skip the event
- each active event is equal-weighted
- overlapping positions in the same ticker are skipped by default
- transaction costs are deducted from every active trade

The default transaction cost is:

```text
10 basis points round trip
```

Trade return:

```text
long trade return = stock_return - transaction_cost
short trade return = -stock_return - transaction_cost
```

The strategy uses actual stock return for simulated P&L. Abnormal return is still reported because it tells us whether the signal captured company-specific reaction after market movement.

## Metrics

The backtest reports:

- cumulative return
- Sharpe ratio over event-return periods
- max drawdown
- win rate
- average win
- average loss
- average trade return
- turnover
- average side-adjusted abnormal return

The Sharpe ratio is computed over event periods, not daily calendar returns. It is useful for comparing versions of this project, but it should not be interpreted as a production-grade daily portfolio Sharpe.

## Comparisons

The comparison command evaluates:

- signal strategy
- random strategy
- naive long-all-events strategy
- signal strategy after removing the top winning outlier trades

The outlier stress test is important because event-driven earnings strategies can look good because of a small number of very large moves.

## CLI

```powershell
.\.venv\Scripts\earnings-signal.exe run-backtest
.\.venv\Scripts\earnings-signal.exe run-backtest --model-name logistic_regression_v1_walk_forward
.\.venv\Scripts\earnings-signal.exe run-backtest --long-only
.\.venv\Scripts\earnings-signal.exe compare-backtests --model-name logistic_regression_v1_walk_forward
```

Typical flow:

```powershell
.\.venv\Scripts\earnings-signal.exe run-walk-forward-validation --model logistic --feature-group all --write-predictions
.\.venv\Scripts\earnings-signal.exe compare-backtests --model-name logistic_regression_v1_walk_forward
```

## Current Limitations

This is a research backtest, not a production trading simulator. It does not yet model intraday entry timing, borrow availability for shorts, slippage by liquidity, portfolio cash constraints, or sector exposure limits.
