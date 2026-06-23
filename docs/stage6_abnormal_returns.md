# Stage 6: Abnormal Return Target Construction

Stage 6 turns historical earnings events into realized outcome labels. These labels are the target variable for the signal model.

## Target Definition

The default target window is:

```text
T0 close to T+3 close
```

The implementation uses the first available trading date on or after the earnings date as T0. It then uses the third available trading row after T0 as T+3.

```text
stock_return = stock_T3_adjusted_close / stock_T0_adjusted_close - 1
market_return = QQQ_T3_adjusted_close / QQQ_T0_adjusted_close - 1
abnormal_return = stock_return - market_return
```

Adjusted close is preferred when available. If adjusted close is missing, the code falls back to close.

## Labels

The default neutral band is 50 basis points:

```text
bullish = abnormal_return > +0.005
bearish = abnormal_return < -0.005
neutral = otherwise
```

The threshold is stored with each realized outcome so backtests can be traced back to the exact target construction policy.

## Stored Fields

Outcomes are stored in `realized_outcomes` with:

- target window
- benchmark ticker
- event price date
- outcome price date
- stock start/end prices
- benchmark start/end prices
- stock return
- market return
- abnormal return
- label
- label threshold
- price provider

This makes the target auditable instead of storing only the final label.

## CLI

```powershell
.\.venv\Scripts\earnings-signal.exe compute-outcomes
.\.venv\Scripts\earnings-signal.exe compute-outcomes --benchmark QQQ --threshold 0.005 --horizon 3
.\.venv\Scripts\earnings-signal.exe inspect-outcomes --limit 10
```

Before running this on real data, make sure price history exists for both the stock tickers and the benchmark ticker over the event windows.

## Leakage Policy

Stage 6 uses future prices only to create labels after the fact. These realized outcome values must not be joined into model features. They are for training targets, validation, and backtest evaluation only.
