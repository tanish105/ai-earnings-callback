# Methodology Notes

## Raw Return vs. Abnormal Return

Raw return answers: did the stock go up or down?

Abnormal return answers: did the stock outperform or underperform the market over the same period?

For this project, abnormal return is the core target because the signal should explain company-specific reaction, not just broad market movement.

V1 formula:

```text
abnormal_return = stock_return_T0_to_T3 - QQQ_return_T0_to_T3
```

## Event Window

The default event window is:

```text
T0 close to T+3 close
```

This means the system measures price reaction from the close on the earnings-call/report date to the close three trading days later.

Stage 6 should validate whether this window should remain the default or be compared against alternatives such as T+1 and T+5.

## Label Policy

V1 default:

- bullish: abnormal return greater than +50 basis points
- bearish: abnormal return less than -50 basis points
- neutral: abnormal return between -50 and +50 basis points

The neutral band prevents tiny noisy moves from being treated as meaningful directional outcomes.

## Leakage Rules

The model must not use information that would not have been available when the signal was generated.

Examples of leakage to avoid:

- using future prices as input features,
- using post-event analyst commentary,
- randomly splitting events across time,
- tuning thresholds on the final test period,
- using revised historical data without documenting it.

## Validation Policy

The default validation method is chronological walk-forward validation.

Random train/test splits are not acceptable for the main result because they can leak market regimes and future language patterns into training.

## Bias Risks

Important risks to track throughout the project:

- survivorship bias from using today's index constituents,
- transcript availability bias,
- look-ahead bias,
- outlier-driven backtest results,
- transaction cost assumptions,
- overfitting with too many engineered features.
