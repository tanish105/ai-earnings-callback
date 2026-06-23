# Stage 7: Signal Model and Validation

Stage 7 converts event-level transcript features into bullish, bearish, or neutral signals.

## V1 Modeling Choices

The first version uses classification:

```text
bearish / neutral / bullish
```

The target labels come from Stage 6 abnormal returns. Regression against the raw abnormal return can be added later, but classification is easier to explain in the MVP product and maps directly to the final user-facing signal.

## Feature Groups

The ablation study compares:

- `lm`: Loughran-McDonald dictionary features only
- `finbert`: FinBERT sentiment features only
- `topics`: deterministic keyword topic features only
- `lm_finbert`: dictionary + FinBERT features
- `all`: dictionary + FinBERT + topic features

Feature columns are built by pivoting `model_features` into one row per event and prefixing each feature with its feature set.

## Models

Stage 7 v1 supports:

- `rule`: deterministic baseline using finance sentiment and topic sentiment features
- `logistic`: logistic regression with median imputation, standard scaling, and balanced class weights
- `xgboost`: XGBoost multiclass classifier, available through the optional `tree` dependency

The rule baseline is intentionally simple. Its job is to be a sanity check: the ML model should beat it before we trust the ML model.

## Validation

The first validation method is chronological split:

```text
older events -> train
newer events -> test
```

This avoids the biggest problem with random splits in financial data: training on future language and market regimes while testing on earlier events.

Walk-forward validation uses a fixed-event expanding window:

```text
Train on first 75 events
Predict next 20 events

Train on first 95 events
Predict next 20 events

Train on first 115 events
Predict next 20 events
...
```

The first implementation uses:

- minimum training events: `75`
- step size: `20`
- retraining style: fixed number of events

This is simpler than quarterly retraining and does not require every calendar quarter to have enough events. Quarterly retraining can be added later once the dataset is larger and the fiscal-quarter metadata is more complete.

## Metrics

Each model reports:

- accuracy / directional hit rate
- macro precision
- macro recall
- macro F1
- information coefficient
- average abnormal return by predicted signal bucket
- confusion matrix

Information coefficient is computed as the rank correlation between model signal score and realized abnormal return. It answers whether stronger bullish scores tended to line up with stronger future abnormal returns.

## CLI

```powershell
.\.venv\Scripts\earnings-signal.exe train-signal-model --model rule --feature-group all
.\.venv\Scripts\earnings-signal.exe train-signal-model --model logistic --feature-group all --write-predictions
.\.venv\Scripts\earnings-signal.exe train-signal-model --model xgboost --feature-group all
.\.venv\Scripts\earnings-signal.exe run-ablation-study --model logistic
.\.venv\Scripts\earnings-signal.exe run-walk-forward-validation --model logistic --feature-group all
```

To save model artifacts:

```powershell
.\.venv\Scripts\earnings-signal.exe train-signal-model --model logistic --feature-group all --artifact-dir data/model_artifacts
```

`data/` is ignored by git, so large or generated model artifacts stay out of the repository.
