from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from earnings_signal.db import connect, init_db


LABELS = ("bearish", "neutral", "bullish")
SIGNAL_VALUES = {"bearish": -1.0, "neutral": 0.0, "bullish": 1.0}
FEATURE_GROUPS = {
    "lm": ("lm_dictionary_v1",),
    "finbert": ("finbert_v1",),
    "topics": ("keyword_topics_v1",),
    "lm_finbert": ("lm_dictionary_v1", "finbert_v1"),
    "all": ("lm_dictionary_v1", "finbert_v1", "keyword_topics_v1"),
}


@dataclass(frozen=True)
class ModelingDataset:
    frame: pd.DataFrame
    feature_columns: list[str]


@dataclass(frozen=True)
class SplitDataset:
    train: pd.DataFrame
    test: pd.DataFrame


@dataclass(frozen=True)
class ModelEvaluation:
    model_name: str
    feature_group: str
    train_event_count: int
    test_event_count: int
    feature_count: int
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    information_coefficient: float | None
    average_abnormal_return_by_signal: dict[str, float]
    confusion_matrix: dict[str, dict[str, int]]
    predictions: list[dict[str, Any]] = field(default_factory=list)
    skipped_reason: str | None = None


@dataclass(frozen=True)
class AblationStudyResult:
    evaluations: list[ModelEvaluation]


@dataclass(frozen=True)
class WalkForwardResult:
    model_name: str
    feature_group: str
    min_train_events: int
    step_size: int
    fold_count: int
    evaluation: ModelEvaluation
    fold_evaluations: list[ModelEvaluation]


@dataclass(frozen=True)
class EventSignal:
    event_id: str
    model_name: str
    signal: str
    confidence: float
    score: float
    feature_coverage: float = 1.0


@dataclass(frozen=True)
class ModelArtifact:
    model_name: str
    feature_group: str
    feature_columns: list[str]
    pipeline: Any
    metrics: dict[str, Any]


def load_modeling_dataset(
    db_path: str | Path | None = None,
    feature_sets: tuple[str, ...] = FEATURE_GROUPS["all"],
) -> ModelingDataset:
    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    with con:
        events = con.execute(
            """
            SELECT
                e.event_id,
                e.ticker,
                e.earnings_date,
                o.label,
                o.abnormal_return
            FROM earnings_events e
            JOIN realized_outcomes o USING (event_id)
            WHERE o.label IS NOT NULL
              AND o.abnormal_return IS NOT NULL
            ORDER BY e.earnings_date, e.ticker, e.event_id
            """
        ).df()
        placeholders = ", ".join("?" for _ in feature_sets)
        features = con.execute(
            f"""
            SELECT
                event_id,
                feature_set || ':' || feature_name AS feature_name,
                feature_value
            FROM model_features
            WHERE feature_set IN ({placeholders})
              AND feature_value IS NOT NULL
            """,
            list(feature_sets),
        ).df()

    if events.empty:
        return ModelingDataset(frame=events, feature_columns=[])
    if features.empty:
        frame = events.copy()
        return ModelingDataset(frame=frame, feature_columns=[])

    feature_matrix = features.pivot_table(
        index="event_id",
        columns="feature_name",
        values="feature_value",
        aggfunc="mean",
    ).reset_index()
    frame = events.merge(feature_matrix, on="event_id", how="inner")
    feature_columns = [
        column
        for column in frame.columns
        if column not in {"event_id", "ticker", "earnings_date", "label", "abnormal_return"}
    ]
    frame = frame.sort_values(["earnings_date", "ticker", "event_id"]).reset_index(drop=True)
    return ModelingDataset(frame=frame, feature_columns=feature_columns)


def chronological_split(
    dataset: ModelingDataset,
    train_fraction: float = 0.7,
    min_train_events: int = 3,
    min_test_events: int = 1,
) -> SplitDataset:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    row_count = len(dataset.frame)
    if row_count < min_train_events + min_test_events:
        raise ValueError(
            f"Need at least {min_train_events + min_test_events} labeled events, found {row_count}"
        )

    split_index = int(row_count * train_fraction)
    split_index = max(min_train_events, min(split_index, row_count - min_test_events))
    return SplitDataset(
        train=dataset.frame.iloc[:split_index].copy(),
        test=dataset.frame.iloc[split_index:].copy(),
    )


def walk_forward_splits(
    dataset: ModelingDataset,
    min_train_events: int = 75,
    step_size: int = 20,
) -> list[SplitDataset]:
    if min_train_events < 2:
        raise ValueError("min_train_events must be at least 2")
    if step_size < 1:
        raise ValueError("step_size must be at least 1")
    row_count = len(dataset.frame)
    if row_count <= min_train_events:
        raise ValueError(
            f"Need more than {min_train_events} labeled events for walk-forward validation, "
            f"found {row_count}"
        )

    splits = []
    train_end = min_train_events
    while train_end < row_count:
        test_end = min(train_end + step_size, row_count)
        splits.append(
            SplitDataset(
                train=dataset.frame.iloc[:train_end].copy(),
                test=dataset.frame.iloc[train_end:test_end].copy(),
            )
        )
        train_end = test_end
    return splits


def evaluate_rule_baseline(
    db_path: str | Path | None = None,
    feature_group: str = "all",
    train_fraction: float = 0.7,
    decision_threshold: float = 0.05,
    write_predictions: bool = False,
) -> ModelEvaluation:
    dataset = load_modeling_dataset(
        db_path=db_path,
        feature_sets=_feature_sets_for_group(feature_group),
    )
    split = chronological_split(dataset, train_fraction=train_fraction)
    if not dataset.feature_columns:
        return _skipped_evaluation(
            model_name="rule_baseline_v1",
            feature_group=feature_group,
            reason="No model features are available for selected feature group.",
        )

    predictions = []
    for _, row in split.test.iterrows():
        score = _rule_score(row)
        signal = _label_from_score(score, decision_threshold)
        predictions.append(_prediction_record(row, signal, min(abs(score), 1.0), score))

    evaluation = _evaluate_predictions(
        model_name="rule_baseline_v1",
        feature_group=feature_group,
        train=split.train,
        test=split.test,
        feature_count=len(dataset.feature_columns),
        predictions=predictions,
    )
    if write_predictions:
        write_signal_outputs(db_path, evaluation)
    return evaluation


def train_logistic_regression(
    db_path: str | Path | None = None,
    feature_group: str = "all",
    train_fraction: float = 0.7,
    write_predictions: bool = False,
    artifact_dir: str | Path | None = None,
) -> ModelEvaluation:
    dataset = load_modeling_dataset(
        db_path=db_path,
        feature_sets=_feature_sets_for_group(feature_group),
    )
    split = chronological_split(dataset, train_fraction=train_fraction)
    evaluation = _evaluate_model_on_split(
        dataset=dataset,
        split=split,
        model_type="logistic",
        feature_group=feature_group,
        model_name="logistic_regression_v1",
    )
    if write_predictions:
        write_signal_outputs(db_path, evaluation)
    if artifact_dir:
        if not evaluation.skipped_reason:
            model = _fit_logistic_model(dataset, split)
            save_model_artifact(model, dataset.feature_columns, evaluation, artifact_dir)
    return evaluation


def train_xgboost_classifier(
    db_path: str | Path | None = None,
    feature_group: str = "all",
    train_fraction: float = 0.7,
    write_predictions: bool = False,
    artifact_dir: str | Path | None = None,
) -> ModelEvaluation:
    try:
        __import__("xgboost")
    except ImportError:
        return _skipped_evaluation(
            model_name="xgboost_classifier_v1",
            feature_group=feature_group,
            reason='XGBoost is not installed. Install with: pip install -e ".[tree]"',
        )

    dataset = load_modeling_dataset(
        db_path=db_path,
        feature_sets=_feature_sets_for_group(feature_group),
    )
    split = chronological_split(dataset, train_fraction=train_fraction)
    evaluation = _evaluate_model_on_split(
        dataset=dataset,
        split=split,
        model_type="xgboost",
        feature_group=feature_group,
        model_name="xgboost_classifier_v1",
    )
    if write_predictions:
        write_signal_outputs(db_path, evaluation)
    if artifact_dir:
        if not evaluation.skipped_reason:
            model = _fit_xgboost_model(dataset, split)
            save_model_artifact(model, dataset.feature_columns, evaluation, artifact_dir)
    return evaluation


def run_ablation_study(
    db_path: str | Path | None = None,
    model_type: str = "logistic",
    train_fraction: float = 0.7,
) -> AblationStudyResult:
    evaluations = []
    for feature_group in ("lm", "finbert", "topics", "lm_finbert", "all"):
        if model_type == "rule":
            evaluation = evaluate_rule_baseline(
                db_path=db_path,
                feature_group=feature_group,
                train_fraction=train_fraction,
            )
        elif model_type == "logistic":
            evaluation = train_logistic_regression(
                db_path=db_path,
                feature_group=feature_group,
                train_fraction=train_fraction,
            )
        elif model_type == "xgboost":
            evaluation = train_xgboost_classifier(
                db_path=db_path,
                feature_group=feature_group,
                train_fraction=train_fraction,
            )
        else:
            raise ValueError("model_type must be one of: rule, logistic, xgboost")
        evaluations.append(evaluation)
    return AblationStudyResult(evaluations=evaluations)


def run_walk_forward_validation(
    db_path: str | Path | None = None,
    model_type: str = "logistic",
    feature_group: str = "all",
    min_train_events: int = 75,
    step_size: int = 20,
    write_predictions: bool = False,
) -> WalkForwardResult:
    dataset = load_modeling_dataset(
        db_path=db_path,
        feature_sets=_feature_sets_for_group(feature_group),
    )
    splits = walk_forward_splits(
        dataset,
        min_train_events=min_train_events,
        step_size=step_size,
    )
    fold_evaluations = []
    all_predictions: list[dict[str, Any]] = []
    feature_count = len(dataset.feature_columns)
    model_name = _model_name_for_type(model_type)

    for fold_index, split in enumerate(splits, start=1):
        evaluation = _evaluate_model_on_split(
            dataset=dataset,
            split=split,
            model_type=model_type,
            feature_group=feature_group,
            model_name=f"{model_name}_fold_{fold_index}",
        )
        fold_evaluations.append(evaluation)
        if not evaluation.skipped_reason:
            all_predictions.extend(evaluation.predictions)

    if all_predictions:
        combined_evaluation = _evaluate_predictions(
            model_name=f"{model_name}_walk_forward",
            feature_group=feature_group,
            train=dataset.frame.iloc[:min_train_events],
            test=dataset.frame.iloc[min_train_events:],
            feature_count=feature_count,
            predictions=all_predictions,
        )
    else:
        combined_evaluation = _skipped_evaluation(
            model_name=f"{model_name}_walk_forward",
            feature_group=feature_group,
            reason="All walk-forward folds were skipped.",
        )

    if write_predictions:
        write_signal_outputs(db_path, combined_evaluation)

    return WalkForwardResult(
        model_name=combined_evaluation.model_name,
        feature_group=feature_group,
        min_train_events=min_train_events,
        step_size=step_size,
        fold_count=len(fold_evaluations),
        evaluation=combined_evaluation,
        fold_evaluations=fold_evaluations,
    )


# `signal_outputs` can hold multiple rows per event_id now (PK is (event_id, model_name)) since a
# live-submitted event may have both a rule-baseline and a trained-model signal. Any query that joins
# earnings_events/pipeline_status to signal_outputs on event_id alone will fan out one row per model
# once both exist - this subquery picks a single "primary" row per event (rule baseline preferred,
# matching the Phase 1 "rule stays primary" decision; otherwise the most recently generated).
PRIMARY_SIGNAL_SUBQUERY_SQL = """
    SELECT event_id, model_name, signal, confidence
    FROM (
        SELECT event_id, model_name, signal, confidence,
               ROW_NUMBER() OVER (
                   PARTITION BY event_id
                   ORDER BY CASE WHEN model_name LIKE '%rule%' THEN 0 ELSE 1 END, generated_at DESC
               ) AS rn
        FROM signal_outputs
    )
    WHERE rn = 1
"""


def write_signal_outputs(
    db_path: str | Path | None,
    evaluation: ModelEvaluation,
) -> int:
    if evaluation.skipped_reason:
        return 0
    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    rows_written = 0
    with con:
        for prediction in evaluation.predictions:
            con.execute(
                """
                INSERT OR REPLACE INTO signal_outputs (
                    event_id, model_name, signal, confidence, generated_at
                )
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                [
                    prediction["event_id"],
                    evaluation.model_name,
                    prediction["signal"],
                    prediction["confidence"],
                ],
            )
            rows_written += 1
    return rows_written


def score_event_with_rule_baseline(
    event_id: str,
    db_path: str | Path | None = None,
    model_name: str = "live_rule_baseline_v1",
    decision_threshold: float = 0.05,
    write_signal: bool = True,
) -> EventSignal:
    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    with con:
        rows = con.execute(
            """
            SELECT feature_set || ':' || feature_name AS feature_key, feature_value
            FROM model_features
            WHERE event_id = ? AND feature_value IS NOT NULL
            """,
            [event_id],
        ).fetchall()
        if not rows:
            raise ValueError(f"No model features found for event_id={event_id}")

        feature_values = {feature_key: feature_value for feature_key, feature_value in rows}
        score = _rule_score(pd.Series(feature_values))
        signal = _label_from_score(score, decision_threshold)
        confidence = min(abs(score), 1.0)

        if write_signal:
            con.execute(
                """
                INSERT OR REPLACE INTO signal_outputs (
                    event_id, model_name, signal, confidence, generated_at
                )
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                [event_id, model_name, signal, confidence],
            )

    return EventSignal(
        event_id=event_id,
        model_name=model_name,
        signal=signal,
        confidence=confidence,
        score=score,
    )


@lru_cache(maxsize=None)
def load_model_artifact(
    artifact_dir: str | Path,
    model_name: str,
    feature_group: str,
) -> ModelArtifact:
    artifact_dir = Path(artifact_dir)
    artifact_path = artifact_dir / f"{model_name}_{feature_group}.pkl"
    metadata_path = artifact_dir / f"{model_name}_{feature_group}.json"
    if not artifact_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"No saved model artifact for model_name={model_name} feature_group={feature_group} "
            f"in {artifact_dir}"
        )
    with artifact_path.open("rb") as file:
        pipeline = pickle.load(file)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return ModelArtifact(
        model_name=model_name,
        feature_group=feature_group,
        feature_columns=list(metadata["feature_columns"]),
        pipeline=pipeline,
        metrics=metadata["metrics"],
    )


def score_event_with_trained_model(
    event_id: str,
    db_path: str | Path | None = None,
    artifact_dir: str | Path = "models",
    model_name: str = "logistic_regression_v1",
    feature_group: str = "all",
    write_signal: bool = True,
) -> EventSignal:
    artifact = load_model_artifact(Path(artifact_dir), model_name, feature_group)
    output_model_name = f"{model_name}_{feature_group}"

    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    with con:
        rows = con.execute(
            """
            SELECT feature_set || ':' || feature_name AS feature_key, feature_value
            FROM model_features
            WHERE event_id = ? AND feature_value IS NOT NULL
            """,
            [event_id],
        ).fetchall()
        if not rows:
            raise ValueError(f"No model features found for event_id={event_id}")

        feature_values = {feature_key: feature_value for feature_key, feature_value in rows}
        present_count = sum(1 for column in artifact.feature_columns if column in feature_values)
        feature_coverage = (
            present_count / len(artifact.feature_columns) if artifact.feature_columns else 0.0
        )

        row_frame = pd.DataFrame(
            [{column: feature_values.get(column, float("nan")) for column in artifact.feature_columns}],
            columns=artifact.feature_columns,
        )
        labels = (
            list(artifact.pipeline.classes_) if hasattr(artifact.pipeline, "classes_") else list(LABELS)
        )
        if labels and not isinstance(labels[0], str):
            # xgboost artifacts are fitted on integer-encoded labels with no saved label
            # order, so their raw predictions can't be decoded back to signal strings here.
            raise ValueError(
                f"Model artifact {model_name} predicts numeric class ids, not signal labels "
                "(xgboost artifacts aren't supported by score_event_with_trained_model yet)"
            )
        raw_prediction = artifact.pipeline.predict(row_frame)[0]
        signal = str(raw_prediction)
        probabilities = _safe_predict_proba(artifact.pipeline, row_frame)
        confidence = _confidence_from_probabilities(signal, probabilities, 0, labels=labels)
        score = SIGNAL_VALUES.get(signal, 0.0)

        if write_signal:
            con.execute(
                """
                INSERT OR REPLACE INTO signal_outputs (
                    event_id, model_name, signal, confidence, generated_at
                )
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                [event_id, output_model_name, signal, confidence],
            )

    return EventSignal(
        event_id=event_id,
        model_name=output_model_name,
        signal=signal,
        confidence=confidence,
        score=score,
        feature_coverage=feature_coverage,
    )


def save_model_artifact(
    model: Any,
    feature_columns: list[str],
    evaluation: ModelEvaluation,
    artifact_dir: str | Path,
) -> Path:
    output_dir = Path(artifact_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / f"{evaluation.model_name}_{evaluation.feature_group}.pkl"
    metadata_path = output_dir / f"{evaluation.model_name}_{evaluation.feature_group}.json"
    with artifact_path.open("wb") as file:
        pickle.dump(model, file)
    metadata = {
        "model_name": evaluation.model_name,
        "feature_group": evaluation.feature_group,
        "feature_columns": feature_columns,
        "metrics": _evaluation_summary(evaluation),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return artifact_path


def format_evaluation(evaluation: ModelEvaluation) -> str:
    if evaluation.skipped_reason:
        return (
            f"{evaluation.model_name} [{evaluation.feature_group}] skipped: "
            f"{evaluation.skipped_reason}"
        )
    return (
        f"{evaluation.model_name} [{evaluation.feature_group}] "
        f"train={evaluation.train_event_count} test={evaluation.test_event_count} "
        f"features={evaluation.feature_count} accuracy={evaluation.accuracy:.4f} "
        f"macro_precision={evaluation.macro_precision:.4f} "
        f"macro_recall={evaluation.macro_recall:.4f} "
        f"macro_f1={evaluation.macro_f1:.4f} "
        f"ic={_format_optional_float(evaluation.information_coefficient)}"
    )


def _feature_sets_for_group(feature_group: str) -> tuple[str, ...]:
    try:
        return FEATURE_GROUPS[feature_group]
    except KeyError as exc:
        raise ValueError(f"Unknown feature group: {feature_group}") from exc


def _model_name_for_type(model_type: str) -> str:
    if model_type == "rule":
        return "rule_baseline_v1"
    if model_type == "logistic":
        return "logistic_regression_v1"
    if model_type == "xgboost":
        return "xgboost_classifier_v1"
    raise ValueError("model_type must be one of: rule, logistic, xgboost")


def _evaluate_model_on_split(
    dataset: ModelingDataset,
    split: SplitDataset,
    model_type: str,
    feature_group: str,
    model_name: str,
) -> ModelEvaluation:
    if model_type == "rule":
        if not dataset.feature_columns:
            return _skipped_evaluation(
                model_name=model_name,
                feature_group=feature_group,
                reason="No model features are available for selected feature group.",
            )
        predictions = []
        for _, row in split.test.iterrows():
            score = _rule_score(row)
            signal = _label_from_score(score, 0.05)
            predictions.append(_prediction_record(row, signal, min(abs(score), 1.0), score))
        return _evaluate_predictions(
            model_name=model_name,
            feature_group=feature_group,
            train=split.train,
            test=split.test,
            feature_count=len(dataset.feature_columns),
            predictions=predictions,
        )

    skipped = _validate_supervised_training_inputs(dataset, split, model_name, feature_group)
    if skipped is not None:
        return skipped

    if model_type == "logistic":
        model = _fit_logistic_model(dataset, split)
        predictions = _predict_with_estimator(model, split.test, dataset.feature_columns)
    elif model_type == "xgboost":
        try:
            model = _fit_xgboost_model(dataset, split)
        except RuntimeError as exc:
            return _skipped_evaluation(
                model_name=model_name,
                feature_group=feature_group,
                reason=str(exc),
            )
        predictions = _predict_with_xgboost_model(model, dataset, split)
    else:
        raise ValueError("model_type must be one of: rule, logistic, xgboost")

    return _evaluate_predictions(
        model_name=model_name,
        feature_group=feature_group,
        train=split.train,
        test=split.test,
        feature_count=len(dataset.feature_columns),
        predictions=predictions,
    )


def _fit_logistic_model(
    dataset: ModelingDataset,
    split: SplitDataset,
) -> Pipeline:
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(split.train[dataset.feature_columns], split.train["label"])
    return model


def _fit_xgboost_model(
    dataset: ModelingDataset,
    split: SplitDataset,
) -> Pipeline:
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise RuntimeError('XGBoost is not installed. Install with: pip install -e ".[tree]"') from exc

    train_labels = [label for label in LABELS if label in set(split.train["label"])]
    label_to_int = {label: index for index, label in enumerate(train_labels)}
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                XGBClassifier(
                    objective="multi:softprob",
                    num_class=len(train_labels),
                    n_estimators=50,
                    max_depth=2,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    eval_metric="mlogloss",
                    n_jobs=1,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(
        split.train[dataset.feature_columns],
        split.train["label"].map(label_to_int),
    )
    return model


def _predict_with_xgboost_model(
    model: Pipeline,
    dataset: ModelingDataset,
    split: SplitDataset,
) -> list[dict[str, Any]]:
    train_labels = [label for label in LABELS if label in set(split.train["label"])]
    int_to_label = {index: label for index, label in enumerate(train_labels)}
    raw_predictions = model.predict(split.test[dataset.feature_columns])
    probabilities = _safe_predict_proba(model, split.test[dataset.feature_columns])
    predictions = []
    for row_index, (_, row) in enumerate(split.test.iterrows()):
        signal = int_to_label[int(raw_predictions[row_index])]
        confidence = _confidence_from_probabilities(signal, probabilities, row_index, labels=train_labels)
        predictions.append(_prediction_record(row, signal, confidence, SIGNAL_VALUES[signal]))
    return predictions


def _validate_supervised_training_inputs(
    dataset: ModelingDataset,
    split: SplitDataset,
    model_name: str,
    feature_group: str,
) -> ModelEvaluation | None:
    if not dataset.feature_columns:
        return _skipped_evaluation(
            model_name=model_name,
            feature_group=feature_group,
            reason="No model features are available for selected feature group.",
        )
    train_classes = set(split.train["label"])
    if len(train_classes) < 2:
        return _skipped_evaluation(
            model_name=model_name,
            feature_group=feature_group,
            reason="Training split must contain at least two label classes.",
        )
    return None


def _predict_with_estimator(
    model: Pipeline,
    test: pd.DataFrame,
    feature_columns: list[str],
) -> list[dict[str, Any]]:
    labels = list(model.classes_) if hasattr(model, "classes_") else list(LABELS)
    raw_predictions = model.predict(test[feature_columns])
    probabilities = _safe_predict_proba(model, test[feature_columns])
    predictions = []
    for row_index, (_, row) in enumerate(test.iterrows()):
        signal = str(raw_predictions[row_index])
        confidence = _confidence_from_probabilities(signal, probabilities, row_index, labels=labels)
        predictions.append(_prediction_record(row, signal, confidence, SIGNAL_VALUES[signal]))
    return predictions


def _safe_predict_proba(model: Any, features: pd.DataFrame) -> Any | None:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)
    return None


def _confidence_from_probabilities(
    signal: str,
    probabilities: Any | None,
    row_index: int,
    labels: tuple[str, ...] | list[str],
) -> float:
    if probabilities is None:
        return 1.0
    try:
        label_index = list(labels).index(signal)
    except ValueError:
        return float(max(probabilities[row_index]))
    return float(probabilities[row_index][label_index])


def _rule_score(row: pd.Series) -> float:
    feature_values = {
        key: float(value)
        for key, value in row.items()
        if isinstance(key, str) and ":" in key and pd.notna(value)
    }
    return (
        feature_values.get("finbert_v1:full_transcript.sentiment_score_mean", 0.0)
        + 0.5 * feature_values.get("finbert_v1:prepared_vs_qa_sentiment_gap", 0.0)
        - 0.5 * feature_values.get("finbert_v1:qa_negative_minus_prepared_negative", 0.0)
        + 0.5
        * feature_values.get(
            "keyword_topics_v1:full_transcript.guidance.finbert_sentiment_mean",
            0.0,
        )
        + 0.25
        * feature_values.get(
            "keyword_topics_v1:full_transcript.margins.finbert_sentiment_mean",
            0.0,
        )
        - 0.25
        * feature_values.get(
            "keyword_topics_v1:full_transcript.headwinds.finbert_sentiment_mean",
            0.0,
        )
        + 2.0 * feature_values.get("lm_dictionary_v1:full_transcript.net_positive_rate", 0.0)
    )


def _label_from_score(score: float, decision_threshold: float) -> str:
    if score > decision_threshold:
        return "bullish"
    if score < -decision_threshold:
        return "bearish"
    return "neutral"


def _prediction_record(
    row: pd.Series,
    signal: str,
    confidence: float,
    score: float,
) -> dict[str, Any]:
    return {
        "event_id": row["event_id"],
        "ticker": row["ticker"],
        "earnings_date": row["earnings_date"],
        "actual_label": row["label"],
        "abnormal_return": float(row["abnormal_return"]),
        "signal": signal,
        "confidence": float(confidence),
        "score": float(score),
    }


def _evaluate_predictions(
    model_name: str,
    feature_group: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_count: int,
    predictions: list[dict[str, Any]],
) -> ModelEvaluation:
    y_true = [prediction["actual_label"] for prediction in predictions]
    y_pred = [prediction["signal"] for prediction in predictions]
    precision, recall, f1, _support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(LABELS),
        average="macro",
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(LABELS))
    return ModelEvaluation(
        model_name=model_name,
        feature_group=feature_group,
        train_event_count=len(train),
        test_event_count=len(test),
        feature_count=feature_count,
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_precision=float(precision),
        macro_recall=float(recall),
        macro_f1=float(f1),
        information_coefficient=_information_coefficient(predictions),
        average_abnormal_return_by_signal=_average_abnormal_return_by_signal(predictions),
        confusion_matrix=_confusion_matrix_dict(matrix),
        predictions=predictions,
    )


def _information_coefficient(predictions: list[dict[str, Any]]) -> float | None:
    if len(predictions) < 2:
        return None
    frame = pd.DataFrame(
        {
            "score": [prediction["score"] for prediction in predictions],
            "abnormal_return": [prediction["abnormal_return"] for prediction in predictions],
        }
    )
    if frame["score"].nunique() < 2 or frame["abnormal_return"].nunique() < 2:
        return None
    return float(frame["score"].rank().corr(frame["abnormal_return"].rank()))


def _average_abnormal_return_by_signal(
    predictions: list[dict[str, Any]],
) -> dict[str, float]:
    frame = pd.DataFrame(predictions)
    if frame.empty:
        return {}
    return {
        signal: float(value)
        for signal, value in frame.groupby("signal")["abnormal_return"].mean().items()
    }


def _confusion_matrix_dict(matrix: Any) -> dict[str, dict[str, int]]:
    return {
        actual_label: {
            predicted_label: int(matrix[actual_index][predicted_index])
            for predicted_index, predicted_label in enumerate(LABELS)
        }
        for actual_index, actual_label in enumerate(LABELS)
    }


def _skipped_evaluation(
    model_name: str,
    feature_group: str,
    reason: str,
) -> ModelEvaluation:
    return ModelEvaluation(
        model_name=model_name,
        feature_group=feature_group,
        train_event_count=0,
        test_event_count=0,
        feature_count=0,
        accuracy=0.0,
        macro_precision=0.0,
        macro_recall=0.0,
        macro_f1=0.0,
        information_coefficient=None,
        average_abnormal_return_by_signal={},
        confusion_matrix={},
        predictions=[],
        skipped_reason=reason,
    )


def _evaluation_summary(evaluation: ModelEvaluation) -> dict[str, Any]:
    return {
        "train_event_count": evaluation.train_event_count,
        "test_event_count": evaluation.test_event_count,
        "feature_count": evaluation.feature_count,
        "accuracy": evaluation.accuracy,
        "macro_precision": evaluation.macro_precision,
        "macro_recall": evaluation.macro_recall,
        "macro_f1": evaluation.macro_f1,
        "information_coefficient": evaluation.information_coefficient,
        "average_abnormal_return_by_signal": evaluation.average_abnormal_return_by_signal,
        "confusion_matrix": evaluation.confusion_matrix,
        "skipped_reason": evaluation.skipped_reason,
    }


def _format_optional_float(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"
