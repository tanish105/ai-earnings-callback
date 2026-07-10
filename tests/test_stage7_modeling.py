from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path

import duckdb
import pytest

from earnings_signal.db import init_db
from earnings_signal.modeling import (
    chronological_split,
    evaluate_rule_baseline,
    load_model_artifact,
    load_modeling_dataset,
    run_ablation_study,
    run_walk_forward_validation,
    score_event_with_rule_baseline,
    score_event_with_trained_model,
    train_logistic_regression,
    train_xgboost_classifier,
    walk_forward_splits,
)


def test_load_modeling_dataset_and_chronological_split(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _seed_modeling_fixture(db_path)

    dataset = load_modeling_dataset(db_path=db_path)
    split = chronological_split(dataset, train_fraction=0.7)

    assert len(dataset.frame) == 12
    assert dataset.feature_columns
    assert len(split.train) == 8
    assert len(split.test) == 4
    assert split.train["earnings_date"].max() < split.test["earnings_date"].min()


def test_rule_baseline_evaluates_and_writes_signal_outputs(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _seed_modeling_fixture(db_path)

    evaluation = evaluate_rule_baseline(
        db_path=db_path,
        feature_group="all",
        write_predictions=True,
    )

    assert evaluation.model_name == "rule_baseline_v1"
    assert evaluation.test_event_count == 4
    assert len(evaluation.predictions) == 4
    assert 0.0 <= evaluation.accuracy <= 1.0
    assert evaluation.confusion_matrix

    with duckdb.connect(str(db_path)) as con:
        output_count = con.execute("SELECT COUNT(*) FROM signal_outputs").fetchone()[0]

    assert output_count == 4


def test_logistic_regression_trains_evaluates_and_saves_artifact(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    artifact_dir = tmp_path / "artifacts"
    _seed_modeling_fixture(db_path)

    evaluation = train_logistic_regression(
        db_path=db_path,
        feature_group="all",
        write_predictions=True,
        artifact_dir=artifact_dir,
    )

    assert evaluation.model_name == "logistic_regression_v1"
    assert evaluation.train_event_count == 8
    assert evaluation.test_event_count == 4
    assert evaluation.feature_count > 0
    assert len(evaluation.predictions) == 4
    assert (artifact_dir / "logistic_regression_v1_all.pkl").exists()
    assert (artifact_dir / "logistic_regression_v1_all.json").exists()


def test_load_model_artifact_reads_saved_pipeline_and_metadata(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    artifact_dir = tmp_path / "artifacts"
    _seed_modeling_fixture(db_path)

    train_logistic_regression(db_path=db_path, feature_group="all", artifact_dir=artifact_dir)

    artifact = load_model_artifact(artifact_dir, "logistic_regression_v1", "all")

    assert artifact.model_name == "logistic_regression_v1"
    assert artifact.feature_group == "all"
    assert artifact.feature_columns
    assert hasattr(artifact.pipeline, "predict")


def test_load_model_artifact_missing_files_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model_artifact(tmp_path / "no_such_dir", "logistic_regression_v1", "all")


def test_score_event_with_trained_model_writes_second_signal_row_alongside_rule_baseline(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "test.duckdb"
    artifact_dir = tmp_path / "artifacts"
    _seed_modeling_fixture(db_path)
    event_id = "TEST-2024-E001-2024-01-01"

    train_logistic_regression(db_path=db_path, feature_group="all", artifact_dir=artifact_dir)
    score_event_with_rule_baseline(event_id=event_id, db_path=db_path)

    signal = score_event_with_trained_model(
        event_id=event_id,
        db_path=db_path,
        artifact_dir=artifact_dir,
        model_name="logistic_regression_v1",
        feature_group="all",
    )

    assert signal.model_name == "logistic_regression_v1_all"
    assert signal.signal in {"bearish", "neutral", "bullish"}
    assert signal.feature_coverage == pytest.approx(1.0)

    with duckdb.connect(str(db_path)) as con:
        rows = con.execute(
            "SELECT model_name FROM signal_outputs WHERE event_id = ? ORDER BY model_name",
            [event_id],
        ).fetchall()

    model_names = {row[0] for row in rows}
    assert "logistic_regression_v1_all" in model_names
    assert "live_rule_baseline_v1" in model_names


def test_score_event_with_trained_model_missing_event_raises(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    artifact_dir = tmp_path / "artifacts"
    _seed_modeling_fixture(db_path)

    train_logistic_regression(db_path=db_path, feature_group="all", artifact_dir=artifact_dir)

    with pytest.raises(ValueError):
        score_event_with_trained_model(
            event_id="NOPE-DOES-NOT-EXIST",
            db_path=db_path,
            artifact_dir=artifact_dir,
            model_name="logistic_regression_v1",
            feature_group="all",
        )


def test_ablation_study_compares_expected_feature_groups(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _seed_modeling_fixture(db_path)

    result = run_ablation_study(db_path=db_path, model_type="logistic")

    assert [evaluation.feature_group for evaluation in result.evaluations] == [
        "lm",
        "finbert",
        "topics",
        "lm_finbert",
        "all",
    ]
    assert all(evaluation.model_name == "logistic_regression_v1" for evaluation in result.evaluations)


def test_xgboost_classifier_trains_when_dependency_is_available(tmp_path: Path) -> None:
    if importlib.util.find_spec("xgboost") is None:
        pytest.skip("xgboost is not installed")

    db_path = tmp_path / "test.duckdb"
    _seed_modeling_fixture(db_path)

    evaluation = train_xgboost_classifier(db_path=db_path, feature_group="all")

    assert evaluation.model_name == "xgboost_classifier_v1"
    assert evaluation.skipped_reason is None
    assert len(evaluation.predictions) == 4


def test_walk_forward_splits_use_fixed_event_windows(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _seed_modeling_fixture(db_path, event_count=100)

    dataset = load_modeling_dataset(db_path=db_path)
    splits = walk_forward_splits(dataset, min_train_events=75, step_size=20)

    assert len(splits) == 2
    assert len(splits[0].train) == 75
    assert len(splits[0].test) == 20
    assert len(splits[1].train) == 95
    assert len(splits[1].test) == 5
    assert splits[0].train["earnings_date"].max() < splits[0].test["earnings_date"].min()


def test_walk_forward_validation_aggregates_predictions(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _seed_modeling_fixture(db_path, event_count=100)

    result = run_walk_forward_validation(
        db_path=db_path,
        model_type="logistic",
        feature_group="all",
        min_train_events=75,
        step_size=20,
        write_predictions=True,
    )

    assert result.min_train_events == 75
    assert result.step_size == 20
    assert result.fold_count == 2
    assert result.evaluation.model_name == "logistic_regression_v1_walk_forward"
    assert result.evaluation.test_event_count == 25
    assert len(result.evaluation.predictions) == 25

    with duckdb.connect(str(db_path)) as con:
        output_count = con.execute("SELECT COUNT(*) FROM signal_outputs").fetchone()[0]

    assert output_count == 25


def _seed_modeling_fixture(db_path: Path, event_count: int = 12) -> None:
    init_db(db_path)
    pattern = ["bearish", "neutral", "bullish", "bearish", "neutral", "bullish"]
    labels = [pattern[index % len(pattern)] for index in range(event_count)]
    with duckdb.connect(str(db_path)) as con:
        for index, label in enumerate(labels, start=1):
            month = ((index - 1) % 12) + 1
            year = 2024 + ((index - 1) // 12)
            event_id = f"TEST-{year}-E{index:03d}-{year}-{month:02d}-01"
            earnings_date = date(year, month, 1)
            con.execute(
                """
                INSERT INTO earnings_events (
                    event_id, ticker, company_name, earnings_date, transcript_source
                )
                VALUES (?, 'TEST', 'Test Co.', ?, 'fixture')
                """,
                [event_id, earnings_date],
            )
            abnormal_return = {
                "bearish": -0.03,
                "neutral": 0.0,
                "bullish": 0.03,
            }[label]
            con.execute(
                """
                INSERT INTO realized_outcomes (
                    event_id,
                    target_window,
                    abnormal_return,
                    label,
                    label_threshold
                )
                VALUES (?, 'fixture_window', ?, ?, 0.005)
                """,
                [event_id, abnormal_return, label],
            )
            _insert_features(con, event_id, label)


def _insert_features(
    con: duckdb.DuckDBPyConnection,
    event_id: str,
    label: str,
) -> None:
    signal = {
        "bearish": -1.0,
        "neutral": 0.0,
        "bullish": 1.0,
    }[label]
    features = {
        "lm_dictionary_v1": {
            "full_transcript.net_positive_rate": signal * 0.03,
            "q_and_a.net_positive_rate": signal * 0.02,
        },
        "finbert_v1": {
            "full_transcript.sentiment_score_mean": signal * 0.6,
            "prepared_vs_qa_sentiment_gap": signal * 0.1,
            "qa_negative_minus_prepared_negative": -signal * 0.05,
        },
        "keyword_topics_v1": {
            "full_transcript.guidance.finbert_sentiment_mean": signal * 0.5,
            "full_transcript.margins.finbert_sentiment_mean": signal * 0.3,
            "full_transcript.headwinds.finbert_sentiment_mean": -signal * 0.2,
        },
    }
    for feature_set, feature_values in features.items():
        for feature_name, feature_value in feature_values.items():
            con.execute(
                """
                INSERT INTO model_features (
                    event_id, feature_set, feature_name, feature_value
                )
                VALUES (?, ?, ?, ?)
                """,
                [event_id, feature_set, feature_name, feature_value],
            )
