from __future__ import annotations

from pathlib import Path

import duckdb

from earnings_signal.db import init_db
from earnings_signal.finbert_sentiment import (
    FEATURE_SET,
    backfill_finbert_chunk_text,
    compare_finbert_to_lm_baseline,
    compute_finbert_sentiment_features,
    get_finbert_evidence,
)
from earnings_signal.ingest_transcripts import ingest_transcript_csv
from earnings_signal.preprocess_transcripts import preprocess_all_transcripts
from earnings_signal.sentiment_baseline import compute_lm_sentiment_features


def test_compute_finbert_sentiment_features_with_fake_predictor(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    csv_path = tmp_path / "transcripts.csv"
    transcript = """
    Prepared Remarks
    Jane Smith -- Chief Executive Officer
    Revenue growth was strong. Execution improved across the platform.

    Questions & Answers
    Alex Morgan -- Example Securities Analyst
    Could demand pressure margins next quarter?
    Jane Smith -- Chief Executive Officer
    We remain confident but we are watching risk carefully.
    """
    csv_path.write_text(
        "\n".join(
            [
                "ticker,company_name,earnings_date,transcript_source,transcript_text",
                f'MSFT,Microsoft Corporation,2024-01-30,fixture,"{transcript}"',
            ]
        ),
        encoding="utf-8",
    )

    init_db(db_path)
    ingest_transcript_csv(csv_path, db_path)
    preprocess_all_transcripts(db_path)

    def fake_predictor(texts: list[str]) -> list[dict[str, float]]:
        predictions: list[dict[str, float]] = []
        for text in texts:
            lower = text.lower()
            if "strong" in lower or "improved" in lower:
                predictions.append({"positive": 0.8, "negative": 0.1, "neutral": 0.1})
            elif "pressure" in lower or "risk" in lower:
                predictions.append({"positive": 0.1, "negative": 0.7, "neutral": 0.2})
            else:
                predictions.append({"positive": 0.2, "negative": 0.2, "neutral": 0.6})
        return predictions

    result = compute_finbert_sentiment_features(
        db_path=db_path,
        model_name="fake-finbert",
        predictor=fake_predictor,
        max_chunk_words=30,
    )

    assert result.events_scored == 1
    assert result.chunks_scored > 0
    assert result.features_written > 0

    with duckdb.connect(str(db_path)) as con:
        features = dict(
            con.execute(
                """
                SELECT feature_name, feature_value
                FROM model_features
                WHERE feature_set = ?
                """,
                [FEATURE_SET],
            ).fetchall()
        )
        chunk_rows = con.execute("SELECT COUNT(*) FROM finbert_chunk_scores").fetchone()[0]
        chunk_text_count = con.execute(
            "SELECT COUNT(*) FROM finbert_chunk_scores WHERE chunk_text IS NOT NULL"
        ).fetchone()[0]

    assert chunk_rows == result.chunks_scored
    assert chunk_text_count == result.chunks_scored
    assert features["prepared_remarks.positive_mean"] > features["prepared_remarks.negative_mean"]
    assert features["q_and_a.negative_mean"] > 0
    assert "prepared_vs_qa_sentiment_gap" in features
    assert "management_answer_minus_analyst_question_sentiment" in features

    compute_lm_sentiment_features(db_path, dictionary_path="config/loughran_mcdonald_seed.csv")
    comparison_rows = compare_finbert_to_lm_baseline(db_path, limit=5)

    assert len(comparison_rows) == 1
    assert comparison_rows[0].ticker == "MSFT"

    positive_rows, negative_rows = get_finbert_evidence(db_path, ticker="MSFT", limit=1, model_name="fake-finbert")

    assert positive_rows[0].sentiment_score > 0
    assert "strong" in positive_rows[0].chunk_text.lower()
    assert negative_rows[0].sentiment_score < 0


def test_backfill_finbert_chunk_text_for_existing_scores(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    csv_path = tmp_path / "transcripts.csv"
    transcript = """
    Prepared Remarks
    Jane Smith -- Chief Executive Officer
    Strong execution improved revenue growth.

    Questions & Answers
    Alex Morgan -- Example Securities Analyst
    Could risk pressure demand?
    Jane Smith -- Chief Executive Officer
    We will manage the risk carefully.
    """
    csv_path.write_text(
        "\n".join(
            [
                "ticker,company_name,earnings_date,transcript_source,transcript_text",
                f'AAPL,Apple Inc.,2024-01-30,fixture,"{transcript}"',
            ]
        ),
        encoding="utf-8",
    )

    init_db(db_path)
    ingest_transcript_csv(csv_path, db_path)
    preprocess_all_transcripts(db_path)

    compute_finbert_sentiment_features(
        db_path=db_path,
        model_name="fake-finbert",
        predictor=lambda texts: [
            {"positive": 0.5, "negative": 0.2, "neutral": 0.3} for _ in texts
        ],
        max_chunk_words=30,
    )

    with duckdb.connect(str(db_path)) as con:
        con.execute("UPDATE finbert_chunk_scores SET chunk_text = NULL")
        null_count = con.execute(
            "SELECT COUNT(*) FROM finbert_chunk_scores WHERE chunk_text IS NULL"
        ).fetchone()[0]

    updated = backfill_finbert_chunk_text(db_path, model_name="fake-finbert", max_chunk_words=30)

    assert updated == null_count
    with duckdb.connect(str(db_path)) as con:
        remaining_null_count = con.execute(
            "SELECT COUNT(*) FROM finbert_chunk_scores WHERE chunk_text IS NULL"
        ).fetchone()[0]

    assert remaining_null_count == 0


def test_finbert_schema_is_created_by_init_db(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    init_db(db_path)

    with duckdb.connect(str(db_path)) as con:
        tables = {
            row[0]
            for row in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }

    assert "finbert_chunk_scores" in tables
