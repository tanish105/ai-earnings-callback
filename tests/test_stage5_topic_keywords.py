from __future__ import annotations

from pathlib import Path

import duckdb

from earnings_signal.db import init_db
from earnings_signal.finbert_sentiment import compute_finbert_sentiment_features
from earnings_signal.ingest_transcripts import ingest_transcript_csv
from earnings_signal.preprocess_transcripts import preprocess_all_transcripts
from earnings_signal.topic_keywords import (
    FEATURE_SET,
    compute_topic_keyword_features,
    count_keyword_mentions,
    count_topic_mentions,
    inspect_topic_features,
)


def test_keyword_counting_handles_phrases_and_word_boundaries() -> None:
    text = "AI demand improved. Generative AI demand did not mention paid."

    assert count_keyword_mentions(text, "ai") == 2
    assert count_keyword_mentions(text, "generative ai") == 1
    assert count_keyword_mentions(text, "aid") == 0
    assert count_topic_mentions(text, ("ai", "generative ai")) == 3


def test_compute_topic_keyword_features_writes_counts_sentiment_and_deltas(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    csv_path = tmp_path / "transcripts.csv"
    transcript_1 = """
    Prepared Remarks
    Jane Smith -- Chief Executive Officer
    Demand improved and AI adoption increased. Guidance remains stable.

    Questions & Answers
    Alex Morgan -- Example Securities Analyst
    Could pricing pressure affect margins?
    Jane Smith -- Chief Executive Officer
    Margins remain healthy and demand is resilient.
    """
    transcript_2 = """
    Prepared Remarks
    Jane Smith -- Chief Executive Officer
    Generative AI demand accelerated. Guidance improved and pricing remains strong.

    Questions & Answers
    Alex Morgan -- Example Securities Analyst
    Are headwinds creating margin pressure or inventory risk?
    Jane Smith -- Chief Executive Officer
    We see macro pressure, but AI demand and margins remain durable.
    """
    csv_path.write_text(
        "\n".join(
            [
                "ticker,company_name,earnings_date,fiscal_year,fiscal_quarter,transcript_source,transcript_text",
                f'MSFT,Microsoft Corporation,2024-01-30,2024,2,fixture,"{transcript_1}"',
                f'MSFT,Microsoft Corporation,2024-04-25,2024,3,fixture,"{transcript_2}"',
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
            if "headwinds" in lower or "pressure" in lower:
                predictions.append({"positive": 0.1, "negative": 0.8, "neutral": 0.1})
            elif "ai" in lower or "improved" in lower:
                predictions.append({"positive": 0.8, "negative": 0.1, "neutral": 0.1})
            else:
                predictions.append({"positive": 0.3, "negative": 0.2, "neutral": 0.5})
        return predictions

    compute_finbert_sentiment_features(
        db_path=db_path,
        model_name="fake-finbert",
        predictor=fake_predictor,
        max_chunk_words=30,
    )
    result = compute_topic_keyword_features(db_path)

    assert result.events_scored == 2
    assert result.features_written > 0
    assert result.hits_written > 0

    with duckdb.connect(str(db_path)) as con:
        latest_event_id = "MSFT-2024-Q3-2024-04-25"
        features = dict(
            con.execute(
                """
                SELECT feature_name, feature_value
                FROM model_features
                WHERE event_id = ? AND feature_set = ?
                """,
                [latest_event_id, FEATURE_SET],
            ).fetchall()
        )
        hit_count = con.execute("SELECT COUNT(*) FROM keyword_topic_hits").fetchone()[0]

    assert hit_count > 0
    assert features["full_transcript.ai.count"] >= 2
    assert features["full_transcript.margins.count"] >= 1
    assert features["full_transcript.ai.finbert_chunk_count"] >= 1
    assert "previous_quarter.ai.keyword_rate_delta" in features
    assert "previous_quarter.ai.emphasis_share_delta" in features
    assert "previous_quarter.ai.sentiment_delta" in features

    inspected = inspect_topic_features(db_path, topic="ai", limit=1)

    assert len(inspected) == 1
    assert inspected[0].ticker == "MSFT"


def test_keyword_topic_schema_is_created_by_init_db(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    init_db(db_path)

    with duckdb.connect(str(db_path)) as con:
        tables = {
            row[0]
            for row in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }

    assert "keyword_topic_hits" in tables

