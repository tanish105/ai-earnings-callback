from __future__ import annotations

from pathlib import Path

import duckdb

from earnings_signal.db import init_db
from earnings_signal.ingest_transcripts import ingest_transcript_csv
from earnings_signal.preprocess_transcripts import preprocess_all_transcripts
from earnings_signal.sentiment_baseline import (
    FEATURE_SET,
    compute_lm_sentiment_features,
    inspect_lm_sentiment_distribution,
    load_loughran_mcdonald_lexicon,
    score_text,
    tokenize,
)


def test_tokenize_uppercases_words_and_removes_apostrophes() -> None:
    assert tokenize("Growth improved, but management's risk increased.") == [
        "GROWTH",
        "IMPROVED",
        "BUT",
        "MANAGEMENTS",
        "RISK",
        "INCREASED",
    ]


def test_seed_lexicon_scores_financial_categories() -> None:
    lexicon = load_loughran_mcdonald_lexicon(dictionary_path="config/loughran_mcdonald_seed.csv")

    score = score_text(
        "Growth improved but risk and uncertainty could pressure results.",
        lexicon,
    )

    assert score.word_count == 9
    assert score.category_counts["positive"] == 2
    assert score.category_counts["negative"] == 2
    assert score.category_counts["uncertainty"] == 1
    assert score.category_counts["weak_modal"] == 1


def test_compute_lm_sentiment_features_writes_section_features(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    csv_path = tmp_path / "transcripts.csv"
    transcript = """
    Prepared Remarks
    Jane Smith -- Chief Executive Officer
    Growth improved and we achieved strong profitable results with excellent execution.

    Questions & Answers
    Alex Morgan -- Example Securities Analyst
    Could pressure and risk create uncertain demand next quarter?
    Jane Smith -- Chief Executive Officer
    We will manage the challenge and benefit from efficient execution.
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
    result = compute_lm_sentiment_features(
        db_path=db_path,
        dictionary_path="config/loughran_mcdonald_seed.csv",
    )

    assert result.events_scored == 1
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

    assert features["prepared_remarks.positive_count"] >= 5
    assert features["q_and_a.negative_count"] >= 2
    assert features["analyst_question.weak_modal_count"] == 1
    assert features["management_answer.strong_modal_count"] == 1
    assert "full_transcript.net_positive_rate" in features

    positive_rows, negative_rows = inspect_lm_sentiment_distribution(
        db_path=db_path,
        feature_name="full_transcript.net_positive_rate",
        limit=1,
    )

    assert len(positive_rows) == 1
    assert len(negative_rows) == 1
    assert positive_rows[0].ticker == "MSFT"
