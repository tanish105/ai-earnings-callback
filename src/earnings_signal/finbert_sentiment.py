from __future__ import annotations

import logging
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from earnings_signal.db import connect, init_db
from earnings_signal.preprocess_transcripts import split_into_sentence_chunks
from earnings_signal.sentiment_baseline import tokenize

logger = logging.getLogger(__name__)

DEFAULT_FINBERT_MODEL = "ProsusAI/finbert"
FEATURE_SET = "finbert_v1"
SECTION_GROUPS = (
    "full_transcript",
    "prepared_remarks",
    "q_and_a",
    "analyst_question",
    "management_answer",
)
SCORED_SECTION_TYPES = (
    "prepared_remarks",
    "q_and_a",
    "analyst_question",
    "management_answer",
)
LABELS = ("positive", "negative", "neutral")
PredictionFn = Callable[[list[str]], list[dict[str, float]]]


@dataclass(frozen=True)
class FinBertChunkScore:
    event_id: str
    section_type: str
    section_sequence: int
    chunk_index: int
    positive_score: float
    negative_score: float
    neutral_score: float
    sentiment_score: float
    word_count: int
    chunk_text: str


@dataclass(frozen=True)
class FinBertResult:
    events_scored: int
    chunks_scored: int
    features_written: int
    model_name: str


@dataclass(frozen=True)
class SentimentComparisonRow:
    event_id: str
    ticker: str
    earnings_date: str
    lm_net_positive_rate: float
    finbert_sentiment_score_mean: float
    difference: float


@dataclass(frozen=True)
class FinBertEvidenceRow:
    event_id: str
    ticker: str
    earnings_date: str
    section_type: str
    section_sequence: int
    chunk_index: int
    positive_score: float
    negative_score: float
    neutral_score: float
    sentiment_score: float
    chunk_text: str


def compute_finbert_sentiment_features(
    db_path: str | Path | None = None,
    model_name: str = DEFAULT_FINBERT_MODEL,
    batch_size: int = 16,
    max_chunk_words: int = 160,
    predictor: PredictionFn | None = None,
    skip_existing: bool = False,
) -> FinBertResult:
    init_db(db_path) if db_path else init_db()
    predictor = predictor or build_hf_finbert_predictor(model_name=model_name, batch_size=batch_size)
    con = connect(db_path) if db_path else connect()
    events_scored = 0
    chunks_scored = 0
    features_written = 0

    with con:
        event_ids = [
            row[0]
            for row in con.execute(
                "SELECT DISTINCT event_id FROM transcript_sections ORDER BY event_id"
            ).fetchall()
        ]

        for event_id in event_ids:
            if skip_existing and _event_has_finbert_features(con, event_id):
                logger.info("Skipping existing FinBERT features for event_id=%s", event_id)
                continue

            rows = con.execute(
                """
                SELECT section_type, sequence, text
                FROM transcript_sections
                WHERE event_id = ? AND section_type IN (
                    'prepared_remarks', 'q_and_a', 'analyst_question', 'management_answer'
                )
                ORDER BY section_type, sequence
                """,
                [event_id],
            ).fetchall()

            chunk_inputs: list[tuple[str, int, int, str]] = []
            for section_type, sequence, text in rows:
                for chunk_index, chunk_text in enumerate(
                    split_into_sentence_chunks(text, max_words=max_chunk_words)
                ):
                    if chunk_text.strip():
                        chunk_inputs.append((section_type, sequence, chunk_index, chunk_text))

            if not chunk_inputs:
                continue

            predictions = predictor([chunk_text for _, _, _, chunk_text in chunk_inputs])
            if len(predictions) != len(chunk_inputs):
                raise ValueError(
                    f"FinBERT predictor returned {len(predictions)} predictions for "
                    f"{len(chunk_inputs)} chunks"
                )

            chunk_scores: list[FinBertChunkScore] = []
            for (section_type, sequence, chunk_index, chunk_text), prediction in zip(
                chunk_inputs, predictions, strict=True
            ):
                normalized = _normalize_prediction(prediction)
                positive = normalized["positive"]
                negative = normalized["negative"]
                neutral = normalized["neutral"]
                chunk_scores.append(
                    FinBertChunkScore(
                        event_id=event_id,
                        section_type=section_type,
                        section_sequence=sequence,
                        chunk_index=chunk_index,
                        positive_score=positive,
                        negative_score=negative,
                        neutral_score=neutral,
                        sentiment_score=positive - negative,
                        word_count=len(tokenize(chunk_text)),
                        chunk_text=chunk_text,
                    )
                )

            con.execute(
                "DELETE FROM finbert_chunk_scores WHERE event_id = ? AND model_name = ?",
                [event_id, model_name],
            )
            for score in chunk_scores:
                con.execute(
                    """
                    INSERT INTO finbert_chunk_scores (
                        event_id, section_type, section_sequence, chunk_index, model_name,
                        positive_score, negative_score, neutral_score, sentiment_score, word_count,
                        chunk_text
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        score.event_id,
                        score.section_type,
                        score.section_sequence,
                        score.chunk_index,
                        model_name,
                        score.positive_score,
                        score.negative_score,
                        score.neutral_score,
                        score.sentiment_score,
                        score.word_count,
                        score.chunk_text,
                    ],
                )
                chunks_scored += 1

            feature_values = _event_feature_values(chunk_scores)
            con.execute(
                "DELETE FROM model_features WHERE event_id = ? AND feature_set = ?",
                [event_id, FEATURE_SET],
            )
            for feature_name, feature_value in feature_values.items():
                con.execute(
                    """
                    INSERT INTO model_features (
                        event_id, feature_set, feature_name, feature_value
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    [event_id, FEATURE_SET, feature_name, feature_value],
                )
                features_written += 1

            events_scored += 1

    logger.info(
        "FinBERT sentiment features completed: events=%s chunks=%s features=%s model=%s",
        events_scored,
        chunks_scored,
        features_written,
        model_name,
    )
    return FinBertResult(
        events_scored=events_scored,
        chunks_scored=chunks_scored,
        features_written=features_written,
        model_name=model_name,
    )


def build_hf_finbert_predictor(model_name: str, batch_size: int = 16) -> PredictionFn:
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError(
            "FinBERT inference requires optional dependencies. Install them with "
            'pip install -e ".[finbert]"'
        ) from exc

    classifier = pipeline(
        task="text-classification",
        model=model_name,
        tokenizer=model_name,
        top_k=None,
        truncation=True,
        batch_size=batch_size,
    )

    def predict(texts: list[str]) -> list[dict[str, float]]:
        outputs = classifier(texts)
        return [_labels_to_scores(output) for output in outputs]

    return predict


def compare_finbert_to_lm_baseline(
    db_path: str | Path | None = None,
    limit: int = 10,
) -> list[SentimentComparisonRow]:
    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    with con:
        rows = con.execute(
            """
            SELECT
                e.event_id,
                e.ticker,
                CAST(e.earnings_date AS VARCHAR) AS earnings_date,
                lm.feature_value AS lm_net_positive_rate,
                fb.feature_value AS finbert_sentiment_score_mean,
                fb.feature_value - lm.feature_value AS difference
            FROM earnings_events e
            JOIN model_features lm
                ON e.event_id = lm.event_id
                AND lm.feature_set = 'lm_dictionary_v1'
                AND lm.feature_name = 'full_transcript.net_positive_rate'
            JOIN model_features fb
                ON e.event_id = fb.event_id
                AND fb.feature_set = ?
                AND fb.feature_name = 'full_transcript.sentiment_score_mean'
            ORDER BY ABS(fb.feature_value - lm.feature_value) DESC
            LIMIT ?
            """,
            [FEATURE_SET, limit],
        ).fetchall()

    return [
        SentimentComparisonRow(
            event_id=event_id,
            ticker=ticker,
            earnings_date=earnings_date,
            lm_net_positive_rate=lm_net_positive_rate,
            finbert_sentiment_score_mean=finbert_sentiment_score_mean,
            difference=difference,
        )
        for (
            event_id,
            ticker,
            earnings_date,
            lm_net_positive_rate,
            finbert_sentiment_score_mean,
            difference,
        ) in rows
    ]


def backfill_finbert_chunk_text(
    db_path: str | Path | None = None,
    model_name: str = DEFAULT_FINBERT_MODEL,
    max_chunk_words: int = 120,
) -> int:
    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()

    with con:
        before_count = con.execute(
            """
            SELECT COUNT(*)
            FROM finbert_chunk_scores
            WHERE model_name = ? AND chunk_text IS NULL
            """,
            [model_name],
        ).fetchone()[0]
        rows = con.execute(
            """
            SELECT DISTINCT event_id, section_type, section_sequence
            FROM finbert_chunk_scores
            WHERE model_name = ? AND chunk_text IS NULL
            ORDER BY event_id, section_type, section_sequence
            """,
            [model_name],
        ).fetchall()

        for event_id, section_type, section_sequence in rows:
            section = con.execute(
                """
                SELECT text
                FROM transcript_sections
                WHERE event_id = ? AND section_type = ? AND sequence = ?
                """,
                [event_id, section_type, section_sequence],
            ).fetchone()
            if not section:
                continue

            chunks = split_into_sentence_chunks(section[0], max_words=max_chunk_words)
            for chunk_index, chunk_text in enumerate(chunks):
                con.execute(
                    """
                    UPDATE finbert_chunk_scores
                    SET chunk_text = ?
                    WHERE event_id = ?
                      AND section_type = ?
                      AND section_sequence = ?
                      AND chunk_index = ?
                      AND model_name = ?
                      AND chunk_text IS NULL
                    """,
                    [chunk_text, event_id, section_type, section_sequence, chunk_index, model_name],
                )

        after_count = con.execute(
            """
            SELECT COUNT(*)
            FROM finbert_chunk_scores
            WHERE model_name = ? AND chunk_text IS NULL
            """,
            [model_name],
        ).fetchone()[0]

    return before_count - after_count


def get_finbert_evidence(
    db_path: str | Path | None = None,
    event_id: str | None = None,
    ticker: str | None = None,
    limit: int = 3,
    model_name: str = DEFAULT_FINBERT_MODEL,
) -> tuple[list[FinBertEvidenceRow], list[FinBertEvidenceRow]]:
    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    event_filter, params = _event_filter(event_id=event_id, ticker=ticker, model_name=model_name)

    with con:
        positive_rows = _fetch_evidence_rows(con, event_filter, params, "sentiment_score DESC", limit)
        negative_rows = _fetch_evidence_rows(con, event_filter, params, "sentiment_score ASC", limit)
    return positive_rows, negative_rows


def _event_has_finbert_features(con, event_id: str) -> bool:
    feature_count = con.execute(
        """
        SELECT COUNT(*)
        FROM model_features
        WHERE event_id = ? AND feature_set = ?
        """,
        [event_id, FEATURE_SET],
    ).fetchone()[0]
    return feature_count > 0


def _event_filter(
    event_id: str | None,
    ticker: str | None,
    model_name: str,
) -> tuple[str, list[str]]:
    if event_id:
        return "f.event_id = ? AND f.model_name = ?", [event_id, model_name]
    if ticker:
        return (
            """
            f.event_id = (
                SELECT event_id
                FROM earnings_events
                WHERE ticker = ?
                ORDER BY earnings_date DESC
                LIMIT 1
            )
            AND f.model_name = ?
            """,
            [ticker.upper(), model_name],
        )
    raise ValueError("Provide either event_id or ticker for FinBERT evidence lookup.")


def _fetch_evidence_rows(
    con,
    event_filter: str,
    params: list[str],
    order_by: str,
    limit: int,
) -> list[FinBertEvidenceRow]:
    rows = con.execute(
        f"""
        SELECT
            f.event_id,
            e.ticker,
            CAST(e.earnings_date AS VARCHAR) AS earnings_date,
            f.section_type,
            f.section_sequence,
            f.chunk_index,
            f.positive_score,
            f.negative_score,
            f.neutral_score,
            f.sentiment_score,
            COALESCE(f.chunk_text, '') AS chunk_text
        FROM finbert_chunk_scores f
        JOIN earnings_events e USING (event_id)
        WHERE {event_filter}
        ORDER BY {order_by}
        LIMIT ?
        """,
        [*params, limit],
    ).fetchall()
    return [
        FinBertEvidenceRow(
            event_id=event_id,
            ticker=ticker,
            earnings_date=earnings_date,
            section_type=section_type,
            section_sequence=section_sequence,
            chunk_index=chunk_index,
            positive_score=positive_score,
            negative_score=negative_score,
            neutral_score=neutral_score,
            sentiment_score=sentiment_score,
            chunk_text=chunk_text,
        )
        for (
            event_id,
            ticker,
            earnings_date,
            section_type,
            section_sequence,
            chunk_index,
            positive_score,
            negative_score,
            neutral_score,
            sentiment_score,
            chunk_text,
        ) in rows
    ]


def _event_feature_values(chunk_scores: list[FinBertChunkScore]) -> dict[str, float]:
    scores_by_group: dict[str, list[FinBertChunkScore]] = {}
    for section_group in SECTION_GROUPS:
        if section_group == "full_transcript":
            scores_by_group[section_group] = [
                score
                for score in chunk_scores
                if score.section_type in {"prepared_remarks", "q_and_a"}
            ]
        else:
            scores_by_group[section_group] = [
                score for score in chunk_scores if score.section_type == section_group
            ]

    features: dict[str, float] = {}
    for section_group, scores in scores_by_group.items():
        features.update(_section_group_features(section_group, scores))

    features["prepared_vs_qa_sentiment_gap"] = (
        features["prepared_remarks.sentiment_score_mean"] - features["q_and_a.sentiment_score_mean"]
    )
    features["qa_negative_minus_prepared_negative"] = (
        features["q_and_a.negative_mean"] - features["prepared_remarks.negative_mean"]
    )
    features["management_answer_minus_analyst_question_sentiment"] = (
        features["management_answer.sentiment_score_mean"]
        - features["analyst_question.sentiment_score_mean"]
    )
    return features


def _section_group_features(
    section_group: str,
    scores: list[FinBertChunkScore],
) -> dict[str, float]:
    features: dict[str, float] = {f"{section_group}.chunk_count": float(len(scores))}
    if not scores:
        for label in LABELS:
            features[f"{section_group}.{label}_mean"] = 0.0
        features[f"{section_group}.sentiment_score_mean"] = 0.0
        features[f"{section_group}.sentiment_score_std"] = 0.0
        features[f"{section_group}.word_count"] = 0.0
        return features

    positive_scores = [score.positive_score for score in scores]
    negative_scores = [score.negative_score for score in scores]
    neutral_scores = [score.neutral_score for score in scores]
    sentiment_scores = [score.sentiment_score for score in scores]

    features[f"{section_group}.positive_mean"] = _weighted_mean(positive_scores, scores)
    features[f"{section_group}.negative_mean"] = _weighted_mean(negative_scores, scores)
    features[f"{section_group}.neutral_mean"] = _weighted_mean(neutral_scores, scores)
    features[f"{section_group}.sentiment_score_mean"] = _weighted_mean(sentiment_scores, scores)
    features[f"{section_group}.sentiment_score_std"] = (
        statistics.pstdev(sentiment_scores) if len(sentiment_scores) > 1 else 0.0
    )
    features[f"{section_group}.word_count"] = float(sum(score.word_count for score in scores))
    return features


def _weighted_mean(values: list[float], scores: list[FinBertChunkScore]) -> float:
    total_words = sum(score.word_count for score in scores)
    if total_words <= 0:
        return sum(values) / len(values) if values else 0.0
    return sum(value * score.word_count for value, score in zip(values, scores, strict=True)) / total_words


def _normalize_prediction(prediction: dict[str, float]) -> dict[str, float]:
    normalized = {label: float(prediction.get(label, 0.0)) for label in LABELS}
    total = sum(normalized.values())
    if total <= 0:
        return {"positive": 0.0, "negative": 0.0, "neutral": 1.0}
    return {label: score / total for label, score in normalized.items()}


def _labels_to_scores(output) -> dict[str, float]:
    if isinstance(output, dict):
        label = str(output["label"]).lower()
        return {label: float(output["score"])}

    scores: dict[str, float] = {}
    for item in output:
        label = str(item["label"]).lower()
        if label in LABELS:
            scores[label] = float(item["score"])
    return scores
