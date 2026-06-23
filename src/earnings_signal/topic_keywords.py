from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import duckdb

from earnings_signal.db import connect, init_db
from earnings_signal.sentiment_baseline import tokenize

logger = logging.getLogger(__name__)

FEATURE_SET = "keyword_topics_v1"
SECTION_GROUPS = (
    "full_transcript",
    "prepared_remarks",
    "q_and_a",
    "analyst_question",
    "management_answer",
)
TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "guidance": ("guidance", "outlook", "forecast", "expect", "expects", "expected"),
    "headwinds": ("headwind", "headwinds", "pressure", "challenge", "challenges", "constraint"),
    "demand": ("demand", "customer demand", "orders", "bookings", "consumption"),
    "pricing": ("pricing", "price", "prices", "discount", "discounting", "promotion"),
    "margins": ("margin", "margins", "gross margin", "operating margin", "profitability"),
    "inventory": ("inventory", "inventories", "supply", "backlog", "channel inventory"),
    "restructuring": ("restructuring", "layoffs", "workforce", "cost reduction", "severance"),
    "ai": ("ai", "artificial intelligence", "generative ai", "machine learning", "accelerator"),
    "macro": ("macro", "macroeconomic", "inflation", "rates", "fx", "foreign exchange"),
}


@dataclass(frozen=True)
class TopicKeywordResult:
    events_scored: int
    features_written: int
    hits_written: int


@dataclass(frozen=True)
class TopicInspectionRow:
    event_id: str
    ticker: str
    earnings_date: str
    feature_name: str
    feature_value: float


def compute_topic_keyword_features(db_path: str | Path | None = None) -> TopicKeywordResult:
    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    events_scored = 0
    features_written = 0
    hits_written = 0

    with con:
        event_ids = [
            row[0]
            for row in con.execute(
                "SELECT DISTINCT event_id FROM transcript_sections ORDER BY event_id"
            ).fetchall()
        ]

        for event_id in event_ids:
            sections_by_group = _load_event_sections(con, event_id)
            feature_values: dict[str, float] = {}
            hit_rows: list[tuple[str, str, str, str, int, float]] = []

            for section_group in SECTION_GROUPS:
                text = sections_by_group.get(section_group, "")
                word_count = len(tokenize(text))
                feature_values[f"{section_group}.word_count"] = float(word_count)
                topic_counts = {
                    topic: count_topic_mentions(text, keywords)
                    for topic, keywords in TOPIC_KEYWORDS.items()
                }
                total_topic_mentions = sum(topic_counts.values())

                for topic, keywords in TOPIC_KEYWORDS.items():
                    topic_count = topic_counts[topic]
                    topic_rate = _safe_rate(topic_count, word_count)
                    topic_share = _safe_rate(topic_count, total_topic_mentions)
                    feature_values[f"{section_group}.{topic}.count"] = float(topic_count)
                    feature_values[f"{section_group}.{topic}.rate"] = topic_rate
                    feature_values[f"{section_group}.{topic}.share"] = topic_share
                    feature_values[f"{section_group}.{topic}.mentioned"] = float(topic_count > 0)

                    for keyword in keywords:
                        keyword_count = count_keyword_mentions(text, keyword)
                        if keyword_count:
                            hit_rows.append(
                                (
                                    event_id,
                                    section_group,
                                    topic,
                                    keyword,
                                    keyword_count,
                                    _safe_rate(keyword_count, word_count),
                                )
                            )

            feature_values.update(_topic_sentiment_features(con, event_id))
            feature_values.update(_previous_event_delta_features(con, event_id, feature_values))

            con.execute(
                "DELETE FROM keyword_topic_hits WHERE event_id = ?",
                [event_id],
            )
            con.execute(
                "DELETE FROM model_features WHERE event_id = ? AND feature_set = ?",
                [event_id, FEATURE_SET],
            )

            for hit_row in hit_rows:
                con.execute(
                    """
                    INSERT INTO keyword_topic_hits (
                        event_id, section_group, topic, keyword, keyword_count, keyword_rate
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    list(hit_row),
                )
                hits_written += 1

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
        "Topic keyword features completed: events=%s features=%s hits=%s",
        events_scored,
        features_written,
        hits_written,
    )
    return TopicKeywordResult(
        events_scored=events_scored,
        features_written=features_written,
        hits_written=hits_written,
    )


def inspect_topic_features(
    db_path: str | Path | None = None,
    topic: str = "ai",
    section_group: str = "full_transcript",
    metric: str = "rate",
    limit: int = 10,
) -> list[TopicInspectionRow]:
    feature_name = f"{section_group}.{topic}.{metric}"
    con = duckdb.connect(str(db_path), read_only=True) if db_path else connect()
    with con:
        rows = con.execute(
            """
            SELECT
                e.event_id,
                e.ticker,
                CAST(e.earnings_date AS VARCHAR) AS earnings_date,
                mf.feature_name,
                mf.feature_value
            FROM model_features mf
            JOIN earnings_events e USING (event_id)
            WHERE mf.feature_set = ? AND mf.feature_name = ?
            ORDER BY mf.feature_value DESC
            LIMIT ?
            """,
            [FEATURE_SET, feature_name, limit],
        ).fetchall()

    return [
        TopicInspectionRow(
            event_id=event_id,
            ticker=ticker,
            earnings_date=earnings_date,
            feature_name=row_feature_name,
            feature_value=feature_value,
        )
        for event_id, ticker, earnings_date, row_feature_name, feature_value in rows
    ]


def count_topic_mentions(text: str, keywords: tuple[str, ...]) -> int:
    return sum(count_keyword_mentions(text, keyword) for keyword in keywords)


def count_keyword_mentions(text: str, keyword: str) -> int:
    pattern = _keyword_pattern(keyword)
    return len(pattern.findall(text))


def _load_event_sections(con, event_id: str) -> dict[str, str]:
    rows = con.execute(
        """
        SELECT section_type, text
        FROM transcript_sections
        WHERE event_id = ?
        ORDER BY section_type, sequence
        """,
        [event_id],
    ).fetchall()
    sections: dict[str, list[str]] = {}
    for section_type, text in rows:
        sections.setdefault(section_type, []).append(text)

    return {
        "full_transcript": "\n".join(
            sections.get("prepared_remarks", []) + sections.get("q_and_a", [])
        ),
        "prepared_remarks": "\n".join(sections.get("prepared_remarks", [])),
        "q_and_a": "\n".join(sections.get("q_and_a", [])),
        "analyst_question": "\n".join(sections.get("analyst_question", [])),
        "management_answer": "\n".join(sections.get("management_answer", [])),
    }


def _topic_sentiment_features(con, event_id: str) -> dict[str, float]:
    features: dict[str, float] = {}
    rows = con.execute(
        """
        SELECT section_type, chunk_text, sentiment_score, word_count
        FROM finbert_chunk_scores
        WHERE event_id = ? AND chunk_text IS NOT NULL
        """,
        [event_id],
    ).fetchall()

    for topic, keywords in TOPIC_KEYWORDS.items():
        for section_group in SECTION_GROUPS:
            matching_rows = [
                (sentiment_score, word_count)
                for section_type, chunk_text, sentiment_score, word_count in rows
                if _section_matches_group(section_type, section_group)
                and count_topic_mentions(chunk_text, keywords) > 0
            ]
            total_words = sum(word_count for _, word_count in matching_rows)
            weighted_sentiment = (
                sum(sentiment * word_count for sentiment, word_count in matching_rows) / total_words
                if total_words
                else 0.0
            )
            features[f"{section_group}.{topic}.finbert_sentiment_mean"] = weighted_sentiment
            features[f"{section_group}.{topic}.finbert_chunk_count"] = float(len(matching_rows))

    return features


def _previous_event_delta_features(
    con,
    event_id: str,
    feature_values: dict[str, float],
) -> dict[str, float]:
    previous_event_id = con.execute(
        """
        SELECT previous.event_id
        FROM earnings_events current
        JOIN earnings_events previous
            ON current.ticker = previous.ticker
            AND previous.earnings_date < current.earnings_date
        WHERE current.event_id = ?
        ORDER BY previous.earnings_date DESC
        LIMIT 1
        """,
        [event_id],
    ).fetchone()
    if not previous_event_id:
        return {}

    previous_features = dict(
        con.execute(
            """
            SELECT feature_name, feature_value
            FROM model_features
            WHERE event_id = ? AND feature_set = ?
            """,
            [previous_event_id[0], FEATURE_SET],
        ).fetchall()
    )

    deltas: dict[str, float] = {}
    for topic in TOPIC_KEYWORDS:
        for base_name in (
            f"full_transcript.{topic}.rate",
            f"full_transcript.{topic}.share",
            f"full_transcript.{topic}.finbert_sentiment_mean",
        ):
            if base_name in previous_features:
                suffix = base_name.rsplit(".", maxsplit=1)[-1]
                deltas[f"{base_name}_delta_prev"] = feature_values.get(base_name, 0.0) - previous_features[
                    base_name
                ]
                if suffix == "rate":
                    deltas[f"previous_quarter.{topic}.keyword_rate_delta"] = deltas[
                        f"{base_name}_delta_prev"
                    ]
                elif suffix == "share":
                    deltas[f"previous_quarter.{topic}.emphasis_share_delta"] = deltas[
                        f"{base_name}_delta_prev"
                    ]
                elif suffix == "finbert_sentiment_mean":
                    deltas[f"previous_quarter.{topic}.sentiment_delta"] = deltas[
                        f"{base_name}_delta_prev"
                    ]
    return deltas


def _section_matches_group(section_type: str, section_group: str) -> bool:
    if section_group == "full_transcript":
        return section_type in {"prepared_remarks", "q_and_a"}
    return section_type == section_group


def _keyword_pattern(keyword: str) -> re.Pattern[str]:
    escaped = re.escape(keyword.lower()).replace(r"\ ", r"\s+")
    return re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", re.IGNORECASE)


def _safe_rate(numerator: int | float, denominator: int | float) -> float:
    if denominator <= 0:
        return 0.0
    return float(numerator) / float(denominator)
