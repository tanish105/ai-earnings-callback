from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from earnings_signal.db import connect, init_db
from earnings_signal.finbert_sentiment import DEFAULT_FINBERT_MODEL, get_finbert_evidence
from earnings_signal.sentiment_baseline import CATEGORIES as LM_CATEGORIES
from earnings_signal.topic_keywords import TOPIC_KEYWORDS, _keyword_pattern

DISCLAIMER = (
    "This is not financial advice. This tool analyzes the language used in an earnings call and "
    "compares it to what happened after similar calls historically. It does not know the future, "
    "does not account for your personal financial situation, and can be wrong - sometimes "
    "confidently wrong. Please do your own research and consult a licensed financial advisor "
    "before making investment decisions."
)

LEAF_SECTION_TYPES = ("prepared_remarks", "q_and_a", "analyst_question", "management_answer")
RANKING_SECTION_GROUP = "full_transcript"

TOPIC_PLAIN_LANGUAGE_TEMPLATES: dict[str, dict[str, str]] = {
    "guidance": {
        "supports_bullish": "Management's forward guidance language leaned positive.",
        "supports_bearish": "Management's forward guidance language leaned cautious or negative.",
        "mixed": "Guidance language was present but did not lean clearly positive or negative.",
    },
    "headwinds": {
        "supports_bullish": "Headwinds were mentioned, but in a relatively reassuring tone.",
        "supports_bearish": "Talk of headwinds or pressures leaned negative in tone.",
        "mixed": "Headwinds came up without a clear positive or negative lean.",
    },
    "demand": {
        "supports_bullish": "Commentary on customer demand leaned positive.",
        "supports_bearish": "Commentary on customer demand leaned soft or negative.",
        "mixed": "Demand was discussed without a clear positive or negative lean.",
    },
    "pricing": {
        "supports_bullish": "Pricing and discounting commentary leaned positive.",
        "supports_bearish": "Pricing and discounting commentary leaned negative, suggesting pressure.",
        "mixed": "Pricing was discussed without a clear positive or negative lean.",
    },
    "margins": {
        "supports_bullish": "Margin and profitability commentary leaned positive.",
        "supports_bearish": "Margin and profitability commentary leaned negative.",
        "mixed": "Margins were discussed without a clear positive or negative lean.",
    },
    "inventory": {
        "supports_bullish": "Inventory and supply commentary leaned positive.",
        "supports_bearish": "Inventory and supply commentary leaned negative, suggesting imbalance.",
        "mixed": "Inventory was discussed without a clear positive or negative lean.",
    },
    "restructuring": {
        "supports_bullish": "Restructuring-related commentary leaned reassuring in tone.",
        "supports_bearish": "Restructuring, layoffs, or cost-cutting commentary leaned negative in tone.",
        "mixed": "Restructuring topics came up without a clear positive or negative lean.",
    },
    "ai": {
        "supports_bullish": "AI-related commentary leaned positive in tone.",
        "supports_bearish": "AI-related commentary leaned cautious or negative in tone.",
        "mixed": "AI was discussed without a clear positive or negative lean.",
    },
    "macro": {
        "supports_bullish": "Macroeconomic commentary leaned positive or reassuring.",
        "supports_bearish": "Macroeconomic commentary leaned negative or cautious.",
        "mixed": "Macro conditions were discussed without a clear positive or negative lean.",
    },
}


@dataclass(frozen=True)
class EvidenceExcerpt:
    section_type: str
    text: str
    sentiment_label: str


@dataclass(frozen=True)
class ReasonCard:
    theme: str
    direction: str
    strength: str
    plain_language: str
    matched_keywords: list[str] = field(default_factory=list)
    evidence_excerpts: list[EvidenceExcerpt] = field(default_factory=list)


@dataclass(frozen=True)
class SignalExplanation:
    event_id: str
    ticker: str
    company_name: str
    earnings_date: date
    signal: str
    confidence_label: str
    data_maturity_label: str
    top_reasons: list[ReasonCard]
    lm_word_counts: dict[str, int]
    tone_shift_notes: list[str]
    disclaimer: str = DISCLAIMER


def build_signal_explanation(
    event_id: str,
    db_path: str | Path | None = None,
    evidence_limit: int = 3,
) -> SignalExplanation:
    positive_evidence, negative_evidence = get_finbert_evidence(
        db_path=db_path,
        event_id=event_id,
        limit=evidence_limit,
        model_name=DEFAULT_FINBERT_MODEL,
    )

    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    with con:
        event_row = con.execute(
            """
            SELECT ticker, company_name, earnings_date
            FROM earnings_events
            WHERE event_id = ?
            """,
            [event_id],
        ).fetchone()
        if event_row is None:
            raise ValueError(f"No earnings event found for event_id={event_id}")
        ticker, company_name, earnings_date = event_row

        signal_row = _select_primary_signal(con, event_id)
        if signal_row is None:
            raise ValueError(f"No signal_outputs found for event_id={event_id}")
        model_name, signal, confidence = signal_row

        feature_rows = con.execute(
            """
            SELECT feature_set || ':' || feature_name AS feature_key, feature_value
            FROM model_features
            WHERE event_id = ? AND feature_value IS NOT NULL
            """,
            [event_id],
        ).fetchall()
        feature_values = {feature_key: feature_value for feature_key, feature_value in feature_rows}

        tone_shift_notes, agree = _tone_notes_and_agreement(feature_values)
        confidence_label = _bucket_confidence(confidence)
        if agree is False:
            confidence_label = _cap_confidence_label(confidence_label, "Moderate")

        top_reasons = _build_topic_reason_cards(
            con,
            event_id,
            feature_values,
            evidence_limit=evidence_limit,
            positive_evidence=positive_evidence,
            negative_evidence=negative_evidence,
        )
        lm_word_counts = _lm_word_counts(feature_values)
        data_maturity_label = _data_maturity_label(model_name)

    return SignalExplanation(
        event_id=event_id,
        ticker=ticker,
        company_name=company_name,
        earnings_date=earnings_date,
        signal=signal,
        confidence_label=confidence_label,
        data_maturity_label=data_maturity_label,
        top_reasons=top_reasons,
        lm_word_counts=lm_word_counts,
        tone_shift_notes=tone_shift_notes,
    )


def find_keyword_excerpt(
    con,
    event_id: str,
    section_type: str,
    keyword: str,
    context_words: int = 25,
) -> str | None:
    rows = con.execute(
        """
        SELECT text
        FROM transcript_sections
        WHERE event_id = ? AND section_type = ?
        ORDER BY sequence
        """,
        [event_id, section_type],
    ).fetchall()

    pattern = _keyword_pattern(keyword)
    for (text,) in rows:
        match = pattern.search(text)
        if not match:
            continue
        before_words = text[: match.start()].split()
        after_words = text[match.end() :].split()
        excerpt_words = (
            before_words[-context_words:] + [match.group(0)] + after_words[:context_words]
        )
        return " ".join(excerpt_words).strip()
    return None


def _select_primary_signal(con, event_id: str) -> tuple[str, str, float] | None:
    rows = con.execute(
        """
        SELECT model_name, signal, confidence, generated_at
        FROM signal_outputs
        WHERE event_id = ?
        ORDER BY
            CASE WHEN model_name LIKE '%rule%' THEN 0 ELSE 1 END,
            generated_at DESC
        """,
        [event_id],
    ).fetchall()
    if not rows:
        return None
    model_name, signal, confidence, _generated_at = rows[0]
    return model_name, signal, confidence


def _tone_notes_and_agreement(feature_values: dict[str, float]) -> tuple[list[str], bool | None]:
    notes: list[str] = []
    finbert_full = feature_values.get("finbert_v1:full_transcript.sentiment_score_mean")
    lm_full = feature_values.get("lm_dictionary_v1:full_transcript.net_positive_rate")

    agree: bool | None = None
    if finbert_full is not None and lm_full is not None and finbert_full != 0 and lm_full != 0:
        agree = (finbert_full > 0) == (lm_full > 0)
        if agree:
            notes.append(
                "Two independent readings of the call's tone (a transformer sentiment model and a "
                "finance word-list count) agree on the overall direction."
            )
        else:
            notes.append(
                "Two independent readings of the call's tone (a transformer sentiment model and a "
                "finance word-list count) disagree on the overall direction, so this read is less "
                "certain than it might otherwise look."
            )

    gap = feature_values.get("finbert_v1:prepared_vs_qa_sentiment_gap")
    if gap is not None and abs(gap) >= 0.05:
        if gap > 0:
            notes.append(
                "Tone was noticeably more positive in the prepared remarks than in the Q&A session, "
                "which can mean analysts' follow-up questions surfaced more caution than the "
                "scripted opening."
            )
        else:
            notes.append(
                "Tone was noticeably more positive in the Q&A session than in the prepared remarks, "
                "which can mean management sounded more confident answering questions live than in "
                "the scripted opening."
            )

    qa_negative_gap = feature_values.get("finbert_v1:qa_negative_minus_prepared_negative")
    if qa_negative_gap is not None and qa_negative_gap >= 0.05:
        notes.append(
            "Negative-toned language increased from the prepared remarks to the Q&A session."
        )

    return notes, agree


def _build_topic_reason_cards(
    con,
    event_id: str,
    feature_values: dict[str, float],
    evidence_limit: int,
    positive_evidence: list,
    negative_evidence: list,
) -> list[ReasonCard]:
    contributions: list[tuple[str, float, float]] = []
    for topic in TOPIC_KEYWORDS:
        sentiment_mean = feature_values.get(
            f"keyword_topics_v1:{RANKING_SECTION_GROUP}.{topic}.finbert_sentiment_mean", 0.0
        )
        rate = feature_values.get(f"keyword_topics_v1:{RANKING_SECTION_GROUP}.{topic}.rate", 0.0)
        contribution = sentiment_mean * rate
        contributions.append((topic, contribution, sentiment_mean))

    ranked = sorted(contributions, key=lambda item: abs(item[1]), reverse=True)
    top_ranked = [item for item in ranked if item[1] != 0.0][:5] or ranked[:3]

    reason_cards: list[ReasonCard] = []
    for topic, contribution, sentiment_mean in top_ranked:
        direction = _direction_from_score(contribution)
        strength = _bucket_magnitude(abs(sentiment_mean))
        plain_language = TOPIC_PLAIN_LANGUAGE_TEMPLATES[topic][direction]
        matched_keywords = _top_matched_keywords(con, event_id, topic)
        evidence_excerpts = _gather_evidence_excerpts(
            con,
            event_id,
            matched_keywords,
            sentiment_label=_sentiment_label_from_score(sentiment_mean),
            limit=evidence_limit,
            fallback_rows=positive_evidence if sentiment_mean >= 0 else negative_evidence,
        )
        reason_cards.append(
            ReasonCard(
                theme=topic,
                direction=direction,
                strength=strength,
                plain_language=plain_language,
                matched_keywords=matched_keywords,
                evidence_excerpts=evidence_excerpts,
            )
        )
    return reason_cards


def _top_matched_keywords(con, event_id: str, topic: str, limit: int = 3) -> list[str]:
    rows = con.execute(
        """
        SELECT keyword
        FROM keyword_topic_hits
        WHERE event_id = ? AND section_group = ? AND topic = ?
        ORDER BY keyword_count DESC
        LIMIT ?
        """,
        [event_id, RANKING_SECTION_GROUP, topic, limit],
    ).fetchall()
    return [keyword for (keyword,) in rows]


def _gather_evidence_excerpts(
    con,
    event_id: str,
    matched_keywords: list[str],
    sentiment_label: str,
    limit: int,
    fallback_rows: list,
) -> list[EvidenceExcerpt]:
    excerpts: list[EvidenceExcerpt] = []
    for keyword in matched_keywords:
        for section_type in LEAF_SECTION_TYPES:
            excerpt_text = find_keyword_excerpt(con, event_id, section_type, keyword)
            if excerpt_text:
                excerpts.append(
                    EvidenceExcerpt(
                        section_type=section_type,
                        text=excerpt_text,
                        sentiment_label=sentiment_label,
                    )
                )
                break
        if len(excerpts) >= limit:
            break

    # No keyword-level hit in the transcript text (e.g. a topic ranked purely on a small chunk
    # count with no literal keyword match) - fall back to the strongest FinBERT-scored excerpts
    # for this event, reused across topics since they're not topic-scoped.
    if not excerpts:
        for row in fallback_rows[:limit]:
            excerpts.append(
                EvidenceExcerpt(
                    section_type=row.section_type,
                    text=" ".join(row.chunk_text.split()),
                    sentiment_label=sentiment_label,
                )
            )
    return excerpts


def _lm_word_counts(feature_values: dict[str, float]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for category in LM_CATEGORIES:
        value = feature_values.get(f"lm_dictionary_v1:full_transcript.{category}_count")
        if value is not None:
            counts[category] = int(value)
    return counts


def _data_maturity_label(model_name: str) -> str:
    if "rule" in model_name.lower():
        return "Rule-based read, not a trained prediction."
    return f"Experimental ML model ({model_name}), not yet promoted over the rule baseline."


def _direction_from_score(value: float) -> str:
    if value > 0:
        return "supports_bullish"
    if value < 0:
        return "supports_bearish"
    return "mixed"


def _sentiment_label_from_score(value: float) -> str:
    if value > 0.05:
        return "positive"
    if value < -0.05:
        return "negative"
    return "neutral"


def _bucket_magnitude(value: float) -> str:
    if value < 0.1:
        return "weak"
    if value < 0.3:
        return "moderate"
    return "strong"


def _bucket_confidence(confidence: float | None) -> str:
    if confidence is None:
        return "Low"
    if confidence < 0.45:
        return "Low"
    if confidence < 0.65:
        return "Moderate"
    return "High"


_CONFIDENCE_RANK = {"Low": 0, "Moderate": 1, "High": 2}


def _cap_confidence_label(label: str, cap: str) -> str:
    if _CONFIDENCE_RANK[label] > _CONFIDENCE_RANK[cap]:
        return cap
    return label
