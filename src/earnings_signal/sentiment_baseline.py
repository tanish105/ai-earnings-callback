from __future__ import annotations

import csv
import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from earnings_signal.config import PROJECT_ROOT
from earnings_signal.db import connect, init_db

logger = logging.getLogger(__name__)

SEED_LEXICON_PATH = PROJECT_ROOT / "config" / "loughran_mcdonald_seed.csv"
DEFAULT_FULL_DICTIONARY_PATH = PROJECT_ROOT / "data" / "raw" / (
    "Loughran-McDonald_MasterDictionary_1993-2025.csv"
)
FEATURE_SET = "lm_dictionary_v1"
TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z']*\b")
CATEGORIES = (
    "positive",
    "negative",
    "uncertainty",
    "litigious",
    "strong_modal",
    "weak_modal",
)
SECTION_GROUPS = (
    "full_transcript",
    "prepared_remarks",
    "q_and_a",
    "analyst_question",
    "management_answer",
)


@dataclass(frozen=True)
class FinancialLexicon:
    path: Path
    categories_by_word: dict[str, frozenset[str]]

    @property
    def word_count(self) -> int:
        return len(self.categories_by_word)


@dataclass(frozen=True)
class SectionSentimentScore:
    section_group: str
    word_count: int
    category_counts: dict[str, int]

    def feature_values(self) -> dict[str, float]:
        values: dict[str, float] = {f"{self.section_group}.word_count": float(self.word_count)}
        denominator = self.word_count or 1
        positive = self.category_counts["positive"]
        negative = self.category_counts["negative"]

        for category in CATEGORIES:
            count = self.category_counts[category]
            values[f"{self.section_group}.{category}_count"] = float(count)
            values[f"{self.section_group}.{category}_rate"] = count / denominator

        values[f"{self.section_group}.net_positive_count"] = float(positive - negative)
        values[f"{self.section_group}.net_positive_rate"] = (positive - negative) / denominator
        values[f"{self.section_group}.negative_to_positive_ratio"] = negative / max(positive, 1)
        return values


@dataclass(frozen=True)
class SentimentBaselineResult:
    events_scored: int
    features_written: int
    lexicon_path: Path
    lexicon_word_count: int


@dataclass(frozen=True)
class SentimentInspectionRow:
    event_id: str
    ticker: str
    company_name: str
    earnings_date: str
    feature_name: str
    feature_value: float


def load_loughran_mcdonald_lexicon(
    dictionary_path: str | Path | None = None,
) -> FinancialLexicon:
    path = Path(dictionary_path) if dictionary_path else DEFAULT_FULL_DICTIONARY_PATH
    if not path.exists():
        logger.warning(
            "Full Loughran-McDonald dictionary not found at %s; using seed lexicon at %s",
            path,
            SEED_LEXICON_PATH,
        )
        path = SEED_LEXICON_PATH

    categories_by_word: dict[str, frozenset[str]] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        normalized_fields = {_normalize_field(field): field for field in reader.fieldnames or []}
        word_field = normalized_fields.get("word")
        if not word_field:
            raise ValueError(f"Lexicon file must include a Word/word column: {path}")

        category_fields = {
            category: normalized_fields.get(category)
            for category in CATEGORIES
            if normalized_fields.get(category)
        }
        if not category_fields:
            raise ValueError(f"Lexicon file has no recognized sentiment category columns: {path}")

        for row in reader:
            word = row[word_field].strip().upper()
            if not word:
                continue
            categories = {
                category
                for category, field in category_fields.items()
                if _is_lm_category_member(row.get(field, ""))
            }
            if categories:
                categories_by_word[word] = frozenset(categories)

    return FinancialLexicon(path=path, categories_by_word=categories_by_word)


def score_text(text: str, lexicon: FinancialLexicon) -> SectionSentimentScore:
    tokens = tokenize(text)
    counts = Counter({category: 0 for category in CATEGORIES})
    for token in tokens:
        for category in lexicon.categories_by_word.get(token, ()):
            counts[category] += 1

    return SectionSentimentScore(
        section_group="text",
        word_count=len(tokens),
        category_counts={category: counts[category] for category in CATEGORIES},
    )


def score_event_sections(
    sections_by_type: dict[str, list[str]],
    lexicon: FinancialLexicon,
) -> list[SectionSentimentScore]:
    scores: list[SectionSentimentScore] = []
    full_text = "\n".join(
        sections_by_type.get("prepared_remarks", []) + sections_by_type.get("q_and_a", [])
    )
    section_texts = {
        "full_transcript": full_text,
        "prepared_remarks": "\n".join(sections_by_type.get("prepared_remarks", [])),
        "q_and_a": "\n".join(sections_by_type.get("q_and_a", [])),
        "analyst_question": "\n".join(sections_by_type.get("analyst_question", [])),
        "management_answer": "\n".join(sections_by_type.get("management_answer", [])),
    }

    for section_group in SECTION_GROUPS:
        base_score = score_text(section_texts[section_group], lexicon)
        scores.append(
            SectionSentimentScore(
                section_group=section_group,
                word_count=base_score.word_count,
                category_counts=base_score.category_counts,
            )
        )
    return scores


def compute_lm_sentiment_features(
    db_path: str | Path | None = None,
    dictionary_path: str | Path | None = None,
) -> SentimentBaselineResult:
    init_db(db_path) if db_path else init_db()
    lexicon = load_loughran_mcdonald_lexicon(dictionary_path)
    con = connect(db_path) if db_path else connect()
    events_scored = 0
    features_written = 0

    with con:
        event_ids = [
            row[0]
            for row in con.execute(
                "SELECT DISTINCT event_id FROM transcript_sections ORDER BY event_id"
            ).fetchall()
        ]

        for event_id in event_ids:
            rows = con.execute(
                """
                SELECT section_type, text
                FROM transcript_sections
                WHERE event_id = ?
                ORDER BY section_type, sequence
                """,
                [event_id],
            ).fetchall()
            sections_by_type: dict[str, list[str]] = {}
            for section_type, text in rows:
                sections_by_type.setdefault(section_type, []).append(text)

            feature_values: dict[str, float] = {}
            for score in score_event_sections(sections_by_type, lexicon):
                feature_values.update(score.feature_values())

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
        "LM sentiment features completed: events=%s features=%s lexicon=%s words=%s",
        events_scored,
        features_written,
        lexicon.path,
        lexicon.word_count,
    )
    return SentimentBaselineResult(
        events_scored=events_scored,
        features_written=features_written,
        lexicon_path=lexicon.path,
        lexicon_word_count=lexicon.word_count,
    )


def inspect_lm_sentiment_distribution(
    db_path: str | Path | None = None,
    feature_name: str = "full_transcript.net_positive_rate",
    limit: int = 5,
) -> tuple[list[SentimentInspectionRow], list[SentimentInspectionRow]]:
    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    with con:
        positive_rows = _fetch_inspection_rows(con, feature_name, "DESC", limit)
        negative_rows = _fetch_inspection_rows(con, feature_name, "ASC", limit)
    return positive_rows, negative_rows


def tokenize(text: str) -> list[str]:
    return [match.group(0).upper().replace("'", "") for match in TOKEN_RE.finditer(text)]


def _normalize_field(field: str) -> str:
    return field.strip().lower().replace(" ", "_").replace("-", "_")


def _is_lm_category_member(value: object) -> bool:
    if value is None:
        return False
    text = str(value).strip()
    if not text:
        return False
    try:
        return int(float(text)) > 0
    except ValueError:
        return text.lower() in {"true", "yes", "y", "x"}


def _fetch_inspection_rows(
    con,
    feature_name: str,
    direction: str,
    limit: int,
) -> list[SentimentInspectionRow]:
    rows = con.execute(
        f"""
        SELECT
            mf.event_id,
            e.ticker,
            e.company_name,
            CAST(e.earnings_date AS VARCHAR) AS earnings_date,
            mf.feature_name,
            mf.feature_value
        FROM model_features mf
        JOIN earnings_events e USING (event_id)
        WHERE mf.feature_set = ? AND mf.feature_name = ?
        ORDER BY mf.feature_value {direction}
        LIMIT ?
        """,
        [FEATURE_SET, feature_name, limit],
    ).fetchall()
    return [
        SentimentInspectionRow(
            event_id=event_id,
            ticker=ticker,
            company_name=company_name,
            earnings_date=earnings_date,
            feature_name=row_feature_name,
            feature_value=feature_value,
        )
        for event_id, ticker, company_name, earnings_date, row_feature_name, feature_value in rows
    ]
