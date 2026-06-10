from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from earnings_signal.config import DATA_DIR, RAW_DATA_DIR
from earnings_signal.db import connect, init_db
from earnings_signal.ingest_transcripts import ingest_transcript_csv
from earnings_signal.preprocess_transcripts import preprocess_all_transcripts

logger = logging.getLogger(__name__)

DEFAULT_SOURCES_PATH = Path("config/stage2_review_sources.csv")
DEFAULT_OUTPUT_DIR = DATA_DIR / "stage2_review"
DEFAULT_TRANSCRIPT_CSV = RAW_DATA_DIR / "stage2_review_transcripts.csv"
DEFAULT_REVIEW_CSV = DEFAULT_OUTPUT_DIR / "stage2_review_report.csv"

ARTICLE_START_RE = re.compile(r"^Prepared Remarks:?$", re.IGNORECASE)
ARTICLE_END_RE = re.compile(
    r"^(call participants:?|this article is a transcript|stocks mentioned)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Stage2ReviewResult:
    source_count: int
    transcript_csv: Path
    review_csv: Path
    reviewed_count: int
    pass_count: int


def build_stage2_review_dataset(
    sources_path: str | Path = DEFAULT_SOURCES_PATH,
    output_csv: str | Path = DEFAULT_TRANSCRIPT_CSV,
) -> Path:
    sources_path = Path(sources_path)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    sources = list(csv.DictReader(sources_path.open(newline="", encoding="utf-8")))
    rows: list[dict[str, object]] = []

    for source in sources:
        logger.info("Fetching transcript source: %s", source["source_url"])
        transcript_text = fetch_transcript_text(source["source_url"])
        rows.append(
            {
                **source,
                "transcript_text": transcript_text,
                "source_url": source["source_url"],
            }
        )

    pd.DataFrame(rows).to_csv(output_csv, index=False)
    logger.info("Wrote Stage 2 review transcript CSV: %s", output_csv)
    return output_csv


def fetch_transcript_text(url: str) -> str:
    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0 ai-earnings-callback transcript review"},
        timeout=30,
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    lines = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]
    transcript_lines = _slice_article_text(lines)
    text = "\n".join(transcript_lines).strip()
    has_qa_heading = (
        "Questions and Answers" in text
        or "Questions & Answers" in text
        or "Question-and-Answer Session" in text
        or "move over to investor questions" in text.lower()
        or "move over to analyst questions" in text.lower()
        or "go to investor questions" in text.lower()
        or "go to analyst questions" in text.lower()
        or "start with investor q&a" in text.lower()
        or "get in some analyst questions" in text.lower()
    )
    if "Prepared Remarks" not in text or not has_qa_heading:
        raise ValueError(f"Could not extract transcript body cleanly from {url}")
    return text


def run_stage2_review(
    db_path: str | Path | None = None,
    sources_path: str | Path = DEFAULT_SOURCES_PATH,
    transcript_csv: str | Path = DEFAULT_TRANSCRIPT_CSV,
    review_csv: str | Path = DEFAULT_REVIEW_CSV,
) -> Stage2ReviewResult:
    transcript_csv_path = build_stage2_review_dataset(sources_path, transcript_csv)
    review_csv = Path(review_csv)
    review_csv.parent.mkdir(parents=True, exist_ok=True)

    init_db(db_path) if db_path else init_db()
    ingest_transcript_csv(transcript_csv_path, db_path)
    preprocess_all_transcripts(db_path)

    rows = _build_review_rows(db_path)
    pd.DataFrame(rows).to_csv(review_csv, index=False)
    pass_count = sum(row["manual_review_status"] == "pass" for row in rows)

    return Stage2ReviewResult(
        source_count=len(rows),
        transcript_csv=transcript_csv_path,
        review_csv=review_csv,
        reviewed_count=len(rows),
        pass_count=pass_count,
    )


def _slice_article_text(lines: list[str]) -> list[str]:
    start = 0
    for idx, line in enumerate(lines):
        if ARTICLE_START_RE.match(line) and idx > 0 and not lines[idx - 1].lower().startswith("contents"):
            start = idx
            break

    end = len(lines)
    for idx in range(start + 5, len(lines)):
        if ARTICLE_END_RE.match(lines[idx]):
            end = idx
            break

    sliced = lines[start:end]
    cleaned: list[str] = []
    skip_prefixes = (
        "Image:",
        "Image source:",
        "By Motley Fool",
        "Data source:",
        "NYSE:",
        "NASDAQ:",
        "Contents:",
    )
    for line in sliced:
        if line.startswith(skip_prefixes):
            continue
        cleaned.append(line)
    return cleaned


def _build_review_rows(db_path: str | Path | None = None) -> list[dict[str, object]]:
    con = connect(db_path) if db_path else connect()
    with con:
        rows = con.execute(
            """
            SELECT
                e.event_id,
                e.ticker,
                e.company_name,
                e.earnings_date,
                COUNT(*) AS section_count,
                SUM(CASE WHEN s.section_type = 'prepared_remarks' THEN 1 ELSE 0 END) AS prepared_count,
                SUM(CASE WHEN s.section_type = 'q_and_a' THEN 1 ELSE 0 END) AS qa_count,
                SUM(CASE WHEN s.section_type = 'analyst_question' THEN 1 ELSE 0 END) AS analyst_question_count,
                SUM(CASE WHEN s.section_type = 'management_answer' THEN 1 ELSE 0 END) AS management_answer_count,
                SUM(s.word_count) AS total_section_words
            FROM earnings_events e
            LEFT JOIN transcript_sections s USING (event_id)
            GROUP BY e.event_id, e.ticker, e.company_name, e.earnings_date
            ORDER BY e.ticker, e.earnings_date
            """
        ).fetchall()

    review_rows: list[dict[str, object]] = []
    for (
        event_id,
        ticker,
        company_name,
        earnings_date,
        section_count,
        prepared_count,
        qa_count,
        analyst_question_count,
        management_answer_count,
        total_section_words,
    ) in rows:
        status = _review_status(
            prepared_count,
            qa_count,
            analyst_question_count,
            management_answer_count,
            total_section_words,
        )
        review_rows.append(
            {
                "event_id": event_id,
                "ticker": ticker,
                "company_name": company_name,
                "earnings_date": earnings_date,
                "section_count": section_count,
                "prepared_count": prepared_count,
                "qa_count": qa_count,
                "analyst_question_count": analyst_question_count,
                "management_answer_count": management_answer_count,
                "total_section_words": total_section_words,
                "manual_review_status": status,
                "review_notes": _review_notes(
                    prepared_count,
                    qa_count,
                    analyst_question_count,
                    management_answer_count,
                    total_section_words,
                ),
            }
        )
    return review_rows


def _review_status(
    prepared_count: int,
    qa_count: int,
    analyst_question_count: int,
    management_answer_count: int,
    total_section_words: int,
) -> str:
    if (
        prepared_count >= 1
        and qa_count >= 1
        and analyst_question_count >= 1
        and management_answer_count >= 1
        and total_section_words >= 1000
    ):
        return "pass"
    return "needs_manual_inspection"


def _review_notes(
    prepared_count: int,
    qa_count: int,
    analyst_question_count: int,
    management_answer_count: int,
    total_section_words: int,
) -> str:
    notes: list[str] = []
    if prepared_count < 1:
        notes.append("missing prepared remarks")
    if qa_count < 1:
        notes.append("missing q&a")
    if analyst_question_count < 1:
        notes.append("missing analyst questions")
    if management_answer_count < 1:
        notes.append("missing management answers")
    if total_section_words < 1000:
        notes.append("low extracted word count")
    return "; ".join(notes) if notes else "section boundaries and speaker roles detected"
