from __future__ import annotations

from pathlib import Path

import duckdb

from earnings_signal.db import init_db
from earnings_signal.ingest_transcripts import ingest_transcript_csv
from earnings_signal.preprocess_transcripts import (
    normalize_transcript_text,
    preprocess_all_transcripts,
    quality_check_sections,
    segment_transcript,
    split_into_sentence_chunks,
)


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_earnings_transcript.txt"


def test_normalize_transcript_text_removes_boilerplate_and_operator_instructions() -> None:
    raw = """
    This transcript has been edited for clarity.

    Prepared remarks
    Jane Smith -- Chief Executive Officer
    [Operator Instructions] We had a strong quarter.

    Q&A
    """

    normalized = normalize_transcript_text(raw)

    assert "edited for clarity" not in normalized
    assert "[Operator Instructions]" not in normalized
    assert "Prepared Remarks" in normalized
    assert "Question-and-Answer Session" in normalized


def test_segment_transcript_detects_prepared_qa_and_speaker_roles() -> None:
    raw = FIXTURE_PATH.read_text(encoding="utf-8")

    sections = segment_transcript(raw)
    section_types = {section.section_type for section in sections}
    report = quality_check_sections(sections)

    assert report.ok
    assert "prepared_remarks" in section_types
    assert "q_and_a" in section_types
    assert "management_remarks" in section_types
    assert "analyst_question" in section_types
    assert "management_answer" in section_types

    analyst_sections = [section for section in sections if section.section_type == "analyst_question"]
    assert analyst_sections
    assert analyst_sections[0].speaker == "Alex Morgan"
    assert "guidance" in analyst_sections[0].text


def test_segment_transcript_handles_three_line_speaker_labels() -> None:
    raw = """
    Prepared Remarks:
    Jane Smith
    --
    Chief Executive Officer
    We delivered durable revenue growth and improved operating margins this quarter.

    Questions & Answers:
    Alex Morgan
    --
    Analyst
    Can you discuss whether demand changed late in the quarter?
    Jane Smith
    --
    Chief Executive Officer
    Demand remained resilient, and we continue to invest carefully.
    """

    sections = segment_transcript(raw)

    assert any(section.section_type == "analyst_question" for section in sections)
    assert any(section.section_type == "management_answer" for section in sections)


def test_segment_transcript_handles_webcast_question_boundary() -> None:
    raw = """
    Prepared Remarks:
    Travis Axelrod
    --
    Head of Investor Relations
    We will discuss forward-looking statements before opening remarks.
    Elon Musk
    --
    Chief Executive Officer
    We made progress in manufacturing and autonomy.
    OK. Let's start with investor Q&A. The first question is about production.
    Elon Musk
    --
    Chief Executive Officer
    Production remains a major focus for the team.
    Tony Sacconaghi
    --
    AllianceBernstein -- Analyst
    Can you explain the cost structure for the next vehicle?
    """

    sections = segment_transcript(raw)
    section_types = {section.section_type for section in sections}

    assert "prepared_remarks" in section_types
    assert "q_and_a" in section_types
    assert "management_answer" in section_types
    assert "analyst_question" in section_types


def test_segment_transcript_handles_alphabet_pdf_question_boundary_and_inline_speakers() -> None:
    raw = """
    Operator: Welcome, everyone. Thank you for standing by for the Alphabet First Quarter 2026 Earnings Conference Call.
    Jim Friedland, Head of Investor Relations: Good afternoon everyone, and welcome to Alphabet's earnings conference call.
    Sundar Pichai, CEO, Alphabet and Google: It was a terrific quarter for Alphabet. Cloud accelerated again this quarter due to strong demand for our AI products and infrastructure.
    Anat Ashkenazi, SVP and CFO, Alphabet and Google: We had an outstanding first quarter, delivering our eleventh consecutive quarter of double digit revenue growth.
    Sundar, Philipp and I will now take your questions.
    Operator: Thank you. As a reminder, to ask a question, you will need to press star one.
    Your first question comes from Brian Nowak with Morgan Stanley. Your line is now open.
    Brian Nowak (Morgan Stanley): Thanks for taking my questions. Can you talk about compute constraints and the Search opportunity?
    Sundar Pichai, CEO, Alphabet and Google: Thanks, Brian. We are taking advantage of our investments in Gemini models and applying them in Search across multiple user surfaces.
    Operator: Your next question comes from Doug Anmuth with JP Morgan. Your line is now open.
    Douglas Anmuth (JP Morgan): Can you discuss CapEx and the Cloud backlog opportunity over the next several quarters?
    Anat Ashkenazi, SVP and CFO, Alphabet and Google: We are increasing CapEx thoughtfully to meet the robust demand we are seeing across Cloud and our AI infrastructure.
    """

    sections = segment_transcript(raw)
    section_types = {section.section_type for section in sections}
    report = quality_check_sections(sections)

    assert report.ok
    assert "prepared_remarks" in section_types
    assert "q_and_a" in section_types
    assert "analyst_question" in section_types
    assert "management_answer" in section_types


def test_split_into_sentence_chunks_respects_word_limit() -> None:
    text = "First sentence has useful context. Second sentence adds more context. Third sentence ends."

    chunks = split_into_sentence_chunks(text, max_words=8)

    assert len(chunks) >= 2
    assert all(len(chunk.split()) <= 8 for chunk in chunks)


def test_preprocess_all_transcripts_writes_cleaned_sections(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    csv_path = tmp_path / "transcripts.csv"
    transcript = FIXTURE_PATH.read_text(encoding="utf-8").replace('"', '""')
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
    result = preprocess_all_transcripts(db_path)

    assert result.transcripts_processed == 1
    assert result.sections_written >= 5
    assert not result.warnings

    with duckdb.connect(str(db_path)) as con:
        section_types = {
            row[0]
            for row in con.execute(
                "SELECT DISTINCT section_type FROM transcript_sections ORDER BY section_type"
            ).fetchall()
        }
        raw_count = con.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0]

    assert raw_count == 1
    assert {"prepared_remarks", "q_and_a", "analyst_question", "management_answer"}.issubset(
        section_types
    )
