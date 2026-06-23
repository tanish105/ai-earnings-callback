from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from earnings_signal.db import connect, init_db

logger = logging.getLogger(__name__)

PREPARED_HEADING_RE = re.compile(
    r"^\s*(prepared remarks|presentation|management discussion)\s*:?\s*$",
    re.IGNORECASE,
)
QA_HEADING_RE = re.compile(
    r"^\s*(question[- ]and[- ]answer session|questions (and|&|&) answers|q\s*&\s*a)\s*:?\s*$",
    re.IGNORECASE,
)
QA_BOUNDARY_RE = re.compile(
    r"\b((move|moving|moved)\s+(over|on)\s+to|go\s+to|get\s+in\s+some|start\s+with)\s+"
    r"(investor|analyst)\s+(questions|q\s*&\s*a)\b"
    r"|will\s+now\s+take\s+your\s+questions\b"
    r"|your\s+first\s+question\s+comes\s+from\b"
    r"|our\s+first\s+question\s+comes\s+from\b",
    re.IGNORECASE,
)
OPERATOR_INSTRUCTIONS_RE = re.compile(r"\[\s*operator instructions\s*\]", re.IGNORECASE)
SPEAKER_RE = re.compile(
    r"^\s*(?P<name>[A-Z][A-Za-z .,'-]{1,80})\s+(?:--|-|:)\s+(?P<title>[A-Za-z0-9 &.,'/-]{2,120})\s*$"
)
INLINE_SPEAKER_RE = re.compile(
    r"^\s*(?P<name>[A-Z][A-Za-z .'-]{1,80})"
    r"(?:,\s*(?P<title>[A-Za-z0-9 &.,'/-]{2,120}))?"
    r"(?:\s*\((?P<firm>[A-Za-z0-9 &.,'/-]{2,120})\))?"
    r":\s*(?P<text>.+)$"
)
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

BOILERPLATE_PATTERNS = (
    re.compile(r"^\s*contents\s*:?\s*$", re.IGNORECASE),
    re.compile(r"^\s*(copyright|all rights reserved)\b.*$", re.IGNORECASE),
    re.compile(r"^\s*this transcript.*(edited|clarity|accuracy).*$", re.IGNORECASE),
    re.compile(r"^\s*forward-looking statements?.*$", re.IGNORECASE),
    re.compile(r"^\s*safe harbor statement.*$", re.IGNORECASE),
    re.compile(r"^\s*non-gaap.*reconciliation.*$", re.IGNORECASE),
)

ANALYST_HINTS = (
    "analyst",
    "research",
    "securities",
    "capital",
    "markets",
    "bank",
    "morgan",
    "goldman",
    "jpmorgan",
    "barclays",
    "ubs",
    "citi",
    "wells fargo",
    "deutsche",
)
MANAGEMENT_HINTS = (
    "chief",
    "ceo",
    "cfo",
    "coo",
    "cto",
    "officer",
    "president",
    "founder",
    "chair",
    "treasurer",
    "investor relations",
    "ir",
)


@dataclass(frozen=True)
class TranscriptSection:
    section_type: str
    sequence: int
    text: str
    speaker: str | None = None
    quality_flags: tuple[str, ...] = ()

    @property
    def word_count(self) -> int:
        return len(re.findall(r"\b\w+\b", self.text))

    @property
    def char_count(self) -> int:
        return len(self.text)


@dataclass(frozen=True)
class TranscriptQualityReport:
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.warnings


@dataclass(frozen=True)
class PreprocessingResult:
    transcripts_processed: int
    sections_written: int
    warnings: tuple[str, ...]


def normalize_transcript_text(raw_text: str) -> str:
    """Normalize common transcript noise without mutating the stored raw transcript."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    lines: list[str] = []
    previous_blank = False

    for raw_line in text.split("\n"):
        line = re.sub(r"\s+", " ", raw_line).strip()
        if any(pattern.match(line) for pattern in BOILERPLATE_PATTERNS):
            continue
        if OPERATOR_INSTRUCTIONS_RE.search(line):
            line = OPERATOR_INSTRUCTIONS_RE.sub("", line).strip()
        if PREPARED_HEADING_RE.match(line):
            line = "Prepared Remarks"
        elif QA_HEADING_RE.match(line) or QA_BOUNDARY_RE.search(line):
            line = "Question-and-Answer Session"

        if not line:
            if not previous_blank:
                lines.append("")
            previous_blank = True
            continue

        lines.append(line)
        previous_blank = False

    return "\n".join(lines).strip()


def segment_transcript(raw_text: str) -> list[TranscriptSection]:
    normalized = normalize_transcript_text(raw_text)
    prepared_text, qa_text = _split_prepared_and_qa(normalized)
    sections: list[TranscriptSection] = []
    sequence_by_type: dict[str, int] = {}

    if prepared_text:
        sections.append(_make_section("prepared_remarks", sequence_by_type, prepared_text))
        sections.extend(_speaker_sections(prepared_text, "prepared_remarks", sequence_by_type))

    if qa_text:
        sections.append(_make_section("q_and_a", sequence_by_type, qa_text))
        sections.extend(_speaker_sections(qa_text, "q_and_a", sequence_by_type))

    if not sections and normalized:
        sections.append(
            TranscriptSection(
                section_type="full_transcript",
                sequence=0,
                text=normalized,
                quality_flags=("section_boundary_not_found",),
            )
        )

    return sections


def split_into_sentence_chunks(text: str, max_words: int = 160) -> list[str]:
    sentences = [sentence.strip() for sentence in SENTENCE_BOUNDARY_RE.split(text) if sentence.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        sentence_words = len(re.findall(r"\b\w+\b", sentence))
        if current and current_words + sentence_words > max_words:
            chunks.append(" ".join(current))
            current = []
            current_words = 0
        current.append(sentence)
        current_words += sentence_words

    if current:
        chunks.append(" ".join(current))

    return chunks


def quality_check_sections(sections: list[TranscriptSection]) -> TranscriptQualityReport:
    warnings: list[str] = []
    section_types = {section.section_type for section in sections}

    if "prepared_remarks" not in section_types:
        warnings.append("missing_prepared_remarks")
    if "q_and_a" not in section_types:
        warnings.append("missing_q_and_a")
    if "q_and_a" in section_types and "analyst_question" not in section_types:
        warnings.append("missing_analyst_questions")
    if "q_and_a" in section_types and "management_answer" not in section_types:
        warnings.append("missing_management_answers")
    if any(section.word_count < 10 for section in sections):
        warnings.append("short_section_detected")

    return TranscriptQualityReport(warnings=tuple(sorted(set(warnings))))


def preprocess_all_transcripts(db_path: str | Path | None = None) -> PreprocessingResult:
    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    transcripts_processed = 0
    sections_written = 0
    all_warnings: list[str] = []

    with con:
        transcripts = con.execute(
            """
            SELECT event_id, raw_text
            FROM transcripts
            ORDER BY event_id
            """
        ).fetchall()

        for event_id, raw_text in transcripts:
            sections = segment_transcript(raw_text)
            report = quality_check_sections(sections)
            all_warnings.extend(f"{event_id}:{warning}" for warning in report.warnings)

            con.execute("DELETE FROM transcript_sections WHERE event_id = ?", [event_id])
            for section in sections:
                quality_flags = ",".join(section.quality_flags) if section.quality_flags else None
                con.execute(
                    """
                    INSERT INTO transcript_sections (
                        event_id, section_type, sequence, speaker, text, word_count,
                        char_count, quality_flags
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        event_id,
                        section.section_type,
                        section.sequence,
                        section.speaker,
                        section.text,
                        section.word_count,
                        section.char_count,
                        quality_flags,
                    ],
                )
                sections_written += 1
            transcripts_processed += 1

    logger.info(
        "Transcript preprocessing completed: transcripts=%s sections=%s warnings=%s",
        transcripts_processed,
        sections_written,
        len(all_warnings),
    )
    return PreprocessingResult(
        transcripts_processed=transcripts_processed,
        sections_written=sections_written,
        warnings=tuple(all_warnings),
    )


def _split_prepared_and_qa(text: str) -> tuple[str, str]:
    lines = text.split("\n")
    qa_start: int | None = None

    for idx, line in enumerate(lines):
        if QA_HEADING_RE.match(line):
            qa_start = idx
            break

    if qa_start is None:
        return _remove_prepared_heading(text), ""

    prepared = "\n".join(lines[:qa_start]).strip()
    qa = "\n".join(lines[qa_start + 1 :]).strip()
    return _remove_prepared_heading(prepared), qa


def _remove_prepared_heading(text: str) -> str:
    lines = text.split("\n")
    if lines and PREPARED_HEADING_RE.match(lines[0]):
        return "\n".join(lines[1:]).strip()
    return text.strip()


def _make_section(
    section_type: str,
    sequence_by_type: dict[str, int],
    text: str,
    speaker: str | None = None,
    quality_flags: tuple[str, ...] = (),
) -> TranscriptSection:
    sequence = sequence_by_type.get(section_type, 0)
    sequence_by_type[section_type] = sequence + 1
    return TranscriptSection(
        section_type=section_type,
        sequence=sequence,
        text=text.strip(),
        speaker=speaker,
        quality_flags=quality_flags,
    )


def _speaker_sections(
    section_text: str,
    parent_section_type: str,
    sequence_by_type: dict[str, int],
) -> list[TranscriptSection]:
    blocks = _speaker_blocks(section_text)
    sections: list[TranscriptSection] = []

    for speaker, title, text in blocks:
        if len(text.split()) < 8:
            continue
        section_type = _classify_speaker_section(parent_section_type, title)
        sections.append(_make_section(section_type, sequence_by_type, text, speaker=speaker))

    return sections


def _speaker_blocks(section_text: str) -> list[tuple[str, str, str]]:
    blocks: list[tuple[str, str, str]] = []
    current_speaker: str | None = None
    current_title: str | None = None
    current_lines: list[str] = []
    pending_speaker: str | None = None

    lines = section_text.split("\n")
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        if (
            idx + 2 < len(lines)
            and lines[idx + 1].strip() == "--"
            and _looks_like_speaker_name(line)
        ):
            if current_speaker and current_lines:
                blocks.append((current_speaker, current_title or "", " ".join(current_lines).strip()))
            current_speaker = line
            current_title = lines[idx + 2].strip()
            current_lines = []
            pending_speaker = None
            idx += 3
            continue

        match = SPEAKER_RE.match(line)
        if match:
            if current_speaker and current_lines:
                blocks.append((current_speaker, current_title or "", " ".join(current_lines).strip()))
            current_speaker = match.group("name").strip()
            current_title = match.group("title").strip()
            current_lines = []
            pending_speaker = None
            idx += 1
            continue

        inline_match = INLINE_SPEAKER_RE.match(line)
        if inline_match and _looks_like_speaker_name(inline_match.group("name").strip()):
            if current_speaker and current_lines:
                blocks.append((current_speaker, current_title or "", " ".join(current_lines).strip()))
            current_speaker = inline_match.group("name").strip()
            current_title = (inline_match.group("title") or inline_match.group("firm") or "").strip()
            current_lines = [inline_match.group("text").strip()]
            pending_speaker = None
            idx += 1
            continue

        if line == "--" and pending_speaker and idx + 1 < len(lines):
            if current_speaker and current_lines:
                blocks.append((current_speaker, current_title or "", " ".join(current_lines).strip()))
            current_speaker = pending_speaker
            current_title = lines[idx + 1].strip()
            current_lines = []
            pending_speaker = None
            idx += 2
            continue

        if current_speaker:
            current_lines.append(line)
        elif _looks_like_speaker_name(line):
            pending_speaker = line

        idx += 1

    if current_speaker and current_lines:
        blocks.append((current_speaker, current_title or "", " ".join(current_lines).strip()))

    return blocks


def _looks_like_speaker_name(line: str) -> bool:
    if not line or len(line) > 80:
        return False
    if line.lower() in {"operator", "prepared remarks", "question-and-answer session"}:
        return True
    if re.search(r"[.!?]", line):
        if not re.fullmatch(r"[A-Z][A-Za-z .,'-]{1,80}", line):
            return False
    words = line.split()
    return 1 <= len(words) <= 6 and all(word[:1].isupper() for word in words if word[:1].isalpha())


def _classify_speaker_section(parent_section_type: str, title: str) -> str:
    title_lower = title.lower()
    if parent_section_type == "prepared_remarks":
        return "management_remarks"
    if any(hint in title_lower for hint in ANALYST_HINTS):
        return "analyst_question"
    if any(hint in title_lower for hint in MANAGEMENT_HINTS):
        return "management_answer"
    return "q_and_a_turn"
