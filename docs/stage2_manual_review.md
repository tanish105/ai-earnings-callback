# Stage 2 Manual Review Notes

The first reviewed transcript fixture is `tests/fixtures/sample_earnings_transcript.txt`.

Expected section behavior:

- Prepared remarks are detected before `Question-and-Answer Session`.
- Q&A is detected after `Question-and-Answer Session`.
- CEO/CFO speaker turns are classified as management text.
- analyst speaker turns are classified as analyst questions.
- raw transcript text remains stored in `transcripts`; cleaned text is stored in `transcript_sections`.

Use this file as the first known-good example before reviewing real Nasdaq-100 transcripts.

## Real Transcript Review

Reviewed 20 real Motley Fool transcript pages from Nasdaq-100 companies using:

- Source manifest: `config/stage2_review_sources.csv`
- Local ignored transcript CSV: `data/raw/stage2_review_transcripts.csv`
- Local ignored review DB: `data/stage2_review/stage2_review.duckdb`
- Local ignored review report: `data/stage2_review/stage2_review_report.csv`

Result: 20 / 20 transcripts passed the Stage 2 structural review.

Review criteria:

- prepared remarks detected
- Q&A detected
- at least one analyst question detected
- at least one management answer detected
- extracted section word count is at least 1,000 words

Issues discovered and fixed during review:

- Motley Fool pages use `Questions & Answers` in some article bodies.
- Some pages use three-line speaker labels: `Name`, `--`, `Title`.
- Tesla webcast transcripts may transition to Q&A with phrases like `start with investor Q&A` instead of a formal Q&A heading.
- Q&A speaker-turn splitting must start a new speaker block even when a previous speaker is already active.

The full downloaded transcript text is intentionally kept in ignored local `data/` files and should not be committed.
