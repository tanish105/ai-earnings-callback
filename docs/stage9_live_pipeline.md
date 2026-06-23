# Stage 9: User-Submitted Live Analysis Pipeline

Stage 9 adds the backend workflow for live user submissions. Instead of waiting for an external feed, a user provides an earnings-call transcript/report and the system processes it immediately through the same core pipeline used for historical research.

## Workflow

The v1 live pipeline:

1. Validates submitted metadata and transcript text.
2. Saves the event and raw transcript.
3. Records pipeline status and step logs.
4. Cleans and segments the transcript.
5. Computes Loughran-McDonald sentiment features.
6. Computes deterministic topic keyword features.
7. Generates a rule-based live signal.
8. Marks the signal as waiting for outcome.
9. Later attempts to evaluate the outcome once price data exists.

The live signal uses `live_rule_baseline_v1`. It does not need realized outcome labels, so it can run immediately on a newly submitted transcript.

## Statuses

Current status is stored in `pipeline_status`:

- `submitted`
- `transcript_available`
- `processed`
- `signal_generated`
- `waiting_for_outcome`
- `outcome_evaluated`
- `failed`

Step history is stored in `pipeline_step_logs`.

## CLI

Recommended one-line command:

```powershell
.\.venv\Scripts\earnings-signal.exe submit-transcript data/raw/demo.pdf --ticker GOOGL --company "Alphabet Inc." --date 2026-04-29 --source earnings_release_pdf --url "https://s206.q4cdn.com/479360582/files/doc_events/2026/Apr/29/Alphabet-2026_Q1_Earnings_Transcript.pdf"
```

Submit and process immediately:

```powershell
.\.venv\Scripts\earnings-signal.exe submit-transcript `
  --ticker MSFT `
  --company-name "Microsoft Corporation" `
  --earnings-date 2024-01-30 `
  --transcript-file data/raw/msft_transcript.txt
```

Submit a local PDF earnings release or transcript:

```powershell
.\.venv\Scripts\earnings-signal.exe submit-transcript `
  --ticker GOOGL `
  --company-name "Alphabet Inc." `
  --earnings-date 2026-04-29 `
  --transcript-file data/raw/2026q1-alphabet-earnings-release.pdf `
  --transcript-source earnings_release_pdf `
  --source-url "https://s206.q4cdn.com/479360582/files/doc_financials/2026/q1/2026q1-alphabet-earnings-release.pdf"
```

Only save the submission:

```powershell
.\.venv\Scripts\earnings-signal.exe submit-transcript `
  --ticker MSFT `
  --company-name "Microsoft Corporation" `
  --earnings-date 2024-01-30 `
  --transcript-file data/raw/msft_transcript.txt `
  --no-run-pipeline
```

Process a saved submission:

```powershell
.\.venv\Scripts\earnings-signal.exe process-submission --event-id MSFT-20240130
```

Inspect submitted events:

```powershell
.\.venv\Scripts\earnings-signal.exe inspect-submissions
```

Attempt pending outcome evaluation once stock and benchmark prices are available:

```powershell
.\.venv\Scripts\earnings-signal.exe evaluate-pending-outcomes --benchmark QQQ
```

## Notes

This stage is the backend/CLI version of the live product flow. The browser upload form, event detail page, and visual pipeline status UI are part of the application/API layer in Stage 11.

PDF support uses `pypdf` text extraction. It works for PDFs with embedded text, such as most investor-relations earnings releases. It will not extract text from scanned/image-only PDFs without adding OCR later.
