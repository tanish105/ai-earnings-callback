# Stage 10: Replay Mode

Replay mode makes the project demoable even when no company is reporting earnings live.

## How It Works

Replay mode is non-destructive:

1. Selects an existing historical earnings event with a stored transcript.
2. Copies that event into a new replay event ID.
3. Runs the same live processing pipeline on the replay copy.
4. Prints progress step by step.
5. Reveals the realized outcome if the source event already has one.

The original historical event is left intact.

## Replay Steps

The CLI streams these steps:

- `event_detected`
- `transcript_ingested`
- `transcript_cleaned`
- `sentiment_scored`
- `topics_extracted`
- `signal_generated`
- `outcome_revealed`

Replay metadata is stored in `replay_runs`. Step history is also written to `pipeline_step_logs` for the replay event.

## CLI

List replayable events:

```powershell
.\.venv\Scripts\earnings-signal.exe list-replay-events
.\.venv\Scripts\earnings-signal.exe list-replay-events --ticker GOOGL
```

Replay by event ID:

```powershell
.\.venv\Scripts\earnings-signal.exe run-replay --event-id GOOGL-20260429
```

Replay by ticker and earnings date:

```powershell
.\.venv\Scripts\earnings-signal.exe run-replay --ticker GOOGL --date 2026-04-29
```

Add demo pacing:

```powershell
.\.venv\Scripts\earnings-signal.exe run-replay --ticker GOOGL --date 2026-04-29 --delay-seconds 0.75
```

## Notes

If the source event has a realized outcome, replay copies that outcome to the replay event and reveals it at the end. If the source event does not have an outcome yet, replay still demonstrates the full text-to-signal pipeline and reports that no outcome is available.
