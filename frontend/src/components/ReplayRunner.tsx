"use client";

import { useRef, useState } from "react";
import Link from "next/link";
import type { ReplayCandidate, ReplayProgressStep, ReplayResult } from "@/lib/replayTypes";

const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

type RunState = "idle" | "running" | "done" | "error";

function formatPercent(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return `${(value * 100).toFixed(2)}%`;
}

export function ReplayRunner({ candidates }: { candidates: ReplayCandidate[] }) {
  const [selectedEventId, setSelectedEventId] = useState(candidates[0]?.event_id ?? "");
  const [runState, setRunState] = useState<RunState>("idle");
  const [steps, setSteps] = useState<ReplayProgressStep[]>([]);
  const [result, setResult] = useState<ReplayResult | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const sourceRef = useRef<EventSource | null>(null);

  function startReplay() {
    if (!selectedEventId) return;
    sourceRef.current?.close();
    setSteps([]);
    setResult(null);
    setErrorMessage(null);
    setRunState("running");

    const url = `${API_BASE_URL}/replay/stream?event_id=${encodeURIComponent(selectedEventId)}&delay_seconds=0.6`;
    const source = new EventSource(url);
    sourceRef.current = source;

    source.addEventListener("step", (event) => {
      const step = JSON.parse((event as MessageEvent).data) as ReplayProgressStep;
      setSteps((prev) => [...prev, step]);
    });

    source.addEventListener("done", (event) => {
      const payload = JSON.parse((event as MessageEvent).data) as ReplayResult;
      setResult(payload);
      setRunState("done");
      source.close();
    });

    source.addEventListener("error", (event) => {
      const raw = (event as MessageEvent).data;
      if (raw) {
        try {
          const payload = JSON.parse(raw) as { detail?: string };
          setErrorMessage(payload.detail ?? "Replay failed.");
        } catch {
          setErrorMessage("Replay failed.");
        }
      } else {
        setErrorMessage("Lost connection to the replay stream.");
      }
      setRunState("error");
      source.close();
    });
  }

  if (candidates.length === 0) {
    return (
      <p className="text-sm text-muted-foreground">
        No replay candidates are available yet — the historical dataset needs at least one event
        with a known outcome.
      </p>
    );
  }

  return (
    <div className="flex flex-col gap-8">
      <div className="flex flex-wrap items-end gap-3">
        <div className="flex flex-col gap-1">
          <label htmlFor="candidate" className="text-sm font-medium">
            Historical event
          </label>
          <select
            id="candidate"
            value={selectedEventId}
            onChange={(e) => setSelectedEventId(e.target.value)}
            disabled={runState === "running"}
            className="cursor-pointer rounded-lg border border-border bg-background px-3 py-2 focus:border-primary focus:ring-3 focus:ring-primary/20 focus:outline-none disabled:cursor-not-allowed"
          >
            {candidates.map((candidate) => (
              <option key={candidate.event_id} value={candidate.event_id}>
                {candidate.ticker} — {candidate.company_name} ({candidate.earnings_date})
              </option>
            ))}
          </select>
        </div>
        <button
          type="button"
          onClick={startReplay}
          disabled={runState === "running"}
          className="cursor-pointer rounded-lg bg-accent px-6 py-2.5 font-semibold text-white transition-colors hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {runState === "running" ? "Replaying…" : "Run replay"}
        </button>
      </div>

      {steps.length > 0 && (
        <ol className="flex flex-col gap-3">
          {steps.map((step, idx) => (
            <li key={idx} className="flex items-start gap-3">
              <span
                className={`mt-0.5 h-2.5 w-2.5 shrink-0 rounded-full ${
                  step.status === "failed"
                    ? "bg-destructive"
                    : step.status === "complete"
                      ? "bg-emerald-600"
                      : "animate-pulse bg-primary"
                }`}
                aria-hidden
              />
              <div>
                <p className="text-sm font-medium capitalize">
                  {step.step_name.replaceAll("_", " ")}
                </p>
                <p className="text-sm text-muted-foreground">{step.message}</p>
              </div>
            </li>
          ))}
          {runState === "running" && (
            <li className="flex items-center gap-3 pl-5.5 text-sm text-muted-foreground">
              <span
                className="h-4 w-4 animate-spin rounded-full border-2 border-border border-t-primary"
                role="status"
                aria-label="Running"
              />
              Working…
            </li>
          )}
        </ol>
      )}

      {errorMessage && (
        <p role="alert" className="text-sm text-destructive">
          {errorMessage}
        </p>
      )}

      {result && (
        <div className="flex flex-col gap-3 rounded-lg border border-border bg-muted/40 p-6">
          <h2 className="font-semibold">Replay complete</h2>
          <p className="text-sm">
            Generated signal: <span className="font-semibold">{result.signal ?? "—"}</span>
            {result.confidence !== null && (
              <span className="text-muted-foreground">
                {" "}
                ({(result.confidence * 100).toFixed(0)}% confidence)
              </span>
            )}
          </p>
          {result.outcome_label && (
            <p className="text-sm">
              Actual 3-day abnormal return:{" "}
              <span className="font-semibold">{formatPercent(result.abnormal_return)}</span>{" "}
              <span className="text-muted-foreground capitalize">({result.outcome_label})</span>
            </p>
          )}
          <Link
            href={`/events/${result.replay_event_id}`}
            className="mt-2 w-fit rounded-lg bg-accent px-5 py-2 text-sm font-semibold text-white transition-colors hover:opacity-90"
          >
            View full explanation
          </Link>
        </div>
      )}
    </div>
  );
}
