"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { ApiError, createSubmission, getSubmissionStatus } from "@/lib/apiClient";
import type { PipelineStatusRow } from "@/lib/types";

const POLL_INTERVAL_MS = 2000;
const MAX_POLL_ATTEMPTS = 90; // ~3 minutes

const TERMINAL_STATUSES = new Set(["waiting_for_outcome", "outcome_evaluated", "failed"]);

const STATUS_LABELS: Record<string, string> = {
  submitted: "Submitted",
  transcript_available: "Transcript received",
  processed: "Features computed",
  signal_generated: "Signal generated",
  waiting_for_outcome: "Done — waiting on 3-day outcome",
  outcome_evaluated: "Done — outcome evaluated",
  failed: "Failed",
};

function wordCount(text: string): number {
  return text.trim().split(/\s+/).filter(Boolean).length;
}

export function SubmissionForm() {
  const [ticker, setTicker] = useState("");
  const [companyName, setCompanyName] = useState("");
  const [earningsDate, setEarningsDate] = useState("");
  const [transcriptText, setTranscriptText] = useState("");
  const [sourceUrl, setSourceUrl] = useState("");

  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [status, setStatus] = useState<PipelineStatusRow | null>(null);
  const [pollTimedOut, setPollTimedOut] = useState(false);

  const pollAttempts = useRef(0);
  const pollHandle = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (pollHandle.current) clearTimeout(pollHandle.current);
    };
  }, []);

  const transcriptWords = wordCount(transcriptText);
  const transcriptTooShort = transcriptText.length > 0 && transcriptWords < 50;

  function schedulePoll(eventId: string) {
    pollHandle.current = setTimeout(async () => {
      pollAttempts.current += 1;
      try {
        const row = await getSubmissionStatus(eventId);
        setStatus(row);
        if (!TERMINAL_STATUSES.has(row.status) && pollAttempts.current < MAX_POLL_ATTEMPTS) {
          schedulePoll(eventId);
        } else if (pollAttempts.current >= MAX_POLL_ATTEMPTS && !TERMINAL_STATUSES.has(row.status)) {
          setPollTimedOut(true);
        }
      } catch {
        // Transient poll failure — keep retrying up to the attempt cap rather than giving up
        // on one bad response.
        if (pollAttempts.current < MAX_POLL_ATTEMPTS) {
          schedulePoll(eventId);
        } else {
          setPollTimedOut(true);
        }
      }
    }, POLL_INTERVAL_MS);
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setSubmitError(null);

    if (transcriptWords < 50) {
      setSubmitError("Transcript must contain at least 50 words.");
      return;
    }

    setSubmitting(true);
    try {
      const accepted = await createSubmission({
        ticker: ticker.trim(),
        company_name: companyName.trim(),
        earnings_date: earningsDate,
        transcript_text: transcriptText.trim(),
        transcript_source: "user_upload",
        source_url: sourceUrl.trim() || undefined,
      });
      pollAttempts.current = 0;
      setPollTimedOut(false);
      setStatus({
        event_id: accepted.event_id,
        ticker: ticker.trim().toUpperCase(),
        company_name: companyName.trim(),
        earnings_date: earningsDate,
        status: "submitted",
        last_step: null,
        signal: null,
        confidence: null,
        error_message: null,
        outcome_check_after: null,
      });
      schedulePoll(accepted.event_id);
    } catch (err) {
      setSubmitError(err instanceof ApiError ? err.message : "Submission failed. Please try again.");
    } finally {
      setSubmitting(false);
    }
  }

  if (status) {
    return <StatusView status={status} pollTimedOut={pollTimedOut} />;
  }

  return (
    <form onSubmit={handleSubmit} className="mx-auto flex w-full max-w-xl flex-col gap-5">
      <div className="flex flex-col gap-1">
        <label htmlFor="ticker" className="text-sm font-medium">
          Ticker
        </label>
        <input
          id="ticker"
          name="ticker"
          required
          value={ticker}
          onChange={(e) => setTicker(e.target.value)}
          placeholder="AAPL"
          className="rounded-lg border border-border bg-background px-3 py-2 focus:border-primary focus:ring-3 focus:ring-primary/20 focus:outline-none"
        />
      </div>

      <div className="flex flex-col gap-1">
        <label htmlFor="company_name" className="text-sm font-medium">
          Company name
        </label>
        <input
          id="company_name"
          name="company_name"
          required
          value={companyName}
          onChange={(e) => setCompanyName(e.target.value)}
          placeholder="Apple Inc."
          className="rounded-lg border border-border bg-background px-3 py-2 focus:border-primary focus:ring-3 focus:ring-primary/20 focus:outline-none"
        />
      </div>

      <div className="flex flex-col gap-1">
        <label htmlFor="earnings_date" className="text-sm font-medium">
          Earnings call date
        </label>
        <input
          id="earnings_date"
          name="earnings_date"
          type="date"
          required
          value={earningsDate}
          onChange={(e) => setEarningsDate(e.target.value)}
          className="rounded-lg border border-border bg-background px-3 py-2 focus:border-primary focus:ring-3 focus:ring-primary/20 focus:outline-none"
        />
      </div>

      <div className="flex flex-col gap-1">
        <label htmlFor="source_url" className="text-sm font-medium">
          Source URL <span className="font-normal text-muted-foreground">(optional)</span>
        </label>
        <input
          id="source_url"
          name="source_url"
          type="url"
          value={sourceUrl}
          onChange={(e) => setSourceUrl(e.target.value)}
          placeholder="https://..."
          className="rounded-lg border border-border bg-background px-3 py-2 focus:border-primary focus:ring-3 focus:ring-primary/20 focus:outline-none"
        />
      </div>

      <div className="flex flex-col gap-1">
        <label htmlFor="transcript_text" className="text-sm font-medium">
          Transcript text
        </label>
        <textarea
          id="transcript_text"
          name="transcript_text"
          required
          rows={12}
          value={transcriptText}
          onChange={(e) => setTranscriptText(e.target.value)}
          placeholder="Paste the full earnings-call transcript here..."
          aria-describedby="transcript-helper"
          className="rounded-lg border border-border bg-background px-3 py-2 font-mono text-sm focus:border-primary focus:ring-3 focus:ring-primary/20 focus:outline-none"
        />
        <p
          id="transcript-helper"
          className={`text-xs ${transcriptTooShort ? "text-destructive" : "text-muted-foreground"}`}
        >
          {transcriptWords} words {transcriptTooShort && "— minimum 50 words required"}
        </p>
      </div>

      {submitError && (
        <p role="alert" className="text-sm text-destructive">
          {submitError}
        </p>
      )}

      <button
        type="submit"
        disabled={submitting}
        className="cursor-pointer rounded-lg bg-accent px-6 py-3 font-semibold text-white transition-colors hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-60"
      >
        {submitting ? "Submitting…" : "Submit transcript"}
      </button>
    </form>
  );
}

function StatusView({
  status,
  pollTimedOut,
}: {
  status: PipelineStatusRow;
  pollTimedOut: boolean;
}) {
  const isTerminal = TERMINAL_STATUSES.has(status.status);
  const isFailed = status.status === "failed";

  return (
    <div className="mx-auto flex w-full max-w-xl flex-col items-center gap-4 text-center">
      <div
        className={`h-10 w-10 rounded-full border-4 ${
          isFailed
            ? "border-destructive"
            : isTerminal
              ? "border-accent"
              : "animate-spin border-border border-t-primary"
        }`}
        role="status"
        aria-live="polite"
      />
      <h2 className="text-lg font-semibold">
        {STATUS_LABELS[status.status] ?? status.status}
      </h2>
      <p className="text-sm text-muted-foreground">
        {status.ticker} — {status.company_name}
      </p>

      {status.error_message && (
        <p role="alert" className="text-sm text-destructive">
          {status.error_message}
        </p>
      )}

      {status.signal && (
        <p className="text-sm">
          Signal: <span className="font-semibold">{status.signal}</span>
        </p>
      )}

      {pollTimedOut && !isTerminal && (
        <p className="text-sm text-muted-foreground">
          This is taking longer than expected. You can keep this page open, or check back later —
          your submission is still processing.
        </p>
      )}

      {isTerminal && !isFailed && (
        <Link
          href={`/events/${status.event_id}`}
          className="rounded-lg bg-accent px-6 py-3 font-semibold text-white transition-colors hover:opacity-90"
        >
          View event detail
        </Link>
      )}
    </div>
  );
}
