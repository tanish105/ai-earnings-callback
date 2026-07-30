// Server-only: reads API_BASE_URL (not NEXT_PUBLIC_*) since these fetches run in Server Components.
import type { EventDetail, EventEvidence, SignalExplanation } from "@/lib/eventTypes";
import type { AblationStudyResult, BacktestComparison, BacktestResult } from "@/lib/backtestTypes";
import type { ReplayCandidate } from "@/lib/replayTypes";

const API_BASE_URL = process.env.API_BASE_URL ?? "http://localhost:8000";

export type { BacktestMetrics, BacktestResult } from "@/lib/backtestTypes";

// Returns null on any failure (API down, empty dataset, network error) rather than throwing —
// the backtest dataset can legitimately be empty (see PRD Phase 2), and the API being unreachable
// during frontend dev is expected before the backend is running. Callers render a fallback state.
export async function getBacktestSummary(): Promise<BacktestResult | null> {
  try {
    const res = await fetch(`${API_BASE_URL}/models/backtest`, {
      next: { revalidate: 3600 },
    });
    if (!res.ok) return null;
    return (await res.json()) as BacktestResult;
  } catch {
    return null;
  }
}

export async function getBacktestComparison(): Promise<BacktestComparison | null> {
  try {
    const res = await fetch(`${API_BASE_URL}/models/compare`, {
      next: { revalidate: 3600 },
    });
    if (!res.ok) return null;
    return (await res.json()) as BacktestComparison;
  } catch {
    return null;
  }
}

export async function getAblationStudy(
  model: "rule" | "logistic" | "xgboost" = "logistic",
): Promise<AblationStudyResult | null> {
  try {
    const res = await fetch(`${API_BASE_URL}/models/ablation?model=${model}`, {
      next: { revalidate: 3600 },
    });
    if (!res.ok) return null;
    return (await res.json()) as AblationStudyResult;
  } catch {
    return null;
  }
}

export async function getEvent(eventId: string): Promise<EventDetail | null> {
  try {
    const res = await fetch(`${API_BASE_URL}/events/${encodeURIComponent(eventId)}`, {
      cache: "no-store",
    });
    if (!res.ok) return null;
    return (await res.json()) as EventDetail;
  } catch {
    return null;
  }
}

export async function getEventExplanation(eventId: string): Promise<SignalExplanation | null> {
  try {
    const res = await fetch(
      `${API_BASE_URL}/events/${encodeURIComponent(eventId)}/explanation`,
      { cache: "no-store" },
    );
    if (!res.ok) return null;
    return (await res.json()) as SignalExplanation;
  } catch {
    return null;
  }
}

export async function getEventEvidence(eventId: string): Promise<EventEvidence | null> {
  try {
    const res = await fetch(`${API_BASE_URL}/events/${encodeURIComponent(eventId)}/evidence`, {
      cache: "no-store",
    });
    if (!res.ok) return null;
    return (await res.json()) as EventEvidence;
  } catch {
    return null;
  }
}

export async function getReplayCandidates(): Promise<ReplayCandidate[]> {
  try {
    const res = await fetch(`${API_BASE_URL}/replay/candidates?limit=50`, {
      cache: "no-store",
    });
    if (!res.ok) return [];
    return (await res.json()) as ReplayCandidate[];
  } catch {
    return [];
  }
}
