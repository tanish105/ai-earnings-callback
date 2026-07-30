// Client-only: for fetches issued from the browser (Client Components), which need the
// NEXT_PUBLIC_ prefix to be bundled into client JS. See src/lib/api.ts for server-side fetches.
import type { PipelineStatusRow, SubmissionAccepted, SubmissionPayload } from "@/lib/types";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export async function createSubmission(
  payload: SubmissionPayload,
): Promise<SubmissionAccepted> {
  const res = await fetch(`${API_BASE_URL}/submissions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new ApiError(body?.detail ?? `Submission failed (HTTP ${res.status})`, res.status);
  }
  return (await res.json()) as SubmissionAccepted;
}

export async function getSubmissionStatus(eventId: string): Promise<PipelineStatusRow> {
  const res = await fetch(`${API_BASE_URL}/submissions/${encodeURIComponent(eventId)}/status`);
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new ApiError(body?.detail ?? `Status check failed (HTTP ${res.status})`, res.status);
  }
  return (await res.json()) as PipelineStatusRow;
}
