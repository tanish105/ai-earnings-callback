// Shared types — safe to import from both Server and Client Components.

export const PIPELINE_STATUSES = [
  "submitted",
  "transcript_available",
  "processed",
  "signal_generated",
  "waiting_for_outcome",
  "outcome_evaluated",
  "failed",
] as const;

export type PipelineStatus = (typeof PIPELINE_STATUSES)[number];

export interface PipelineStatusRow {
  event_id: string;
  ticker: string;
  company_name: string;
  earnings_date: string;
  status: PipelineStatus;
  last_step: string | null;
  signal: string | null;
  confidence: number | null;
  error_message: string | null;
  outcome_check_after: string | null;
}

export interface SubmissionAccepted {
  event_id: string;
  status: string;
}

export interface SubmissionPayload {
  ticker: string;
  company_name: string;
  earnings_date: string;
  transcript_text: string;
  transcript_source: string;
  source_url?: string;
  fiscal_year?: number;
  fiscal_quarter?: number;
}
