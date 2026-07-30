// Mirrors src/earnings_signal/replay.py dataclasses.

export interface ReplayCandidate {
  event_id: string;
  ticker: string;
  company_name: string;
  earnings_date: string;
  has_outcome: boolean;
  has_transcript: boolean;
}

export interface ReplayProgressStep {
  step_name: string;
  status: string;
  message: string;
}

export interface ReplayResult {
  replay_run_id: string;
  source_event_id: string;
  replay_event_id: string;
  ticker: string;
  earnings_date: string;
  signal: string | null;
  confidence: number | null;
  abnormal_return: number | null;
  outcome_label: string | null;
  progress: ReplayProgressStep[];
}
