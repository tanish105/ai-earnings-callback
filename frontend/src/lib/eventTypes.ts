// Mirrors src/earnings_signal/api/routers/events.py + explain.py dataclasses.

export interface EventSummary {
  event_id: string;
  ticker: string;
  company_name: string;
  earnings_date: string;
  has_transcript: boolean;
  signal: string | null;
  confidence: number | null;
}

export interface EventDetail {
  event_id: string;
  ticker: string;
  company_name: string;
  earnings_date: string;
  fiscal_year: number | null;
  fiscal_quarter: number | null;
  transcript_source: string | null;
  source_url: string | null;
  has_transcript: boolean;
  signal: string | null;
  confidence: number | null;
  model_name: string | null;
  abnormal_return: number | null;
  outcome_label: string | null;
}

export interface FinBertEvidenceRow {
  event_id: string;
  ticker: string;
  earnings_date: string;
  section_type: string;
  section_sequence: number;
  chunk_index: number;
  positive_score: number;
  negative_score: number;
  neutral_score: number;
  sentiment_score: number;
}

export interface EventEvidence {
  positive: FinBertEvidenceRow[];
  negative: FinBertEvidenceRow[];
}

export interface EvidenceExcerpt {
  section_type: string;
  text: string;
  sentiment_label: string;
}

export interface ReasonCard {
  theme: string;
  direction: "supports_bullish" | "supports_bearish" | "mixed";
  strength: "weak" | "moderate" | "strong";
  plain_language: string;
  matched_keywords: string[];
  evidence_excerpts: EvidenceExcerpt[];
}

export interface SignalExplanation {
  event_id: string;
  ticker: string;
  company_name: string;
  earnings_date: string;
  signal: string;
  confidence_label: string;
  data_maturity_label: string;
  top_reasons: ReasonCard[];
  lm_word_counts: Record<string, number>;
  tone_shift_notes: string[];
  disclaimer: string;
}
