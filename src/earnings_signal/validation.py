from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

from earnings_signal.db import connect, init_db
from earnings_signal.ids import normalize_ticker
from earnings_signal.settings import DEFAULT_RESEARCH_SETTINGS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    code: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    issues: list[ValidationIssue]

    @property
    def ok(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)


def validate_stage1_data(db_path: str | Path | None = None) -> ValidationReport:
    init_db(db_path) if db_path else init_db()
    con = connect(db_path) if db_path else connect()
    issues: list[ValidationIssue] = []

    with con:
        counts = con.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM earnings_events) AS event_count,
                (SELECT COUNT(*) FROM transcripts) AS transcript_count,
                (SELECT COUNT(*) FROM price_history) AS price_count
            """
        ).fetchone()

        event_count, transcript_count, price_count = counts
        if event_count == 0:
            issues.append(ValidationIssue("error", "no_events", "No earnings events ingested."))
        if transcript_count == 0:
            issues.append(ValidationIssue("error", "no_transcripts", "No transcripts ingested."))
        if price_count == 0:
            issues.append(ValidationIssue("warning", "no_prices", "No price history ingested yet."))

        missing_transcripts = con.execute(
            """
            SELECT e.event_id
            FROM earnings_events e
            LEFT JOIN transcripts t USING (event_id)
            WHERE t.event_id IS NULL
            ORDER BY e.event_id
            """
        ).fetchall()
        for (event_id,) in missing_transcripts:
            issues.append(
                ValidationIssue(
                    "error",
                    "missing_transcript",
                    f"Event has no transcript: {event_id}",
                )
            )

        missing_price_windows = con.execute(
            """
            SELECT e.event_id, e.ticker, e.earnings_date
            FROM earnings_events e
            LEFT JOIN price_history p
                ON e.ticker = p.ticker
                AND p.price_date BETWEEN e.earnings_date - INTERVAL 5 DAY
                                     AND e.earnings_date + INTERVAL 10 DAY
            GROUP BY e.event_id, e.ticker, e.earnings_date
            HAVING COUNT(p.price_date) = 0
            ORDER BY e.event_id
            """
        ).fetchall()
        for event_id, ticker, earnings_date in missing_price_windows:
            issues.append(
                ValidationIssue(
                    "warning",
                    "missing_price_window",
                    f"No nearby price data for {event_id} ({ticker}, {earnings_date}).",
                )
            )

        duplicate_ticker_dates = con.execute(
            """
            SELECT
                e.ticker,
                e.earnings_date,
                COUNT(*) AS event_count,
                COUNT(DISTINCT t.text_sha256) AS distinct_text_count
            FROM earnings_events e
            LEFT JOIN transcripts t USING (event_id)
            GROUP BY e.ticker, e.earnings_date
            HAVING COUNT(*) > 1
            ORDER BY e.ticker, e.earnings_date
            """
        ).fetchall()
        for ticker, earnings_date, event_count, distinct_text_count in duplicate_ticker_dates:
            if distinct_text_count <= 1:
                issues.append(
                    ValidationIssue(
                        "error",
                        "duplicate_event",
                        f"{ticker} on {earnings_date} has {event_count} earnings_events rows "
                        "sharing identical transcript text (same text_sha256) - likely the "
                        "same call ingested twice under different event_ids; dedupe before "
                        "training.",
                    )
                )
            else:
                issues.append(
                    ValidationIssue(
                        "warning",
                        "duplicate_ticker_date_conflicting_content",
                        f"{ticker} on {earnings_date} has {event_count} earnings_events rows "
                        f"with {distinct_text_count} distinct transcript texts - confirm these "
                        "are genuinely different events (differing fiscal_year/fiscal_quarter) "
                        "rather than a data-entry conflict.",
                    )
                )

        universe = _load_ticker_universe(DEFAULT_RESEARCH_SETTINGS.materialized_universe_path)
        if universe is None:
            issues.append(
                ValidationIssue(
                    "info",
                    "ticker_universe_unavailable",
                    "Skipped unknown-ticker check: "
                    f"{DEFAULT_RESEARCH_SETTINGS.materialized_universe_path} not found.",
                )
            )
        else:
            known_tickers = con.execute(
                "SELECT DISTINCT ticker FROM earnings_events ORDER BY ticker"
            ).fetchall()
            for (ticker,) in known_tickers:
                if ticker not in universe:
                    issues.append(
                        ValidationIssue(
                            "warning",
                            "unknown_ticker",
                            f"Ticker not in materialized {DEFAULT_RESEARCH_SETTINGS.universe_name} "
                            f"universe: {ticker}",
                        )
                    )

    report = ValidationReport(issues=issues)
    logger.info("Stage 1 validation completed: ok=%s issues=%s", report.ok, len(report.issues))
    return report


def _load_ticker_universe(path: Path) -> set[str] | None:
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as file:
        return {
            normalize_ticker(row["ticker"])
            for row in csv.DictReader(file)
            if row.get("ticker")
        }
