from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from earnings_signal.db import connect, init_db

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

    report = ValidationReport(issues=issues)
    logger.info("Stage 1 validation completed: ok=%s issues=%s", report.ok, len(report.issues))
    return report
