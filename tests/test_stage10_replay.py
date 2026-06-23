from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb

from earnings_signal.db import init_db
from earnings_signal.replay import list_replay_candidates, run_replay


def test_list_replay_candidates_returns_events_with_transcripts(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _seed_replay_fixture(db_path)

    rows = list_replay_candidates(db_path=db_path, ticker="MSFT")

    assert len(rows) == 1
    assert rows[0].event_id == "MSFT-20240130"
    assert rows[0].has_transcript
    assert rows[0].has_outcome


def test_run_replay_copies_event_runs_pipeline_and_reveals_outcome(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _seed_replay_fixture(db_path)
    progress_messages = []

    result = run_replay(
        db_path=db_path,
        ticker="MSFT",
        earnings_date="2024-01-30",
        progress_callback=lambda step: progress_messages.append(step.step_name),
    )

    assert result.source_event_id == "MSFT-20240130"
    assert result.replay_event_id.startswith("REPLAY-replay-")
    assert result.signal in {"bullish", "bearish", "neutral"}
    assert result.abnormal_return == 0.04
    assert result.outcome_label == "bullish"
    assert progress_messages == [
        "event_detected",
        "transcript_ingested",
        "transcript_cleaned",
        "sentiment_scored",
        "topics_extracted",
        "signal_generated",
        "outcome_revealed",
    ]

    with duckdb.connect(str(db_path)) as con:
        replay_run = con.execute(
            "SELECT source_event_id, replay_event_id, status FROM replay_runs"
        ).fetchone()
        status = con.execute(
            "SELECT status FROM pipeline_status WHERE event_id = ?",
            [result.replay_event_id],
        ).fetchone()[0]
        outcome = con.execute(
            "SELECT abnormal_return, label FROM realized_outcomes WHERE event_id = ?",
            [result.replay_event_id],
        ).fetchone()
        log_steps = [
            row[0]
            for row in con.execute(
                """
                SELECT step_name
                FROM pipeline_step_logs
                WHERE event_id = ?
                ORDER BY logged_at, step_name
                """,
                [result.replay_event_id],
            ).fetchall()
        ]

    assert replay_run == ("MSFT-20240130", result.replay_event_id, "completed")
    assert status == "outcome_evaluated"
    assert outcome == (0.04, "bullish")
    assert "replay_event_detected" in log_steps
    assert "replay_outcome_revealed" in log_steps


def _seed_replay_fixture(db_path: Path) -> None:
    init_db(db_path)
    transcript = """
    Prepared Remarks
    Jane Smith -- Chief Executive Officer
    We delivered strong revenue growth this quarter with resilient demand across enterprise
    customers. Guidance remains constructive, margins improved, and our teams continue to
    execute with discipline. We are seeing healthy adoption of AI products and durable customer
    engagement. Operating expense growth is controlled and cash flow remains strong.

    John Lee -- Chief Financial Officer
    Revenue exceeded our internal expectations and profitability improved as pricing stayed
    stable. We continue to invest carefully while protecting gross margins and long-term growth.

    Questions & Answers
    Alex Morgan -- Example Securities Analyst
    Can you discuss whether macro headwinds are changing demand or pricing assumptions?

    Jane Smith -- Chief Executive Officer
    We remain cautious about the macro environment, but demand signals are stable. Customers are
    prioritizing projects with clear returns, and we believe our guidance appropriately reflects
    those assumptions.
    """
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            """
            INSERT INTO earnings_events (
                event_id, ticker, company_name, earnings_date, transcript_source
            )
            VALUES ('MSFT-20240130', 'MSFT', 'Microsoft Corporation', ?, 'fixture')
            """,
            [date(2024, 1, 30)],
        )
        con.execute(
            """
            INSERT INTO transcripts (
                event_id, ticker, raw_text, transcript_source, text_sha256
            )
            VALUES ('MSFT-20240130', 'MSFT', ?, 'fixture', 'fixture-sha')
            """,
            [transcript],
        )
        con.execute(
            """
            INSERT INTO realized_outcomes (
                event_id,
                target_window,
                benchmark_ticker,
                event_price_date,
                outcome_price_date,
                stock_return,
                market_return,
                abnormal_return,
                label,
                label_threshold,
                price_provider
            )
            VALUES (
                'MSFT-20240130',
                't0_close_to_t3_close',
                'QQQ',
                ?,
                ?,
                0.05,
                0.01,
                0.04,
                'bullish',
                0.005,
                'fixture'
            )
            """,
            [date(2024, 1, 30), date(2024, 2, 2)],
        )
