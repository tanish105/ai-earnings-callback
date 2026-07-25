from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb

from earnings_signal.live_pipeline import (
    STATUS_OUTCOME_EVALUATED,
    STATUS_TRANSCRIPT_AVAILABLE,
    STATUS_WAITING_FOR_OUTCOME,
    evaluate_pending_outcomes,
    extract_pdf_text,
    get_submission_status,
    inspect_pipeline_statuses,
    process_submitted_event,
    submit_transcript_file,
    submit_transcript_text,
)
from earnings_signal.modeling import train_logistic_regression

from test_stage7_modeling import _seed_modeling_fixture


def test_submit_transcript_text_can_save_without_running_pipeline(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"

    result = submit_transcript_text(
        transcript_text=_sample_transcript(),
        ticker="msft",
        company_name="Microsoft Corporation",
        earnings_date=date(2024, 1, 30),
        db_path=db_path,
        run_pipeline=False,
    )

    assert result.event_id == "MSFT-20240130"
    assert result.status == STATUS_TRANSCRIPT_AVAILABLE
    assert result.signal is None

    rows = inspect_pipeline_statuses(db_path=db_path)
    assert rows[0].status == STATUS_TRANSCRIPT_AVAILABLE
    assert rows[0].ticker == "MSFT"


def test_submit_transcript_file_runs_live_pipeline_and_generates_pending_signal(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "test.duckdb"
    transcript_path = tmp_path / "transcript.txt"
    transcript_path.write_text(_sample_transcript(), encoding="utf-8")

    result = submit_transcript_file(
        transcript_path=transcript_path,
        ticker="AAPL",
        company_name="Apple Inc.",
        earnings_date="2024-02-01",
        db_path=db_path,
    )

    assert result.event_id == "AAPL-20240201"
    assert result.status == STATUS_WAITING_FOR_OUTCOME
    assert result.signal in {"bullish", "bearish", "neutral"}
    assert result.confidence is not None

    with duckdb.connect(str(db_path)) as con:
        section_count = con.execute("SELECT COUNT(*) FROM transcript_sections").fetchone()[0]
        feature_count = con.execute("SELECT COUNT(*) FROM model_features").fetchone()[0]
        signal_row = con.execute(
            "SELECT model_name, signal FROM signal_outputs WHERE event_id = ?",
            [result.event_id],
        ).fetchone()
        log_count = con.execute("SELECT COUNT(*) FROM pipeline_step_logs").fetchone()[0]

    assert section_count > 0
    assert feature_count > 0
    assert signal_row[0] == "live_rule_baseline_v1"
    assert signal_row[1] == result.signal
    assert log_count >= 5


def test_inspect_pipeline_statuses_does_not_duplicate_rows_with_two_signals(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    result = submit_transcript_text(
        transcript_text=_sample_transcript(),
        ticker="IBM",
        company_name="IBM Corporation",
        earnings_date="2024-01-24",
        db_path=db_path,
        run_pipeline=False,
    )

    with duckdb.connect(str(db_path)) as con:
        con.execute(
            """
            INSERT INTO signal_outputs (event_id, model_name, signal, confidence)
            VALUES (?, 'live_rule_baseline_v1', 'bullish', 0.6),
                   (?, 'logistic_regression_v1_all', 'bearish', 0.4)
            """,
            [result.event_id, result.event_id],
        )

    statuses = inspect_pipeline_statuses(db_path=db_path)
    matching = [row for row in statuses if row.event_id == result.event_id]
    assert len(matching) == 1
    assert matching[0].signal == "bullish"

    single = get_submission_status(result.event_id, db_path=db_path)
    assert single is not None
    assert single.signal == "bullish"

    assert get_submission_status("does-not-exist", db_path=db_path) is None


def test_extract_pdf_text_reads_pages(monkeypatch, tmp_path: Path) -> None:
    pdf_path = tmp_path / "earnings.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 fake fixture")

    class FakePage:
        def __init__(self, text: str | None) -> None:
            self.text = text

        def extract_text(self) -> str | None:
            return self.text

    class FakeReader:
        def __init__(self, path: str) -> None:
            assert path == str(pdf_path)
            self.pages = [FakePage("Prepared Remarks"), FakePage(None), FakePage("Q&A text")]

    monkeypatch.setattr("pypdf.PdfReader", FakeReader)

    assert extract_pdf_text(pdf_path) == "Prepared Remarks\n\nQ&A text"


def test_submit_transcript_file_accepts_pdf_input(monkeypatch, tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    pdf_path = tmp_path / "alphabet_earnings.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 fake fixture")
    monkeypatch.setattr(
        "earnings_signal.live_pipeline.extract_pdf_text",
        lambda path: _sample_transcript(),
    )

    result = submit_transcript_file(
        transcript_path=pdf_path,
        ticker="GOOGL",
        company_name="Alphabet Inc.",
        earnings_date="2026-04-29",
        db_path=db_path,
        transcript_source="earnings_release_pdf",
        source_url="https://example.com/alphabet.pdf",
        run_pipeline=False,
    )

    assert result.event_id == "GOOGL-20260429"
    assert result.status == STATUS_TRANSCRIPT_AVAILABLE

    with duckdb.connect(str(db_path)) as con:
        raw_text, source = con.execute(
            "SELECT raw_text, transcript_source FROM transcripts WHERE event_id = ?",
            [result.event_id],
        ).fetchone()

    assert "Prepared Remarks" in raw_text
    assert source == "earnings_release_pdf"


def test_process_submitted_event_after_saved_submission(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    result = submit_transcript_text(
        transcript_text=_sample_transcript(),
        ticker="NVDA",
        company_name="NVIDIA Corporation",
        earnings_date="2024-02-21",
        db_path=db_path,
        run_pipeline=False,
    )

    processed = process_submitted_event(event_id=result.event_id, db_path=db_path)

    assert processed.status == STATUS_WAITING_FOR_OUTCOME
    assert processed.signal in {"bullish", "bearish", "neutral"}


def test_process_submitted_event_writes_trained_model_signal_when_artifact_exists(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "test.duckdb"
    artifact_dir = tmp_path / "artifacts"

    result = submit_transcript_text(
        transcript_text=_sample_transcript(),
        ticker="ORCL",
        company_name="Oracle Corporation",
        earnings_date="2024-02-10",
        db_path=db_path,
        run_pipeline=True,
    )

    _seed_modeling_fixture(db_path, event_count=12)
    train_logistic_regression(db_path=db_path, feature_group="all", artifact_dir=artifact_dir)

    reprocessed = process_submitted_event(
        event_id=result.event_id,
        db_path=db_path,
        trained_model_artifact_dir=artifact_dir,
        trained_model_name="logistic_regression_v1",
        trained_model_feature_group="all",
    )

    assert reprocessed.status == STATUS_WAITING_FOR_OUTCOME

    with duckdb.connect(str(db_path)) as con:
        rows = con.execute(
            "SELECT model_name FROM signal_outputs WHERE event_id = ?",
            [result.event_id],
        ).fetchall()

    model_names = {row[0] for row in rows}
    assert "live_rule_baseline_v1" in model_names
    assert "logistic_regression_v1_all" in model_names


def test_process_submitted_event_skips_trained_model_when_no_artifact_present(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "test.duckdb"

    result = submit_transcript_text(
        transcript_text=_sample_transcript(),
        ticker="CRM",
        company_name="Salesforce Inc.",
        earnings_date="2024-02-12",
        db_path=db_path,
        run_pipeline=True,
    )

    with duckdb.connect(str(db_path)) as con:
        rows = con.execute(
            "SELECT model_name FROM signal_outputs WHERE event_id = ?",
            [result.event_id],
        ).fetchall()

    assert {row[0] for row in rows} == {"live_rule_baseline_v1"}


def test_evaluate_pending_outcomes_marks_submitted_event_evaluated_when_prices_exist(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "test.duckdb"
    result = submit_transcript_text(
        transcript_text=_sample_transcript(),
        ticker="AMZN",
        company_name="Amazon.com Inc.",
        earnings_date="2024-02-01",
        db_path=db_path,
        run_pipeline=True,
    )
    _insert_price_window(db_path, "AMZN")
    _insert_price_window(db_path, "QQQ")

    updated = evaluate_pending_outcomes(db_path=db_path, benchmark_ticker="QQQ")

    assert updated == 1
    rows = inspect_pipeline_statuses(db_path=db_path)
    assert rows[0].event_id == result.event_id
    assert rows[0].status == STATUS_OUTCOME_EVALUATED


def _sample_transcript() -> str:
    return """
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


def _insert_price_window(db_path: Path, ticker: str) -> None:
    with duckdb.connect(str(db_path)) as con:
        for index, price_date in enumerate(
            [
                date(2024, 2, 1),
                date(2024, 2, 2),
                date(2024, 2, 5),
                date(2024, 2, 6),
            ]
        ):
            price = 100.0 + index
            con.execute(
                """
                INSERT INTO price_history (
                    ticker, price_date, open, high, low, close, adj_close, volume, provider
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 1000, 'yfinance')
                """,
                [ticker, price_date, price, price, price, price, price],
            )
