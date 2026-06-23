from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from earnings_signal.db import init_db
from earnings_signal.ingest_transcripts import ingest_transcript_csv
from earnings_signal.validation import validate_stage1_data


def test_init_db_creates_stage1_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"

    init_db(db_path)

    with duckdb.connect(str(db_path)) as con:
        tables = {
            row[0]
            for row in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }

    assert {
        "companies",
        "earnings_events",
        "transcripts",
        "transcript_sections",
        "price_history",
        "keyword_topic_hits",
        "model_features",
        "finbert_chunk_scores",
        "signal_outputs",
        "realized_outcomes",
        "pipeline_status",
        "pipeline_step_logs",
        "replay_runs",
    }.issubset(tables)


def test_ingest_transcript_csv_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    csv_path = tmp_path / "transcripts.csv"
    transcript = "Management discussion. " * 20
    csv_path.write_text(
        "\n".join(
            [
                "ticker,company_name,earnings_date,fiscal_year,fiscal_quarter,transcript_source,transcript_text",
                f'AAPL,Apple Inc.,2024-01-25,2024,1,fixture,"{transcript}"',
            ]
        ),
        encoding="utf-8",
    )

    first = ingest_transcript_csv(csv_path, db_path)
    second = ingest_transcript_csv(csv_path, db_path)

    assert first.rows_read == 1
    assert second.rows_read == 1
    with duckdb.connect(str(db_path)) as con:
        event_count = con.execute("SELECT COUNT(*) FROM earnings_events").fetchone()[0]
        transcript_count = con.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0]

    assert event_count == 1
    assert transcript_count == 1


def test_ingest_transcript_csv_requires_columns(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("ticker,company_name\nAAPL,Apple Inc.\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required columns"):
        ingest_transcript_csv(csv_path, db_path)


def test_validation_reports_missing_prices_as_warning(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    csv_path = tmp_path / "transcripts.csv"
    transcript = "Management discussion. " * 20
    csv_path.write_text(
        "\n".join(
            [
                "ticker,company_name,earnings_date,transcript_source,transcript_text",
                f'MSFT,Microsoft Corporation,2024-01-30,fixture,"{transcript}"',
            ]
        ),
        encoding="utf-8",
    )
    ingest_transcript_csv(csv_path, db_path)

    report = validate_stage1_data(db_path)

    assert report.ok
    assert any(issue.code == "missing_price_window" for issue in report.issues)
