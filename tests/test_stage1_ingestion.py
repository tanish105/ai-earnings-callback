from __future__ import annotations

import dataclasses
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from earnings_signal.db import init_db
from earnings_signal.ingest_prices import ingest_price_history_batch
from earnings_signal.ingest_transcripts import ingest_transcript_csv
from earnings_signal.settings import DEFAULT_RESEARCH_SETTINGS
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


def test_ingest_price_history_batch_collects_successes_and_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db_path = tmp_path / "test.duckdb"

    class FakeTicker:
        def __init__(self, ticker: str) -> None:
            self.ticker = ticker

        def history(self, **kwargs: object) -> pd.DataFrame:
            if self.ticker == "BAD":
                raise ValueError("no data available for BAD")
            return pd.DataFrame(
                {
                    "Date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                    "Open": [10.0, 11.0],
                    "High": [10.5, 11.5],
                    "Low": [9.5, 10.5],
                    "Close": [10.2, 11.2],
                    "Adj Close": [10.2, 11.2],
                    "Volume": [1000, 1100],
                }
            ).set_index("Date")

    monkeypatch.setattr("earnings_signal.ingest_prices.yf.Ticker", FakeTicker)

    result = ingest_price_history_batch(
        ["AAPL", "BAD", "MSFT"],
        start="2024-01-01",
        end="2024-01-05",
        db_path=db_path,
        max_retries=1,
    )

    assert {r.ticker for r in result.succeeded} == {"AAPL", "MSFT"}
    assert list(result.failed.keys()) == ["BAD"]
    assert "no data available for BAD" in result.failed["BAD"]

    with duckdb.connect(str(db_path)) as con:
        price_count = con.execute("SELECT COUNT(*) FROM price_history").fetchone()[0]

    assert price_count == 4


def test_validation_reports_true_duplicate_event_as_error(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    csv_path = tmp_path / "transcripts.csv"
    transcript = "Management discussion. " * 20
    csv_path.write_text(
        "\n".join(
            [
                "ticker,company_name,earnings_date,fiscal_year,fiscal_quarter,transcript_source,transcript_text",
                f'MSFT,Microsoft Corporation,2024-01-30,2024,2,fixture,"{transcript}"',
                f'MSFT,Microsoft Corporation,2024-01-30,,,fixture,"{transcript}"',
            ]
        ),
        encoding="utf-8",
    )
    ingest_transcript_csv(csv_path, db_path)

    report = validate_stage1_data(db_path)

    assert not report.ok
    assert any(issue.code == "duplicate_event" for issue in report.issues)


def test_validation_reports_conflicting_ticker_date_as_warning(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    csv_path = tmp_path / "transcripts.csv"
    csv_path.write_text(
        "\n".join(
            [
                "ticker,company_name,earnings_date,fiscal_year,fiscal_quarter,transcript_source,transcript_text",
                'MSFT,Microsoft Corporation,2024-01-30,2024,2,fixture,"' + "First call text. " * 20 + '"',
                'MSFT,Microsoft Corporation,2024-01-30,,,fixture,"' + "Different call text. " * 20 + '"',
            ]
        ),
        encoding="utf-8",
    )
    ingest_transcript_csv(csv_path, db_path)

    report = validate_stage1_data(db_path)

    assert any(
        issue.code == "duplicate_ticker_date_conflicting_content" for issue in report.issues
    )
    assert not any(issue.code == "duplicate_event" for issue in report.issues)


def test_validation_reports_unknown_ticker_when_universe_file_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "test.duckdb"
    csv_path = tmp_path / "transcripts.csv"
    transcript = "Management discussion. " * 20
    csv_path.write_text(
        "\n".join(
            [
                "ticker,company_name,earnings_date,transcript_source,transcript_text",
                f'ZZZZ,Unknown Co.,2024-01-30,fixture,"{transcript}"',
            ]
        ),
        encoding="utf-8",
    )
    ingest_transcript_csv(csv_path, db_path)

    universe_path = tmp_path / "nasdaq100_constituents.csv"
    universe_path.write_text("ticker,company_name\nMSFT,Microsoft Corporation\n", encoding="utf-8")
    monkeypatch.setattr(
        "earnings_signal.validation.DEFAULT_RESEARCH_SETTINGS",
        dataclasses.replace(DEFAULT_RESEARCH_SETTINGS, materialized_universe_path=universe_path),
    )

    report = validate_stage1_data(db_path)

    assert any(issue.code == "unknown_ticker" and "ZZZZ" in issue.message for issue in report.issues)


def test_validation_skips_unknown_ticker_check_when_universe_file_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "test.duckdb"
    csv_path = tmp_path / "transcripts.csv"
    transcript = "Management discussion. " * 20
    csv_path.write_text(
        "\n".join(
            [
                "ticker,company_name,earnings_date,transcript_source,transcript_text",
                f'ZZZZ,Unknown Co.,2024-01-30,fixture,"{transcript}"',
            ]
        ),
        encoding="utf-8",
    )
    ingest_transcript_csv(csv_path, db_path)

    monkeypatch.setattr(
        "earnings_signal.validation.DEFAULT_RESEARCH_SETTINGS",
        dataclasses.replace(
            DEFAULT_RESEARCH_SETTINGS, materialized_universe_path=tmp_path / "does_not_exist.csv"
        ),
    )

    report = validate_stage1_data(db_path)

    assert any(issue.code == "ticker_universe_unavailable" for issue in report.issues)
    assert not any(issue.code == "unknown_ticker" for issue in report.issues)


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
