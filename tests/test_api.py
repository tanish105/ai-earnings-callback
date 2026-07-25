from __future__ import annotations

import time
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from earnings_signal.api.deps import get_db_path
from earnings_signal.api.main import create_app
from earnings_signal.live_pipeline import process_submitted_event, submit_transcript_text
from earnings_signal.modeling import score_event_with_rule_baseline


def _fake_predictor(texts: list[str]) -> list[dict[str, float]]:
    predictions: list[dict[str, float]] = []
    for text in texts:
        lower = text.lower()
        if "headwind" in lower or "pressure" in lower:
            predictions.append({"positive": 0.1, "negative": 0.75, "neutral": 0.15})
        elif "guidance" in lower or "margin" in lower or "strong" in lower:
            predictions.append({"positive": 0.8, "negative": 0.1, "neutral": 0.1})
        else:
            predictions.append({"positive": 0.3, "negative": 0.2, "neutral": 0.5})
    return predictions


def _sample_transcript() -> str:
    return """
    Prepared Remarks
    Jane Smith -- Chief Executive Officer
    We delivered strong revenue growth this quarter with resilient customer demand. Guidance for
    next quarter reflects continued confidence, and gross margins improved as pricing discipline
    held. We are seeing healthy adoption of AI products.

    Questions & Answers
    Alex Morgan -- Example Securities Analyst
    Are there any macro headwinds affecting demand right now?

    Jane Smith -- Chief Executive Officer
    We remain cautious about macro headwinds, but overall demand signals are stable.
    """


@pytest.fixture
def seeded_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test.duckdb"
    result = submit_transcript_text(
        transcript_text=_sample_transcript(),
        ticker="CRM",
        company_name="Salesforce Inc.",
        earnings_date=date(2024, 5, 30),
        db_path=db_path,
        run_pipeline=False,
    )
    process_submitted_event(event_id=result.event_id, db_path=db_path, finbert_predictor=_fake_predictor)
    score_event_with_rule_baseline(result.event_id, db_path=db_path)
    return db_path


@pytest.fixture
def client(seeded_db: Path) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_db_path] = lambda: seeded_db
    return TestClient(app)


def test_health_check() -> None:
    app = create_app()
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_list_events_returns_seeded_event(client: TestClient) -> None:
    response = client.get("/events")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["ticker"] == "CRM"
    assert body[0]["has_transcript"] is True
    assert body[0]["signal"] in {"bullish", "bearish", "neutral"}


def test_list_events_ticker_filter(client: TestClient) -> None:
    assert client.get("/events", params={"ticker": "CRM"}).json()
    assert client.get("/events", params={"ticker": "MSFT"}).json() == []


def test_get_event_detail(client: TestClient) -> None:
    event_id = client.get("/events").json()[0]["event_id"]
    response = client.get(f"/events/{event_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["event_id"] == event_id
    assert body["ticker"] == "CRM"
    assert body["model_name"] == "live_rule_baseline_v1"


def test_get_event_detail_404_for_unknown_event(client: TestClient) -> None:
    response = client.get("/events/DOES-NOT-EXIST")
    assert response.status_code == 404


def test_get_event_evidence(client: TestClient) -> None:
    event_id = client.get("/events").json()[0]["event_id"]
    response = client.get(f"/events/{event_id}/evidence")
    assert response.status_code == 200
    body = response.json()
    assert "positive" in body and "negative" in body


def test_get_event_explanation(client: TestClient) -> None:
    event_id = client.get("/events").json()[0]["event_id"]
    response = client.get(f"/events/{event_id}/explanation")
    assert response.status_code == 200
    body = response.json()
    assert body["signal"] in {"bullish", "bearish", "neutral"}
    assert body["disclaimer"]
    assert body["top_reasons"]


def test_get_event_explanation_404_for_unknown_event(client: TestClient) -> None:
    response = client.get("/events/DOES-NOT-EXIST/explanation")
    assert response.status_code == 404


def test_get_pipeline_status(client: TestClient) -> None:
    response = client.get("/pipeline/status")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["status"] == "waiting_for_outcome"


def test_get_replay_candidates(client: TestClient) -> None:
    response = client.get("/replay/candidates")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["ticker"] == "CRM"


def test_get_backtest_empty_when_no_outcomes(client: TestClient) -> None:
    response = client.get("/models/backtest")
    assert response.status_code == 200
    body = response.json()
    assert body["metrics"]["trade_count"] == 0


def test_get_backtest_comparison(client: TestClient) -> None:
    response = client.get("/models/compare")
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) >= {
        "signal_strategy",
        "random_strategy",
        "naive_long_strategy",
        "stress_without_top_outliers",
    }


def test_get_ablation_study_returns_422_with_too_few_labeled_events(client: TestClient) -> None:
    response = client.get("/models/ablation", params={"model": "rule"})
    assert response.status_code == 422
    assert "labeled events" in response.json()["detail"]


def test_get_walk_forward_returns_422_with_too_few_labeled_events(client: TestClient) -> None:
    response = client.get(
        "/models/walk-forward",
        params={"model": "rule", "min_train_events": 1, "step_size": 1},
    )
    assert response.status_code == 422


def test_events_endpoint_503_before_db_exists(tmp_path: Path) -> None:
    app = create_app()
    app.dependency_overrides[get_db_path] = lambda: tmp_path / "does-not-exist.duckdb"
    client = TestClient(app)
    response = client.get("/events")
    assert response.status_code == 503


def _poll_submission_status(client: TestClient, event_id: str, timeout_seconds: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout_seconds
    terminal_statuses = {"waiting_for_outcome", "outcome_evaluated", "failed"}
    last_body: dict = {}
    seen = []
    while time.monotonic() < deadline:
        response = client.get(f"/submissions/{event_id}/status")
        if response.status_code == 200:
            last_body = response.json()
            seen.append(last_body["status"])
            if last_body["status"] in terminal_statuses:
                return last_body
        else:
            seen.append(f"HTTP{response.status_code}")
        time.sleep(0.2)
    raise AssertionError(
        f"Submission {event_id} did not reach a terminal status: {last_body}; history={seen}"
    )


def test_create_submission_processes_asynchronously(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        "earnings_signal.live_pipeline._get_cached_finbert_predictor",
        lambda: _fake_predictor,
    )
    db_path = tmp_path / "submit_test.duckdb"
    from earnings_signal.db import init_db

    init_db(db_path)

    app = create_app()
    app.dependency_overrides[get_db_path] = lambda: db_path
    client = TestClient(app)

    response = client.post(
        "/submissions",
        json={
            "ticker": "ORCL",
            "company_name": "Oracle Corporation",
            "earnings_date": "2024-03-12",
            "transcript_text": _sample_transcript(),
        },
    )
    assert response.status_code == 202
    body = response.json()
    assert body["event_id"] == "ORCL-20240312"

    final_status = _poll_submission_status(client, body["event_id"])
    assert final_status["status"] == "waiting_for_outcome"
    assert final_status["signal"] in {"bullish", "bearish", "neutral"}


def test_create_submission_rejects_short_transcript_synchronously(tmp_path: Path) -> None:
    db_path = tmp_path / "submit_reject.duckdb"
    from earnings_signal.db import init_db

    init_db(db_path)

    app = create_app()
    app.dependency_overrides[get_db_path] = lambda: db_path
    client = TestClient(app)

    response = client.post(
        "/submissions",
        json={
            "ticker": "ORCL",
            "company_name": "Oracle Corporation",
            "earnings_date": "2024-03-12",
            "transcript_text": "too short",
        },
    )
    assert response.status_code == 400
    # No pipeline_status row should have been created for a synchronously-rejected submission.
    status_response = client.get("/submissions/ORCL-20240312/status")
    assert status_response.status_code == 404


def test_submission_status_404_for_unknown_event(client: TestClient) -> None:
    response = client.get("/submissions/DOES-NOT-EXIST/status")
    assert response.status_code == 404


def test_replay_stream_returns_expected_sse_events(client: TestClient) -> None:
    event_id = client.get("/events").json()[0]["event_id"]

    response = client.get("/replay/stream", params={"event_id": event_id})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    body = response.text
    assert "event: step" in body
    assert "event: done" in body
    assert '"signal"' in body


def test_replay_stream_requires_event_id_or_ticker_and_date(client: TestClient) -> None:
    response = client.get("/replay/stream")
    assert response.status_code == 400
