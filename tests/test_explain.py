from __future__ import annotations

from datetime import date
from pathlib import Path

from earnings_signal.explain import (
    DISCLAIMER,
    ReasonCard,
    build_signal_explanation,
)
from earnings_signal.live_pipeline import process_submitted_event, submit_transcript_text


def _fake_predictor(texts: list[str]) -> list[dict[str, float]]:
    predictions: list[dict[str, float]] = []
    for text in texts:
        lower = text.lower()
        if "headwind" in lower or "pressure" in lower or "cautious" in lower:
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
    We delivered strong revenue growth this quarter with resilient customer demand across
    enterprise accounts. Our guidance for next quarter reflects continued confidence, and gross
    margins improved meaningfully as pricing discipline held. We are seeing healthy adoption of
    AI products and durable customer demand across every region we serve.

    John Lee -- Chief Financial Officer
    Revenue exceeded our internal expectations and profitability improved as pricing stayed
    stable. Inventory levels normalized this quarter after some supply constraints last year.

    Questions & Answers
    Alex Morgan -- Example Securities Analyst
    Are there any macro headwinds affecting demand or pricing right now?

    Jane Smith -- Chief Executive Officer
    We remain cautious about macro headwinds and inflation, but overall demand signals are
    stable. We are not planning any restructuring or workforce reductions at this time.
    """


def _submit_and_process(db_path: Path) -> str:
    result = submit_transcript_text(
        transcript_text=_sample_transcript(),
        ticker="ORCL",
        company_name="Oracle Corporation",
        earnings_date=date(2024, 3, 12),
        db_path=db_path,
        run_pipeline=False,
    )
    processed = process_submitted_event(
        event_id=result.event_id,
        db_path=db_path,
        finbert_predictor=_fake_predictor,
    )
    assert processed.signal in {"bullish", "bearish", "neutral"}
    return result.event_id


def test_build_signal_explanation_returns_populated_fields(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    event_id = _submit_and_process(db_path)

    explanation = build_signal_explanation(event_id, db_path=db_path)

    assert explanation.event_id == event_id
    assert explanation.ticker == "ORCL"
    assert explanation.company_name == "Oracle Corporation"
    assert explanation.earnings_date == date(2024, 3, 12)
    assert explanation.signal in {"bullish", "bearish", "neutral"}
    assert explanation.confidence_label in {"Low", "Moderate", "High"}
    assert explanation.data_maturity_label == "Rule-based read, not a trained prediction."
    assert explanation.disclaimer == DISCLAIMER
    assert "not financial advice" in explanation.disclaimer.lower()

    assert 1 <= len(explanation.top_reasons) <= 5
    for reason in explanation.top_reasons:
        assert isinstance(reason, ReasonCard)
        assert reason.direction in {"supports_bullish", "supports_bearish", "mixed"}
        assert reason.strength in {"weak", "moderate", "strong"}
        assert reason.plain_language

    assert explanation.lm_word_counts
    assert all(isinstance(value, int) for value in explanation.lm_word_counts.values())


def test_build_signal_explanation_surfaces_topic_evidence_excerpts(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    event_id = _submit_and_process(db_path)

    explanation = build_signal_explanation(event_id, db_path=db_path, evidence_limit=2)

    themes = {reason.theme for reason in explanation.top_reasons}
    assert themes <= {
        "guidance",
        "headwinds",
        "demand",
        "pricing",
        "margins",
        "inventory",
        "restructuring",
        "ai",
        "macro",
    }

    reasons_with_evidence = [reason for reason in explanation.top_reasons if reason.evidence_excerpts]
    assert reasons_with_evidence, "expected at least one reason card with evidence excerpts"
    for reason in reasons_with_evidence:
        for excerpt in reason.evidence_excerpts:
            assert excerpt.text
            assert excerpt.sentiment_label in {"positive", "negative", "neutral"}


def test_build_signal_explanation_raises_for_unknown_event(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    from earnings_signal.db import init_db

    init_db(db_path)

    try:
        build_signal_explanation("does-not-exist", db_path=db_path)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "No earnings event found" in str(exc)
