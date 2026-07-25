from __future__ import annotations

import pytest

from earnings_signal.review_transcripts import discover_motley_fool_transcript_urls


class _FakeResponse:
    def __init__(self, url: str, text: str, status_code: int = 200) -> None:
        self.url = url
        self.text = text
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_discover_motley_fool_transcript_urls_extracts_and_sorts_by_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    quote_url = "https://www.fool.com/quote/nasdaq/nvda/"
    page_html = """
    <a href="https://www.fool.com/earnings/call-transcripts/2024/11/20/nvidia-nvda-q3-2025-earnings-call-transcript/">Q3</a>
    <a href="https://www.fool.com/earnings/call-transcripts/2024/05/29/nvidia-nvda-q1-2025-earnings-call-transcript/">Q1</a>
    <a href="https://www.fool.com/earnings/call-transcripts/2024/08/28/nvidia-nvda-q2-2025-earnings-call-transcript/">Q2</a>
    <a href="https://www.fool.com/earnings/call-transcripts/2024/08/28/amd-amd-q2-2024-earnings-call-transcript/">unrelated ticker</a>
    """

    def fake_get(url: str, headers: dict, timeout: float) -> _FakeResponse:
        assert url == quote_url
        return _FakeResponse(url=quote_url, text=page_html)

    monkeypatch.setattr("earnings_signal.review_transcripts.requests.get", fake_get)

    results = discover_motley_fool_transcript_urls("nvda")

    assert [item["date"] for item in results] == ["2024-05-29", "2024-08-28", "2024-11-20"]
    assert all("nvda" in item["url"] for item in results)
    assert all("amd" not in item["url"] for item in results)


def test_discover_motley_fool_transcript_urls_raises_when_ticker_slug_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_get(url: str, headers: dict, timeout: float) -> _FakeResponse:
        return _FakeResponse(url="https://www.fool.com", text="<html></html>")

    monkeypatch.setattr("earnings_signal.review_transcripts.requests.get", fake_get)

    with pytest.raises(ValueError, match="No Motley Fool quote page found"):
        discover_motley_fool_transcript_urls("googl")


def test_discover_motley_fool_transcript_urls_deduplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    quote_url = "https://www.fool.com/quote/nasdaq/cost/"
    page_html = """
    <a href="https://www.fool.com/earnings/call-transcripts/2024/03/07/costco-wholesale-cost-q2-2024-earnings-call-transc/">a</a>
    <a href="https://www.fool.com/earnings/call-transcripts/2024/03/07/costco-wholesale-cost-q2-2024-earnings-call-transc/">b (repeat link on page)</a>
    """

    def fake_get(url: str, headers: dict, timeout: float) -> _FakeResponse:
        return _FakeResponse(url=quote_url, text=page_html)

    monkeypatch.setattr("earnings_signal.review_transcripts.requests.get", fake_get)

    results = discover_motley_fool_transcript_urls("cost")

    assert len(results) == 1
