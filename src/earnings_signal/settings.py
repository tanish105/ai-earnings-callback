from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from earnings_signal.config import PROJECT_ROOT


@dataclass(frozen=True)
class ResearchSettings:
    universe_name: str
    universe_source_url: str
    materialized_universe_path: Path
    benchmark_ticker: str
    target_name: str
    event_window: str
    neutral_band_bps: int
    transcript_source: str
    price_source: str


DEFAULT_RESEARCH_SETTINGS = ResearchSettings(
    universe_name="nasdaq_100",
    universe_source_url="https://en.wikipedia.org/wiki/Nasdaq-100",
    materialized_universe_path=PROJECT_ROOT / "data" / "raw" / "nasdaq100_constituents.csv",
    benchmark_ticker="QQQ",
    target_name="three_day_abnormal_return",
    event_window="T0_close_to_T_plus_3_close",
    neutral_band_bps=50,
    transcript_source="user_supplied_csv_plus_manual_transcript_exports",
    price_source="yfinance",
)
