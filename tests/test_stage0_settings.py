from earnings_signal.settings import DEFAULT_RESEARCH_SETTINGS


def test_default_research_settings_use_nasdaq100_v1_universe() -> None:
    settings = DEFAULT_RESEARCH_SETTINGS

    assert settings.universe_name == "nasdaq_100"
    assert settings.universe_source_url == "https://en.wikipedia.org/wiki/Nasdaq-100"
    assert settings.materialized_universe_path.name == "nasdaq100_constituents.csv"
    assert settings.benchmark_ticker == "QQQ"
    assert settings.target_name == "three_day_abnormal_return"
    assert settings.neutral_band_bps == 50
    assert settings.price_source == "yfinance"
    assert settings.transcript_source == "user_supplied_csv_plus_manual_transcript_exports"
