from __future__ import annotations

import re
from datetime import date


def normalize_ticker(ticker: str) -> str:
    return ticker.strip().upper().replace(".", "-")


def make_event_id(ticker: str, earnings_date: date | str, fiscal_year: int | None = None, fiscal_quarter: int | None = None) -> str:
    normalized = normalize_ticker(ticker)
    date_part = str(earnings_date)
    if fiscal_year and fiscal_quarter:
        return f"{normalized}-{fiscal_year}-Q{fiscal_quarter}-{date_part}"
    safe_date = re.sub(r"[^0-9]", "", date_part)
    return f"{normalized}-{safe_date}"

