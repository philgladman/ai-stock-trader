"""Yahoo Finance source via yfinance (unofficial; adjusted history changes over time)."""

from __future__ import annotations

from datetime import date

import pandas as pd


def download_bars(
    tickers: list[str], period: str = "10y", start: date | None = None, end: date | None = None
) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    kwargs: dict = {"interval": "1d", "auto_adjust": True, "progress": False, "threads": True}
    if start is not None:
        kwargs["start"] = start.isoformat()
        if end is not None:
            kwargs["end"] = end.isoformat()
    else:
        kwargs["period"] = period
    raw = yf.download(tickers, group_by="ticker", **kwargs)
    out: dict[str, pd.DataFrame] = {}
    for t in tickers:
        if isinstance(raw.columns, pd.MultiIndex):
            if t not in raw.columns.get_level_values(0):
                continue
            df = raw[t]
        else:
            df = raw
        df = df.rename(columns=str.lower).dropna(how="all")
        out[t] = df
    return out
