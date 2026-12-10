"""Yahoo Finance source via yfinance (unofficial; adjusted history changes over time).

Downloads unadjusted bars with corporate actions (``auto_adjust=False,
actions=True``) and returns, per ticker, the adjusted OHLC used for features
plus raw traded OHLC, dividends and splits used for execution
(``trader.data.prices``). The adjusted columns equal what ``auto_adjust=True``
returns.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from trader.data.calendar import before_date
from trader.data.prices import corporate_actions, from_yahoo


def download_bars(
    tickers: list[str], period: str = "10y", start: date | None = None, end: date | None = None
) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    kwargs: dict = {
        "interval": "1d",
        "auto_adjust": False,
        "actions": True,
        "progress": False,
        "threads": True,
    }
    if start is not None:
        kwargs["start"] = start.isoformat()
    else:
        kwargs["period"] = period
    if end is not None:
        kwargs["end"] = end.isoformat()
    raw = yf.download(tickers, group_by="ticker", **kwargs)
    out: dict[str, pd.DataFrame] = {}
    for t in tickers:
        if isinstance(raw.columns, pd.MultiIndex):
            if t not in raw.columns.get_level_values(0):
                continue
            df = raw[t]
        else:
            df = raw
        if end is not None:
            df = before_date(df, end)
        df = df.rename(columns=str.lower)
        usable = df[["open", "close"]].notna().any(axis=1)
        actions = corporate_actions(df, "dividends", "stock splits")
        df = df.loc[usable | actions]
        if df.empty or "adj close" not in df.columns:
            out[t] = df
            continue
        out[t] = from_yahoo(df)
    return out
