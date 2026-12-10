"""Alpaca market-data source (optional: ``pip install -e '.[alpaca]'``).

Replaces the old standalone ``market_context_features.py``. Bars come back in the
same schema as the Yahoo source and go through the *same* feature code, so there
is one definition per feature name.

Alpaca serves stocks and ETFs only: index and futures tickers such as ``^VIX``
or ``CL=F`` are unavailable. If you substitute a proxy (e.g. VIXY for ^VIX), give
it its own alias in ``features.context`` (``vixy: VIXY``) so its features get new
names (``vixy_zscore``) and a model trained on ``vix_zscore`` cannot silently be
fed a different series. Retrain and re-evaluate after any source change.

Credentials come from ``trader.alpaca_auth`` and depend on ``trading.mode``:
paper keys by default, live keys only when ``trading.mode: live`` and
``ALPACA_ALLOW_LIVE=1`` are both set. See ``.env.example``.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd

from trader.data.calendar import before_date

_PERIOD_DAYS = {"1y": 365, "2y": 730, "5y": 1826, "10y": 3652, "max": 3652 * 3}


def download_bars(
    tickers: list[str],
    period: str = "10y",
    start: date | None = None,
    end: date | None = None,
    trading_mode: str = "paper",
) -> dict[str, pd.DataFrame]:
    try:
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("install the alpaca extra: pip install -e '.[alpaca]'") from exc

    bad = [t for t in tickers if not t.replace(".", "").isalnum()]
    if bad:
        raise ValueError(
            f"Alpaca has no index/futures data for {bad}; use a proxy with its own alias"
        )

    from trader.alpaca_auth import resolve_credentials

    creds = resolve_credentials(trading_mode)
    client = StockHistoricalDataClient(creds.key_id, creds.secret_key)
    end_dt = datetime.combine(end, datetime.min.time()) if end else datetime.now()
    start_dt = (
        datetime.combine(start, datetime.min.time())
        if start
        else end_dt - timedelta(days=_PERIOD_DAYS.get(period, 3652))
    )
    req = StockBarsRequest(
        symbol_or_symbols=tickers,
        timeframe=TimeFrame.Day,
        start=start_dt,
        end=end_dt,
        adjustment=Adjustment.ALL,
        feed=DataFeed.IEX,
    )
    resp = client.get_stock_bars(req)
    if isinstance(resp, dict):  # raw-data mode; not used here
        raise TypeError("expected a BarSet from alpaca-py, got raw data")
    bars: pd.DataFrame = resp.df
    out: dict[str, pd.DataFrame] = {}
    for t in tickers:
        if t in bars.index.get_level_values("symbol"):
            sym = bars.xs(t, level="symbol")
            daily = pd.DataFrame(sym[["open", "high", "low", "close", "volume"]])
            out[t] = before_date(daily, end) if end is not None else daily
    return out
