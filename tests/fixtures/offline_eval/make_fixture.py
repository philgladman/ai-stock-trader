"""Regenerate the synthetic offline-evaluation fixture (run from the repo root).

    python tests/fixtures/offline_eval/make_fixture.py

Writes a small Parquet bar cache (AAA, SPY, ^VIX on NYSE sessions, 2020-06-01 to
2025-12-31) and a constant 4% DTB3 cash series under ``raw/``, in the same format
``trader download`` writes: adjusted OHLC plus raw OHLC, dividends and splits.
AAA pays a quarterly dividend and splits 2-for-1 on 2023-06-01; SPY pays a
quarterly dividend; ^VIX has neither. The adjusted columns are rebuilt from the
raw ones the way Yahoo adjusts them, so execution runs on raw prices. Prices are random walks with a fixed seed: no real
market data and no network. The data runs past the pinned holdout start
(2025-12-04) on purpose, so the run also checks that ``trader evaluate`` cuts it.
CI runs ``trader evaluate`` on it in the test suite and inside the Docker image.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from trader.data.calendar import sessions
from trader.data.prices import adjusted_from_raw
from trader.data.rates import fred_cache_path, write_rate
from trader.data.store import cache_path, write_bars

ROOT = Path(__file__).resolve().parent / "raw"
START, END = pd.Timestamp("2020-06-01"), pd.Timestamp("2025-12-31")


def bars(idx: pd.DatetimeIndex, seed: int, drift: float, vol: float, base: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(idx)
    close = base * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    open_ = close * np.exp(rng.normal(0, vol / 4, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n))
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx
    ).round(4)
    df.index.name = "date"
    return df


def with_actions(
    raw: pd.DataFrame, dividend_yield: float, split_on: str | None = None, ratio: float = 2.0
) -> pd.DataFrame:
    """Adjusted + raw columns for raw bars with quarterly dividends and an optional split."""
    raw = raw.copy()
    split = pd.Series(1.0, index=raw.index)
    if split_on is not None:
        when = pd.Timestamp(split_on)
        raw.loc[raw.index >= when, ["open", "high", "low", "close"]] /= ratio
        split.loc[when] = ratio
    dividend = pd.Series(0.0, index=raw.index)
    if dividend_yield:
        months = raw.index.to_period("M")
        first_of_month = ~months.duplicated()
        quarterly = first_of_month & raw.index.month.isin([2, 5, 8, 11])
        prev_close = raw["close"].shift(1)
        dividend[quarterly] = (prev_close[quarterly] * dividend_yield).round(4)
        dividend.iloc[0] = 0.0
    out = raw.rename(columns={c: f"raw_{c}" for c in ["open", "high", "low", "close"]})
    out["dividend"], out["split"] = dividend, split
    adj = adjusted_from_raw(out)
    for c in ["open", "high", "low", "close"]:
        out[c] = adj[c]
    cols = ["open", "high", "low", "close", "volume"]
    return out[cols + [c for c in out.columns if c not in cols]]


def main() -> None:
    idx = sessions(START, END, "XNYS")
    series = {
        "AAA": with_actions(bars(idx, 0, 0.0004, 0.018, 100.0), 0.004, "2023-06-01"),
        "SPY": with_actions(bars(idx, 1, 0.0003, 0.011, 300.0), 0.0035),
        "^VIX": with_actions(bars(idx, 2, 0.0, 0.05, 20.0), 0.0),
    }
    for ticker, df in series.items():
        write_bars(cache_path(ROOT, "yahoo", ticker), df, ticker, "fixture")
    rate = pd.Series(4.0, index=pd.date_range(START, END, freq="B"), name="DTB3")
    write_rate(fred_cache_path(ROOT), rate, "fixture")


if __name__ == "__main__":
    main()
