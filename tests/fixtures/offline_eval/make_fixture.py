"""Regenerate the synthetic offline-evaluation fixture (run from the repo root).

    python tests/fixtures/offline_eval/make_fixture.py

Writes a small Parquet bar cache (AAA, SPY, ^VIX on NYSE sessions, 2020-06-01 to
2025-12-31) and a constant 4% DTB3 cash series under ``raw/``, in the same format
``trader download`` writes. Prices are random walks with a fixed seed: no real
market data and no network. The data runs past the pinned holdout start
(2025-12-04) on purpose, so the run also checks that ``trader evaluate`` cuts it.
CI runs ``trader evaluate`` on it in the test suite and inside the Docker image.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from trader.data.calendar import sessions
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


def main() -> None:
    idx = sessions(START, END, "XNYS")
    series = {
        "AAA": bars(idx, 0, 0.0004, 0.018, 100.0),
        "SPY": bars(idx, 1, 0.0003, 0.011, 300.0),
        "^VIX": bars(idx, 2, 0.0, 0.05, 20.0),
    }
    for ticker, df in series.items():
        write_bars(cache_path(ROOT, "yahoo", ticker), df, ticker, "fixture")
    rate = pd.Series(4.0, index=pd.date_range(START, END, freq="B"), name="DTB3")
    write_rate(fred_cache_path(ROOT), rate, "fixture")


if __name__ == "__main__":
    main()
