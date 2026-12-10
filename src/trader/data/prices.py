"""Raw traded prices, corporate actions and their link to adjusted prices.

Yahoo serves three things per day: ``Close`` (adjusted for splits only),
``Adj Close`` (adjusted for splits and dividends), and the ``Dividends`` and
``Stock Splits`` on their ex-dates (dividends are split-adjusted too). The bar
cache stores, side by side:

* ``open/high/low/close``: split- and dividend-adjusted (what ``auto_adjust``
  gave before), used for features and labels;
* ``raw_open/raw_high/raw_low/raw_close``: the prices that actually traded that
  day (split-adjusted values times every later split ratio), used for execution;
* ``dividend``: cash per *raw* share on its ex-date (0 otherwise);
* ``split``: shares received per share held on its ex-date (1 otherwise).

``adjusted_from_raw`` rebuilds the adjusted series from raw prices and actions
with Yahoo's method (CRSP-style: before each ex-date multiply by
``1 - dividend / previous close`` and divide by the split ratio), and
``reconcile`` measures how far the stored adjusted prices are from it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PRICE = ["open", "high", "low", "close"]
RAW_PRICE = [f"raw_{c}" for c in PRICE]
ACTION_COLUMNS = ["dividend", "split"]
RAW_COLUMNS = [*RAW_PRICE, *ACTION_COLUMNS]
RAW_EXEC_COLUMNS = ("raw_open", "raw_close", "dividend", "split")


class RawPriceSchemaError(ValueError):
    """A partially populated raw execution schema cannot be treated as adjusted-only."""


def has_raw(bars: pd.DataFrame) -> bool:
    """Check the execution schema without treating price gaps as adjusted-only data."""
    if not any(c in bars.columns for c in RAW_COLUMNS):
        return False
    missing = [c for c in RAW_EXEC_COLUMNS if c not in bars.columns]
    if missing:
        raise RawPriceSchemaError(f"incomplete raw execution schema: missing {missing}")
    return True


def tradable_mask(bars: pd.DataFrame) -> np.ndarray:
    """Whether each session has valid prices on its frame's execution basis."""
    cols = ["open", "close"]
    if has_raw(bars):
        cols.extend(("raw_open", "raw_close"))
    prices = bars[cols].to_numpy(dtype=float)
    usable = (np.isfinite(prices) & (prices > 0)).all(axis=1)
    if "tradable" in bars.columns:
        usable &= bars["tradable"].fillna(False).to_numpy(dtype=bool)
    return usable


def corporate_actions(
    bars: pd.DataFrame, dividend: str = "dividend", split: str = "split"
) -> pd.Series:
    """Mask rows carrying a usable dividend or split, even without prices."""
    div = bars.get(dividend, pd.Series(0.0, index=bars.index)).astype(float)
    ratio = bars.get(split, pd.Series(1.0, index=bars.index)).astype(float)
    return (div.gt(0) & div.lt(float("inf"))) | (ratio.gt(0) & ratio.lt(float("inf")) & ratio.ne(1))


def later_split_factor(split: pd.Series) -> pd.Series:
    """Product of the split ratios strictly after each date (1 after the last split)."""
    r = split.where(split > 0, 1.0).fillna(1.0).to_numpy(dtype=float)
    # cumulative product from the end, shifted so a split's own date is excluded
    rev = np.cumprod(r[::-1])[::-1]
    after = np.append(rev[1:], 1.0)
    return pd.Series(after, index=split.index)


def from_yahoo(raw: pd.DataFrame) -> pd.DataFrame:
    """Bar frame (adjusted + raw + actions) from a yfinance ``auto_adjust=False`` frame.

    ``raw`` has lower-case columns open, high, low, close, adj close, volume,
    dividends, stock splits.
    """
    close = raw["close"].astype(float)
    ratio = raw["adj close"].astype(float) / close
    split = raw.get("stock splits", pd.Series(0.0, index=raw.index)).astype(float)
    split = split.where(np.isfinite(split) & (split > 0), 1.0)
    div = raw.get("dividends", pd.Series(0.0, index=raw.index)).astype(float)
    div = div.where(np.isfinite(div) & (div > 0), 0.0)
    factor = later_split_factor(split)
    out = pd.DataFrame(index=raw.index)
    for c in PRICE:
        out[c] = raw[c].astype(float) * ratio
    out["volume"] = raw["volume"].astype(float)
    for c in PRICE:
        out[f"raw_{c}"] = raw[c].astype(float) * factor
    out["dividend"] = div * factor
    out["split"] = split
    return out


def adjusted_from_raw(bars: pd.DataFrame) -> pd.DataFrame:
    """Yahoo-style split- and dividend-adjusted OHLC rebuilt from raw prices and actions."""
    raw_close = bars["raw_close"].to_numpy(dtype=float)
    div = bars["dividend"].fillna(0.0).to_numpy(dtype=float)
    split = bars["split"].where(bars["split"] > 0, 1.0).fillna(1.0).to_numpy(dtype=float)
    n = len(bars)
    step = np.ones(n)  # factor applied to every date before i because of the action at i
    for i in range(1, n):
        f = 1.0 / split[i]
        if div[i]:
            f *= 1.0 - div[i] / raw_close[i - 1]
        step[i] = f
    # factor for date t = product of step[i] for i > t
    rev = np.cumprod(step[::-1])[::-1]
    factor = np.append(rev[1:], 1.0)
    out = pd.DataFrame(index=bars.index)
    for c in PRICE:
        if f"raw_{c}" in bars:
            out[c] = bars[f"raw_{c}"].to_numpy(dtype=float) * factor
    return out


def reconcile(bars: pd.DataFrame) -> float:
    """Largest relative gap between stored adjusted closes and ``adjusted_from_raw``."""
    if not has_raw(bars) or bars.empty:
        return 0.0
    rebuilt = adjusted_from_raw(bars)["close"]
    gap = (bars["close"] / rebuilt - 1).abs()
    return float(np.nanmax(gap.to_numpy())) if gap.notna().any() else 0.0
