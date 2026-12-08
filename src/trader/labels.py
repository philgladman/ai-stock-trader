"""Forward-return labels aligned with how the backtester fills orders.

Rows are exchange sessions (``trader.data.calendar.session_rows``), so the
horizon counts sessions, not bars. A signal formed at the close of session t
can first be filled at the open of t+1. With a time exit after ``horizon``
sessions the position is sold at the open of t+1+horizon. The label at t is the
open-to-open return over exactly that holding period, under the
pre-registered missing-session policy (``missing_sessions`` in phase2.yaml):

* no bar on the decision session t: no decision, label NaN;
* no bar on the entry session t+1: the entry is skipped (a single-ticker
  model has no "next ranked eligible" name to replace it with), label NaN;
* no bar on the exit session: the exit is carried to the next session with a
  bar, and the label uses that open.

``label_end`` is the position of the exit session, the last bar the label
depends on; cross-validation uses it to purge training rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trader.config import LabelConfig

BUY, HOLD, SELL = 1, 0, -1


def next_tradable(tradable: np.ndarray) -> np.ndarray:
    """``out[k]`` = first position >= k with a bar (``len`` if none)."""
    n = len(tradable)
    out = np.full(n + 1, n, dtype=int)
    for k in range(n - 1, -1, -1):
        out[k] = k if tradable[k] else out[k + 1]
    return out[:n]


def _tradable(bars_or_open: pd.DataFrame | pd.Series) -> np.ndarray:
    if isinstance(bars_or_open, pd.DataFrame):
        if "tradable" in bars_or_open.columns:
            return bars_or_open["tradable"].to_numpy(dtype=bool)
        return bars_or_open[["open", "close"]].notna().all(axis=1).to_numpy()
    return bars_or_open.notna().to_numpy()


def _entry_exit(tradable: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Entry and exit positions per decision row (-1 where there is no trade)."""
    n = len(tradable)
    nxt = next_tradable(tradable)
    i = np.arange(n)
    entry = i + 1
    ok = entry < n
    ok[ok] &= tradable[entry[ok]]
    due = i + 1 + horizon
    exit_ = np.full(n, -1, dtype=int)
    in_range = due < n
    exit_[in_range] = nxt[due[in_range]]
    ok &= (exit_ >= 0) & (exit_ < n)
    return np.where(ok, entry, -1), np.where(ok, exit_, -1)


def forward_return(open_: pd.Series, horizon: int, tradable: np.ndarray | None = None) -> pd.Series:
    """Open(t+1) to open(exit) return; exit = t+1+horizon carried to the next bar."""
    trad = _tradable(open_) if tradable is None else np.asarray(tradable, dtype=bool)
    entry, exit_ = _entry_exit(trad, horizon)
    o = open_.to_numpy(dtype=float)
    out = np.full(len(o), np.nan)
    ok = entry >= 0
    out[ok] = o[exit_[ok]] / o[entry[ok]] - 1
    return pd.Series(out, index=open_.index)


def make_labels(bars: pd.DataFrame, cfg: LabelConfig) -> pd.Series:
    """BUY/HOLD/SELL as float (NaN where the future is not yet known or no trade)."""
    trad = _tradable(bars)
    fwd = forward_return(bars["open"], cfg.horizon, trad)
    fwd[~trad] = np.nan  # no bar on the decision session: no decision
    lab = np.where(fwd >= cfg.buy_threshold, BUY, np.where(fwd <= cfg.sell_threshold, SELL, HOLD))
    out = pd.Series(lab, index=bars.index, dtype="float64", name="label")
    out[fwd.isna()] = np.nan
    return out


def label_end_positions(n: int, cfg: LabelConfig) -> np.ndarray:
    """Position of the last bar each row's label depends on, with every session traded."""
    return np.arange(n) + cfg.span


def label_ends(bars: pd.DataFrame, cfg: LabelConfig) -> np.ndarray:
    """Like :func:`label_end_positions`, but a carried exit extends the label span."""
    _, exit_ = _entry_exit(_tradable(bars), cfg.horizon)
    base = label_end_positions(len(bars), cfg)
    return np.where(exit_ >= 0, np.maximum(exit_, base), base)
