"""Forward-return labels aligned with how the backtester fills orders.

A signal formed at the close of bar t can first be filled at the open of t+1.
With a time exit after ``horizon`` bars the position is sold at the open of
t+1+horizon. The label at t is therefore the open-to-open return over exactly
that holding period, and it depends on prices up to bar ``t + horizon + 1``
(the label *span*). Cross-validation uses ``label_end`` to purge training rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trader.config import LabelConfig

BUY, HOLD, SELL = 1, 0, -1


def forward_return(open_: pd.Series, horizon: int) -> pd.Series:
    entry = open_.shift(-1)
    exit_ = open_.shift(-(horizon + 1))
    return exit_ / entry - 1


def make_labels(bars: pd.DataFrame, cfg: LabelConfig) -> pd.Series:
    """BUY/HOLD/SELL as float (NaN where the future is not yet known)."""
    fwd = forward_return(bars["open"], cfg.horizon)
    lab = np.where(fwd >= cfg.buy_threshold, BUY, np.where(fwd <= cfg.sell_threshold, SELL, HOLD))
    out = pd.Series(lab, index=bars.index, dtype="float64", name="label")
    out[fwd.isna()] = np.nan
    return out


def label_end_positions(n: int, cfg: LabelConfig) -> np.ndarray:
    """Position of the last bar each row's label depends on."""
    return np.arange(n) + cfg.span
