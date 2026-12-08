"""Assemble (features, labels, bars) for one ticker on the exchange session calendar."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from trader.config import Config
from trader.data.availability import same_session
from trader.data.calendar import session_rows
from trader.data.snapshots import bars_hash, snapshot_hash
from trader.features.build import build_features
from trader.labels import label_ends, make_labels


@dataclass
class Dataset:
    ticker: str
    X: pd.DataFrame
    y: pd.Series
    bars: pd.DataFrame
    label_end: np.ndarray
    # (dev_end, holdout_start) from the pre-registered holdout dates; None = the
    # legacy "last cv.holdout_bars rows" rule (tests with synthetic dates only).
    bounds: tuple[int, int] | None = None
    # Every raw series the features and labels were built from (target and context
    # tickers), already cut to ``data_end``: what a model trained on this saw.
    inputs: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def has_label(self) -> np.ndarray:
        return self.y.notna().to_numpy()

    @property
    def tradable(self) -> np.ndarray:
        """Sessions on which the target has a bar (others never trade)."""
        if "tradable" in self.bars.columns:
            return self.bars["tradable"].to_numpy(dtype=bool)
        return np.ones(len(self.bars), dtype=bool)

    @property
    def input_hashes(self) -> dict[str, str]:
        """Content hash of every input series (target and context)."""
        return {t: bars_hash(b) for t, b in sorted(self.inputs.items())}

    @property
    def input_snapshot(self) -> str | None:
        """Snapshot id of the inputs (``snapshot_hash`` over them), None if unknown."""
        return snapshot_hash(self.inputs) if self.inputs else None


def make_dataset(
    ticker: str,
    bars: dict[str, pd.DataFrame],
    cfg: Config,
    context: dict[str, str],
    data_end: pd.Timestamp | str | None = None,
) -> Dataset:
    """Build the research dataset. With ``data_end`` (the pinned holdout start for
    research paths), every series is cut to sessions before it first, so no feature
    or label can read a bar dated on or after the holdout start."""
    if data_end is not None:
        cut = pd.Timestamp(data_end)
        bars = {t: b.loc[b.index < cut] for t, b in bars.items()}
    # Rows are every exchange session (NYSE by default) from the target's first to
    # its last bar; sessions without a bar are kept with tradable=False (audit R3).
    inputs = {t: bars[t] for t in [ticker, *context.values()]}
    target = session_rows(bars[ticker], cfg.data.calendar, ticker)
    ctx = {alias: bars[t] for alias, t in context.items()}
    # A context value dated t feeds the decision at t only if it is final by the
    # decision time (4:30 PM ET); otherwise it is used from t+1 (audit R4).
    same_day = {alias: same_session(t) for alias, t in context.items()}
    X = build_features(target, ctx, cfg.features.columns, cfg.data.max_ffill_days, same_day)
    y = make_labels(target, cfg.labels)
    # Drop the warm-up period (until every feature has a value once). Later gaps
    # are left as NaN and imputed with statistics fitted on training rows only;
    # rows for sessions without a bar have no label and never trade.
    valid = X.notna().all(axis=1).to_numpy()
    if not valid.any():
        raise ValueError(f"{ticker}: no row has all features; not enough history")
    first = int(np.argmax(valid))
    X, y, target = X.iloc[first:], y.iloc[first:], target.iloc[first:]
    return Dataset(ticker, X, y, target, label_ends(target, cfg.labels), inputs=inputs)
