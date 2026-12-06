"""Assemble (features, labels, bars) for one ticker on its own trading calendar."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from trader.config import Config
from trader.features.build import build_features
from trader.labels import label_end_positions, make_labels


@dataclass
class Dataset:
    ticker: str
    X: pd.DataFrame
    y: pd.Series
    bars: pd.DataFrame
    label_end: np.ndarray

    @property
    def has_label(self) -> np.ndarray:
        return self.y.notna().to_numpy()


def make_dataset(
    ticker: str, bars: dict[str, pd.DataFrame], cfg: Config, context: dict[str, str]
) -> Dataset:
    target = bars[ticker]
    ctx = {alias: bars[t] for alias, t in context.items()}
    X = build_features(target, ctx, cfg.features.columns, cfg.data.max_ffill_days)
    y = make_labels(target, cfg.labels)

    # Drop the warm-up period (until every feature has a value once). Later gaps
    # are left as NaN and imputed with statistics fitted on training rows only.
    valid = X.notna().all(axis=1).to_numpy()
    if not valid.any():
        raise ValueError(f"{ticker}: no row has all features; not enough history")
    first = int(np.argmax(valid))
    X, y, target = X.iloc[first:], y.iloc[first:], target.iloc[first:]
    return Dataset(ticker, X, y, target, label_end_positions(len(X), cfg.labels))
