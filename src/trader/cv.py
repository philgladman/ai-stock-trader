"""Purged, embargoed walk-forward splits with a locked final holdout.

Layout over n rows (oldest -> newest)::

    [ ---------------- development ---------------- ][embargo][ holdout ]
    [ train ... ][embargo][ test fold 1 ]
    [ train ............ ][embargo][ test fold 2 ]  ... expanding window

* Every training row's label ends strictly before its fold's test start (purge),
  and the last training row sits at least ``embargo`` bars before it.
* ``embargo`` must be >= the label span (horizon + 1); ``Config`` enforces this.
* The holdout is never part of any fold. Score it once with ``trader holdout``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fold:
    number: int
    train: np.ndarray
    test: np.ndarray


@dataclass(frozen=True)
class Plan:
    n: int
    dev_end: int  # exclusive; development rows are [0, dev_end)
    holdout: np.ndarray
    folds: list[Fold]


def holdout_bounds(n: int, holdout_bars: int, embargo: int) -> tuple[int, int]:
    """Return (dev_end, holdout_start)."""
    if holdout_bars == 0:
        return n, n
    holdout_start = n - holdout_bars
    dev_end = holdout_start - embargo
    if dev_end <= 0:
        raise ValueError("not enough rows for the holdout plus embargo")
    return dev_end, holdout_start


def purged_train_indices(
    upto: int, test_start: int, label_end: np.ndarray, embargo: int, has_label: np.ndarray
) -> np.ndarray:
    idx = np.arange(min(upto, max(test_start - embargo, 0)))
    keep = (label_end[idx] < test_start) & has_label[idx]
    return idx[keep]


def walk_forward_plan(
    n: int,
    label_end: np.ndarray,
    has_label: np.ndarray,
    n_splits: int,
    min_train_fraction: float,
    embargo: int,
    holdout_bars: int,
) -> Plan:
    dev_end, holdout_start = holdout_bounds(n, holdout_bars, embargo)
    first_test = int(dev_end * min_train_fraction)
    size = (dev_end - first_test) // n_splits
    if size < 2:
        raise ValueError("test folds too small; use fewer splits or more data")
    folds = []
    for k in range(n_splits):
        start = first_test + k * size
        stop = dev_end if k == n_splits - 1 else start + size
        train = purged_train_indices(start, start, label_end, embargo, has_label)
        if len(train) == 0:
            raise ValueError(f"fold {k + 1} has no training rows")
        folds.append(Fold(k + 1, train, np.arange(start, stop)))
    return Plan(n=n, dev_end=dev_end, holdout=np.arange(holdout_start, n), folds=folds)
