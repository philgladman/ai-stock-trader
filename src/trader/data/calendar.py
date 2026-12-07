"""Align series that trade on different calendars onto the target's trading days."""

from __future__ import annotations

import pandas as pd


def align_to_calendar(
    frame: pd.DataFrame | pd.Series, calendar: pd.DatetimeIndex, max_ffill: int = 5
) -> pd.DataFrame | pd.Series:
    """Reindex ``frame`` onto ``calendar`` using only past observations.

    Compute features on each asset's *native* calendar first (so a 1-day change
    is a real 1-bar change), then align. On a target day where the asset did not
    trade (futures/FX holidays), carry the last known value forward for at most
    ``max_ffill`` target days. Values are never back-filled.
    """
    union = frame.index.union(calendar)
    filled = frame.reindex(union).ffill(limit=max_ffill) if max_ffill > 0 else frame.reindex(union)
    return filled.reindex(calendar)
