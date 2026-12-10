"""Exchange trading calendar (NYSE by default) and point-in-time alignment.

The master calendar is the exchange's real session schedule from
``exchange_calendars`` (holidays, special closures such as 2018-12-05 and
2025-01-09, early closes), not whatever days the target ticker happens to have.
"""

from __future__ import annotations

import logging
from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd

from trader.data.prices import tradable_mask

log = logging.getLogger(__name__)


@lru_cache(maxsize=8)
def _calendar(code: str):  # type: ignore[no-untyped-def]
    import exchange_calendars as xc

    return xc.get_calendar(code, start="1990-01-01")


def sessions(start: pd.Timestamp, end: pd.Timestamp, code: str = "XNYS") -> pd.DatetimeIndex:
    """Trading sessions in ``[start, end]`` as a tz-naive, normalised index."""
    cal = _calendar(code)
    start = max(pd.Timestamp(start).normalize(), cal.first_session)
    end = min(pd.Timestamp(end).normalize(), cal.last_session)
    out = cal.sessions_in_range(start, end)
    idx = pd.DatetimeIndex(out).tz_localize(None) if out.tz is not None else pd.DatetimeIndex(out)
    return idx.rename("date")


def local_session_dates(index: pd.Index) -> pd.DatetimeIndex:
    """New York calendar dates as a timezone-naive session index."""
    index = pd.DatetimeIndex(index)
    if index.tz is not None:
        index = index.tz_convert("America/New_York").tz_localize(None)
    return index.normalize()


def before_date_mask(index: pd.Index, cut_before: date | str | pd.Timestamp) -> np.ndarray:
    """Identify sessions strictly before a New York calendar date."""
    cut = pd.Timestamp(cut_before).tz_localize(None).normalize()
    return local_session_dates(index) < cut


def before_date[FrameT: (pd.DataFrame, pd.Series)](
    frame: FrameT, cut_before: date | str | pd.Timestamp
) -> FrameT:
    """Keep sessions strictly before a New York calendar date."""
    return frame.loc[before_date_mask(frame.index, cut_before)]


def conform_to_sessions(bars: pd.DataFrame, code: str = "XNYS", ticker: str = "?") -> pd.DataFrame:
    """Keep only bars dated on exchange sessions; report gaps and extras.

    Bars on non-session dates (vendor artefacts, holiday prints) are dropped.
    Missing sessions are *not* filled: there is no price to trade at, so the
    row simply does not exist for the traded asset.
    """
    if bars.empty:
        return bars
    cal_idx = sessions(bars.index[0], bars.index[-1], code)
    idx = pd.DatetimeIndex(bars.index)
    extra = idx.difference(cal_idx)
    missing = cal_idx.difference(idx)
    if len(extra):
        log.warning("%s: dropping %d bars on non-%s-session dates", ticker, len(extra), code)
    if len(missing):
        log.warning("%s: %d %s sessions have no bar", ticker, len(missing), code)
    return bars.loc[bars.index.isin(cal_idx)]


def session_rows(bars: pd.DataFrame, code: str = "XNYS", ticker: str = "?") -> pd.DataFrame:
    """One row per exchange session from the first to the last bar, with ``tradable``.

    Bars on non-session dates are dropped (as in :func:`conform_to_sessions`).
    A session with no bar is *kept* as a row of NaN prices with
    ``tradable=False``: nothing is forward-filled, and the horizon, holding
    periods and the skip/defer policy all count sessions, not bars (audit R3).
    """
    conformed = conform_to_sessions(bars, code, ticker)
    if conformed.empty:
        out = conformed.copy()
        out["tradable"] = pd.Series(dtype=bool)
        return out
    cal_idx = sessions(conformed.index[0], conformed.index[-1], code)
    out = conformed.reindex(cal_idx)
    out.index.name = "date"
    out["tradable"] = tradable_mask(out)
    for d in out.index[~out["tradable"].to_numpy()]:
        log.info("%s: session %s has no bar: row kept, not tradable", ticker, d.date())
    return out


def align_to_calendar[FrameT: (pd.DataFrame, pd.Series)](
    frame: FrameT, calendar: pd.DatetimeIndex, max_ffill: int = 5, same_day: bool = True
) -> FrameT:
    """As-of join of ``frame`` onto ``calendar`` using only past observations.

    For each calendar date ``c`` take the row of ``frame`` with the latest date
    ``<= c`` (never a later one); with ``same_day=False`` (the source is not
    final by the decision time, see ``trader.data.availability``) the latest
    date ``< c``. If that observation is more than ``max_ffill`` calendar
    sessions old, the value is NaN. Compute features on each asset's *native*
    calendar first, then align with this function.
    """
    frame = frame.sort_index()
    native = pd.DatetimeIndex(frame.index)
    cal = pd.DatetimeIndex(calendar)
    # last native row dated <= c (or < c when the same-day value is not yet final)
    pos = native.searchsorted(cal, side="right" if same_day else "left") - 1
    has_obs = pos >= 0
    safe_pos = np.where(has_obs, pos, 0)
    obs_dates = native[safe_pos]
    # staleness in sessions: 0 if observed on c, 1 if on the previous session (or a
    # non-session day between the previous session and c), ...
    staleness = np.arange(len(cal)) + 1 - cal.searchsorted(obs_dates, side="right")
    ok = has_obs & (staleness <= max_ffill)
    out = frame.iloc[safe_pos]
    out.index = cal
    if isinstance(out, pd.Series):
        return out.where(ok)
    return out.where(pd.Series(ok, index=cal), axis=0)
