"""Bar quality checks: drop impossible or unfinished bars, flag suspicious ones.

Dropped (the row is removed before anything uses it):

* ``non_positive``: an open/high/low/close at or below zero (CL=F printed
  -37.63 on 2020-04-20; no long-only price model can trade that). Rate series
  such as ^IRX are yields, not prices, so zero or negative values are only flagged.
* ``weekend``: a bar dated on a Saturday or Sunday (a vendor's partial print,
  e.g. a Sunday-evening futures bar).
* ``unclosed``: a bar dated after the last *closed* exchange session as of the
  download time (session close plus a grace period). An intraday download would
  otherwise cache a partial bar as if it were final.

Flagged (kept, counted in the quality report):

* ``ohlc_inconsistent``: high below max(open, close) or low above min(open, close).
* ``jump``: an absolute close-to-close return above ``JUMP_LIMIT``.
* ``stale_volume``: the same non-zero volume repeated ``STALE_VOLUME_RUN`` or more
  sessions in a row (a feed repeating its last value).
* ``non_positive_rate``: zero or negative values on a rate series.
* ``raw_adjusted_mismatch``: the stored adjusted close differs by more than
  ``RAW_ADJ_TOLERANCE`` from the one rebuilt from raw prices, dividends and
  splits (``trader.data.prices.adjusted_from_raw``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from trader.data.prices import RAW_PRICE, adjusted_from_raw, corporate_actions, has_raw

PRICE_COLUMNS = ["open", "high", "low", "close"]
# Yahoo yield indices (13-week, 5-, 10-, 30-year): values are rates, not prices.
RATE_TICKERS = frozenset({"^IRX", "^FVX", "^TNX", "^TYX"})
JUMP_LIMIT = 0.5
STALE_VOLUME_RUN = 5
OHLC_TOLERANCE = 1e-6
# Stored adjusted closes vs the ones rebuilt from raw prices, dividends and splits.
RAW_ADJ_TOLERANCE = 1e-3
CLOSE_GRACE = pd.Timedelta(minutes=30)
MAX_LISTED_DATES = 20


@dataclass
class QualityReport:
    ticker: str
    rows_in: int = 0
    rows_out: int = 0
    dropped: dict[str, list[str]] = field(default_factory=dict)
    flagged: dict[str, list[str]] = field(default_factory=dict)

    @property
    def clean(self) -> bool:
        return not self.dropped and not self.flagged

    def to_dict(self) -> dict[str, Any]:
        def summary(d: dict[str, list[str]]) -> dict[str, Any]:
            return {k: {"count": len(v), "dates": v[:MAX_LISTED_DATES]} for k, v in d.items()}

        return {
            "ticker": self.ticker,
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "dropped": summary(self.dropped),
            "flagged": summary(self.flagged),
        }

    def line(self) -> str:
        """One-line human summary for CLI output."""
        if self.clean:
            return "quality ok"
        parts = [f"dropped {k}={len(v)}" for k, v in self.dropped.items()]
        parts += [f"flagged {k}={len(v)}" for k, v in self.flagged.items()]
        return "quality: " + ", ".join(parts)


def _dates(idx: pd.Index) -> list[str]:
    return [str(pd.Timestamp(d).date()) for d in idx]


def last_closed_session(as_of: pd.Timestamp, code: str = "XNYS") -> pd.Timestamp:
    """Latest session whose close (plus ``CLOSE_GRACE``) is at or before ``as_of``."""
    from trader.data.calendar import _calendar

    cal = _calendar(code)
    ts = pd.Timestamp(as_of)
    ts = ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")
    local_day = ts.tz_convert("America/New_York").tz_localize(None).normalize()
    session = cal.date_to_session(local_day, direction="previous")
    while cal.session_close(session) + CLOSE_GRACE > ts:
        session = cal.previous_session(session)
    session = pd.Timestamp(session)
    return session.tz_localize(None) if session.tz is not None else session


def flag_bars(bars: pd.DataFrame, ticker: str = "?") -> dict[str, list[str]]:
    """Suspicious-but-kept rows of a validated bar frame (see module docstring)."""
    flags: dict[str, list[str]] = {}
    if bars.empty:
        return flags
    o, h, low, c = (bars[k] for k in PRICE_COLUMNS)
    tol = OHLC_TOLERANCE * c.abs()
    bad_hl = (h < np.maximum(o, c) - tol) | (low > np.minimum(o, c) + tol) | (h < low - tol)
    if bad_hl.any():
        flags["ohlc_inconsistent"] = _dates(bars.index[bad_hl.to_numpy()])
    if ticker in RATE_TICKERS:
        nonpos = (bars[PRICE_COLUMNS] <= 0).any(axis=1)
        if nonpos.any():
            flags["non_positive_rate"] = _dates(bars.index[nonpos.to_numpy()])
    else:
        prev = c.shift(1)
        ret = (c / prev - 1).where(prev > 0)
        jump = ret.abs() > JUMP_LIMIT
        if jump.any():
            flags["jump"] = _dates(bars.index[jump.to_numpy()])
    if has_raw(bars) and len(bars) > 1:
        rebuilt = adjusted_from_raw(bars)["close"]
        gap = (bars["close"] / rebuilt - 1).abs() > RAW_ADJ_TOLERANCE
        if gap.any():
            flags["raw_adjusted_mismatch"] = _dates(bars.index[gap.to_numpy()])
    vol = bars["volume"]
    if (vol > 0).any():
        run_id = (vol != vol.shift(1)).cumsum()
        run_len = vol.groupby(run_id).transform("size")
        stale = (vol > 0) & (run_len >= STALE_VOLUME_RUN)
        if stale.any():
            flags["stale_volume"] = _dates(bars.index[stale.to_numpy()])
    return flags


def clean_bars(
    bars: pd.DataFrame,
    ticker: str = "?",
    as_of: pd.Timestamp | None = None,
    calendar: str = "XNYS",
) -> tuple[pd.DataFrame, QualityReport]:
    """Drop impossible/unfinished rows and flag suspicious ones. Idempotent.

    ``bars`` must already be validated (``store.validate_bars``). ``as_of`` is
    when the data was downloaded; bars dated after the last session closed by
    then are dropped. Without ``as_of`` the closed-session rule is skipped.
    """
    report = QualityReport(ticker, rows_in=len(bars))
    keep = pd.Series(True, index=bars.index)
    idx = pd.DatetimeIndex(bars.index)
    weekend = pd.Series(idx.day_of_week >= 5, index=bars.index)
    if weekend.any():
        report.dropped["weekend"] = _dates(idx[weekend.to_numpy()])
        keep &= ~weekend
    if as_of is not None and len(bars):
        cutoff = last_closed_session(as_of, calendar)
        late = pd.Series(idx > cutoff, index=bars.index) & keep
        if late.any():
            report.dropped["unclosed"] = _dates(idx[late.to_numpy()])
            keep &= ~late
    if ticker not in RATE_TICKERS:
        nonpos = (bars[PRICE_COLUMNS] <= 0).any(axis=1) & keep
        if nonpos.any():
            retained = nonpos & corporate_actions(bars)
            dropped = nonpos & ~retained
            if dropped.any():
                report.dropped["non_positive"] = _dates(idx[dropped.to_numpy()])
                keep &= ~dropped
            if retained.any():
                bars = bars.copy()
                cols = [c for c in [*PRICE_COLUMNS, *RAW_PRICE, "volume"] if c in bars]
                bars.loc[retained, cols] = np.nan
                report.flagged["actions_without_prices"] = _dates(idx[retained.to_numpy()])
    out = bars.loc[keep.to_numpy()]
    report.flagged.update(flag_bars(out, ticker))
    report.rows_out = len(out)
    return out, report
