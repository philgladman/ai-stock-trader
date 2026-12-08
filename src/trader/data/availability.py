"""When each source's daily value is final, and which values a decision may use.

Decisions are made at ``DECISION_TIME`` (4:30 PM ET) after the close of session
t and filled at the next open. A context observation dated t may feed that
decision only if the source publishes its final value for t by then; otherwise
the decision at t uses the previous observation (it becomes usable at t+1).

Availability times (America/New_York, on the observation's own date):

* US-listed stocks and ETFs: 4:00 PM (NYSE close).
* ``^VIX``: 4:15 PM (Cboe publishes the final VIX after the 4:15 PM SPX options close).
* Cboe Treasury yield indices (``^IRX``, ``^FVX``, ``^TNX``, ``^TYX``): 3:00 PM.
* US cash indices (``^GSPC``, ``^DJI``, ``^IXIC``, ``^RUT``, ``^NDX``): 4:00 PM.
* Futures (``=F``) and ICE indices (``.NYB``, e.g. the dollar index ``DX-Y.NYB``):
  5:00 PM. Yahoo's daily bar for these runs to the 5:00 PM ET session break, so
  its close is not final at the decision time.
* Any other ``^`` symbol: unknown, treated as *not* available the same day.
"""

from __future__ import annotations

from datetime import time

DECISION_TIME = time(16, 30)

_KNOWN: dict[str, time] = {
    "^VIX": time(16, 15),
    "^IRX": time(15, 0),
    "^FVX": time(15, 0),
    "^TNX": time(15, 0),
    "^TYX": time(15, 0),
    "^GSPC": time(16, 0),
    "^DJI": time(16, 0),
    "^IXIC": time(16, 0),
    "^RUT": time(16, 0),
    "^NDX": time(16, 0),
}
EQUITY_CLOSE = time(16, 0)
FUTURES_FINAL = time(17, 0)
UNKNOWN = time(23, 59)


def available_at(ticker: str) -> time:
    """Time of day (ET) at which ``ticker``'s value for a date is final."""
    t = ticker.upper()
    if t in _KNOWN:
        return _KNOWN[t]
    if "=" in t or t.endswith(".NYB"):
        return FUTURES_FINAL
    if t.startswith("^"):
        return UNKNOWN
    return EQUITY_CLOSE


def same_session(ticker: str, decision_time: time = DECISION_TIME) -> bool:
    """May a decision at ``decision_time`` on date t use ``ticker``'s value dated t?"""
    return available_at(ticker) <= decision_time
