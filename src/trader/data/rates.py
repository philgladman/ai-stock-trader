"""Cash rate: 3-month T-bill (FRED DTB3) earned on uninvested cash.

DTB3 is the secondary-market 3-month bill rate on a *discount* basis, in percent,
published by the Fed (H.15) via FRED with no API key. It is converted to a
bond-equivalent yield and accrued on calendar days (``days / 365``).

Timing: cash held over the period (t-1, t] earns the rate observed on session
t-1, i.e. the series is lagged one session, so nothing dated t is used for t.
Yahoo's ``^IRX`` (13-week bill, also discount basis) is a cross-check, and the
fallback when FRED cannot be reached and nothing is cached.
"""

from __future__ import annotations

import io
import json
import logging
import urllib.request
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trader.data.calendar import _calendar, align_to_calendar, before_date, before_date_mask
from trader.data.parquet import read_daily_table

log = logging.getLogger(__name__)

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
DTB3 = "DTB3"
IRX = "^IRX"
BILL_DAYS = 91  # 13-week bill
_META_KEY = b"trader"


def discount_to_bey(discount_pct: pd.Series | float) -> pd.Series | float:
    """Bank-discount rate (percent) of a 91-day bill -> bond-equivalent yield (decimal).

    price = 1 - d * 91/360; BEY = (1/price - 1) * 365/91 = 365 d / (360 - 91 d).
    """
    d = discount_pct / 100.0
    return 365.0 * d / (360.0 - BILL_DAYS * d)


def cash_returns(
    rate_pct: pd.Series,
    sessions: pd.DatetimeIndex,
    max_ffill: int = 5,
    discount_basis: bool = True,
    calendar: str = "XNYS",
) -> pd.Series:
    """Per-session simple return on cash for the period ending at each session.

    ``rate_pct`` is a dated annual rate in percent (DTB3 or ^IRX). It is joined
    as of each session (bond-market holidays reuse the last value for at most
    ``max_ffill`` sessions), converted to a bond-equivalent yield, lagged one
    session and accrued over the calendar days between sessions. The first
    session has no prior period and returns 0. Every later period must have a
    usable lagged observation.
    """
    sessions = pd.DatetimeIndex(sessions)
    if len(sessions) < 2:
        return pd.Series(0.0, index=sessions, name="cash_return")
    aligned = _align_rate(rate_pct, sessions, max_ffill, calendar)
    bey = discount_to_bey(aligned) if discount_basis else aligned / 100.0
    lagged = pd.Series(bey, index=sessions).shift(1)  # rate known at t-1 for (t-1, t]
    days = pd.Series(sessions, index=sessions).diff().dt.days
    return _require_coverage(lagged * days / 365.0).rename("cash_return")


def _align_rate(
    rate_pct: pd.Series, sessions: pd.DatetimeIndex, max_ffill: int, calendar: str
) -> pd.Series:
    rate = rate_pct.astype(float)
    rate = rate.loc[np.isfinite(rate)]
    if rate.empty or sessions.empty:
        return pd.Series(float("nan"), index=sessions)
    # Without pre-roll, any observation before the evaluation grid looks just
    # one session old at its start, even if it was published months earlier.
    market = pd.DatetimeIndex(_calendar(calendar).sessions).tz_localize(None)
    start = max(0, int(market.searchsorted(sessions[0])) - max_ffill)
    end = int(market.searchsorted(sessions[-1], side="right"))
    grid = market[start:end].union(sessions).sort_values()
    return align_to_calendar(rate, grid, max_ffill).reindex(sessions)


def _require_coverage(returns: pd.Series) -> pd.Series:
    missing = ~np.isfinite(returns.iloc[1:])
    if missing.any():
        first_gap = pd.Timestamp(missing[missing].index[0]).date()
        raise ValueError(
            f"missing or stale lagged cash rate on {int(missing.sum())} sessions "
            f"(first: {first_gap})"
        )
    if len(returns) and not np.isfinite(returns.iloc[0]):
        returns = returns.copy()
        returns.iloc[0] = 0.0  # no accrual before the first ledger session
    return returns


def crosscheck(
    primary_pct: pd.Series,
    other_pct: pd.Series,
    sessions: pd.DatetimeIndex,
    tolerance_bps: float = 10.0,
    max_ffill: int = 5,
    calendar: str = "XNYS",
) -> dict[str, Any]:
    """Compare two discount-basis rate series on ``sessions``; flag gaps over tolerance."""
    a = _align_rate(primary_pct, sessions, max_ffill, calendar)
    b = _align_rate(other_pct, sessions, max_ffill, calendar)
    both = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    if both.empty:
        return {"n_compared": 0, "n_over_tolerance": 0, "max_abs_diff_bps": float("nan")}
    diff_bps = (both["a"] - both["b"]).abs() * 100.0
    return {
        "n_compared": len(both),
        "n_over_tolerance": int((diff_bps > tolerance_bps).sum()),
        "max_abs_diff_bps": float(diff_bps.max()),
        "mean_abs_diff_bps": float(diff_bps.mean()),
        "tolerance_bps": tolerance_bps,
    }


# ---------------------------------------------------------------------------
# FRED download + cache (data/raw/fred/DTB3.parquet, provenance in metadata)
# ---------------------------------------------------------------------------


def fred_cache_path(cache_dir: Path, series: str = DTB3) -> Path:
    return Path(cache_dir) / "fred" / f"{series}.parquet"


def parse_fred_csv(text: str, series: str = DTB3) -> pd.Series:
    """FRED graph CSV -> float Series in percent (missing values become NaN)."""
    df = pd.read_csv(io.StringIO(text), na_values=[".", ""])
    date_col = df.columns[0]
    if series not in df.columns:
        raise ValueError(f"FRED CSV has no {series} column: {list(df.columns)}")
    out = pd.Series(
        pd.to_numeric(df[series], errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(pd.to_datetime(df[date_col]), name="date"),
        name=series,
    )
    return out.sort_index()


def download_fred(
    series: str = DTB3,
    timeout: float = 30.0,
    *,
    cut_before: date | str | pd.Timestamp | None = None,
) -> pd.Series:
    url = FRED_CSV_URL.format(series=series)
    if cut_before is not None:
        through = pd.Timestamp(cut_before).normalize() - pd.Timedelta(days=1)
        url += f"&coed={through.date()}"
    # Default urllib User-Agent on purpose: FRED's CDN stalls some custom agents.
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (fixed https URL)
        text = resp.read().decode()
    rate = parse_fred_csv(text, series)
    return before_date(rate, cut_before) if cut_before is not None else rate


def write_rate(
    path: Path,
    rate: pd.Series,
    source: str,
    *,
    downloaded_at: datetime | None = None,
) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    obs = rate.dropna()
    meta: dict[str, Any] = {
        "series": rate.name,
        "source": source,
        "units": "percent, discount basis",
        "downloaded_at": (downloaded_at or datetime.now(UTC)).isoformat(timespec="seconds"),
        "rows": len(rate),
        "first_date": str(obs.index[0].date()) if len(obs) else None,
        "last_date": str(obs.index[-1].date()) if len(obs) else None,
    }
    table = pa.Table.from_pandas(rate.to_frame("rate_pct"), preserve_index=True)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), _META_KEY: json.dumps(meta).encode()}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)
    return meta


def read_rate(
    path: Path, *, cut_before: date | str | pd.Timestamp | None = None
) -> tuple[pd.Series, dict[str, Any]]:
    table = read_daily_table(path, cut_before)
    meta = json.loads((table.schema.metadata or {}).get(_META_KEY, b"{}"))
    df = table.to_pandas()
    s = df["rate_pct"].astype(float)
    s.index = pd.DatetimeIndex(df.index, name="date")
    return s.rename(meta.get("series", path.stem)), meta


@dataclass
class CashRate:
    """Per-session cash returns plus provenance for reports."""

    returns: pd.Series
    source: str
    meta: dict[str, Any] = field(default_factory=dict)
    crosscheck: dict[str, Any] | None = None

    def on(self, index: pd.Index) -> pd.Series:
        """Cash returns for ``index``, requiring coverage after the first session."""
        return _require_coverage(self.returns.reindex(pd.DatetimeIndex(index)))

    @property
    def content_hash(self) -> str:
        import hashlib

        blob = pd.util.hash_pandas_object(self.returns, index=True).to_numpy().tobytes()
        return hashlib.sha256(blob).hexdigest()[:16]


def zero_cash(sessions: pd.DatetimeIndex) -> CashRate:
    return CashRate(pd.Series(0.0, index=pd.DatetimeIndex(sessions)), "zero")


def load_cash_rate(
    sessions: pd.DatetimeIndex,
    cache_dir: Path,
    offline: bool = False,
    refresh: bool = True,
    irx: pd.Series | None = None,
    tolerance_bps: float = 10.0,
    max_ffill: int = 5,
    calendar: str = "XNYS",
    *,
    cut_before: date | str | pd.Timestamp | None = None,
) -> CashRate:
    """DTB3 cash returns on ``sessions``, cached under ``<cache_dir>/fred/``.

    Online, the series is refreshed (FRED revises little, but appends daily).
    An unavailable or incomplete FRED response falls back to the cache, then
    to ``irx`` (Yahoo ^IRX close, percent) for exploratory research when fully
    covered. ``irx`` is also the cross-check when given. A ``cut_before`` bounds
    both sources and leaves the shared rate cache untouched.
    """
    if cut_before is not None:
        sessions = sessions[before_date_mask(sessions, cut_before)]
        if len(sessions) == 0:
            raise ValueError("no cash sessions before the research cutoff")
        if irx is not None:
            irx = before_date(irx, cut_before)
    path = fred_cache_path(cache_dir)
    failure: ValueError | None = None

    def fred_cash(rate: pd.Series, meta: dict[str, Any]) -> CashRate:
        returns = cash_returns(rate, sessions, max_ffill, calendar=calendar)
        check = (
            crosscheck(rate, irx, sessions, tolerance_bps, max_ffill, calendar)
            if irx is not None and irx.notna().any()
            else None
        )
        if check and check["n_over_tolerance"]:
            log.warning(
                "DTB3 vs ^IRX differ by more than %g bps on %d of %d sessions (max %.1f bps)",
                tolerance_bps,
                check["n_over_tolerance"],
                check["n_compared"],
                check["max_abs_diff_bps"],
            )
        return CashRate(returns, "fred:DTB3", meta, check)

    if not offline and (refresh or not path.exists()):
        try:
            if cut_before is None:
                rate = download_fred(DTB3)
            else:
                rate = before_date(download_fred(DTB3, cut_before=cut_before), cut_before)
        except Exception as exc:  # network or format failure
            log.warning("FRED %s download failed (%s); trying the cache", DTB3, type(exc).__name__)
        else:
            try:
                fresh = fred_cash(rate, {})
            except ValueError as exc:
                failure = exc
                log.warning("FRED %s download has insufficient coverage; trying the cache", DTB3)
            else:
                if cut_before is None:
                    fresh.meta = write_rate(path, rate, "fred")
                return fresh
    if path.exists():
        rate, meta = read_rate(path, cut_before=cut_before)
        try:
            return fred_cash(rate, meta)
        except ValueError as exc:
            failure = exc
    if irx is not None:
        returns = cash_returns(irx, sessions, max_ffill, calendar=calendar)
        log.warning("no covered DTB3 rate; using Yahoo ^IRX for exploratory cash returns")
        return CashRate(returns, "yahoo:^IRX", {})
    if failure is not None:
        raise failure
    raise FileNotFoundError(
        f"no cash rate: FRED {DTB3} unavailable, no cache at {path}, and no ^IRX fallback"
    )


def annualised(returns: pd.Series) -> float:
    """Average annual cash yield implied by per-session returns (for reports)."""
    r = returns.to_numpy(dtype=float)
    if len(r) < 2:
        return float("nan")
    growth = float(np.prod(1.0 + r[1:]))
    return growth ** (252.0 / (len(r) - 1)) - 1.0
