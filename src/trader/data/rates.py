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
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trader.data.calendar import align_to_calendar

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
) -> pd.Series:
    """Per-session simple return on cash for the period ending at each session.

    ``rate_pct`` is a dated annual rate in percent (DTB3 or ^IRX). It is joined
    as of each session (bond-market holidays reuse the last value for at most
    ``max_ffill`` sessions), converted to a bond-equivalent yield, lagged one
    session and accrued over the calendar days between sessions. The first
    session has no prior period and returns 0.
    """
    sessions = pd.DatetimeIndex(sessions)
    rate = rate_pct.dropna().astype(float)
    aligned = align_to_calendar(rate, sessions, max_ffill)
    if aligned.isna().all():
        raise ValueError("cash rate series does not cover any of the sessions")
    stale = int(aligned.isna().sum())
    if stale:
        log.warning("cash rate missing or stale on %d sessions; earning 0 there", stale)
    bey = discount_to_bey(aligned) if discount_basis else aligned / 100.0
    lagged = pd.Series(bey, index=sessions).shift(1)  # rate known at t-1 for (t-1, t]
    days = pd.Series(sessions, index=sessions).diff().dt.days
    out = (lagged * days / 365.0).fillna(0.0)
    return out.rename("cash_return")


def crosscheck(
    primary_pct: pd.Series,
    other_pct: pd.Series,
    sessions: pd.DatetimeIndex,
    tolerance_bps: float = 10.0,
    max_ffill: int = 5,
) -> dict[str, Any]:
    """Compare two discount-basis rate series on ``sessions``; flag gaps over tolerance."""
    a = align_to_calendar(primary_pct.dropna().astype(float), sessions, max_ffill)
    b = align_to_calendar(other_pct.dropna().astype(float), sessions, max_ffill)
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


def download_fred(series: str = DTB3, timeout: float = 30.0) -> pd.Series:
    url = FRED_CSV_URL.format(series=series)
    # Default urllib User-Agent on purpose: FRED's CDN stalls some custom agents.
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (fixed https URL)
        text = resp.read().decode()
    return parse_fred_csv(text, series)


def write_rate(path: Path, rate: pd.Series, source: str) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    obs = rate.dropna()
    meta: dict[str, Any] = {
        "series": rate.name,
        "source": source,
        "units": "percent, discount basis",
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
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


def read_rate(path: Path) -> tuple[pd.Series, dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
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
        """Cash returns for ``index`` (sessions not covered earn 0)."""
        return self.returns.reindex(pd.DatetimeIndex(index)).fillna(0.0)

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
) -> CashRate:
    """DTB3 cash returns on ``sessions``, cached under ``<cache_dir>/fred/``.

    Online, the series is refreshed (FRED revises little, but appends daily).
    If FRED fails, the cache is used; with no cache, ``irx`` (Yahoo ^IRX close,
    percent) is the fallback. ``irx`` is also the cross-check when given.
    """
    path = fred_cache_path(cache_dir)
    rate: pd.Series | None = None
    meta: dict[str, Any] = {}
    if not offline and (refresh or not path.exists()):
        try:
            rate = download_fred(DTB3)
            meta = write_rate(path, rate, "fred")
        except Exception as exc:  # network or format failure
            log.warning("FRED %s download failed (%s); trying the cache", DTB3, exc)
    if rate is None and path.exists():
        rate, meta = read_rate(path)
    if rate is not None:
        check = (
            crosscheck(rate, irx, sessions, tolerance_bps, max_ffill) if irx is not None else None
        )
        if check and check["n_over_tolerance"]:
            log.warning(
                "DTB3 vs ^IRX differ by more than %g bps on %d of %d sessions (max %.1f bps)",
                tolerance_bps,
                check["n_over_tolerance"],
                check["n_compared"],
                check["max_abs_diff_bps"],
            )
        returns = cash_returns(rate, sessions, max_ffill)
        return CashRate(returns, "fred:DTB3", meta, check)
    if irx is not None:
        log.warning("no DTB3 available; falling back to Yahoo ^IRX for the cash rate")
        return CashRate(cash_returns(irx, sessions, max_ffill), "yahoo:^IRX", {})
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
