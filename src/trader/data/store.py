"""Parquet cache of raw daily OHLCV bars with provenance metadata.

Layout::

    <cache_dir>/<source>/<interval>/<TICKER>.parquet   current working copy
    <snapshot_dir>/objects/<content_hash>.parquet      every version ever cached

Each cache file carries schema metadata under the ``trader`` key: source,
ticker, interval, ``downloaded_at`` (UTC ISO-8601), the requested range, whether
prices are adjusted, row count, first/last date, a content hash and the quality
report. A series assembled for a Phase 2 bundle may also record where it came
from (``origin``: Yahoo, a Yahoo successor ticker or the private sp500-data
dataset, plus a free-text ``origin_detail``) and every declared per-security
adjustment override applied to it (``adjustments``). The working copy is replaced on refresh, but the old and new versions
are both kept as immutable, content-addressed objects (``trader.data.snapshots``),
so a refresh never destroys the data an earlier run used.

``load_bars`` checks the cache against the requested range: a cache that does
not cover it is updated incrementally online and is an error offline. Downloads
run in batches with retry and backoff, and a failure is reported per ticker
instead of aborting the rest. Every frame passes ``quality.clean_bars``
(closed sessions only, no non-positive prices, flags for odd bars).
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from trader import __version__
from trader.config import DataConfig
from trader.data.calendar import before_date
from trader.data.parquet import read_daily_table
from trader.data.prices import RAW_COLUMNS, RawPriceSchemaError, corporate_actions, has_raw
from trader.data.quality import QualityReport, clean_bars, last_closed_session
from trader.data.snapshots import bars_hash, snapshot_hash, store_object

log = logging.getLogger(__name__)

BAR_COLUMNS = ["open", "high", "low", "close", "volume"]
META_KEY = b"trader"
INTERVAL = "1d"
BATCH_SIZE = 20
RETRIES = 3
BACKOFF_SECONDS = 2.0
# Sessions re-fetched before the cached last bar on an incremental update. If the
# vendor's overlap differs (history re-adjusted for a dividend or split), the
# ticker is downloaded again in full instead of stitching two adjustments.
OVERLAP_SESSIONS = 5
OVERLAP_RTOL = 1e-6
# Legacy cache files (no requested_start in metadata) count as covering a start
# up to this many days before their first bar (vendors round period starts).
LEGACY_START_SLACK = pd.Timedelta(days=7)

__all__ = [
    "BAR_COLUMNS",
    "BarFile",
    "DownloadError",
    "LoadReport",
    "RangeMismatchError",
    "bars_hash",
    "cache_info",
    "cache_path",
    "load_bars",
    "load_bars_report",
    "read_bars",
    "snapshot_hash",
    "validate_bars",
    "write_bars",
]

Fetch = Callable[[list[str], date | None, date | None], dict[str, pd.DataFrame]]


class RangeMismatchError(ValueError):
    """The cache does not cover the requested date range (and we may not download)."""


class DownloadError(RuntimeError):
    """One or more tickers could not be downloaded and have no usable cache."""

    def __init__(self, failures: dict[str, str]):
        self.failures = dict(failures)
        lines = "; ".join(f"{t}: {why}" for t, why in sorted(failures.items()))
        super().__init__(f"download failed for {len(failures)} ticker(s): {lines}")


@dataclass(frozen=True)
class BarFile:
    bars: pd.DataFrame
    meta: dict[str, Any]


@dataclass
class LoadReport:
    """What ``load_bars_report`` did for each ticker."""

    status: dict[str, str] = field(default_factory=dict)  # cache|full|incremental|stale
    failures: dict[str, str] = field(default_factory=dict)
    quality: dict[str, QualityReport] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def validate_bars(bars: pd.DataFrame, ticker: str = "?") -> pd.DataFrame:
    """Normalise and sanity-check a bar frame: sorted unique tz-naive DatetimeIndex."""
    missing = [c for c in BAR_COLUMNS if c not in bars.columns]
    if missing:
        raise ValueError(f"{ticker}: bars missing columns {missing}")
    cols = BAR_COLUMNS + ([c for c in RAW_COLUMNS if c in bars] if has_raw(bars) else [])
    out = bars[cols].astype("float64").copy()
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    usable = _price_rows(out)
    actions_only = ~usable & corporate_actions(out)
    out.loc[actions_only, [c for c in cols if c not in ("dividend", "split")]] = np.nan
    return out.loc[usable | actions_only]


def _price_rows(bars: pd.DataFrame) -> pd.Series:
    prices = bars[["open", "close"]].to_numpy(dtype=float)
    return pd.Series(np.isfinite(prices).all(axis=1), index=bars.index)


# Cache directory per source. Alpaca's free feed is IEX only (a small share of
# consolidated volume, history from 2016), so its bars live under their own
# alias and can never be mistaken for the Yahoo bars research uses (audit L7).
SOURCE_DIRS = {"yahoo": "yahoo", "alpaca": "alpaca_iex"}
# Where a cached series really came from. ``source`` stays "yahoo" for every series
# that uses the Yahoo cache schema, so ``origin`` is what tells them apart.
ORIGINS = ("yahoo", "yahoo_successor", "sp500_data")
MAX_ORIGIN_DETAIL = 512


def cache_path(cache_dir: Path, source: str, ticker: str) -> Path:
    safe = "".join(ch if ch.isalnum() else "_" for ch in ticker.upper())
    return Path(cache_dir) / SOURCE_DIRS.get(source, source) / INTERVAL / f"{safe}.parquet"


def _iso(d: date | pd.Timestamp | None) -> str | None:
    return None if d is None else str(pd.Timestamp(d).date())


def write_bars(
    path: Path,
    bars: pd.DataFrame,
    ticker: str,
    source: str,
    *,
    requested_start: date | pd.Timestamp | None = None,
    requested_end: date | pd.Timestamp | None = None,
    quality: QualityReport | None = None,
    snapshot_dir: Path | None = None,
    downloaded_at: datetime | None = None,
    origin: str | None = None,
    origin_detail: str | None = None,
    adjustments: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Write the working copy at ``path``; with ``snapshot_dir`` keep every version.

    The previous working copy (if any) and the new frame are both stored as
    content-addressed objects before the working copy is replaced.

    ``origin`` (one of ``ORIGINS``), ``origin_detail`` and ``adjustments`` are recorded in
    the metadata only when given; they never enter the content hash.
    """
    if origin is not None and origin not in ORIGINS:
        raise ValueError(f"origin must be one of {ORIGINS}, not {origin!r}")
    if origin_detail is not None and len(origin_detail) > MAX_ORIGIN_DETAIL:
        raise ValueError("origin_detail is too long")
    meta: dict[str, Any] = {
        "ticker": ticker,
        "source": source,
        "interval": INTERVAL,
        "adjusted": True,
        "downloaded_at": (downloaded_at or datetime.now(UTC)).isoformat(timespec="seconds"),
        "requested_start": _iso(requested_start),
        "requested_end": _iso(requested_end),
        "rows": len(bars),
        "first_date": _iso(bars.index[0]) if len(bars) else None,
        "last_date": _iso(bars.index[-1]) if len(bars) else None,
        "content_hash": bars_hash(bars),
        "raw_prices": has_raw(bars),
        "quality": quality.to_dict() if quality is not None else None,
        "trader_version": __version__,
    }
    if origin is not None:
        meta["origin"] = origin
    if origin_detail is not None:
        meta["origin_detail"] = origin_detail
    if adjustments:
        meta["adjustments"] = [dict(item) for item in adjustments]
    if snapshot_dir is not None:
        if path.exists():
            store_object(read_bars(path).bars, snapshot_dir)
        store_object(bars, snapshot_dir)
    table = pa.Table.from_pandas(bars, preserve_index=True)
    existing = table.schema.metadata or {}
    table = table.replace_schema_metadata({**existing, META_KEY: json.dumps(meta).encode()})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)
    return meta


def read_bars(path: Path, *, cut_before: date | str | pd.Timestamp | None = None) -> BarFile:
    table = read_daily_table(path, cut_before)
    raw = (table.schema.metadata or {}).get(META_KEY)
    meta = json.loads(raw) if raw else {}
    return BarFile(table.to_pandas(), meta)


# --------------------------------------------------------------------------- range


_PERIOD = re.compile(r"^(\d+)(d|wk|mo|y)$")


def requested_range(
    cfg: DataConfig, now: pd.Timestamp
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """(start, end) the config asks for; ``None`` = open (``period: max`` / no end)."""
    end = pd.Timestamp(cfg.end) if cfg.end is not None else None
    if cfg.start is not None:
        return pd.Timestamp(cfg.start), end
    if cfg.period == "max":
        return None, end
    m = _PERIOD.match(cfg.period)
    if not m:
        raise ValueError(f"unsupported data.period {cfg.period!r} (use e.g. 10y, 6mo, 30d, max)")
    n, unit = int(m.group(1)), m.group(2)
    offset = {
        "d": pd.DateOffset(days=n),
        "wk": pd.DateOffset(weeks=n),
        "mo": pd.DateOffset(months=n),
        "y": pd.DateOffset(years=n),
    }[unit]
    anchor = (end if end is not None else pd.Timestamp(now).tz_localize(None)).normalize()
    return anchor - offset, end


def _covers_start(meta: dict[str, Any], bars: pd.DataFrame, start: pd.Timestamp | None) -> bool:
    if start is None:  # period: max
        return meta.get("requested_start") is None and meta.get("first_date") is not None
    if meta.get("requested_start"):
        return pd.Timestamp(meta["requested_start"]) <= start
    return len(bars) > 0 and bars.index[0] <= start + LEGACY_START_SLACK


def _expected_last(end: pd.Timestamp, calendar: str) -> pd.Timestamp:
    from trader.data.calendar import _calendar

    cal = _calendar(calendar)
    s = pd.Timestamp(cal.date_to_session(end.normalize(), direction="previous"))
    return s.tz_localize(None) if s.tz is not None else s


def _expected_first(start: pd.Timestamp, calendar: str) -> pd.Timestamp:
    from trader.data.calendar import _calendar

    s = pd.Timestamp(_calendar(calendar).date_to_session(start.normalize(), direction="next"))
    return s.tz_localize(None) if s.tz is not None else s


# --------------------------------------------------------------------------- download


def _source_fetch(cfg: DataConfig, trading_mode: str) -> Fetch:
    def fetch(tickers: list[str], start: date | None, end: date | None) -> dict[str, pd.DataFrame]:
        if cfg.source == "yahoo":
            from trader.data.yahoo import download_bars

            return download_bars(tickers, period=cfg.period, start=start, end=end)
        from trader.data.alpaca import download_bars as alpaca_download

        return alpaca_download(
            tickers, period=cfg.period, start=start, end=end, trading_mode=trading_mode
        )

    return fetch


def download(
    tickers: Iterable[str], cfg: DataConfig, trading_mode: str = "paper"
) -> dict[str, pd.DataFrame]:
    """Raw one-shot download (no cache, no retry). Prefer ``load_bars``."""
    start, end = requested_range(cfg, pd.Timestamp.now(tz="America/New_York"))
    anchored_start = start.date() if start is not None and (cfg.start or cfg.end) else None
    exclusive_end = (end + pd.Timedelta(days=1)).date() if end is not None else None
    return _source_fetch(cfg, trading_mode)(
        list(dict.fromkeys(tickers)), anchored_start, exclusive_end
    )


def fetch_batched(
    tickers: list[str],
    fetch: Callable[[list[str]], dict[str, pd.DataFrame]],
    batch_size: int = BATCH_SIZE,
    retries: int = RETRIES,
    backoff: float = BACKOFF_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Fetch in batches with exponential backoff; return (frames, per-ticker failures).

    A batch that keeps raising is retried ticker by ticker, so one bad symbol
    cannot take its batch down with it. An empty or missing result is a failure
    for that ticker only.
    """

    def attempt(batch: list[str]) -> dict[str, pd.DataFrame] | str:
        err = "unknown error"
        for i in range(retries):
            try:
                return fetch(batch)
            except Exception as exc:  # network/vendor errors are retried
                err = type(exc).__name__
                if i + 1 < retries:
                    wait = backoff * 2**i
                    log.warning("fetch %s failed (%s); retry in %.1fs", batch, err, wait)
                    sleep(wait)
        return err

    frames: dict[str, pd.DataFrame] = {}
    failures: dict[str, str] = {}
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        got = attempt(batch)
        if isinstance(got, str):
            if len(batch) == 1:
                failures[batch[0]] = got
                continue
            singles = {}
            for t in batch:
                one = attempt([t])
                if isinstance(one, str):
                    failures[t] = one
                else:
                    singles.update(one)
            got = singles
        for t in batch:
            if t in failures:
                continue
            df = got.get(t)
            if df is None or df.empty:
                failures[t] = "no data returned"
            else:
                frames[t] = df
    return frames, failures


def _overlap_matches(old: pd.DataFrame, new: pd.DataFrame) -> bool:
    common = old.index.intersection(new.index)
    if len(common) == 0:
        return False
    raw = has_raw(old)
    if raw != has_raw(new):
        return False
    cols = ["open", "close"]
    if raw:
        cols.extend(c for c in RAW_COLUMNS if c in old and c in new)
    a = old.loc[common, cols].to_numpy()
    b = new.loc[common, cols].to_numpy()
    return bool(np.allclose(a, b, rtol=OVERLAP_RTOL, atol=0.0, equal_nan=True))


# --------------------------------------------------------------------------- load


def load_bars_report(
    tickers: Iterable[str],
    cfg: DataConfig,
    refresh: bool = False,
    offline: bool = False,
    trading_mode: str = "paper",
    *,
    cut_before: date | str | pd.Timestamp | None = None,
    now: pd.Timestamp | None = None,
    fetch: Fetch | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, pd.DataFrame], LoadReport]:
    """Bars for ``tickers`` checked against the requested range, plus a report.

    * cached and covering the range: served from cache;
    * ``refresh``: every ticker downloaded again in full;
    * cache ends before the last closed session: incremental update online
      (offline: served with a warning, unless ``data.end`` is explicit);
    * cache starts after the requested start: full download online, a
      ``RangeMismatchError`` offline;
    * download failures: reported per ticker; a ticker with a cache falls back
      to it (stale, with a warning) unless ``refresh``; otherwise
      ``DownloadError`` after every other ticker has been written.

    Explicit ``data.start``/``data.end`` trim the returned frames to that range.
    A ``cut_before`` bounds reads and downloads without changing the requested
    start or writing the bounded download back to the shared working cache.
    """
    tickers = list(dict.fromkeys(tickers))
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now.tz is None:
        now = now.tz_localize("America/New_York")
    report = LoadReport()
    start, end = requested_range(cfg, now)
    closed = last_closed_session(now, cfg.calendar)
    target = min(_expected_last(end, cfg.calendar), closed) if end is not None else closed
    cut = pd.Timestamp(cut_before).tz_localize(None).normalize() if cut_before is not None else None
    if cut is not None and target >= cut:
        target = _expected_last(cut - pd.Timedelta(days=1), cfg.calendar)
    bounded_start = (cfg.start is not None or end is not None) and start is not None
    first = _expected_first(start, cfg.calendar) if bounded_start and start is not None else None
    if (first is not None and first > target) or (
        cut is not None and start is not None and start > target
    ):
        raise RangeMismatchError("no closed sessions inside the requested range")
    fetch_end = (target + pd.Timedelta(days=1)).date()  # vendors treat end as exclusive
    fetch = fetch or _source_fetch(cfg, trading_mode)

    def coverage(bars: pd.DataFrame, meta: dict[str, Any]) -> tuple[bool, bool]:
        # Range coverage is based on dated observations. Whether a priced row
        # can execute is a separate decision for the replay's price basis.
        prices = bars.loc[_price_rows(bars)]
        if prices.empty:
            return False, False
        start_ok = _covers_start(meta, prices, start) if first is None else first in prices.index
        end_ok = target in prices.index if end is not None else prices.index[-1] >= target
        return start_ok, end_ok

    def prepare(
        frame: pd.DataFrame, ticker: str, as_of: pd.Timestamp | None
    ) -> tuple[pd.DataFrame, QualityReport]:
        if cut is not None:
            frame = before_date(frame, cut)
        return clean_bars(validate_bars(frame, ticker), ticker, as_of, cfg.calendar)

    out: dict[str, pd.DataFrame] = {}
    cached: dict[str, pd.DataFrame] = {}
    cache_coverage: dict[str, tuple[bool, bool]] = {}
    full: list[str] = []
    incremental: dict[str, pd.Timestamp] = {}
    mismatched: dict[str, str] = {}
    for t in tickers:
        path = cache_path(cfg.cache_dir, cfg.source, t)
        if not path.exists():
            full.append(t)
            continue
        bf = read_bars(path, cut_before=cut)
        as_of = pd.Timestamp(bf.meta["downloaded_at"]) if bf.meta.get("downloaded_at") else None
        try:
            bars, q = prepare(bf.bars, t, as_of)
        except RawPriceSchemaError:
            if offline:
                mismatched[t] = "cache has an incomplete raw execution schema"
            else:
                full.append(t)
            continue
        cached[t] = bars
        start_ok, end_ok = coverage(bars, bf.meta)
        cache_coverage[t] = (start_ok, end_ok)
        report.quality[t] = q
        if refresh and not (offline and cut is not None):
            full.append(t)
            continue
        if cfg.source == "yahoo" and "raw_prices" not in bf.meta:
            # written before raw prices and corporate actions were stored
            if not offline:
                full.append(t)
                continue
            report.warnings.append(
                f"{t}: cache has no raw prices (written by an older version); "
                "execution falls back to adjusted prices until `trader download`"
            )
        if start_ok and end_ok:
            out[t] = bars
            report.status[t] = "cache"
        elif offline:
            if not start_ok:
                prices = bars.loc[_price_rows(bars)]
                actual_start = _iso(prices.index[0]) if len(prices) else None
                mismatched[t] = f"cache starts {actual_start}, requested {_iso(start) or 'max'}"
            elif end is not None:
                last = _iso(bars.index[-1]) if len(bars) else None
                mismatched[t] = f"cache ends {last}, requested through {_iso(target)}"
            else:
                out[t] = bars
                report.status[t] = "stale"
                report.warnings.append(
                    f"{t}: offline cache ends {_iso(bars.index[-1])}, "
                    f"last closed session {_iso(target)}"
                )
        elif not start_ok or not len(bars):
            full.append(t)
        else:
            sessions_idx = bars.index[bars.index <= target]
            k = max(0, len(sessions_idx) - OVERLAP_SESSIONS)
            incremental[t] = bars.index[k]
    if mismatched:
        raise RangeMismatchError(
            "cache does not cover the requested range (run `trader download`): "
            + "; ".join(f"{t}: {why}" for t, why in sorted(mismatched.items()))
        )
    missing = [t for t in full if t not in cached]
    if offline and missing:
        raise FileNotFoundError(f"not cached and --offline set: {missing}")

    fetched_at = now.tz_convert("UTC").to_pydatetime()

    def prepare_download(t: str, raw: pd.DataFrame) -> tuple[pd.DataFrame, QualityReport] | None:
        try:
            return prepare(raw, t, now)
        except RawPriceSchemaError:
            report.failures[t] = "download has an incomplete raw execution schema"
            return None

    def save(t: str, raw: pd.DataFrame, status: str) -> None:
        prepared = prepare_download(t, raw)
        if prepared is None:
            return
        bars, q = prepared
        if not _price_rows(bars).any():
            report.failures[t] = "no usable bars after quality checks"
            return
        start_ok, end_ok = coverage(bars, {"requested_start": _iso(start)})
        if (first is not None and not start_ok) or (end is not None and not end_ok):
            report.failures[t] = (
                f"download does not cover requested range {_iso(start) or 'max'} "
                f"through {_iso(target)}"
            )
            return
        if cut is None:
            write_bars(
                cache_path(cfg.cache_dir, cfg.source, t),
                bars,
                t,
                cfg.source,
                requested_start=start,
                requested_end=end,
                quality=q,
                snapshot_dir=cfg.snapshot_dir,
                downloaded_at=fetched_at,
                origin="yahoo" if cfg.source == "yahoo" else None,
            )
        out[t] = bars
        report.quality[t] = q
        report.status[t] = status

    def run(names: list[str], since: date | None) -> dict[str, pd.DataFrame]:
        if not names:
            return {}
        log.info("downloading %d tickers from %s since %s", len(names), cfg.source, since)
        frames, failures = fetch_batched(names, lambda b: fetch(b, since, fetch_end), sleep=sleep)
        report.failures.update(failures)
        return frames

    # An end-only finite period is anchored to the requested end, not today.
    full_start = start.date() if start is not None and (bounded_start or cut is not None) else None
    for t, raw in run(full, full_start).items():
        save(t, raw, "full")
    # incremental updates, grouped by the date they resume from
    by_since: dict[date, list[str]] = {}
    for t, resume in incremental.items():
        by_since.setdefault(resume.date(), []).append(t)
    redo: list[str] = []
    for since, names in sorted(by_since.items()):
        for t, raw in run(names, since).items():
            prepared = prepare_download(t, raw)
            if prepared is None:
                continue
            fresh, _ = prepared
            old = cached[t]
            if not _overlap_matches(old, fresh):
                redo.append(t)  # history re-adjusted: start over
                continue
            merged = pd.concat([old.loc[old.index < fresh.index[0]], fresh])
            save(t, merged, "incremental")
    for t, raw in run(redo, full_start).items():
        save(t, raw, "full")

    hard: dict[str, str] = {}
    for t in tickers:
        if t in out:
            continue
        why = report.failures.get(t, "not downloaded")
        start_ok, end_ok = cache_coverage.get(t, (False, False))
        if t in cached and not refresh and start_ok and (end is None or end_ok):
            out[t] = cached[t]
            report.status[t] = "stale"
            report.warnings.append(f"{t}: update failed ({why}); using cached bars")
        else:
            hard[t] = why
    for w in report.warnings:
        log.warning(w)
    if hard:
        raise DownloadError(hard)
    if cfg.start is not None or cfg.end is not None:
        lo = start
        hi = pd.Timestamp(cfg.end) if cfg.end is not None else None
        out = {t: b.loc[lo:hi] for t, b in out.items()}
    return {t: out[t] for t in tickers}, report


def load_bars(
    tickers: Iterable[str],
    cfg: DataConfig,
    refresh: bool = False,
    offline: bool = False,
    trading_mode: str = "paper",
    **kwargs: Any,
) -> dict[str, pd.DataFrame]:
    """Bars for ``tickers`` (see ``load_bars_report``; this drops the report)."""
    bars, _ = load_bars_report(tickers, cfg, refresh, offline, trading_mode, **kwargs)
    return bars


def cache_info(tickers: Iterable[str], cfg: DataConfig) -> list[dict[str, Any]]:
    """Metadata of cached files (for `trader download` output and run logging)."""
    info = []
    for t in dict.fromkeys(tickers):
        path = cache_path(cfg.cache_dir, cfg.source, t)
        if path.exists():
            info.append({"path": str(path), **read_bars(path).meta})
    return info
