"""Parquet cache of raw daily OHLCV bars with provenance metadata.

Layout::

    <cache_dir>/<source>/<interval>/<TICKER>.parquet

Each file carries schema metadata under the ``trader`` key: source, ticker,
interval, ``downloaded_at`` (UTC ISO-8601), whether prices are adjusted, row
count, first/last date and a content hash. ``snapshot_hash`` combines the
content hashes of every ticker an experiment used, so a run can be tied to the
exact data it saw (yfinance rewrites adjusted history after dividends).
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from trader import __version__
from trader.config import DataConfig

log = logging.getLogger(__name__)

BAR_COLUMNS = ["open", "high", "low", "close", "volume"]
META_KEY = b"trader"
INTERVAL = "1d"


@dataclass(frozen=True)
class BarFile:
    bars: pd.DataFrame
    meta: dict[str, Any]


def validate_bars(bars: pd.DataFrame, ticker: str = "?") -> pd.DataFrame:
    """Normalise and sanity-check a bar frame: sorted unique tz-naive DatetimeIndex."""
    missing = [c for c in BAR_COLUMNS if c not in bars.columns]
    if missing:
        raise ValueError(f"{ticker}: bars missing columns {missing}")
    out = bars[BAR_COLUMNS].astype("float64").copy()
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna(subset=["open", "close"])
    return out


def bars_hash(bars: pd.DataFrame) -> str:
    """Content hash for model cards (detects silently re-adjusted history)."""
    h = hashlib.sha256(pd.util.hash_pandas_object(bars, index=True).to_numpy().tobytes())
    return h.hexdigest()[:16]


def snapshot_hash(bars: dict[str, pd.DataFrame]) -> str:
    """One hash over every ticker's content hash (order-independent)."""
    blob = "|".join(f"{t}:{bars_hash(b)}" for t, b in sorted(bars.items()))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def cache_path(cache_dir: Path, source: str, ticker: str) -> Path:
    safe = "".join(ch if ch.isalnum() else "_" for ch in ticker.upper())
    return Path(cache_dir) / source / INTERVAL / f"{safe}.parquet"


def write_bars(path: Path, bars: pd.DataFrame, ticker: str, source: str) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "ticker": ticker,
        "source": source,
        "interval": INTERVAL,
        "adjusted": True,
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": len(bars),
        "first_date": str(bars.index[0].date()) if len(bars) else None,
        "last_date": str(bars.index[-1].date()) if len(bars) else None,
        "content_hash": bars_hash(bars),
        "trader_version": __version__,
    }
    table = pa.Table.from_pandas(bars, preserve_index=True)
    existing = table.schema.metadata or {}
    table = table.replace_schema_metadata({**existing, META_KEY: json.dumps(meta).encode()})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)
    return meta


def read_bars(path: Path) -> BarFile:
    table = pq.read_table(path)
    raw = (table.schema.metadata or {}).get(META_KEY)
    meta = json.loads(raw) if raw else {}
    return BarFile(table.to_pandas(), meta)


def download(
    tickers: Iterable[str], cfg: DataConfig, trading_mode: str = "paper"
) -> dict[str, pd.DataFrame]:
    tickers = list(dict.fromkeys(tickers))
    if cfg.source == "yahoo":
        from trader.data.yahoo import download_bars

        return download_bars(tickers, period=cfg.period, start=cfg.start, end=cfg.end)
    from trader.data.alpaca import download_bars as alpaca_download

    return alpaca_download(
        tickers,
        period=cfg.period,
        start=cfg.start,
        end=cfg.end,
        trading_mode=trading_mode,
    )


def load_bars(
    tickers: Iterable[str],
    cfg: DataConfig,
    refresh: bool = False,
    offline: bool = False,
    trading_mode: str = "paper",
) -> dict[str, pd.DataFrame]:
    """Return bars for ``tickers``, downloading anything not cached (or everything if ``refresh``)."""
    tickers = list(dict.fromkeys(tickers))
    out: dict[str, pd.DataFrame] = {}
    todo: list[str] = []
    for t in tickers:
        path = cache_path(cfg.cache_dir, cfg.source, t)
        if path.exists() and not refresh:
            out[t] = read_bars(path).bars
        else:
            todo.append(t)
    if todo:
        if offline:
            raise FileNotFoundError(f"not cached and --offline set: {todo}")
        log.info("downloading %d tickers from %s: %s", len(todo), cfg.source, todo)
        fresh = download(todo, cfg, trading_mode)
        for t in todo:
            if t not in fresh or fresh[t].empty:
                raise RuntimeError(f"no data returned for {t}")
            bars = validate_bars(fresh[t], t)
            write_bars(cache_path(cfg.cache_dir, cfg.source, t), bars, t, cfg.source)
            out[t] = bars
    return {t: validate_bars(out[t], t) for t in tickers}


def cache_info(tickers: Iterable[str], cfg: DataConfig) -> list[dict[str, Any]]:
    """Metadata of cached files (for `trader download` output and run logging)."""
    info = []
    for t in dict.fromkeys(tickers):
        path = cache_path(cfg.cache_dir, cfg.source, t)
        if path.exists():
            info.append({"path": str(path), **read_bars(path).meta})
    return info
