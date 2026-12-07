"""Parquet cache of raw daily OHLCV bars, one file per ticker."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from trader.config import DataConfig

log = logging.getLogger(__name__)

BAR_COLUMNS = ["open", "high", "low", "close", "volume"]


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


def _cache_path(cache_dir: Path, ticker: str) -> Path:
    safe = "".join(ch if ch.isalnum() else "_" for ch in ticker.upper())
    return Path(cache_dir) / f"{safe}.parquet"


def bars_hash(bars: pd.DataFrame) -> str:
    """Content hash for model cards (detects silently re-adjusted history)."""
    h = hashlib.sha256(pd.util.hash_pandas_object(bars, index=True).to_numpy().tobytes())
    return h.hexdigest()[:16]


def download(
    tickers: Iterable[str], cfg: DataConfig, trading_mode: str = "paper"
) -> dict[str, pd.DataFrame]:
    tickers = list(dict.fromkeys(tickers))
    if cfg.source == "yahoo":
        from trader.data.yahoo import download_bars

        return download_bars(tickers, period=cfg.period, start=cfg.start, end=cfg.end)
    from trader.data.alpaca import download_bars

    return download_bars(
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
        path = _cache_path(cfg.cache_dir, t)
        if path.exists() and not refresh:
            out[t] = pd.read_parquet(path)
        else:
            todo.append(t)
    if todo:
        if offline:
            raise FileNotFoundError(f"not cached and --offline set: {todo}")
        log.info("downloading %d tickers from %s: %s", len(todo), cfg.source, todo)
        fresh = download(todo, cfg, trading_mode)
        Path(cfg.cache_dir).mkdir(parents=True, exist_ok=True)
        for t in todo:
            if t not in fresh or fresh[t].empty:
                raise RuntimeError(f"no data returned for {t}")
            bars = validate_bars(fresh[t], t)
            bars.to_parquet(_cache_path(cfg.cache_dir, t))
            out[t] = bars
    return {t: validate_bars(out[t], t) for t in tickers}
