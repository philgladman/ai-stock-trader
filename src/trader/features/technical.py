"""Single-asset technical features computed from the target's own OHLCV bars."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def technical_features(bars: pd.DataFrame) -> pd.DataFrame:
    o, h, lo, c, v = (bars[k] for k in ("open", "high", "low", "close", "volume"))
    f = pd.DataFrame(index=bars.index)

    ma = {w: c.rolling(w).mean() for w in (5, 10, 20, 50, 200)}
    f["ma_ratio_5_20"] = ma[5] / ma[20]
    f["ma_ratio_10_50"] = ma[10] / ma[50]
    f["ma_ratio_50_200"] = ma[50] / ma[200]
    f["close_ma50_ratio"] = c / ma[50]
    f["close_ma200_ratio"] = c / ma[200]

    # MACD normalised by price so it is comparable across tickers and years.
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    f["macd_hist"] = macd - signal
    f["macd_hist_pct"] = (macd - signal) / c

    for n in (1, 3, 5, 10, 20):
        f[f"ret_{n}d"] = c.pct_change(n)
    f["gap_pct"] = o / c.shift(1) - 1

    f["rsi_7"] = _rsi(c, 7)
    f["rsi_14"] = _rsi(c, 14)

    bb_mid = ma[20]
    bb_std = c.rolling(20).std()
    upper, lower = bb_mid + 2 * bb_std, bb_mid - 2 * bb_std
    f["bb_pct"] = (c - lower) / (upper - lower).replace(0, np.nan)
    f["bb_width"] = (upper - lower) / bb_mid

    low14, high14 = lo.rolling(14).min(), h.rolling(14).max()
    stoch_k = (c - low14) / (high14 - low14).replace(0, np.nan) * 100
    f["stoch_k"] = stoch_k
    f["stoch_d"] = stoch_k.rolling(3).mean()

    tp = (h + lo + c) / 3
    tp_mad = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    f["cci_20"] = (tp - tp.rolling(20).mean()) / (0.015 * tp_mad.replace(0, np.nan))

    prev_close = c.shift(1)
    tr = pd.concat([h - lo, (h - prev_close).abs(), (lo - prev_close).abs()], axis=1).max(axis=1)
    f["atr_pct"] = tr.rolling(14).mean() / c
    f["realized_vol_20"] = c.pct_change().rolling(20).std() * np.sqrt(252)
    f["high_low_ratio"] = (h - lo) / c

    vol_ma20 = v.rolling(20).mean()
    f["vol_ratio"] = v / vol_ma20.replace(0, np.nan)
    f["vol_zscore"] = (v - vol_ma20) / v.rolling(20).std().replace(0, np.nan)

    # Rolling replacements for the old cumulative OBV / VWAP, which depended on
    # the first downloaded bar (vwap_ratio drifted 1.11 -> 3.09 over 10 years).
    signed_vol = np.sign(c.diff()) * v
    f["obv_flow_20"] = signed_vol.rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    f["vwap_ratio_20"] = c / ((tp * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan))

    rng = (h - lo).replace(0, np.nan)
    f["body_ratio"] = (c - o).abs() / rng
    f["upper_shadow"] = (h - np.maximum(c, o)) / rng
    f["lower_shadow"] = (np.minimum(c, o) - lo) / rng
    return f
