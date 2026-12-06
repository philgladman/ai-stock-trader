"""
macro_features.py — Market Regime & Macro Context Features
-----------------------------------------------------------
Drop this file next to ml_trading_bot.py and integrate as shown below.

Adds the following features to each bar:
  S&P 500 (SPY):
    spy_ret_1d, spy_ret_5d, spy_ret_20d   — SPY momentum
    spy_ma50_ratio                         — price / 50d MA
    spy_ma200_ratio                        — price / 200d MA
    spy_vol_20d                            — SPY 20-day return volatility

  Regime:
    bull_bear          — 1 if SPY > 200d MA (bull), -1 if below (bear)
    regime_strength    — how far SPY is above/below its 200d MA (z-score)

  VIX (fear index):
    vix_level          — raw VIX close
    vix_ma20_ratio     — VIX / 20d MA  (>1 = rising fear, <1 = falling)
    vix_zscore         — VIX z-score over 60 days

Integration
-----------
In ml_trading_bot.py, make these two changes:

  1. At the top:
       from macro_features import MacroFeatures, MACRO_COLS

  2. In run(), initialise once:
       macro = MacroFeatures(data_client)

  3. In process_symbol(), after add_features():
       df = macro.merge(df)

  4. Extend FEATURE_COLS:
       FEATURE_COLS = FEATURE_COLS + MACRO_COLS
"""

import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.enums import DataFeed
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

log = logging.getLogger(__name__)

# All column names this module adds — import this into ml_trading_bot.py
MACRO_COLS = [
    "spy_ret_1d",
    "spy_ret_5d",
    "spy_ret_20d",
    "spy_ma50_ratio",
    "spy_ma200_ratio",
    "spy_vol_20d",
    "bull_bear",
    "regime_strength",
    "vix_level",
    "vix_ma20_ratio",
    "vix_zscore",
]


class MacroFeatures:
    """
    Fetches SPY and VIX data once and caches it.
    Call .merge(df) to left-join macro features onto a symbol's bar DataFrame.
    Call .refresh() to re-fetch (e.g. on daily retrain).
    """

    def __init__(self, data_client: StockHistoricalDataClient, lookback_days: int = 365 * 2):
        self._client        = data_client
        self._lookback_days = lookback_days
        self._cache: pd.DataFrame | None = None
        self.refresh()

    # ── Public API ────────────────────────────────────────────────────────────

    def refresh(self) -> None:
        """Re-fetch SPY + VIX and rebuild the macro feature table."""
        log.info("MacroFeatures: fetching SPY and VIX data…")
        spy = self._fetch("SPY")
        vix = self._fetch("VIXY")   # VIXY is a tradeable VIX proxy on Alpaca
                                     # Replace with "^VIX" if your data provider supports indices

        if spy.empty:
            log.warning("MacroFeatures: SPY data unavailable — macro features will be NaN")
            self._cache = pd.DataFrame(columns=MACRO_COLS)
            return

        macro = self._build_spy_features(spy)

        if not vix.empty:
            vix_feats = self._build_vix_features(vix)
            macro = macro.join(vix_feats, how="left")
        else:
            log.warning("MacroFeatures: VIX data unavailable — VIX features will be NaN")
            for col in ["vix_level", "vix_ma20_ratio", "vix_zscore"]:
                macro[col] = np.nan

        self._cache = macro
        log.info("MacroFeatures: ready. Shape=%s", self._cache.shape)

    def merge(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Left-join macro features onto *df* by date index.
        Missing macro dates are forward-filled (handles holidays/weekends).
        """
        if self._cache is None or self._cache.empty:
            for col in MACRO_COLS:
                df[col] = np.nan
            return df

        # Normalise index to date only for alignment
        macro_daily = self._cache.copy()
        macro_daily.index = pd.to_datetime(macro_daily.index).normalize()

        df_out = df.copy()
        df_out.index = pd.to_datetime(df_out.index).normalize()

        df_out = df_out.join(macro_daily[MACRO_COLS], how="left")
        df_out[MACRO_COLS] = df_out[MACRO_COLS].ffill()   # fill non-trading days
        return df_out

    # ── Internal ──────────────────────────────────────────────────────────────

    def _fetch(self, symbol: str) -> pd.DataFrame:
        try:
            end   = datetime.now(tz=ZoneInfo("America/New_York"))
            start = end - timedelta(days=self._lookback_days)
            req   = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Day,
                start=start,
                end=end,
                feed=DataFeed.IEX
            )
            bars = self._client.get_stock_bars(req).df
            if isinstance(bars.index, pd.MultiIndex):
                bars = bars.xs(symbol, level="symbol")
            return bars.sort_index()
        except Exception as e:
            log.error("MacroFeatures: failed to fetch %s — %s", symbol, e)
            return pd.DataFrame()

    def _build_spy_features(self, spy: pd.DataFrame) -> pd.DataFrame:
        s = spy["close"].copy()

        f = pd.DataFrame(index=spy.index)

        # Momentum
        f["spy_ret_1d"]  = s.pct_change(1)
        f["spy_ret_5d"]  = s.pct_change(5)
        f["spy_ret_20d"] = s.pct_change(20)

        # Price vs moving averages
        ma50  = s.rolling(50).mean()
        ma200 = s.rolling(200).mean()
        f["spy_ma50_ratio"]  = s / ma50
        f["spy_ma200_ratio"] = s / ma200

        # Volatility (annualised)
        f["spy_vol_20d"] = s.pct_change().rolling(20).std() * np.sqrt(252)

        # Bull / bear regime: +1 above 200d MA, -1 below
        f["bull_bear"] = np.where(s > ma200, 1, -1)

        # Regime strength: how many std devs above/below 200d MA
        spread = s - ma200
        f["regime_strength"] = (
            spread / spread.rolling(60).std().replace(0, np.nan)
        )

        return f

    def _build_vix_features(self, vix: pd.DataFrame) -> pd.DataFrame:
        v = vix["close"].copy()

        f = pd.DataFrame(index=vix.index)
        f["vix_level"]     = v
        f["vix_ma20_ratio"]= v / v.rolling(20).mean()
        f["vix_zscore"]    = (v - v.rolling(60).mean()) / v.rolling(60).std().replace(0, np.nan)

        return f


# ── Quick sanity check ────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    from alpaca.data.historical import StockHistoricalDataClient

    logging.basicConfig(level=logging.INFO)

    client = StockHistoricalDataClient(
        os.environ["ALPACA_API_KEY"],
        os.environ["ALPACA_SECRET_KEY"],
    )

    macro = MacroFeatures(client)
    print(macro._cache.tail(10).to_string())
    print(len(macro._cache))
    print("\nColumns:", list(macro._cache.columns))
