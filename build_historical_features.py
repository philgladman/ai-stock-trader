from pathlib import Path
import yfinance as yf
import pandas as pd
import numpy as np

target_stock_ticker = "AAPL"
time_period         = "10y" # 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max
time_interval       = "1d"  # 1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 4h, 1d, 5d, 1wk, 1mo, 3mo
# BUY_THRESHOLD       =  0.01   # expect > +2% over next 5 days → BUY
# SELL_THRESHOLD      = -0.01   # expect < -2% over next 5 days → SELL
#                               # everything else               → HOLD
# FORWARD_DAYS        = 5       # look 5 days ahead


spy          = yf.download("SPY",  period=time_period, interval=time_interval, auto_adjust=True)
vix          = yf.download("^VIX", period=time_period, interval=time_interval, auto_adjust=True)
xlk          = yf.download("XLK",  period=time_period, interval=time_interval, auto_adjust=True)
smh          = yf.download("SMH",  period=time_period, interval=time_interval, auto_adjust=True)
tnx          = yf.download("^TNX", period=time_period, interval=time_interval, auto_adjust=True)
dxy          = yf.download("DX-Y.NYB", period=time_period, interval=time_interval, auto_adjust=True)
gold         = yf.download("GC=F", period=time_period, interval=time_interval, auto_adjust=True)
oil          = yf.download("CL=F", period=time_period, interval=time_interval, auto_adjust=True)
# Related stocks
msft         = yf.download("MSFT", period=time_period, interval=time_interval, auto_adjust=True)
nvda         = yf.download("NVDA", period=time_period, interval=time_interval, auto_adjust=True)
amzn         = yf.download("AMZN", period=time_period, interval=time_interval, auto_adjust=True)
tsla         = yf.download("TSLA", period=time_period, interval=time_interval, auto_adjust=True)
googl        = yf.download("GOOGL", period=time_period, interval=time_interval, auto_adjust=True)
meta         = yf.download("META", period=time_period, interval=time_interval, auto_adjust=True)
jpm          = yf.download("JPM",  period=time_period, interval=time_interval, auto_adjust=True)
qqq          = yf.download("QQQ",  period=time_period, interval=time_interval, auto_adjust=True)
nflx         = yf.download("NFLX", period=time_period, interval=time_interval, auto_adjust=True)
dis          = yf.download("DIS",  period=time_period, interval=time_interval, auto_adjust=True)
target_stock = yf.download(target_stock_ticker, period=time_period, interval=time_interval, auto_adjust=True)

print(spy.info())
print(vix.info())
print(xlk.info())
print(smh.info())
print(tnx.info())
print(dxy.info())
print(gold.info())
print(oil.info())
print(msft.info())
print(nvda.info())
print(amzn.info())
print(tsla.info())
print(googl.info())
print(meta.info())
print(jpm.info())
print(qqq.info())
print(nflx.info())
print(dis.info())
print(target_stock.info())
input("Press Enter to continue...")

macro = pd.DataFrame(index=target_stock.index)

macro["day_of_week"] = macro.index.day_name()

# ──────────────────────────────────────────────────────────────────────────────
# TARGET STOCK — Raw OHLCV
# ──────────────────────────────────────────────────────────────────────────────

macro["target_stock_ticker"] = target_stock_ticker
macro["target_stock_close"]  = target_stock["Close"]
macro["target_stock_high"]   = target_stock["High"]
macro["target_stock_low"]    = target_stock["Low"]
macro["target_stock_open"]   = target_stock["Open"]
macro["target_stock_volume"] = target_stock["Volume"]

print(macro.head())
input("Press Enter to continue...")

# ──────────────────────────────────────────────────────────────────────────────
# TREND — Moving Averages & Ratios
# ──────────────────────────────────────────────────────────────────────────────

macro["ma_5"]   = macro["target_stock_close"].rolling(5).mean()
macro["ma_10"]  = macro["target_stock_close"].rolling(10).mean()
macro["ma_20"]  = macro["target_stock_close"].rolling(20).mean()
macro["ma_50"]  = macro["target_stock_close"].rolling(50).mean()
macro["ma_200"] = macro["target_stock_close"].rolling(200).mean()

# Ratios — normalized crossover signals (use these as features, not raw MAs)
macro["ma_ratio_5_20"]   = macro["ma_5"]  / macro["ma_20"]
macro["ma_ratio_10_50"]  = macro["ma_10"] / macro["ma_50"]
macro["ma_ratio_50_200"] = macro["ma_50"] / macro["ma_200"]


print(macro.tail())
input("Press Enter to continue...")
# Exponential MAs (used for MACD below)
macro["ema_12"] = macro["target_stock_close"].ewm(span=12, adjust=False).mean()
macro["ema_26"] = macro["target_stock_close"].ewm(span=26, adjust=False).mean()

# ──────────────────────────────────────────────────────────────────────────────
# MOMENTUM — MACD & Returns
# ──────────────────────────────────────────────────────────────────────────────

macro["macd"]        = macro["ema_12"] - macro["ema_26"]
macro["macd_signal"] = macro["macd"].ewm(span=9, adjust=False).mean()
macro["macd_hist"]   = macro["macd"] - macro["macd_signal"]

# Price returns over multiple lookback windows
macro["ret_1d"]  = macro["target_stock_close"].pct_change(1)
macro["ret_3d"]  = macro["target_stock_close"].pct_change(3)
macro["ret_5d"]  = macro["target_stock_close"].pct_change(5)
macro["ret_10d"] = macro["target_stock_close"].pct_change(10)
macro["ret_20d"] = macro["target_stock_close"].pct_change(20)

# Gap — overnight jump from previous close to today's open
macro["gap_pct"] = (
    macro["target_stock_open"] - macro["target_stock_close"].shift(1)
) / macro["target_stock_close"].shift(1)

# ──────────────────────────────────────────────────────────────────────────────
# OSCILLATORS — RSI, Bollinger Bands, Stochastic, CCI
# ──────────────────────────────────────────────────────────────────────────────

# RSI (14)
_delta    = macro["target_stock_close"].diff()
_gain_14  = _delta.clip(lower=0).rolling(14).mean()
_loss_14  = (-_delta.clip(upper=0)).rolling(14).mean()
macro["rsi_14"] = 100 - (100 / (1 + _gain_14 / _loss_14.replace(0, np.nan)))

# RSI (7) — faster version
_gain_7  = _delta.clip(lower=0).rolling(7).mean()
_loss_7  = (-_delta.clip(upper=0)).rolling(7).mean()
macro["rsi_7"] = 100 - (100 / (1 + _gain_7 / _loss_7.replace(0, np.nan)))

# Bollinger Bands (20, 2σ)
_bb_mid             = macro["target_stock_close"].rolling(20).mean()
_bb_std             = macro["target_stock_close"].rolling(20).std()
macro["bb_upper"]   = _bb_mid + 2 * _bb_std
macro["bb_lower"]   = _bb_mid - 2 * _bb_std
macro["bb_pct"]     = (
    (macro["target_stock_close"] - macro["bb_lower"]) /
    (macro["bb_upper"] - macro["bb_lower"]).replace(0, np.nan)
)
macro["bb_width"]   = (macro["bb_upper"] - macro["bb_lower"]) / _bb_mid

# Stochastic Oscillator %K and %D (14, 3)
_low_14         = macro["target_stock_low"].rolling(14).min()
_high_14        = macro["target_stock_high"].rolling(14).max()
macro["stoch_k"] = (
    (macro["target_stock_close"] - _low_14) /
    (_high_14 - _low_14).replace(0, np.nan) * 100
)
macro["stoch_d"] = macro["stoch_k"].rolling(3).mean()

# CCI (20) — Commodity Channel Index
_tp         = (macro["target_stock_high"] + macro["target_stock_low"] + macro["target_stock_close"]) / 3
_tp_ma      = _tp.rolling(20).mean()
_tp_mad     = _tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
macro["cci_20"] = (_tp - _tp_ma) / (0.015 * _tp_mad.replace(0, np.nan))

# ──────────────────────────────────────────────────────────────────────────────
# VOLATILITY — ATR, Realized Vol, High-Low Range
# ──────────────────────────────────────────────────────────────────────────────

# Average True Range (14)
_prev_close   = macro["target_stock_close"].shift(1)
_tr           = pd.concat([
    macro["target_stock_high"] - macro["target_stock_low"],
    (macro["target_stock_high"] - _prev_close).abs(),
    (macro["target_stock_low"]  - _prev_close).abs(),
], axis=1).max(axis=1)
macro["atr_14"]  = _tr.rolling(14).mean()
macro["atr_pct"] = macro["atr_14"] / macro["target_stock_close"]   # normalised

# Realized (historical) volatility — annualised
macro["realized_vol_20"] = macro["ret_1d"].rolling(20).std() * np.sqrt(252)

# Intrabar high-low range as % of close
macro["high_low_ratio"] = (
    (macro["target_stock_high"] - macro["target_stock_low"]) /
    macro["target_stock_close"]
)

# ──────────────────────────────────────────────────────────────────────────────
# VOLUME — Relative Volume, OBV, VWAP
# ──────────────────────────────────────────────────────────────────────────────

_vol_ma20          = macro["target_stock_volume"].rolling(20).mean()
_vol_std20         = macro["target_stock_volume"].rolling(20).std()
macro["vol_ratio"]  = macro["target_stock_volume"] / _vol_ma20.replace(0, np.nan)
macro["vol_zscore"] = (
    (macro["target_stock_volume"] - _vol_ma20) /
    _vol_std20.replace(0, np.nan)
)

# On-Balance Volume (OBV)
_obv_direction  = np.sign(macro["target_stock_close"].diff())
macro["obv"]     = (_obv_direction * macro["target_stock_volume"]).cumsum()
macro["obv_slope"] = macro["obv"].diff(5)   # 5-bar slope = direction of accumulation

# VWAP ratio — requires typical price * volume
_typical_price   = (macro["target_stock_high"] + macro["target_stock_low"] + macro["target_stock_close"]) / 3
_cum_tp_vol      = (_typical_price * macro["target_stock_volume"]).cumsum()
_cum_vol         = macro["target_stock_volume"].cumsum()
_vwap            = _cum_tp_vol / _cum_vol.replace(0, np.nan)
macro["vwap_ratio"] = macro["target_stock_close"] / _vwap.replace(0, np.nan)

# ──────────────────────────────────────────────────────────────────────────────
# CANDLE STRUCTURE — Body, Shadows
# ──────────────────────────────────────────────────────────────────────────────

_range              = (macro["target_stock_high"] - macro["target_stock_low"]).replace(0, np.nan)
_body               = (macro["target_stock_close"] - macro["target_stock_open"]).abs()
_upper_wick_top     = macro[["target_stock_close", "target_stock_open"]].max(axis=1)
_lower_wick_bottom  = macro[["target_stock_close", "target_stock_open"]].min(axis=1)

macro["body_ratio"]    = _body / _range
macro["upper_shadow"]  = (macro["target_stock_high"] - _upper_wick_top)  / _range
macro["lower_shadow"]  = (_lower_wick_bottom - macro["target_stock_low"]) / _range
macro["is_bullish_bar"] = (macro["target_stock_close"] > macro["target_stock_open"]).astype(int)

# ──────────────────────────────────────────────────────────────────────────────
# SPY — Market Regime Features
# ──────────────────────────────────────────────────────────────────────────────

macro["spy_close"] = spy["Close"]

macro["spy_1d_pct_change"]  = macro["spy_close"].pct_change(1)
macro["spy_5d_pct_change"]  = macro["spy_close"].pct_change(5)
macro["spy_20d_pct_change"] = macro["spy_close"].pct_change(20)

macro["spy_ma50"]  = macro["spy_close"].rolling(50).mean()
macro["spy_ma200"] = macro["spy_close"].rolling(200).mean()

macro["spy_ma50_ratio"]  = macro["spy_close"] / macro["spy_ma50"]
macro["spy_ma200_ratio"] = macro["spy_close"] / macro["spy_ma200"]
macro["spy_vol_20d"]     = macro["spy_1d_pct_change"].rolling(20).std()

macro["bull_bear"] = np.where(macro["spy_close"] > macro["spy_ma200"], 1, -1)
macro["regime_strength"] = (
    (macro["spy_close"] - macro["spy_ma200"]) /
    macro["spy_close"].rolling(60).std()
)

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# VIX — Fear Index Features
# ──────────────────────────────────────────────────────────────────────────────

macro["vix_close"] = vix["Close"]

macro["vix_ma20"]   = macro["vix_close"].rolling(20).mean()
macro["vix_std60"]  = macro["vix_close"].rolling(60).std()
macro["vix_ma60"]   = macro["vix_close"].rolling(60).mean()

macro["vix_level"]      = macro["vix_close"]
macro["vix_ma20_ratio"] = macro["vix_close"] / macro["vix_ma20"].replace(0, np.nan)
macro["vix_zscore"]     = (macro["vix_close"] - macro["vix_ma60"]) / macro["vix_std60"].replace(0, np.nan)
macro["vix_ret_1d"]     = macro["vix_close"].pct_change(1)

# Rolling correlation between SPY and VIX returns (20-day)
# Normally negative; when it breaks down a regime change may be coming
macro["vix_spy_corr"] = (
    macro["spy_1d_pct_change"]
    .rolling(20)
    .corr(macro["vix_ret_1d"])
)

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# XLK — Technology Sector ETF Features
# ──────────────────────────────────────────────────────────────────────────────

macro["xlk_close"] = xlk["Close"]

macro["xlk_1d_pct_change"]  = macro["xlk_close"].pct_change(1)
macro["xlk_5d_pct_change"]  = macro["xlk_close"].pct_change(5)
macro["xlk_20d_pct_change"] = macro["xlk_close"].pct_change(20)

macro["xlk_ma50"]  = macro["xlk_close"].rolling(50).mean()
macro["xlk_ma200"] = macro["xlk_close"].rolling(200).mean()

macro["xlk_ma50_ratio"]  = macro["xlk_close"] / macro["xlk_ma50"]
macro["xlk_ma200_ratio"] = macro["xlk_close"] / macro["xlk_ma200"]
macro["xlk_vol_20d"]     = macro["xlk_1d_pct_change"].rolling(20).std()

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# SMH — Semiconductor ETF Features
# ──────────────────────────────────────────────────────────────────────────────

macro["smh_close"] = smh["Close"]

macro["smh_1d_pct_change"]  = macro["smh_close"].pct_change(1)
macro["smh_5d_pct_change"]  = macro["smh_close"].pct_change(5)
macro["smh_20d_pct_change"] = macro["smh_close"].pct_change(20)

macro["smh_ma50"]  = macro["smh_close"].rolling(50).mean()
macro["smh_ma200"] = macro["smh_close"].rolling(200).mean()

macro["smh_ma50_ratio"]  = macro["smh_close"] / macro["smh_ma50"]
macro["smh_ma200_ratio"] = macro["smh_close"] / macro["smh_ma200"]
macro["smh_vol_20d"]     = macro["smh_1d_pct_change"].rolling(20).std()

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# TNX — 10-Year Treasury Yield Features
# ──────────────────────────────────────────────────────────────────────────────

macro["tnx_close"] = tnx["Close"]

macro["tnx_1d_change"]  = macro["tnx_close"].diff(1)
macro["tnx_5d_change"]  = macro["tnx_close"].diff(5)
macro["tnx_20d_change"] = macro["tnx_close"].diff(20)

macro["tnx_ma20"]  = macro["tnx_close"].rolling(20).mean()
macro["tnx_ma60"]  = macro["tnx_close"].rolling(60).mean()

macro["tnx_level"]      = macro["tnx_close"]
macro["tnx_ma20_ratio"] = macro["tnx_close"] / macro["tnx_ma20"].replace(0, np.nan)
macro["tnx_zscore"]     = (macro["tnx_close"] - macro["tnx_ma60"]) / macro["tnx_close"].rolling(60).std().replace(0, np.nan)

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# DXY — US Dollar Index Features
# ──────────────────────────────────────────────────────────────────────────────

macro["dxy_close"] = dxy["Close"]

macro["dxy_1d_pct_change"]  = macro["dxy_close"].pct_change(1)
macro["dxy_5d_pct_change"]  = macro["dxy_close"].pct_change(5)
macro["dxy_20d_pct_change"] = macro["dxy_close"].pct_change(20)

macro["dxy_ma50"]  = macro["dxy_close"].rolling(50).mean()
macro["dxy_ma200"] = macro["dxy_close"].rolling(200).mean()

macro["dxy_ma50_ratio"]  = macro["dxy_close"] / macro["dxy_ma50"]
macro["dxy_ma200_ratio"] = macro["dxy_close"] / macro["dxy_ma200"]
macro["dxy_vol_20d"]     = macro["dxy_1d_pct_change"].rolling(20).std()

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# GOLD — Precious Metal Features
# ──────────────────────────────────────────────────────────────────────────────

macro["gold_close"] = gold["Close"]

macro["gold_1d_pct_change"]  = macro["gold_close"].pct_change(1)
macro["gold_5d_pct_change"]  = macro["gold_close"].pct_change(5)
macro["gold_20d_pct_change"] = macro["gold_close"].pct_change(20)

macro["gold_ma50"]  = macro["gold_close"].rolling(50).mean()
macro["gold_ma200"] = macro["gold_close"].rolling(200).mean()

macro["gold_ma50_ratio"]  = macro["gold_close"] / macro["gold_ma50"]
macro["gold_ma200_ratio"] = macro["gold_close"] / macro["gold_ma200"]
macro["gold_vol_20d"]     = macro["gold_1d_pct_change"].rolling(20).std()

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# OIL — Energy Commodity Features
# ──────────────────────────────────────────────────────────────────────────────

macro["oil_close"] = oil["Close"]

macro["oil_1d_pct_change"]  = macro["oil_close"].pct_change(1)
macro["oil_5d_pct_change"]  = macro["oil_close"].pct_change(5)
macro["oil_20d_pct_change"] = macro["oil_close"].pct_change(20)

macro["oil_ma50"]  = macro["oil_close"].rolling(50).mean()
macro["oil_ma200"] = macro["oil_close"].rolling(200).mean()

macro["oil_ma50_ratio"]  = macro["oil_close"] / macro["oil_ma50"]
macro["oil_ma200_ratio"] = macro["oil_close"] / macro["oil_ma200"]
macro["oil_vol_20d"]     = macro["oil_1d_pct_change"].rolling(20).std()

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# MSFT — Microsoft Stock Features
# ──────────────────────────────────────────────────────────────────────────────

macro["msft_close"] = msft["Close"]

macro["msft_1d_pct_change"]  = macro["msft_close"].pct_change(1)
macro["msft_5d_pct_change"]  = macro["msft_close"].pct_change(5)
macro["msft_20d_pct_change"] = macro["msft_close"].pct_change(20)

macro["msft_ma50"]  = macro["msft_close"].rolling(50).mean()
macro["msft_ma200"] = macro["msft_close"].rolling(200).mean()

macro["msft_ma50_ratio"]  = macro["msft_close"] / macro["msft_ma50"]
macro["msft_ma200_ratio"] = macro["msft_close"] / macro["msft_ma200"]
macro["msft_vol_20d"]     = macro["msft_1d_pct_change"].rolling(20).std()

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# NVDA — Nvidia Stock Features
# ──────────────────────────────────────────────────────────────────────────────

macro["nvda_close"] = nvda["Close"]

macro["nvda_1d_pct_change"]  = macro["nvda_close"].pct_change(1)
macro["nvda_5d_pct_change"]  = macro["nvda_close"].pct_change(5)
macro["nvda_20d_pct_change"] = macro["nvda_close"].pct_change(20)

macro["nvda_ma50"]  = macro["nvda_close"].rolling(50).mean()
macro["nvda_ma200"] = macro["nvda_close"].rolling(200).mean()

macro["nvda_ma50_ratio"]  = macro["nvda_close"] / macro["nvda_ma50"]
macro["nvda_ma200_ratio"] = macro["nvda_close"] / macro["nvda_ma200"]
macro["nvda_vol_20d"]     = macro["nvda_1d_pct_change"].rolling(20).std()

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# AMZN — Amazon Stock Features
# ──────────────────────────────────────────────────────────────────────────────

macro["amzn_close"] = amzn["Close"]

macro["amzn_1d_pct_change"]  = macro["amzn_close"].pct_change(1)
macro["amzn_5d_pct_change"]  = macro["amzn_close"].pct_change(5)
macro["amzn_20d_pct_change"] = macro["amzn_close"].pct_change(20)

macro["amzn_ma50"]  = macro["amzn_close"].rolling(50).mean()
macro["amzn_ma200"] = macro["amzn_close"].rolling(200).mean()

macro["amzn_ma50_ratio"]  = macro["amzn_close"] / macro["amzn_ma50"]
macro["amzn_ma200_ratio"] = macro["amzn_close"] / macro["amzn_ma200"]
macro["amzn_vol_20d"]     = macro["amzn_1d_pct_change"].rolling(20).std()

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# TSLA — Tesla Stock Features
# ──────────────────────────────────────────────────────────────────────────────

macro["tsla_close"] = tsla["Close"]

macro["tsla_1d_pct_change"]  = macro["tsla_close"].pct_change(1)
macro["tsla_5d_pct_change"]  = macro["tsla_close"].pct_change(5)
macro["tsla_20d_pct_change"] = macro["tsla_close"].pct_change(20)

macro["tsla_ma50"]  = macro["tsla_close"].rolling(50).mean()
macro["tsla_ma200"] = macro["tsla_close"].rolling(200).mean()

macro["tsla_ma50_ratio"]  = macro["tsla_close"] / macro["tsla_ma50"]
macro["tsla_ma200_ratio"] = macro["tsla_close"] / macro["tsla_ma200"]
macro["tsla_vol_20d"]     = macro["tsla_1d_pct_change"].rolling(20).std()

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# GOOGL — Alphabet Stock Features
# ──────────────────────────────────────────────────────────────────────────────

macro["googl_close"] = googl["Close"]

macro["googl_1d_pct_change"]  = macro["googl_close"].pct_change(1)
macro["googl_5d_pct_change"]  = macro["googl_close"].pct_change(5)
macro["googl_20d_pct_change"] = macro["googl_close"].pct_change(20)

macro["googl_ma50"]  = macro["googl_close"].rolling(50).mean()
macro["googl_ma200"] = macro["googl_close"].rolling(200).mean()

macro["googl_ma50_ratio"]  = macro["googl_close"] / macro["googl_ma50"]
macro["googl_ma200_ratio"] = macro["googl_close"] / macro["googl_ma200"]
macro["googl_vol_20d"]     = macro["googl_1d_pct_change"].rolling(20).std()

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# META — Meta Platforms Stock Features
# ──────────────────────────────────────────────────────────────────────────────

macro["meta_close"] = meta["Close"]

macro["meta_1d_pct_change"]  = macro["meta_close"].pct_change(1)
macro["meta_5d_pct_change"]  = macro["meta_close"].pct_change(5)
macro["meta_20d_pct_change"] = macro["meta_close"].pct_change(20)

macro["meta_ma50"]  = macro["meta_close"].rolling(50).mean()
macro["meta_ma200"] = macro["meta_close"].rolling(200).mean()

macro["meta_ma50_ratio"]  = macro["meta_close"] / macro["meta_ma50"]
macro["meta_ma200_ratio"] = macro["meta_close"] / macro["meta_ma200"]
macro["meta_vol_20d"]     = macro["meta_1d_pct_change"].rolling(20).std()

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# JPM — JPMorgan Chase Stock Features
# ──────────────────────────────────────────────────────────────────────────────

macro["jpm_close"] = jpm["Close"]

macro["jpm_1d_pct_change"]  = macro["jpm_close"].pct_change(1)
macro["jpm_5d_pct_change"]  = macro["jpm_close"].pct_change(5)
macro["jpm_20d_pct_change"] = macro["jpm_close"].pct_change(20)

macro["jpm_ma50"]  = macro["jpm_close"].rolling(50).mean()
macro["jpm_ma200"] = macro["jpm_close"].rolling(200).mean()

macro["jpm_ma50_ratio"]  = macro["jpm_close"] / macro["jpm_ma50"]
macro["jpm_ma200_ratio"] = macro["jpm_close"] / macro["jpm_ma200"]
macro["jpm_vol_20d"]     = macro["jpm_1d_pct_change"].rolling(20).std()

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# QQQ — Invesco QQQ Stock Features
# ──────────────────────────────────────────────────────────────────────────────

macro["qqq_close"] = qqq["Close"]

macro["qqq_1d_pct_change"]  = macro["qqq_close"].pct_change(1)
macro["qqq_5d_pct_change"]  = macro["qqq_close"].pct_change(5)
macro["qqq_20d_pct_change"] = macro["qqq_close"].pct_change(20)

macro["qqq_ma50"]  = macro["qqq_close"].rolling(50).mean()
macro["qqq_ma200"] = macro["qqq_close"].rolling(200).mean()

macro["qqq_ma50_ratio"]  = macro["qqq_close"] / macro["qqq_ma50"]
macro["qqq_ma200_ratio"] = macro["qqq_close"] / macro["qqq_ma200"]
macro["qqq_vol_20d"]     = macro["qqq_1d_pct_change"].rolling(20).std()

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# NFLX — Netflix Stock Features
# ──────────────────────────────────────────────────────────────────────────────

macro["nflx_close"] = nflx["Close"]

macro["nflx_1d_pct_change"]  = macro["nflx_close"].pct_change(1)
macro["nflx_5d_pct_change"]  = macro["nflx_close"].pct_change(5)
macro["nflx_20d_pct_change"] = macro["nflx_close"].pct_change(20)

macro["nflx_ma50"]  = macro["nflx_close"].rolling(50).mean()
macro["nflx_ma200"] = macro["nflx_close"].rolling(200).mean()

macro["nflx_ma50_ratio"]  = macro["nflx_close"] / macro["nflx_ma50"]
macro["nflx_ma200_ratio"] = macro["nflx_close"] / macro["nflx_ma200"]
macro["nflx_vol_20d"]     = macro["nflx_1d_pct_change"].rolling(20).std()

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# DIS — Disney Stock Features
# ──────────────────────────────────────────────────────────────────────────────

macro["dis_close"] = dis["Close"]

macro["dis_1d_pct_change"]  = macro["dis_close"].pct_change(1)
macro["dis_5d_pct_change"]  = macro["dis_close"].pct_change(5)
macro["dis_20d_pct_change"] = macro["dis_close"].pct_change(20)

macro["dis_ma50"]  = macro["dis_close"].rolling(50).mean()
macro["dis_ma200"] = macro["dis_close"].rolling(200).mean()

macro["dis_ma50_ratio"]  = macro["dis_close"] / macro["dis_ma50"]
macro["dis_ma200_ratio"] = macro["dis_close"] / macro["dis_ma200"]
macro["dis_vol_20d"]     = macro["dis_1d_pct_change"].rolling(20).std()

macro = macro.copy()  # Defragment DataFrame

# ──────────────────────────────────────────────────────────────────────────────
# FEATURE COLUMNS — pass this list to your ML pipeline
# ──────────────────────────────────────────────────────────────────────────────

# FEATURE_COLS = [
#     # Day of Week
#     "day_of_week",
#     # Trend
#     "ma_ratio_5_20", "ma_ratio_10_50", "ma_ratio_50_200",
#     # Momentum
#     "macd", "macd_signal", "macd_hist",
#     "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_20d", "gap_pct",
#     # Oscillators
#     "rsi_14", "rsi_7",
#     "bb_pct", "bb_width",
#     "stoch_k", "stoch_d",
#     "cci_20",
#     # Volatility
#     "atr_pct", "realized_vol_20", "high_low_ratio",
#     # Volume
#     "vol_ratio", "vol_zscore", "obv_slope", "vwap_ratio",
#     # Candle structure
#     "body_ratio", "upper_shadow", "lower_shadow", "is_bullish_bar",
#     # SPY macro
#     "spy_ma50_ratio", "spy_ma200_ratio",
#     "spy_1d_pct_change", "spy_5d_pct_change", "spy_vol_20d",
#     "bull_bear", "regime_strength",
#     # VIX fear index
#     "vix_level", "vix_zscore", "vix_ma20_ratio", "vix_ret_1d", "vix_spy_corr",
#     # XLK technology sector
#     "xlk_ma50_ratio", "xlk_ma200_ratio",
#     "xlk_1d_pct_change", "xlk_5d_pct_change", "xlk_vol_20d",
#     # SMH semiconductor
#     "smh_ma50_ratio", "smh_ma200_ratio",
#     "smh_1d_pct_change", "smh_5d_pct_change", "smh_vol_20d",
#     # TNX interest rates
#     "tnx_level", "tnx_zscore", "tnx_ma20_ratio", "tnx_1d_change", "tnx_5d_change",
#     # DXY dollar index
#     "dxy_ma50_ratio", "dxy_ma200_ratio",
#     "dxy_1d_pct_change", "dxy_5d_pct_change", "dxy_vol_20d",
#     # GOLD precious metal
#     "gold_ma50_ratio", "gold_ma200_ratio",
#     "gold_1d_pct_change", "gold_5d_pct_change", "gold_vol_20d",
#     # OIL energy commodity
#     "oil_ma50_ratio", "oil_ma200_ratio",
#     "oil_1d_pct_change", "oil_5d_pct_change", "oil_vol_20d",
#     # MSFT microsoft
#     "msft_ma50_ratio", "msft_ma200_ratio",
#     "msft_1d_pct_change", "msft_5d_pct_change", "msft_vol_20d",
#     # NVDA nvidia
#     "nvda_ma50_ratio", "nvda_ma200_ratio",
#     "nvda_1d_pct_change", "nvda_5d_pct_change", "nvda_vol_20d",
#     # AMZN amazon
#     "amzn_ma50_ratio", "amzn_ma200_ratio",
#     "amzn_1d_pct_change", "amzn_5d_pct_change", "amzn_vol_20d",
#     # TSLA tesla
#     "tsla_ma50_ratio", "tsla_ma200_ratio",
#     "tsla_1d_pct_change", "tsla_5d_pct_change", "tsla_vol_20d",
#     # GOOGL alphabet
#     "googl_ma50_ratio", "googl_ma200_ratio",
#     "googl_1d_pct_change", "googl_5d_pct_change", "googl_vol_20d",
#     # META meta platforms
#     "meta_ma50_ratio", "meta_ma200_ratio",
#     "meta_1d_pct_change", "meta_5d_pct_change", "meta_vol_20d",
#     # JPM jpmorgan
#     "jpm_ma50_ratio", "jpm_ma200_ratio",
#     "jpm_1d_pct_change", "jpm_5d_pct_change", "jpm_vol_20d",
#     # QQQ invesco qqq
#     "qqq_ma50_ratio", "qqq_ma200_ratio",
#     "qqq_1d_pct_change", "qqq_5d_pct_change", "qqq_vol_20d",
#     # NFLX netflix
#     "nflx_ma50_ratio", "nflx_ma200_ratio",
#     "nflx_1d_pct_change", "nflx_5d_pct_change", "nflx_vol_20d",
#     # DIS disney
#     "dis_ma50_ratio", "dis_ma200_ratio",
#     "dis_1d_pct_change", "dis_5d_pct_change", "dis_vol_20d",
# ]

FEATURE_COLS = [
    "vwap_ratio", "jpm_vol_20d", "googl_vol_20d", "meta_ma200_ratio", "macd_hist", "ma_ratio_50_200", "dis_ma50_ratio", "nflx_ma50_ratio", "vix_zscore", "msft_vol_20d", "tsla_vol_20d", "oil_5d_pct_change", "dxy_5d_pct_change", "rsi_7", "rsi_14", "stoch_d", "cci_20", "body_ratio", "dis_5d_pct_change", "amzn_vol_20d"
]

# ──────────────────────────────────────────────────────────────────────────────
# CLEANUP — drop rows with NaNs in any feature or label column
# ──────────────────────────────────────────────────────────────────────────────

# print("#"*50)
# print(macro["target_future_return"].describe())
# print("#"*50)
# print(macro["target_label"].value_counts())
# print("#"*50)
# print(macro["target_label"].value_counts(normalize=True))
# print("#"*50)


# macro = macro.dropna(subset=FEATURE_COLS + ["target_label"])
# macro = macro[FEATURE_COLS + ["target_label"]]

macro = macro.dropna(subset=FEATURE_COLS + ["target_stock_close"])
macro = macro[FEATURE_COLS + ["target_stock_close"]]

print(f"Final dataframe shape: {macro.shape}")
print("#"*50)
print(f"Features: {len(FEATURE_COLS)}")
print("#"*50)
print(macro[FEATURE_COLS].tail(3))
print("#"*50)

# print("#"*50)
# print("Printing Feature Columns:\n")
# for col in macro.columns:
#     print(col)
# print("#"*50)

working_dir = Path(__file__).resolve().parent
output_file = target_stock_ticker.lower() + "_" + time_period + "_" + time_interval + f"_{len(FEATURE_COLS)}_features" + "_macro.csv"
output_file_path = working_dir / output_file
macro.to_csv(output_file_path, index=True)

### Next step is to add Machine Learning
### Feed this data to pipeline and predict next days target_stock something
