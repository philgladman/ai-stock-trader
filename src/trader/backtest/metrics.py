"""Performance metrics from an equity curve."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trader.backtest.engine import BacktestResult

TRADING_DAYS = 252


def cagr(equity: pd.Series) -> float:
    years = (len(equity) - 1) / TRADING_DAYS
    if years <= 0 or equity.iloc[0] <= 0:
        return float("nan")
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1)


def sharpe_of_returns(returns: pd.Series) -> float:
    """Annualised Sharpe of daily (excess) returns."""
    r = returns.dropna()
    sd = r.std(ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return 0.0
    return float(r.mean() / sd * np.sqrt(TRADING_DAYS))


def sharpe(equity: pd.Series, risk_free_rate: float = 0.0) -> float:
    """Annualised Sharpe of an equity curve vs a constant annual rate (diagnostics)."""
    return sharpe_of_returns(equity.pct_change().dropna() - risk_free_rate / TRADING_DAYS)


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    return float((equity / peak - 1).min())


def performance(result: BacktestResult, risk_free_rate: float = 0.0) -> dict[str, float]:
    eq = result.equity
    trades = result.trades
    n_trades = len(trades)
    return {
        "total_return": float(eq.iloc[-1] / eq.iloc[0] - 1),
        "cagr": cagr(eq),
        "sharpe": sharpe(eq, risk_free_rate),
        "max_drawdown": max_drawdown(eq),
        "exposure": float(result.exposure.mean()),
        "n_trades": n_trades,
        "hit_rate": float((trades["return"] > 0).mean()) if n_trades else float("nan"),
        "avg_trade_return": float(trades["return"].mean()) if n_trades else float("nan"),
    }


# ---------------------------------------------------------------------------
# Deflated Sharpe ratio (Bailey & Lopez de Prado, 2014)
# ---------------------------------------------------------------------------

EULER_GAMMA = 0.5772156649015329


def probabilistic_sharpe(
    sr: float, n_obs: int, skew: float = 0.0, kurtosis: float = 3.0, sr_benchmark: float = 0.0
) -> float:
    """P[true SR > sr_benchmark] given an estimated per-period ``sr`` from ``n_obs``
    returns with sample ``skew`` and (non-excess) ``kurtosis``. All SRs per period."""
    from scipy.stats import norm

    if n_obs < 2:
        return float("nan")
    denom = 1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr**2
    if denom <= 0:
        return float("nan")
    z = (sr - sr_benchmark) * np.sqrt(n_obs - 1) / np.sqrt(denom)
    return float(norm.cdf(z))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Expected maximum of ``n_trials`` per-period Sharpe estimates with true SR 0
    and cross-trial variance ``var_sr`` (False Strategy Theorem)."""
    from scipy.stats import norm

    if n_trials <= 1 or var_sr <= 0:
        return 0.0
    n = float(n_trials)
    return float(
        np.sqrt(var_sr)
        * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / n) + EULER_GAMMA * norm.ppf(1 - 1 / (n * np.e)))
    )


def deflated_sharpe(returns: pd.Series | np.ndarray, n_trials: int, var_sr: float) -> dict:
    """Deflated Sharpe ratio of a daily return series.

    ``n_trials`` is the number of distinct strategies/configs tried (from the
    trial log) and ``var_sr`` the variance of their per-period Sharpe ratios.
    DSR is the probability that the true Sharpe exceeds the best Sharpe you
    would expect from ``n_trials`` skill-less attempts. Values near 1 are
    evidence of skill; around 0.5 or below, the result is consistent with luck.
    """
    from scipy.stats import kurtosis as _kurt
    from scipy.stats import skew as _skew

    r = pd.Series(np.asarray(returns, dtype=float)).dropna()
    n = len(r)
    sd = r.std(ddof=1)
    if n < 3 or not np.isfinite(sd) or sd == 0:
        return {"dsr": float("nan"), "sr": 0.0, "sr0": 0.0, "n_obs": n, "n_trials": n_trials}
    sr = float(r.mean() / sd)
    sk = float(_skew(r, bias=False))
    ku = float(_kurt(r, fisher=False, bias=False))
    sr0 = expected_max_sharpe(n_trials, var_sr)
    return {
        "dsr": probabilistic_sharpe(sr, n, sk, ku, sr0),
        "psr": probabilistic_sharpe(sr, n, sk, ku, 0.0),
        "sr": sr,
        "sr_annual": sr * np.sqrt(TRADING_DAYS),
        "sr0": sr0,
        "sr0_annual": sr0 * np.sqrt(TRADING_DAYS),
        "skew": sk,
        "kurtosis": ku,
        "n_obs": n,
        "n_trials": n_trials,
    }
