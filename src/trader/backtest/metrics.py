"""Performance metrics from an equity curve."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def cagr(equity: pd.Series) -> float:
    years = (len(equity) - 1) / TRADING_DAYS
    if years <= 0 or equity.iloc[0] <= 0:
        return float("nan")
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1)


def sharpe(equity: pd.Series, risk_free_rate: float = 0.0) -> float:
    rets = equity.pct_change().dropna()
    excess = rets - risk_free_rate / TRADING_DAYS
    sd = excess.std(ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return 0.0
    return float(excess.mean() / sd * np.sqrt(TRADING_DAYS))


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    return float((equity / peak - 1).min())


def performance(result, risk_free_rate: float = 0.0) -> dict[str, float]:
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
