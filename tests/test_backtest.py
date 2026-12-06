from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trader.backtest.costs import Costs
from trader.backtest.engine import buy_and_hold, run_backtest
from trader.backtest.metrics import cagr, max_drawdown, performance, sharpe

NO_COST = Costs(0, 0)


def _bars(opens, closes):
    idx = pd.bdate_range("2020-01-01", periods=len(opens))
    o, c = np.asarray(opens, float), np.asarray(closes, float)
    return pd.DataFrame(
        {"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c, "volume": 1.0},
        index=idx,
    )


def test_signal_fills_at_next_open_not_signal_close():
    b = _bars([10, 20, 20, 20, 20], [10, 20, 20, 20, 20])
    sig = pd.Series([1, 0, 0, 0, 0], index=b.index, dtype=float)
    r = run_backtest(sig, b, horizon=2, costs=NO_COST)
    # Bought at open of bar 1 (20), not close of bar 0 (10): no free 100% gain.
    assert r.trades.iloc[0]["entry_date"] == b.index[1]
    assert r.total_return == pytest.approx(0.0)


def test_time_exit_matches_label_horizon():
    b = _bars([10, 11, 12, 13, 14, 15, 16], [10, 11, 12, 13, 14, 15, 16])
    sig = pd.Series([1, 0, 0, 0, 0, 0, 0], index=b.index, dtype=float)
    r = run_backtest(sig, b, horizon=3, costs=NO_COST)
    tr = r.trades.iloc[0]
    assert tr["entry_date"] == b.index[1] and tr["exit_date"] == b.index[4]
    assert tr["return"] == pytest.approx(14 / 11 - 1)  # == label: open[t+1+h]/open[t+1]-1


def test_signal_on_last_bar_is_not_filled():
    b = _bars([10, 10, 10], [10, 10, 30])
    sig = pd.Series([0, 0, 1], index=b.index, dtype=float)
    r = run_backtest(sig, b, horizon=2, costs=NO_COST)
    assert r.trades.empty and r.total_return == 0


def test_costs_are_charged_on_both_sides():
    b = _bars([100] * 6, [100] * 6)
    sig = pd.Series([1, 0, 0, 0, 0, 0], index=b.index, dtype=float)
    r = run_backtest(sig, b, horizon=2, costs=Costs(commission_bps=10, slippage_bps=5))
    expected = (1 - 5e-4) / (1 + 5e-4) * (1 - 10e-4) / (1 + 10e-4) - 1
    assert r.total_return == pytest.approx(expected)
    assert r.total_return < 0


def test_buy_and_hold_uses_same_timing_and_costs():
    b = _bars([10, 12, 13, 15], [11, 12, 14, 18])
    r = buy_and_hold(b, NO_COST)
    assert r.total_return == pytest.approx(18 / 12 - 1)  # buy open[1], sell last close
    r_cost = buy_and_hold(b, Costs(5, 5))
    assert r_cost.total_return < r.total_return


def test_signal_exit_rule():
    b = _bars([10, 11, 12, 13, 14, 15], [10, 11, 12, 13, 14, 15])
    sig = pd.Series([1, 0, -1, 0, 0, 0], index=b.index, dtype=float)
    r = run_backtest(sig, b, horizon=10, costs=NO_COST, exit_rule="signal")
    assert r.trades.iloc[0]["exit_date"] == b.index[3]  # SELL at close 2 -> open 3


def test_oracle_on_close_cannot_profit_from_known_close():
    """A strategy that 'knows' today's close-to-close jump gets nothing, because it
    can only trade at the next open, after the jump."""
    closes = np.array([10, 10, 20, 20, 20, 20], float)
    b = _bars(closes.copy(), closes)
    jump_today = pd.Series(np.r_[0, np.diff(closes) > 0], index=b.index, dtype=float)
    r = run_backtest(jump_today, b, horizon=1, costs=NO_COST)
    assert r.total_return == pytest.approx(0.0)


def test_metrics_on_known_curves():
    eq = pd.Series([100.0, 110.0, 99.0, 121.0])
    assert max_drawdown(eq) == pytest.approx(99 / 110 - 1)
    flat = pd.Series(np.linspace(100, 200, 253))
    assert cagr(flat) == pytest.approx(1.0)
    assert sharpe(pd.Series([100.0] * 10)) == 0.0
    grow = pd.Series(100 * 1.001 ** np.arange(300) * (1 + 1e-4 * (np.arange(300) % 2)))
    assert sharpe(grow) > 5


def test_performance_hit_rate(bars):
    sig = pd.Series(0.0, index=bars.index)
    sig.iloc[::50] = 1
    r = run_backtest(sig, bars, horizon=10, costs=Costs(5, 5))
    p = performance(r)
    assert p["n_trades"] == len(r.trades) > 0
    assert 0 <= p["hit_rate"] <= 1
    assert 0 < p["exposure"] < 1
