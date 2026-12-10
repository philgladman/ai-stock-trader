"""Continuous OOS ledger: no fold stitching, costs on real trades, cash, random portfolios."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_bars
from trader.backtest.costs import Costs
from trader.backtest.engine import buy_and_hold, run_backtest
from trader.backtest.ledger import (
    buy_and_hold_plan,
    plan_from_signals,
    random_plan,
    random_portfolio_test,
    run_ledger,
)
from trader.backtest.metrics import deflated_sharpe, sharpe_of_returns
from trader.config import Config
from trader.data.rates import CashRate
from trader.dataset import make_dataset
from trader.evaluate import continuous_report

COSTS = Costs(5, 5)
NO_COST = Costs(0, 0)


def _bars(close: np.ndarray, open_: np.ndarray | None = None) -> pd.DataFrame:
    open_ = close if open_ is None else open_
    idx = pd.bdate_range("2020-01-01", periods=len(close))
    return pd.DataFrame(
        {"open": open_, "high": np.maximum(open_, close), "low": np.minimum(open_, close),
         "close": close, "volume": 1.0},
        index=idx,
    )  # fmt: skip


def _true_buy_and_hold(bars: pd.DataFrame, costs: Costs, cash: float = 10_000.0) -> float:
    """Decide at the first close, buy at the next open, sell at the last close."""
    px = bars["open"].iloc[1] * (1 + costs.slippage_bps / 1e4)
    shares = cash / (px * (1 + costs.commission_bps / 1e4))
    value = shares * bars["close"].iloc[-1] * (1 - costs.slippage_bps / 1e4)
    return value * (1 - costs.commission_bps / 1e4) / cash - 1


def _stitched_buy_and_hold(bars: pd.DataFrame, cuts: list[int], costs: Costs) -> float:
    """The old method: one buy-and-hold per fold, fold returns compounded."""
    edges = [0, *cuts, len(bars)]
    total = 1.0
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        total *= 1 + buy_and_hold(bars.iloc[a:b], costs).total_return
    return total - 1


def test_ledger_matches_engine_on_random_signals():
    bars = make_bars(n=400, seed=5)
    for seed in range(30):
        rng = np.random.default_rng(seed)
        sig = pd.Series(rng.choice([-1.0, 0.0, 1.0], len(bars), p=[0.3, 0.3, 0.4]), bars.index)
        for rule in ("time", "signal", "time_or_signal"):
            h = int(rng.integers(1, 30))
            a = run_backtest(sig, bars, h, COSTS, rule, position_fraction=0.6)
            b = run_ledger(bars, plan_from_signals(sig, h, rule), COSTS, position_fraction=0.6)
            np.testing.assert_allclose(a.equity.to_numpy(), b.equity.to_numpy(), rtol=1e-12)
            assert (a.exposure.to_numpy() == b.exposure.to_numpy()).all()
            assert len(a.trades) == len(b.trades)


def test_price_doubling_at_fold_boundary_ledger_equals_continuous_buy_and_hold():
    # Flat, then the price doubles overnight exactly between two folds.
    close = np.r_[np.full(50, 100.0), np.full(50, 200.0)]
    open_ = close.copy()
    bars = _bars(close, open_)
    stitched = _stitched_buy_and_hold(bars, [50], COSTS)
    ledger = run_ledger(bars, buy_and_hold_plan(len(bars)), COSTS).total_return
    true = _true_buy_and_hold(bars, COSTS)
    assert ledger == pytest.approx(true, abs=1e-12)
    assert true == pytest.approx(1.0, abs=0.01)  # +100% less ~20 bps of costs
    assert stitched < 0  # the stitched curve misses the whole move and pays costs twice


def test_always_long_equals_buy_and_hold():
    bars = make_bars(n=300, seed=3)
    always = pd.Series(1.0, index=bars.index)
    plan = plan_from_signals(always, horizon=20, exit_rule="signal")
    assert plan == buy_and_hold_plan(len(bars))
    res = run_ledger(bars, plan, COSTS)
    assert res.total_return == pytest.approx(_true_buy_and_hold(bars, COSTS), abs=1e-12)


def test_walk_forward_uses_one_ledger_across_folds(universe, cash, monkeypatch):
    """Always-long model through the real pipeline: OOS return is continuous B&H,
    not the compounded per-fold buy-and-holds."""
    import trader.evaluate as ev

    def always_buy(ds, train, test, cfg):
        return None, pd.Series(1.0, index=ds.X.index[test])

    monkeypatch.setattr(ev, "_fit_predict", always_buy)
    cfg = Config(
        tickers=["AAA"],
        labels={"horizon": 10},
        cv={"n_splits": 3, "holdout_bars": 120},
        backtest={"n_random": 0, "exit_rule": "signal", "cash": "zero"},
        features={"context": {"spy": "SPY"}, "columns": ["ret_5d", "spy_20d_pct_change"]},
        tracking={"enabled": False},
    )
    ds = make_dataset("AAA", universe, cfg, {"spy": "SPY"})
    res = ev.walk_forward(ds, cfg, universe["SPY"])
    s = res["summary"]
    oos = ds.bars.loc[s["oos_start"] : s["oos_end"]]
    assert len(oos) == s["oos_sessions"]
    true = _true_buy_and_hold(oos, COSTS)
    assert s["oos_strat_total_return"] == pytest.approx(true, abs=1e-12)
    assert s["oos_bh_total_return"] == pytest.approx(true, abs=1e-12)
    stitched = np.prod([1 + f["bh_total_return"] for f in res["folds"]]) - 1
    assert abs(stitched - true) > 1e-4  # per-fold diagnostics really are a different number
    assert s["total_trades"] == 1


def test_costs_are_charged_only_on_real_trades():
    bars = _bars(np.full(30, 100.0))
    assert run_ledger(bars, [], COSTS).total_return == 0.0
    one = run_ledger(bars, [(1, 10)], COSTS).total_return
    two = run_ledger(bars, [(1, 10), (12, 20)], COSTS).total_return
    rt = (1 - 5e-4) ** 2 / ((1 + 5e-4) ** 2)  # slippage + commission, in and out
    assert one == pytest.approx(rt - 1, rel=1e-9)
    assert two == pytest.approx(rt**2 - 1, rel=1e-9)


def test_unavailable_final_session_leaves_a_marked_position_and_no_exit_fee():
    bars = _bars(np.array([100.0, 100.0, 120.0, np.nan]))
    signals = pd.Series([1.0, 0.0, -1.0, 0.0], index=bars.index)
    tradable = bars["open"].notna().to_numpy()
    plan = plan_from_signals(signals, 20, "signal", tradable)
    result = run_ledger(bars, plan, COSTS)
    entry_fill = 100.0 * (1 + COSTS.slippage_bps / 1e4)
    qty = 10_000.0 / (entry_fill * (1 + COSTS.commission_bps / 1e4))

    assert plan == [(1, None)]
    assert result.trades.empty and result.exposure.iloc[-1]
    assert result.terminal_shares == pytest.approx(qty)
    assert result.traded_notional == pytest.approx(qty * entry_fill)
    assert result.equity.iloc[-1] == pytest.approx(qty * 120.0)
    assert any(event["event"] == "terminal_unresolved" for event in result.events)


def test_cash_accrues_while_flat_and_not_while_invested():
    bars = _bars(np.full(11, 100.0))
    r = np.r_[0.5, np.full(10, 0.001)]  # first value is ignored (no prior period)
    flat = run_ledger(bars, [], NO_COST, r)
    assert flat.total_return == pytest.approx(1.001**10 - 1, rel=1e-12)
    # Bought at open 1: cash earns only the night before the buy, nothing after.
    inv = run_ledger(bars, [(1, None)], NO_COST, r)
    assert inv.total_return == pytest.approx(0.001, abs=1e-12)
    # Excess returns subtract the same cash return.
    np.testing.assert_allclose(flat.excess_returns.to_numpy(), 0.0, atol=1e-15)


@pytest.mark.parametrize("bad_rate", [np.nan, np.inf])
def test_ledger_refuses_uncovered_or_nonfinite_cash_intervals(bad_rate):
    bars = _bars(np.full(4, 100.0))
    rates = np.array([0.0, 0.0, bad_rate, 0.0])
    with pytest.raises(ValueError, match="cash"):
        run_ledger(bars, [], NO_COST, rates)


def test_ledger_rejects_cash_series_for_different_sessions():
    bars = _bars(np.full(4, 100.0))
    shifted = pd.Series(0.01, index=bars.index + pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="same index"):
        run_ledger(bars, [], NO_COST, shifted)


def test_benchmark_keeps_the_candidate_session_grid():
    bars = _bars(np.full(5, 100.0))
    benchmark = bars.drop(index=bars.index[1])
    cash = CashRate(pd.Series([0.0, 0.01, 0.02, 0.0, 0.0], index=bars.index), "fixture")
    cfg = Config(backtest={"n_random": 0, "commission_bps": 0, "slippage_bps": 0})

    report, _ = continuous_report(bars, pd.Series(0, index=bars.index), cfg, benchmark, cash)

    assert report["oos_sessions"] == 5
    # Benchmark has no bar the first day it could enter, so cash still earns both returns.
    assert report["oos_bench_total_return"] == pytest.approx(1.01 * 1.02 - 1)


@pytest.mark.parametrize("endpoint", [0, -1])
def test_benchmark_must_cover_both_period_endpoints(endpoint):
    bars = _bars(np.full(5, 100.0))
    benchmark = bars.drop(index=bars.index[endpoint])
    cfg = Config(backtest={"n_random": 0, "cash": "zero"})

    report, _ = continuous_report(bars, pd.Series(0, index=bars.index), cfg, benchmark)

    assert report["oos_sessions"] == 5
    assert np.isnan(report["oos_bench_total_return"])
    assert np.isnan(report["excess_vs_bench"])


def test_ledger_rejects_overlapping_or_out_of_range_trades():
    bars = _bars(np.full(10, 100.0))
    for bad in ([(0, 3)], [(1, 5), (5, 8)], [(2, 2)], [(1, 10)], [(1, None), (5, 7)]):
        with pytest.raises(ValueError):
            run_ledger(bars, bad, NO_COST)


# ---------------------------------------------------------------------------
# Random portfolios matched on exposure and turnover
# ---------------------------------------------------------------------------


def test_random_plans_match_exposure_and_turnover_exactly():
    bars = make_bars(n=500, seed=9)
    rng = np.random.default_rng(1)
    sig = pd.Series(rng.choice([-1.0, 0.0, 1.0], len(bars), p=[0.2, 0.4, 0.4]), bars.index)
    for rule in ("time", "signal"):
        plan = plan_from_signals(sig, 20, rule)
        base = run_ledger(bars, plan, COSTS)
        draws = np.random.default_rng(7)
        starts: set[tuple] = set()
        for _ in range(200):
            rp = random_plan(plan, len(bars), draws)
            res = run_ledger(bars, rp, COSTS)  # validates spacing and range
            assert int(res.exposure.sum()) == int(base.exposure.sum())
            assert len(res.trades) == len(base.trades)
            starts.add(tuple(rp))
        assert len(starts) > 150  # timing really varies


def test_random_plan_preserves_the_terminal_holding():
    plan = [(3, 6), (16, None)]
    rng = np.random.default_rng(12)

    for _ in range(25):
        (entry, exit_), terminal = random_plan(plan, 20, rng)
        assert exit_ - entry == 3
        assert terminal == (16, None)


def test_random_test_rejects_plans_with_missing_decisions_or_fills(monkeypatch):
    import trader.backtest.ledger as ledger

    bars = _bars(np.linspace(100.0, 130.0, 14))
    bars.loc[bars.index[[2, 8]], ["open", "close"]] = np.nan
    choices = iter([[(3, 6)], [(5, 8)], [(10, 13)]])
    monkeypatch.setattr(ledger, "random_plan", lambda *args, **kwargs: next(choices))
    scored_entries = []

    def statistic(result):
        scored_entries.append(result.trades.iloc[0]["entry_date"])
        return result.total_return

    comparison = random_portfolio_test(bars, [(4, 7)], NO_COST, statistic, n_draws=1, seed=3)

    assert scored_entries == [bars.index[4], bars.index[10]]
    assert comparison["n_draws"] == 1
    assert 0 < comparison["p_value"] <= 1


def test_random_test_leaves_significance_unavailable_when_draws_are_not_finite():
    bars = _bars(np.linspace(100.0, 110.0, 10))
    calls = 0

    def statistic(result):
        nonlocal calls
        calls += 1
        return result.total_return if calls <= 2 else float("nan")

    comparison = random_portfolio_test(bars, [(2, 5)], NO_COST, statistic, n_draws=3, seed=3)

    assert comparison["n_draws"] == 1
    assert np.isnan(comparison["p_value"])
    assert np.isnan(comparison["percentile"])


def test_random_portfolio_p_value_rewards_foresight_only():
    bars = make_bars(n=400, seed=11, drift=0.0)
    fwd = bars["open"].shift(-11) / bars["open"].shift(-1) - 1
    oracle = (fwd > 0).astype(float).where(fwd.notna(), 0.0)
    plan = plan_from_signals(oracle, 10, "time")

    def stat(r):
        return sharpe_of_returns(r.excess_returns)

    good = random_portfolio_test(bars, plan, COSTS, stat, n_draws=199, seed=3)
    assert good["p_value"] <= 0.01 and good["percentile"] >= 0.99
    assert good["p_value"] == pytest.approx(1 / 200)


def test_random_entries_on_noise_give_uniform_p_values_and_dsr_near_half():
    """Shuffled-label style null: skill-less signals on driftless prices."""
    ps, psr = [], []
    for seed in range(40):
        bars = make_bars(n=300, seed=100 + seed, drift=0.0)
        sig = pd.Series(np.random.default_rng(seed).permutation(np.r_[np.ones(60), np.zeros(240)]), bars.index)  # fmt: skip
        plan = plan_from_signals(sig, 10, "time")
        res = random_portfolio_test(
            bars, plan, COSTS, lambda r: float(r.total_return), n_draws=99, seed=seed
        )
        ps.append(res["p_value"])
        bh = run_ledger(bars, buy_and_hold_plan(len(bars)), NO_COST)
        psr.append(deflated_sharpe(bh.excess_returns, n_trials=1, var_sr=0.0)["dsr"])
    assert 0.35 < np.mean(ps) < 0.65
    assert np.mean(np.array(ps) <= 0.05) < 0.2
    assert 0.3 < np.mean(psr) < 0.7


def test_shuffled_labels_through_the_pipeline_are_not_significant(universe, cash, monkeypatch):
    import trader.evaluate as ev

    real_make = ev.make_dataset
    cfg = Config(
        tickers=["AAA"],
        labels={"horizon": 10},
        cv={"n_splits": 3, "holdout_bars": 120},
        backtest={"n_random": 199},
        model={"name": "logreg"},
        features={"context": {"spy": "SPY"}, "columns": ["ret_5d", "rsi_14", "spy_20d_pct_change"]},
        tracking={"enabled": False},
    )
    ds = real_make("AAA", universe, cfg, {"spy": "SPY"})
    rng = np.random.default_rng(0)
    known = ds.y.notna()
    ds.y.loc[known] = rng.permutation(ds.y.loc[known].to_numpy())
    s = ev.walk_forward(ds, cfg, universe["SPY"], cash)["summary"]
    assert s["random_p_value"] > 0.05


# ---------------------------------------------------------------------------
# Optional real-data regression (runs only where the Yahoo cache exists)
# ---------------------------------------------------------------------------

REAL = Path(os.environ.get("TRADER_REAL_DATA_DIR", "data/raw")) / "yahoo" / "1d" / "AAPL.parquet"


@pytest.mark.skipif(not REAL.exists(), reason="needs the cached AAPL bars (trader download)")
def test_real_aapl_stitched_vs_continuous_buy_and_hold():
    """Audit R1 on real data: stitched +71.0% vs continuous +64.5% over
    2022-08-03 -> 2025-11-03 (snapshot of 2026-12-06). The ledger must equal
    true buy-and-hold; the stitched number must not."""
    from trader.cv import walk_forward_plan
    from trader.data.store import read_bars

    aapl = read_bars(REAL).bars
    cfg = Config()
    ctx = {"spy": "SPY", "vix": "^VIX"}
    universe = {"AAPL": aapl}
    for t in ctx.values():
        universe[t] = read_bars(REAL.parent / f"{t.replace('^', '_')}.parquet").bars
    ds = make_dataset("AAPL", universe, cfg, ctx)
    plan = walk_forward_plan(len(ds.X), ds.label_end, ds.has_label, 5, 0.6, cfg.embargo, 252)
    test = np.concatenate([f.test for f in plan.folds])
    oos = ds.bars.iloc[test]
    cuts = np.cumsum([len(f.test) for f in plan.folds])[:-1].tolist()
    stitched = _stitched_buy_and_hold(oos, cuts, COSTS)
    ledger = run_ledger(oos, buy_and_hold_plan(len(oos)), COSTS).total_return
    assert ledger == pytest.approx(_true_buy_and_hold(oos, COSTS), abs=1e-12)
    assert abs(stitched - ledger) > 0.03
    if str(oos.index[0].date()) == "2022-08-03" and str(oos.index[-1].date()) == "2025-11-03":
        assert stitched == pytest.approx(0.710, abs=0.005)
        assert ledger == pytest.approx(0.645, abs=0.005)
