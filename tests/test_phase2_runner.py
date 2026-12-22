"""Phase 2 panel runner on synthetic prepared bundles (no network, no real data)."""

from __future__ import annotations

import shutil
from copy import deepcopy
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from trader import prepare
from trader.backtest.costs import Costs
from trader.data.calendar import sessions
from trader.data.prices import adjusted_from_raw
from trader.data.rates import fred_cache_path, write_rate
from trader.data.store import cache_path, write_bars
from trader.panel import runner
from trader.panel.bundle import BundleError, load_bundle
from trader.panel.portfolio import Market, run_portfolio
from trader.panel.signals import Rebalance, annual_refits, build_panel, select, selections
from trader.panel.spec import Phase2Spec
from trader.prereg import load_prereg

START = date(2013, 1, 2)
FIRST_OOS = date(2015, 1, 2)
CUT = date(2016, 12, 1)
END = date(2017, 3, 1)
GRID = sessions(pd.Timestamp(START), pd.Timestamp(CUT) - pd.Timedelta(days=1))
DEV_END = GRID[-22].date()
N_SECURITIES = 30
TOP_K = 8
SPLIT_DAY = pd.Timestamp("2015-06-15")
DELIST_AFTER = pd.Timestamp("2015-09-15")


def _prereg():
    baseline = load_prereg()
    raw = deepcopy(baseline.raw)
    raw["data"].update(window=[START, END], first_oos_decision=FIRST_OOS, dev_oos_end=DEV_END)
    raw["holdout"].update(start=CUT, end=END)
    raw["portfolio"]["top_k"] = TOP_K
    return replace(baseline, raw=raw)


def _frame(index, seed, *, level=100.0, drift=0.0003):
    rng = np.random.default_rng(seed)
    close = level * np.exp(np.cumsum(rng.normal(drift, 0.015, len(index))))
    open_ = close * np.exp(rng.normal(0, 0.004, len(index)))
    frame = pd.DataFrame(
        {
            "raw_open": open_,
            "raw_high": np.maximum(open_, close) * 1.004,
            "raw_low": np.minimum(open_, close) * 0.996,
            "raw_close": close,
            "dividend": 0.0,
            "split": 1.0,
        },
        index=index,
    )
    return frame


def _bars(raw):
    adjusted = adjusted_from_raw(raw)
    out = adjusted.assign(volume=2_000_000.0)
    for column in raw.columns:
        out[column] = raw[column]
    return out


def _sid(k):
    return f"sec-{k:02d}"


def _sym(k):
    return f"TS{chr(65 + k // 10)}{chr(65 + k % 10)}"


def _write_inputs(root):
    index = sessions(pd.Timestamp(START), pd.Timestamp(CUT) + pd.Timedelta(days=10))
    cache = root / "raw"
    members, symbols = [], []
    for k in range(N_SECURITIES):
        raw = _frame(index, k, drift=0.0001 * (k % 7))
        end = None
        if k == 1:  # 2-for-1 split and quarterly dividends, executed on raw prices
            raw.loc[raw.index >= SPLIT_DAY, ["raw_open", "raw_high", "raw_low", "raw_close"]] /= 2
            raw.loc[SPLIT_DAY, "split"] = 2.0
            for day in raw.index[60::63]:
                raw.loc[day, "dividend"] = 0.4
        if k == 2:  # delisted: bars stop, membership ends the next session
            raw = raw.loc[raw.index <= DELIST_AFTER]
            end = index[index > DELIST_AFTER][0].date()
        if k == 3:  # below the locked $5 price filter
            raw[["raw_open", "raw_high", "raw_low", "raw_close"]] *= 0.01
        bars = _bars(raw)
        write_bars(
            cache_path(cache, "yahoo", _sym(k)), bars, _sym(k), "yahoo", requested_start=index[0]
        )
        row = {
            "security_id": _sid(k),
            "start": START.isoformat(),
            "end": end.isoformat() if end else None,
        }
        members.append(row)
        symbols.append({**row, "symbol": _sym(k)})
    spy = _bars(_frame(index, 101))
    write_bars(cache_path(cache, "yahoo", "SPY"), spy, "SPY", "yahoo", requested_start=index[0])
    vix = _frame(index, 102, level=18.0, drift=0.0)
    vix = pd.DataFrame(
        {
            "open": vix["raw_open"],
            "high": vix["raw_high"],
            "low": vix["raw_low"],
            "close": vix["raw_close"],
            "volume": 0.0,
        },
        index=index,
    )
    write_bars(cache_path(cache, "yahoo", "^VIX"), vix, "^VIX", "yahoo", requested_start=index[0])
    write_rate(fred_cache_path(cache), pd.Series(4.0, index=index, name="DTB3"), "fred")
    provenance = {
        "source": "synthetic fixture",
        "version": "1",
        "coverage_start": START.isoformat(),
        "coverage_end": CUT.isoformat(),
    }
    manifest = {
        "schema_version": 1,
        "membership": {**provenance, "intervals": members},
        "yahoo_symbols": {**provenance, "intervals": symbols},
    }
    path = root / "universe.json"
    import json

    path.write_text(json.dumps(manifest))
    return path, cache


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    import trader.preflight as preflight

    prereg = _prereg()
    root = tmp_path_factory.mktemp("phase2-panel")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(preflight, "load_prereg", lambda: prereg)
        universe, cache = _write_inputs(root)
        report = prepare.prepare_phase2(universe, cache, root / "bundle", "synthetic Yahoo v1")
    assert report["status"] == "prepared", report["blockers"]
    spec = Phase2Spec.from_prereg(prereg)
    run = runner.run_phase2_panel(root / "bundle", spec, n_random=19)
    return {"bundle": root / "bundle", "spec": spec, "run": run}


def test_spec_reads_every_locked_value():
    spec = Phase2Spec.from_prereg()
    assert (spec.top_k, spec.rebalance_every, spec.horizon, spec.embargo) == (50, 20, 20, 21)
    assert spec.weight == pytest.approx(0.02) == spec.weight_at_entry
    assert (spec.min_history, spec.min_price, spec.min_dollar_volume) == (252, 5.0, 10_000_000)
    assert spec.delisting_haircut == 0.30
    assert spec.commission_bps + spec.slippage_bps == 10
    assert (spec.n_random, spec.random_seed, spec.random_p_max) == (1000, 20261207, 0.05)
    assert spec.cut == date(2025, 12, 4) and spec.dev_oos_end == date(2025, 11, 3)
    assert len(spec.stock_features) == 14 and len(spec.market_features) == 4


def test_config_hash_tracks_spec_values_not_lock_fields(tmp_path):
    import yaml

    spec = Phase2Spec.from_prereg()
    assert spec.config_hash() == Phase2Spec.from_prereg().config_hash()
    assert replace(spec, top_k=40).config_hash() != spec.config_hash()
    raw = yaml.safe_load(load_prereg().path.read_text())
    raw["candidate"]["config_hash"] = raw["candidate"]["code_hash"] = "TBD_AT_LOCK"
    p = tmp_path / "phase2.yaml"
    p.write_text(yaml.safe_dump(raw))
    assert Phase2Spec.from_prereg(load_prereg(p)).config_hash() == spec.config_hash()


def test_spec_refuses_unimplemented_mechanics():
    pre = load_prereg()
    raw = deepcopy(pre.raw)
    raw["missing_sessions"]["entry"] = "skip"
    with pytest.raises(ValueError, match="missing_sessions.entry"):
        Phase2Spec.from_prereg(replace(pre, raw=raw))


def test_end_to_end_bundle_report_is_exploratory_and_comparable(world):
    run, spec = world["run"], world["spec"]
    rep = run.report
    assert rep["registered"] is False and "not a registered trial" in rep["status"]
    assert rep["oos_start"] == FIRST_OOS.isoformat()
    assert pd.Timestamp(rep["oos_end"]) < pd.Timestamp(CUT)
    assert rep["execution_prices"] == "raw" and rep["min_names_held"] == TOP_K
    assert rep["oos_spy_available"] is True and rep["oos_rsp_available"] is False
    assert np.isfinite(rep["oos_strat_sharpe"]) and np.isfinite(rep["excess_vs_spy"])
    assert rep["random_draws"] == 19 and 0 < rep["random_p_value"] <= 1
    assert rep["dsr_headline"] == "all_trials" and rep["n_trials_all"] >= 33
    assert set(rep["gate_preview"]) >= {"beats_spy", "random_p_below_max"}
    # SPY runs on exactly the candidate's sessions, through the same ledger and cash.
    data = load_bundle(world["bundle"], spec)
    costs = Costs(spec.commission_bps, spec.slippage_bps)
    spy = runner.benchmark(
        data.context["SPY"], run.base.equity.index, costs, run.base.cash_returns, spec.initial_cash
    )
    assert spy is not None and spy.equity.index.equals(run.base.equity.index)
    assert rep["oos_spy_total_return"] == pytest.approx(spy.total_return)
    # The sub-$5 name is never eligible; the delisted name is never scored after its bars end.
    assert all(_sid(3) not in rb.pool for rb in run.rebalances)
    assert all(
        _sid(2) not in rb.pool
        for rb in run.rebalances
        if run.panel.sessions[rb.decision_pos] > DELIST_AFTER
    )
    # Equal-weight top K every 20 sessions, entries one session after the decision.
    gaps = {
        b.decision_pos - a.decision_pos
        for a, b in zip(run.rebalances, run.rebalances[1:], strict=False)
    }
    assert gaps == {20}
    assert all(
        len(rb.names) == TOP_K and rb.exec_pos == rb.decision_pos + 1 for rb in run.rebalances
    )
    assert {d["reason"] for d in run.base.fills.to_dict("records")} >= {"entry", "exit"}


def test_annual_expanding_refits_are_purged_and_embargoed(world):
    run, spec = world["run"], world["spec"]
    refits = run.signals.refits
    assert [r["year"] for r in refits] == [2015, 2016]
    for r in refits:
        assert r["max_train_pos"] < r["refit_pos"] - spec.embargo
        assert r["max_label_end"] < r["refit_pos"]
        assert r["train_first"] == refits[0]["train_first"]
    assert refits[1]["train_rows"] > refits[0]["train_rows"]
    years = {run.panel.sessions[p].year for p in run.signals.scores}
    assert years == {2015, 2016}


def test_future_bars_cannot_change_a_decision(world):
    spec, run = world["spec"], world["run"]
    decision = run.rebalances[14].decision_pos  # a 2016 decision: second refit
    data = load_bundle(world["bundle"], spec)
    rng = np.random.default_rng(7)
    later = data.sessions[decision + 1]
    prices = ["open", "high", "low", "close", "raw_open", "raw_high", "raw_low", "raw_close"]
    for bars in [*data.bars.values(), *data.context.values()]:
        future = bars.index >= later
        scale = rng.uniform(0.5, 1.5, future.sum())
        for column in prices:
            if column in bars:
                bars.loc[future, column] = bars.loc[future, column].to_numpy() * scale
        bars.loc[future, "volume"] = bars.loc[future, "volume"].to_numpy() * 3
    panel = build_panel(data, spec)
    pd.testing.assert_frame_equal(
        panel.on(decision)[list(spec.features)], run.panel.on(decision)[list(spec.features)]
    )
    decisions = [rb.decision_pos for rb in run.rebalances]
    signals = annual_refits(panel, decisions, spec)
    pd.testing.assert_series_equal(signals.scores[decision], run.signals.scores[decision])
    new = {rb.decision_pos: rb.names for rb in selections(panel, signals, spec)}
    assert new[decision] == next(rb.names for rb in run.rebalances if rb.decision_pos == decision)


def test_bundle_with_an_altered_file_is_refused(world, tmp_path):
    copy = tmp_path / "bundle"
    shutil.copytree(world["bundle"], copy)
    target = cache_path(copy / "raw", "yahoo", _sym(5))
    target.write_bytes(target.read_bytes() + b"\0")
    with pytest.raises(BundleError, match="checksum"):
        load_bundle(copy, world["spec"])


def test_non_tradable_pick_is_replaced_by_the_next_ranked_eligible_name():
    scores = pd.Series({"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.6, "e": 0.5})
    tradable = pd.Series({"a": True, "b": False, "c": True, "d": True, "e": True})
    assert select(scores, tradable, 3) == (("a", "c", "d"), ("b",))
    # ties break on the security id, so selection is deterministic
    assert select(pd.Series({"z": 1.0, "y": 1.0}), pd.Series({"z": True, "y": True}), 1)[0] == (
        "y",
    )


# --------------------------------------------------------------------------- ledger


def _market(n=8, k=2, **overrides):
    idx = pd.DatetimeIndex(GRID[:n])
    arrays = {
        "open_": np.full((n, k), 100.0),
        "close": np.full((n, k), 100.0),
        "dividend": np.zeros((n, k)),
        "split": np.ones((n, k)),
        "tradable": np.ones((n, k), dtype=bool),
    }
    arrays.update(overrides)
    return Market.build(idx, tuple(f"s{j}" for j in range(k)), **arrays)


def _cash(market, end, rate=0.0):
    return pd.Series(rate, index=market.sessions[: end + 1])


def test_costs_and_dtb3_cash_accrual_on_equal_weight_entries():
    market = _market()
    rate = 0.0002
    res = run_portfolio(
        market,
        [Rebalance(0, 1, ("s0", "s1"))],
        3,
        Costs(5, 5),
        _cash(market, 3, rate),
        top_k=2,
        initial_cash=1000.0,
    )
    expected = 1000.0 * (1 + rate) * (0.9995**2) / (1.0005**2)
    assert res.equity.iloc[-1] == pytest.approx(expected)
    assert res.entries_filled == 2 and res.exits_filled == 2
    # Idle cash accrues before entry; after exit, cash accrues again.
    res2 = run_portfolio(
        market,
        [Rebalance(0, 1, ("s0", "s1"))],
        3,
        Costs(0, 0),
        _cash(market, 3, rate),
        top_k=4,
        initial_cash=1000.0,
    )
    half = 1000.0 * (1 + rate) / 2
    assert res2.equity.iloc[-1] == pytest.approx(half + half * (1 + rate) ** 2)


def test_raw_execution_handles_splits_and_reinvested_dividends():
    n = 8
    open_ = np.full((n, 1), 100.0)
    close = np.full((n, 1), 100.0)
    open_[3:], close[3:] = 50.0, 50.0  # 2-for-1 on session 3
    open_[5:], close[5:] = 49.0, 49.0  # $1 dividend ex session 5
    split = np.ones((n, 1))
    split[3] = 2.0
    div = np.zeros((n, 1))
    div[5] = 1.0
    market = _market(n, 1, open_=open_, close=close, split=split, dividend=div)
    res = run_portfolio(
        market,
        [Rebalance(0, 1, ("s0",))],
        7,
        Costs(0, 0),
        _cash(market, 7),
        top_k=1,
        initial_cash=1000.0,
    )
    eq = res.equity.to_numpy()
    assert eq[2] == pytest.approx(1000.0) and eq[3] == pytest.approx(1000.0)
    assert eq[5] == pytest.approx(1000.0 * 50 / 49 * 49 / 50)
    assert res.dividends_received == pytest.approx(20.0)  # 20 post-split shares x $1


def test_delisted_position_takes_the_locked_stress_haircut():
    n = 8
    trad = np.ones((n, 2), dtype=bool)
    trad[3:, 1] = False  # s1's bars end on session 2
    market = _market(n, 2, tradable=trad)
    args = ([Rebalance(0, 1, ("s0", "s1"))], 6, Costs(0, 0), _cash(market, 6))
    base = run_portfolio(market, *args, top_k=2, initial_cash=1000.0)
    stressed = run_portfolio(market, *args, top_k=2, initial_cash=1000.0, delisting_haircut=0.30)
    assert base.equity.iloc[-1] == pytest.approx(1000.0)
    assert stressed.equity.iloc[-1] == pytest.approx(500.0 + 500.0 * 0.70)
    assert base.delisted == stressed.delisted == 1
    assert any(e["event"] == "delisted" for e in stressed.events)


def test_dropped_name_without_a_bar_exits_at_its_next_open():
    n = 10
    trad = np.ones((n, 3), dtype=bool)
    trad[4:6, 1] = False  # s1 dropped at the session-4 rebalance but has no bar until 6
    market = _market(n, 3, tradable=trad)
    plan = [Rebalance(0, 1, ("s0", "s1")), Rebalance(3, 4, ("s0", "s2"))]
    res = run_portfolio(
        market, plan, 8, Costs(0, 0), _cash(market, 8), top_k=2, initial_cash=1000.0
    )
    carried = res.fills[res.fills["reason"] == "exit_carried"]
    assert list(carried["security_id"]) == ["s1"]
    assert carried["date"].iloc[0] == market.sessions[6]
    assert any(e["event"] == "exit_carried" for e in res.events)
    assert res.equity.iloc[-1] == pytest.approx(1000.0)


@pytest.mark.parametrize(
    "args",
    [["evaluate", "--phase2"], ["holdout"], ["holdout", "--force"], ["train", "--include-holdout"]],
)
def test_registered_scoring_and_holdout_stay_locked(args):
    from trader import cli

    assert cli.main(args) == 2
