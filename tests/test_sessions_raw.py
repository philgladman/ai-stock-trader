"""Sessions as rows, the missing-session policy, availability cutoffs, raw prices (offline)."""

from __future__ import annotations

from datetime import date, time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trader.backtest.costs import Costs
from trader.backtest.engine import run_backtest
from trader.backtest.ledger import (
    apply_session_policy,
    buy_and_hold_plan,
    execution_prices,
    plan_from_signals,
    run_ledger,
)
from trader.config import Config, DataConfig, LabelConfig
from trader.data.availability import available_at, same_session
from trader.data.calendar import session_rows, sessions
from trader.data.prices import RAW_COLUMNS, adjusted_from_raw, from_yahoo, reconcile
from trader.data.store import cache_path, load_bars_report, read_bars, validate_bars, write_bars
from trader.dataset import make_dataset
from trader.features.build import build_features
from trader.labels import forward_return, label_ends, make_labels

from .conftest import make_bars

T = pd.Timestamp
NO_COST = Costs(0, 0)
FIXTURE = Path(__file__).parent / "fixtures" / "offline_eval" / "raw" / "yahoo" / "1d"


def week_bars(drop: list[str] | None = None) -> pd.DataFrame:
    """Two weeks of NYSE bars (2026-11-02 .. 2026-11-13) with some sessions removed."""
    idx = sessions(T("2026-11-02"), T("2026-11-13"))
    px = np.arange(100.0, 100.0 + len(idx))
    b = pd.DataFrame(
        {"open": px, "high": px + 1, "low": px - 1, "close": px + 0.5, "volume": 1e6}, index=idx
    )
    return b.drop(index=[T(d) for d in drop or []])


def with_raw_quotes(bars: pd.DataFrame) -> pd.DataFrame:
    return bars.assign(
        raw_open=bars["open"],
        raw_high=bars["high"],
        raw_low=bars["low"],
        raw_close=bars["close"],
        dividend=0.0,
        split=1.0,
    )


# --------------------------------------------------------------------------- R3: sessions


def test_missing_session_is_kept_as_a_non_tradable_row():
    rows = session_rows(week_bars(drop=["2026-11-06"]))  # Friday
    assert T("2026-11-06") in rows.index and len(rows) == 10
    assert not rows.loc["2026-11-06", "tradable"] and rows["tradable"].sum() == 9
    assert np.isnan(rows.loc["2026-11-06", "open"])  # no forward fill


def test_missing_friday_gives_an_explicit_skip_not_a_monday_entry():
    rows = session_rows(week_bars(drop=["2026-11-06"]))
    sig = pd.Series(0.0, index=rows.index)
    sig.loc["2026-11-05"] = 1  # Thursday BUY; Friday has no bar
    events: list[dict] = []
    plan = plan_from_signals(sig, 5, "time", rows["tradable"].to_numpy(), events)
    assert plan == []  # not silently shifted to Monday
    assert events == [
        {"date": "2026-11-06", "event": "entry_skipped", "detail": "no bar on the entry session"}
    ]
    res = run_ledger(rows, plan, NO_COST)
    assert res.total_return == 0.0 and len(res.trades) == 0


@pytest.mark.parametrize("raw_gap", [False, True])
def test_horizon_counts_sessions_and_a_missing_exit_is_carried(raw_gap):
    gap = T("2026-11-06")
    bars = week_bars()
    if raw_gap:
        bars = with_raw_quotes(bars)
        bars.loc[gap, "raw_close"] = np.nan
    else:
        bars = bars.drop(index=gap)
    rows = session_rows(bars)
    trad = rows["tradable"].to_numpy()
    sig = pd.Series(0.0, index=rows.index)
    sig.loc["2026-11-02"] = 1  # Monday BUY -> Tuesday entry
    plan = plan_from_signals(sig, 3, "time", trad)
    # 3 sessions after Tue 11-03 is Fri 11-06 (counted although it has no bar)
    events: list[dict] = []
    plan = plan_from_signals(sig, 3, "time", trad, events)
    entry, exit_ = plan[0]
    assert rows.index[entry] == T("2026-11-03")
    assert rows.index[exit_] == T("2026-11-09")  # carried to Monday's open
    assert events[0]["event"] == "exit_carried" and events[0]["date"] == "2026-11-06"
    # without the gap the same hold exits on Friday: horizon is sessions, not bars
    full = session_rows(week_bars())
    p2 = plan_from_signals(sig.reindex(full.index).fillna(0), 3, "time")
    assert full.index[p2[0][1]] == T("2026-11-06")
    res = run_ledger(rows, plan, NO_COST)
    assert res.basis == ("raw" if raw_gap else "adjusted")
    assert res.trades.iloc[0]["exit_date"] == T("2026-11-09")
    assert not np.isnan(res.equity).any()  # marked at the last close on the gap


@pytest.mark.parametrize("raw_gap", [False, True])
def test_labels_follow_the_policy_and_extend_the_purge_span(raw_gap):
    gap = T("2026-11-06")
    bars = week_bars()
    if raw_gap:
        bars = with_raw_quotes(bars)
        bars.loc[gap, "raw_open"] = np.nan
    else:
        bars = bars.drop(index=gap)
    rows = session_rows(bars)
    cfg = LabelConfig(horizon=3, buy_threshold=0.01, sell_threshold=-0.01)
    y = make_labels(rows, cfg)
    if raw_gap:  # the label API must enforce eligibility without a precomputed flag, too
        pd.testing.assert_series_equal(make_labels(bars, cfg), y)
    pos = {d: i for i, d in enumerate(rows.index)}
    assert np.isnan(y.loc["2026-11-05"])  # entry session (Fri) has no bar: skipped
    assert np.isnan(y.loc["2026-11-06"])  # no bar on the decision session
    fwd = forward_return(rows["open"], 3, rows["tradable"].to_numpy())
    # decision Mon 11-02: entry Tue 11-03, exit due Fri 11-06 -> carried to Mon 11-09
    assert fwd.loc["2026-11-02"] == pytest.approx(rows.loc["2026-11-09", "open"] / 101.0 - 1)
    ends = label_ends(rows, cfg)
    assert ends[pos[T("2026-11-02")]] == pos[T("2026-11-09")]


def test_model_rows_without_a_bar_never_trade(universe):
    bars = dict(universe)
    gap = bars["AAA"].index[600]
    bars["AAA"] = bars["AAA"].drop(index=gap)
    ds = make_dataset("AAA", bars, Config(), {"spy": "SPY", "vix": "^VIX"})
    assert gap in ds.X.index and not ds.tradable[ds.X.index.get_loc(gap)]
    assert ds.X.loc[gap, ["ret_5d", "ret_20d"]].isna().all()  # no bar: no own features
    assert np.isnan(ds.y.loc[gap])  # no decision, no label, never trained on


def test_random_plans_follow_the_same_policy():
    trad = np.array([True, True, False, True, True, False, True, True])
    events: list[dict] = []
    out = apply_session_policy([(2, 4), (4, 5), (6, None)], trad, events)
    # (2,4) enters on a gap: skipped; (4,5) exits on a gap: carried to 6; (6,None)
    # would then overlap the carried exit: skipped
    assert out == [(4, 6)]
    assert [e["event"] for e in events] == ["entry_skipped", "exit_carried", "entry_skipped"]
    assert buy_and_hold_plan(8, np.array([True, False, True] + [True] * 5)) == [(2, None)]


# --------------------------------------------------------------------------- R4: availability


def test_per_source_availability_cutoffs():
    assert available_at("^VIX") == time(16, 15) and same_session("^VIX")  # final 4:15 PM
    assert not same_session("^VIX", decision_time=time(16, 10))
    assert same_session("SPY") and same_session("AAPL") and same_session("^IRX")
    assert not same_session("CL=F") and not same_session("DX-Y.NYB")  # 5:00 PM
    assert not same_session("^SOMETHING")  # unknown: not assumed available


def test_delayed_context_inputs_are_excluded(universe):
    target = universe["AAA"]
    ctx = {"dxy": universe["SPY"]}
    t = target.index[400]
    lagged = build_features(target, ctx, ["dxy_1d_pct_change"], same_day={"dxy": False})
    same = build_features(target, ctx, ["dxy_1d_pct_change"], same_day={"dxy": True})
    prev = target.index[399]
    # a delayed source feeds the decision at t with its value dated t-1
    assert lagged.loc[t].iloc[0] == pytest.approx(same.loc[prev].iloc[0])
    shocked = {"dxy": universe["SPY"].copy()}
    shocked["dxy"].loc[t, "close"] *= 1.5  # the value dated t changes ...
    after = build_features(target, shocked, ["dxy_1d_pct_change"], same_day={"dxy": False})
    assert after.loc[t].iloc[0] == lagged.loc[t].iloc[0]  # ... and is not used at t


def test_dataset_lags_sources_that_are_final_after_the_decision(universe):
    bars = dict(universe)
    bars["DX-Y.NYB"] = universe["SPY"]
    cfg = Config(features={"context": {"dxy": "DX-Y.NYB"}, "columns": ["dxy_1d_pct_change"]})
    ds = make_dataset("AAA", bars, cfg, {"dxy": "DX-Y.NYB"})
    ret = universe["SPY"]["close"].pct_change()
    t = ds.X.index[300]
    prev = universe["SPY"].index[universe["SPY"].index.get_loc(t) - 1]
    assert ds.X.loc[t, "dxy_1d_pct_change"] == pytest.approx(ret.loc[prev])


# --------------------------------------------------------------------------- R4: raw prices


def raw_fixture() -> pd.DataFrame:
    """Raw bars with a 4-for-1 split and two dividends; adjusted columns Yahoo-style."""
    b = make_bars(n=120, seed=7)
    b = b.rename(columns={c: f"raw_{c}" for c in ["open", "high", "low", "close"]})
    split_day = b.index[60]
    b.loc[b.index >= split_day, ["raw_open", "raw_high", "raw_low", "raw_close"]] /= 4
    b["split"] = 1.0
    b.loc[split_day, "split"] = 4.0
    b["dividend"] = 0.0
    b.loc[b.index[30], "dividend"] = 0.80  # before the split, per pre-split share
    b.loc[b.index[90], "dividend"] = 0.25
    adj = adjusted_from_raw(b)
    for c in ["open", "high", "low", "close"]:
        b[c] = adj[c]
    return b


def test_split_and_dividend_fixture_reconciles_raw_and_adjusted():
    b = raw_fixture()
    assert reconcile(b) < 1e-12
    # Yahoo's view of the same history: split-adjusted Close, Adj Close, actions
    factor = pd.Series(np.where(b.index < b.index[60], 4.0, 1.0), index=b.index)
    yahoo = pd.DataFrame(
        {
            "open": b["raw_open"] / factor,
            "high": b["raw_high"] / factor,
            "low": b["raw_low"] / factor,
            "close": b["raw_close"] / factor,
            "adj close": b["close"],
            "volume": b["volume"],
            "dividends": b["dividend"] / factor,
            "stock splits": b["split"].where(b["split"] != 1.0, 0.0),
        }
    )
    back = from_yahoo(yahoo)
    pd.testing.assert_frame_equal(back[RAW_COLUMNS], b[RAW_COLUMNS], check_names=False)
    pd.testing.assert_series_equal(back["close"], b["close"], check_names=False)
    # executing on raw prices with the actions earns what the adjusted series says
    raw_bh = run_ledger(b, [(1, None)], NO_COST)
    adj_bh = run_ledger(b.drop(columns=RAW_COLUMNS), [(1, None)], NO_COST)
    assert raw_bh.basis == "raw" and adj_bh.basis == "adjusted"
    assert raw_bh.total_return == pytest.approx(adj_bh.total_return, abs=1e-4)
    assert raw_bh.dividends_received > 0
    r_raw, r_adj = raw_bh.equity.pct_change(), adj_bh.equity.pct_change()
    split_day = b.index[60]
    # no -75% jump on the split day (small gap: the earlier dividend is held as cash)
    assert r_raw.loc[split_day] == pytest.approx(r_adj.loc[split_day], abs=1e-3)


def test_execution_prices_are_raw_and_features_adjusted():
    b = raw_fixture()
    px = execution_prices(b)
    assert px.basis == "raw" and px.opens[5] == b["raw_open"].iloc[5]
    assert px.splits[60] == 4.0 and px.dividends[30] == 0.80


@pytest.mark.parametrize("bad_quote", [np.nan, 0.0, np.inf])
def test_one_bad_raw_quote_skips_the_entry_without_adjusted_fallback(bad_quote):
    bars = with_raw_quotes(week_bars())
    signal_day, entry_day = bars.index[:2]
    bars.loc[entry_day, "raw_open"] = bad_quote
    px = execution_prices(bars)
    assert px.basis == "raw"
    assert px.tradable[:3] == [True, False, True]
    assert not session_rows(bars).loc[entry_day, "tradable"]

    signal = pd.Series(0.0, index=bars.index)
    signal.loc[signal_day] = 1
    result = run_backtest(signal, bars, horizon=3, costs=NO_COST)
    assert result.trades.empty and result.total_return == 0.0
    with pytest.raises(ValueError, match="session without a bar"):
        run_ledger(bars, [(1, 4)], NO_COST)


def test_partial_raw_schema_fails_explicitly_and_legacy_frames_still_run():
    bars = with_raw_quotes(week_bars())
    partial = bars.drop(columns="dividend")
    with pytest.raises(ValueError, match="raw"):
        execution_prices(partial)
    with pytest.raises(ValueError, match="raw"):
        validate_bars(partial)
    assert run_ledger(bars.drop(columns=RAW_COLUMNS), [(1, 2)], NO_COST).basis == "adjusted"


@pytest.mark.parametrize("raw_gap", [False, True])
def test_actions_survive_price_gaps_and_the_ledger_marks_them_without_a_fill(raw_gap):
    bars = week_bars()
    prices = ["open", "high", "low", "close"]
    raw_prices = [f"raw_{column}" for column in prices]
    split_day, dividend_day = bars.index[4:6]
    for column in prices:
        bars[column] = 50.0
        bars[f"raw_{column}"] = np.where(bars.index < split_day, 100.0, 50.0)
    bars["split"] = 1.0
    bars["dividend"] = 0.0
    bars.loc[split_day, "split"] = 2.0
    bars.loc[dividend_day, "dividend"] = 1.25
    gap_columns = raw_prices if raw_gap else prices + raw_prices
    bars.loc[[split_day, dividend_day], gap_columns] = np.nan

    rows = session_rows(validate_bars(bars))
    assert not rows.loc[split_day, "tradable"] and not rows.loc[dividend_day, "tradable"]
    assert rows.loc[split_day, "split"] == 2.0
    assert rows.loc[dividend_day, "dividend"] == 1.25
    assert rows.loc[[split_day, dividend_day], gap_columns].isna().all().all()

    result = run_ledger(rows, [(1, 6)], NO_COST)
    assert result.basis == "raw"
    assert result.equity.loc[split_day] == pytest.approx(10_000.0)
    # The dividend becomes cash and reduces the stale per-share mark by the same amount.
    assert result.equity.loc[dividend_day] == pytest.approx(10_000.0)
    assert result.dividends_received == pytest.approx(250.0)
    assert result.trades.iloc[0]["exit_date"] == rows.index[6]
    assert result.trades.iloc[0]["return"] == pytest.approx(0.025)

    terminal = run_ledger(rows.loc[:dividend_day], [(1, None)], NO_COST)
    assert terminal.entries_filled == 1 and terminal.exits_filled == 0
    assert terminal.terminal_shares == pytest.approx(200.0)
    assert terminal.traded_notional == pytest.approx(10_000.0)
    assert terminal.equity.iloc[-1] == pytest.approx(10_000.0)
    assert terminal.dividends_received == pytest.approx(250.0)
    assert any(event["event"] == "terminal_unresolved" for event in terminal.events)


def test_yahoo_actions_only_rows_make_it_to_the_bar_cache(tmp_path, monkeypatch):
    import yfinance

    from trader.data.yahoo import download_bars

    raw = week_bars()
    raw["adj close"] = raw["close"]
    raw["stock splits"] = 0.0
    raw["dividends"] = 0.0
    action, empty = raw.index[4:6]
    raw.loc[[action, empty], ["open", "close", "high", "low", "adj close"]] = np.nan
    raw.loc[action, ["stock splits", "dividends"]] = [2.0, 1.5]
    monkeypatch.setattr(yfinance, "download", lambda *args, **kwargs: raw)
    cfg = DataConfig(cache_dir=tmp_path / "raw", snapshot_dir=tmp_path / "snap", period="max")

    def fetch(tickers, start, end):
        return download_bars(tickers, period=cfg.period, start=start, end=end)

    frames, _ = load_bars_report(
        ["AAA"], cfg, now=T("2026-11-13 18:00", tz="America/New_York"), fetch=fetch
    )
    path = cache_path(cfg.cache_dir, "yahoo", "AAA")
    pd.testing.assert_frame_equal(frames["AAA"], read_bars(path).bars)
    assert frames["AAA"].loc[action, "split"] == 2.0
    assert frames["AAA"].loc[action, "dividend"] == 1.5
    assert np.isnan(frames["AAA"].loc[action, "raw_open"])
    assert empty not in frames["AAA"].index


def test_offline_fixture_carries_reconciled_raw_prices():
    for t in ("AAA", "SPY", "_VIX"):
        bf = read_bars(FIXTURE / f"{t}.parquet")
        assert bf.meta["raw_prices"] and reconcile(bf.bars) < 1e-9
    aaa = read_bars(FIXTURE / "AAA.parquet").bars
    assert (aaa["split"] != 1).sum() == 1 and (aaa["dividend"] > 0).sum() > 10


def test_legacy_cache_without_raw_prices_is_refreshed_online(tmp_path):
    cfg = DataConfig(
        cache_dir=tmp_path / "raw", snapshot_dir=tmp_path / "snap", start=date(2026, 6, 1)
    )
    old = make_bars(n=140, start="2026-06-01")
    path = cache_path(cfg.cache_dir, "yahoo", "AAA")
    write_bars(path, old, "AAA", "yahoo", requested_start=date(2026, 6, 1))
    # simulate a file written before raw prices existed
    import json

    import pyarrow.parquet as pq

    table = pq.read_table(path)
    meta = json.loads(table.schema.metadata[b"trader"])
    meta.pop("raw_prices")
    pq.write_table(table.replace_schema_metadata({b"trader": json.dumps(meta).encode()}), path)
    now = T(old.index[-1]) + pd.Timedelta(hours=20)
    fresh = raw_fixture()
    fresh.index = old.index[: len(fresh)]
    calls = []

    def fetch(tickers, start, end):
        calls.append(start)
        return {"AAA": fresh}

    bars, report = load_bars_report(
        ["AAA"], cfg, now=now.tz_localize("America/New_York"), fetch=fetch
    )
    assert report.status == {"AAA": "full"} and calls == [date(2026, 6, 1)]
    assert set(RAW_COLUMNS) <= set(bars["AAA"].columns)
    _, offline = load_bars_report(
        ["AAA"], cfg, offline=True, now=now.tz_localize("America/New_York")
    )
    assert offline.status["AAA"] in ("cache", "stale")


def test_refresh_upgrades_explicit_adjusted_only_cache_without_mixing_price_bases(tmp_path):
    start = date(2026, 6, 1)
    cfg = DataConfig(cache_dir=tmp_path / "raw", snapshot_dir=tmp_path / "snap", start=start)
    adjusted = make_bars(n=140, start=start.isoformat())
    old = adjusted.iloc[:-7]
    path = cache_path(cfg.cache_dir, "yahoo", "AAA")
    assert write_bars(path, old, "AAA", "yahoo", requested_start=start)["raw_prices"] is False

    fresh = with_raw_quotes(adjusted)
    split_day = fresh.index[40]
    fresh.loc[split_day, "split"] = 2.0
    cols = ["raw_open", "raw_high", "raw_low", "raw_close"]
    fresh.loc[fresh.index < split_day, cols] *= 2.0
    calls = []

    def fetch(tickers, start, end):
        calls.append(start)
        return {"AAA": fresh.loc[(fresh.index >= T(start)) & (fresh.index < T(end))]}

    now = fresh.index[-1].tz_localize("America/New_York") + pd.Timedelta(hours=20)
    bars, report = load_bars_report(["AAA"], cfg, now=now, fetch=fetch)
    assert report.status == {"AAA": "full"} and calls[-1] == start
    assert read_bars(path).meta["raw_prices"] is True
    pd.testing.assert_frame_equal(bars["AAA"], validate_bars(fresh), check_freq=False)
    pd.testing.assert_frame_equal(read_bars(path).bars, bars["AAA"], check_freq=False)


def test_alpaca_iex_bars_use_their_own_cache_alias(tmp_path):
    assert cache_path(tmp_path, "alpaca", "AAPL").parts[-3] == "alpaca_iex"
    assert cache_path(tmp_path, "yahoo", "AAPL").parts[-3] == "yahoo"
