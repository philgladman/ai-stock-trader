"""NYSE calendar, point-in-time alignment and the Parquet cache (all offline)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trader.config import Config, DataConfig
from trader.data.calendar import align_to_calendar, conform_to_sessions, sessions
from trader.data.store import (
    cache_info,
    cache_path,
    load_bars,
    read_bars,
    snapshot_hash,
    write_bars,
)
from trader.dataset import make_dataset

from .conftest import make_bars

T = pd.Timestamp


def test_nyse_sessions_follow_the_real_exchange_calendar():
    s = sessions(T("2018-11-20"), T("2026-12-31"))
    for closed in ["2018-12-05", "2025-01-09", "2026-04-03", "2026-07-03", "2026-11-26"]:
        assert T(closed) not in s, closed  # Bush & Carter closures, Good Friday, holidays
    for open_ in ["2018-12-04", "2026-11-27", "2026-12-24"]:
        assert T(open_) in s, open_  # includes early-close sessions
    assert s.tz is None and (s == s.normalize()).all()


def test_conform_to_sessions_drops_non_session_bars():
    bars = make_bars(n=300, calendar="bdays")  # includes NYSE holidays
    out = conform_to_sessions(bars)
    assert out.index.isin(sessions(out.index[0], out.index[-1])).all()
    assert len(out) < len(bars)
    assert T("2015-04-03") in bars.index and T("2015-04-03") not in out.index  # Good Friday


def test_align_uses_latest_observation_at_or_before_each_session():
    cal = sessions(T("2015-01-02"), T("2015-03-31"))
    native = pd.Series(np.arange(len(cal), dtype=float), index=cal)
    sparse = native.iloc[::3]  # observed every third session
    out = align_to_calendar(sparse, cal, max_ffill=5)
    for c in cal:
        expected = sparse.loc[:c].iloc[-1]
        assert out.loc[c] == expected
        assert sparse.index[sparse.index <= c][-1] <= c  # never a later date


def test_align_never_reads_future_observations():
    cal = sessions(T("2015-01-02"), T("2015-06-30"))
    obs = pd.DataFrame({"x": np.random.default_rng(0).normal(size=len(cal))}, index=cal)
    base = align_to_calendar(obs, cal)
    t = cal[60]
    shocked = obs.copy()
    shocked.loc[shocked.index > t, "x"] += 1e6
    pd.testing.assert_frame_equal(base.loc[:t], align_to_calendar(shocked, cal).loc[:t])


def test_align_staleness_limit_in_sessions():
    cal = sessions(T("2015-01-02"), T("2015-02-27"))
    obs = pd.Series([1.0, 2.0], index=[cal[0], cal[10]])
    out = align_to_calendar(obs, cal, max_ffill=3)
    assert out.loc[cal[3]] == 1.0 and np.isnan(out.loc[cal[4]])  # 3 sessions old ok, 4 not
    assert out.loc[cal[10]] == 2.0 and out.loc[cal[13]] == 2.0 and np.isnan(out.loc[cal[14]])


def test_holiday_dated_observation_counts_for_the_next_session():
    # A futures print dated Good Friday 2015-04-03 is the latest info at Monday's close.
    cal = sessions(T("2015-03-30"), T("2015-04-10"))
    obs = pd.Series([1.0, 2.0], index=[T("2015-04-02"), T("2015-04-03")])
    out = align_to_calendar(obs, cal, max_ffill=0)
    assert out.loc[T("2015-04-02")] == 1.0
    assert np.isnan(out.loc[T("2015-04-06")])  # 1 session stale > max_ffill=0
    out1 = align_to_calendar(obs, cal, max_ffill=1)
    assert out1.loc[T("2015-04-06")] == 2.0


def test_parquet_cache_layout_and_metadata(tmp_path):
    bars = make_bars(n=50)
    cfg = DataConfig(cache_dir=tmp_path)
    path = cache_path(tmp_path, "yahoo", "^VIX")
    assert path == tmp_path / "yahoo" / "1d" / "_VIX.parquet"
    meta = write_bars(path, bars, "^VIX", "yahoo")
    back = read_bars(path)
    pd.testing.assert_frame_equal(back.bars, bars, check_freq=False, check_names=False)
    for key in ("source", "ticker", "interval", "downloaded_at", "content_hash", "rows"):
        assert key in back.meta
    assert back.meta == meta and back.meta["source"] == "yahoo" and back.meta["rows"] == 50
    assert cache_info(["^VIX"], cfg)[0]["path"] == str(path)
    loaded = load_bars(["^VIX"], cfg, offline=True)  # served from cache, no network
    assert len(loaded["^VIX"]) == 50
    with pytest.raises(FileNotFoundError):
        load_bars(["MISSING"], cfg, offline=True)


def test_snapshot_hash_tracks_content_not_order():
    a, b = make_bars(n=30, seed=1), make_bars(n=30, seed=2)
    h = snapshot_hash({"A": a, "B": b})
    assert h == snapshot_hash({"B": b, "A": a})
    b2 = b.copy()
    b2.iloc[5, 3] *= 1.0001  # a silently re-adjusted price
    assert snapshot_hash({"A": a, "B": b2}) != h


def test_dataset_rows_are_nyse_sessions(universe):
    bars = dict(universe)
    holiday_bar = bars["AAA"].iloc[[0]].copy()
    holiday_bar.index = pd.DatetimeIndex([T("2015-12-25")])
    bars["AAA"] = pd.concat([bars["AAA"], holiday_bar]).sort_index()
    cfg = Config(features={"context": {"oil": "CL=F"}, "columns": ["ret_5d", "oil_5d_pct_change"]})
    ds = make_dataset("AAA", bars, cfg, {"oil": "CL=F"})
    assert T("2015-12-25") not in ds.X.index
    assert ds.X.index.isin(sessions(ds.X.index[0], ds.X.index[-1])).all()
