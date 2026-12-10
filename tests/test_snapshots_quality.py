"""Range-checked cache, batched downloads, immutable snapshots, bar quality (offline)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from trader.config import Config, DataConfig
from trader.data.calendar import sessions
from trader.data.quality import RATE_TICKERS, clean_bars, flag_bars, last_closed_session
from trader.data.snapshots import load_snapshot, object_path, record_snapshot, snapshot_hash
from trader.data.store import (
    DownloadError,
    RangeMismatchError,
    cache_path,
    fetch_batched,
    load_bars,
    load_bars_report,
    read_bars,
    validate_bars,
    write_bars,
)
from trader.dataset import make_dataset
from trader.evaluate import model_id

from .conftest import make_bars

T = pd.Timestamp
ET = "America/New_York"
NOW = T("2026-12-08 18:00", tz=ET)  # Tuesday evening: 2026-12-08 is closed


def frame(start: str, end: str, seed: int = 0, scale: float = 1.0) -> pd.DataFrame:
    idx = sessions(T(start), T(end))
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))) * scale
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1_000, 9_000, len(idx)).astype(float),
        },
        index=idx,
    )


def cfg_for(tmp_path, **kw) -> DataConfig:
    return DataConfig(cache_dir=tmp_path / "raw", snapshot_dir=tmp_path / "snap", **kw)


def seed_cache(cfg: DataConfig, ticker: str, bars: pd.DataFrame, **kw) -> None:
    kw.setdefault("downloaded_at", NOW.to_pydatetime())
    write_bars(cache_path(cfg.cache_dir, "yahoo", ticker), bars, ticker, "yahoo", **kw)


class FakeFetch:
    """Stands in for the vendor: serves slices of ``data``, records calls."""

    def __init__(self, data: dict[str, pd.DataFrame], fail: dict[str, int] | None = None):
        self.data, self.fail, self.calls = data, dict(fail or {}), []

    def __call__(self, tickers, start, end):
        self.calls.append((list(tickers), start, end))
        for t in tickers:
            if self.fail.get(t, 0) > 0:
                self.fail[t] -= 1
                raise ConnectionError(f"rate limited ({t})")
        out = {}
        for t in tickers:
            if t in self.data:
                df = self.data[t]
                lo = T(start) if start is not None else df.index[0]
                out[t] = df.loc[(df.index >= lo) & (df.index < T(end))]
        return out


# --------------------------------------------------------------------------- range


def test_offline_range_mismatch_fails(tmp_path):
    cfg = cfg_for(tmp_path, start=date(2026, 1, 2))
    seed_cache(cfg, "AAA", frame("2026-06-01", "2026-12-08"), requested_start=date(2026, 6, 1))
    with pytest.raises(RangeMismatchError, match="AAA: cache starts 2026-06-01"):
        load_bars(["AAA"], cfg, offline=True, now=NOW)
    # an explicit end the cache does not reach is a mismatch too
    cfg2 = cfg_for(tmp_path, start=date(2026, 6, 1), end=date(2026, 12, 8))
    seed_cache(cfg2, "BBB", frame("2026-06-01", "2026-12-01"), requested_start=date(2026, 6, 1))
    with pytest.raises(RangeMismatchError, match="BBB: cache ends 2026-12-01"):
        load_bars(["BBB"], cfg2, offline=True, now=NOW)


def test_offline_covered_range_served_and_trimmed(tmp_path):
    cfg = cfg_for(tmp_path, start=date(2026, 7, 1), end=date(2026, 11, 30))
    seed_cache(cfg, "AAA", frame("2026-06-01", "2026-12-08"), requested_start=date(2026, 6, 1))
    bars, report = load_bars_report(["AAA"], cfg, offline=True, now=NOW)
    assert report.status == {"AAA": "cache"}
    assert bars["AAA"].index[0] >= T("2026-07-01") and bars["AAA"].index[-1] <= T("2026-11-30")


@pytest.mark.parametrize("missing", ["2026-11-02", "2026-12-02"])
def test_wide_offline_cache_still_needs_priced_bars_at_explicit_endpoints(tmp_path, missing):
    cfg = cfg_for(tmp_path, start=date(2026, 11, 2), end=date(2026, 12, 2))
    bars = frame("2026-10-01", "2026-12-08").drop(index=T(missing))
    seed_cache(cfg, "AAA", bars, requested_start=date(2026, 10, 1))

    with pytest.raises(RangeMismatchError, match="AAA"):
        load_bars(["AAA"], cfg, offline=True, now=NOW)


def test_offline_stale_period_cache_warns_but_serves(tmp_path):
    cfg = cfg_for(tmp_path, period="3mo")
    seed_cache(cfg, "AAA", frame("2026-06-01", "2026-12-01"), requested_start=date(2026, 6, 1))
    bars, report = load_bars_report(["AAA"], cfg, offline=True, now=NOW)
    assert report.status == {"AAA": "stale"} and "2026-12-01" in report.warnings[0]
    assert bars["AAA"].index[-1] == T("2026-12-01")


def test_end_only_download_anchors_period_to_the_explicit_end(tmp_path):
    cfg = cfg_for(tmp_path, period="1mo", end=date(2026, 12, 2))
    fetch = FakeFetch({"AAA": frame("2026-09-01", "2026-12-08")})
    bars, report = load_bars_report(["AAA"], cfg, now=NOW, fetch=fetch)

    assert fetch.calls == [(["AAA"], date(2026, 11, 2), date(2026, 12, 3))]
    assert report.status == {"AAA": "full"}
    pd.testing.assert_index_equal(
        bars["AAA"].index, sessions(T("2026-11-02"), T("2026-12-02")), check_freq=False
    )


@pytest.mark.parametrize("existing_cache", [False, True])
def test_research_fetch_is_bounded_and_does_not_write_the_shared_cache(tmp_path, existing_cache):
    cfg = cfg_for(tmp_path, start=date(2026, 10, 1))
    cut = T("2026-11-20")
    full = frame("2026-10-01", "2026-12-08")
    path = cache_path(cfg.cache_dir, "yahoo", "AAA")
    before = None
    if existing_cache:
        seed_cache(cfg, "AAA", full.loc[:"2026-11-17"], requested_start=date(2026, 10, 1))
        before = path.read_bytes()
    calls = []

    def fetch(tickers, start, end):
        calls.append((tickers, end))
        # A provider which returns additional rows must not bring protected dates in.
        return {"AAA": full.loc[T(start) :] if start is not None else full}

    bars, _ = load_bars_report(["AAA"], cfg, now=NOW, fetch=fetch, cut_before=cut)

    assert calls and all(call == (["AAA"], cut.date()) for call in calls)
    pd.testing.assert_frame_equal(bars["AAA"], validate_bars(full.loc[full.index < cut]))
    if before is None:
        assert not path.exists()
    else:
        assert path.read_bytes() == before


@pytest.mark.parametrize("index_name", ["date", None])
def test_research_cache_filters_before_bar_checks_and_leaves_file_intact(
    tmp_path, monkeypatch, index_name
):
    import pyarrow.parquet as pq

    import trader.data.store as store

    cfg = cfg_for(tmp_path, start=date(2026, 10, 1))
    cut = T("2026-11-20")
    full = frame("2026-10-01", "2026-12-08").rename_axis(index_name)
    seed_cache(cfg, "AAA", full, requested_start=date(2026, 10, 1))
    path = cache_path(cfg.cache_dir, "yahoo", "AAA")
    before = path.read_bytes()
    checked = []
    predicates = []
    read_table = pq.read_table

    def check_predicate(source, **kwargs):
        predicates.append(kwargs.get("filters"))
        return read_table(source, **kwargs)

    def checked_clean(frame, *args, **kwargs):
        assert (frame.index < cut).all()
        checked.append(frame)
        return clean_bars(frame, *args, **kwargs)

    monkeypatch.setattr(pq, "read_table", check_predicate)
    monkeypatch.setattr(store, "clean_bars", checked_clean)
    bars, _ = load_bars_report(["AAA"], cfg, offline=True, now=NOW, cut_before=cut)

    assert checked
    assert predicates == [[(index_name or "__index_level_0__", "<", cut.to_pydatetime())]]
    pd.testing.assert_frame_equal(bars["AAA"], validate_bars(full.loc[full.index < cut]))
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("first", "last"),
    [("2026-11-05", "2026-12-02"), ("2026-11-02", "2026-11-30")],
)
def test_download_does_not_accept_partial_explicit_range(tmp_path, first, last):
    cfg = cfg_for(tmp_path, start=date(2026, 11, 2), end=date(2026, 12, 2))
    fetch = FakeFetch({"AAA": frame(first, last)})

    with pytest.raises(DownloadError, match="AAA"):
        load_bars(["AAA"], cfg, now=NOW, fetch=fetch)

    assert not cache_path(cfg.cache_dir, "yahoo", "AAA").exists()


@pytest.mark.parametrize("start", [None, date(2026, 11, 2)])
def test_failed_explicit_end_update_refuses_old_cached_bars(tmp_path, start):
    cfg = cfg_for(tmp_path, start=start, period="1mo", end=date(2026, 12, 2))
    old = frame("2026-11-02", "2026-11-30")
    seed_cache(cfg, "AAA", old, requested_start=date(2026, 11, 2))
    fetch = FakeFetch({}, fail={"AAA": 99})

    with pytest.raises(DownloadError, match="AAA"):
        load_bars(["AAA"], cfg, now=NOW, fetch=fetch, sleep=lambda _: None)

    path = cache_path(cfg.cache_dir, "yahoo", "AAA")
    pd.testing.assert_frame_equal(read_bars(path).bars, old, check_freq=False)


def test_cache_hit_needs_no_download(tmp_path):
    cfg = cfg_for(tmp_path, start=date(2026, 6, 1))
    seed_cache(cfg, "AAA", frame("2026-06-01", "2026-12-08"), requested_start=date(2026, 6, 1))
    fetch = FakeFetch({})
    _, report = load_bars_report(["AAA"], cfg, now=NOW, fetch=fetch)
    assert report.status == {"AAA": "cache"} and fetch.calls == []


# --------------------------------------------------------------------------- download


def test_incremental_update_appends_new_sessions(tmp_path):
    full = frame("2026-06-01", "2026-12-08", seed=1)
    cfg = cfg_for(tmp_path, start=date(2026, 6, 1))
    seed_cache(cfg, "AAA", full.loc[:"2026-12-01"], requested_start=date(2026, 6, 1))
    fetch = FakeFetch({"AAA": full})
    bars, report = load_bars_report(["AAA"], cfg, now=NOW, fetch=fetch)
    assert report.status == {"AAA": "incremental"}
    (called, since, end) = fetch.calls[0]
    assert called == ["AAA"] and since > date(2026, 11, 1) and end == date(2026, 12, 9)
    pd.testing.assert_frame_equal(bars["AAA"], validate_bars(full), check_freq=False)
    assert read_bars(cache_path(cfg.cache_dir, "yahoo", "AAA")).meta["last_date"] == "2026-12-08"


def test_incremental_overlap_mismatch_redownloads_in_full(tmp_path):
    old = frame("2026-06-01", "2026-12-01", seed=1)
    readjusted = frame("2026-06-01", "2026-12-08", seed=1, scale=0.98)  # dividend re-adjust
    cfg = cfg_for(tmp_path, start=date(2026, 6, 1))
    seed_cache(cfg, "AAA", old, requested_start=date(2026, 6, 1))
    fetch = FakeFetch({"AAA": readjusted})
    bars, report = load_bars_report(["AAA"], cfg, now=NOW, fetch=fetch)
    assert report.status == {"AAA": "full"} and len(fetch.calls) == 2
    assert fetch.calls[1][1] == date(2026, 6, 1)  # second call starts over
    pd.testing.assert_frame_equal(bars["AAA"], validate_bars(readjusted), check_freq=False)


def test_batches_retry_with_backoff_and_report_per_ticker(tmp_path):
    data = {t: frame("2026-06-01", "2026-12-08", seed=i) for i, t in enumerate("ABCDE")}
    fetch = FakeFetch(data, fail={"A": 2})  # first two calls raise, then succeed
    waits: list[float] = []
    frames, failures = fetch_batched(
        ["A", "B", "C", "D", "E", "ZZZ"],
        lambda b: fetch(b, date(2026, 6, 1), date(2026, 12, 9)),
        batch_size=4,
        sleep=waits.append,
    )
    assert waits == [2.0, 4.0]  # exponential backoff
    assert sorted(frames) == list("ABCDE") and failures == {"ZZZ": "no data returned"}
    assert [len(c[0]) for c in fetch.calls] == [4, 4, 4, 2]  # batches of 4


def test_one_bad_ticker_does_not_abort_the_others(tmp_path):
    cfg = cfg_for(tmp_path, start=date(2026, 6, 1))
    data = {"AAA": frame("2026-06-01", "2026-12-08"), "BBB": frame("2026-06-01", "2026-12-08")}
    fetch = FakeFetch(data, fail={"BAD": 99})
    with pytest.raises(DownloadError) as err:
        load_bars(["AAA", "BAD", "BBB"], cfg, now=NOW, fetch=fetch, sleep=lambda s: None)
    assert err.value.failures == {"BAD": "ConnectionError"}
    for t in ("AAA", "BBB"):  # the good tickers were still cached
        assert cache_path(cfg.cache_dir, "yahoo", t).exists()


def test_one_malformed_raw_schema_does_not_block_a_valid_sibling_cache(tmp_path):
    cfg = cfg_for(tmp_path, start=date(2026, 6, 1))
    good = frame("2026-06-01", "2026-12-08")
    bad = good.assign(raw_open=good["open"])
    fetch = FakeFetch({"AAA": good, "BAD": bad})

    with pytest.raises(DownloadError) as err:
        load_bars(["AAA", "BAD"], cfg, now=NOW, fetch=fetch)

    assert set(err.value.failures) == {"BAD"}
    assert cache_path(cfg.cache_dir, "yahoo", "AAA").exists()
    assert not cache_path(cfg.cache_dir, "yahoo", "BAD").exists()


def test_failed_update_falls_back_to_stale_cache_unless_refresh(tmp_path):
    cfg = cfg_for(tmp_path, start=date(2026, 6, 1))
    seed_cache(cfg, "AAA", frame("2026-06-01", "2026-12-01"), requested_start=date(2026, 6, 1))
    fetch = FakeFetch({}, fail={"AAA": 99})
    bars, report = load_bars_report(["AAA"], cfg, now=NOW, fetch=fetch, sleep=lambda s: None)
    assert report.status == {"AAA": "stale"} and "AAA" in report.failures
    with pytest.raises(DownloadError):
        load_bars(["AAA"], cfg, refresh=True, now=NOW, fetch=fetch, sleep=lambda s: None)


# --------------------------------------------------------------------------- snapshots


def test_refresh_keeps_the_old_snapshot_readable(tmp_path):
    cfg = cfg_for(tmp_path, start=date(2026, 6, 1))
    v1 = frame("2026-06-01", "2026-12-08", seed=3)
    load_bars(["AAA"], cfg, refresh=True, now=NOW, fetch=FakeFetch({"AAA": v1}))
    bars1 = load_bars(["AAA"], cfg, offline=True, now=NOW)
    snap1 = record_snapshot(bars1, cfg.snapshot_dir, "evaluate")
    assert snap1 == snapshot_hash(bars1)  # ids unchanged from earlier versions

    v2 = v1 * 0.97  # vendor re-adjusted the whole history
    load_bars(["AAA"], cfg, refresh=True, now=NOW, fetch=FakeFetch({"AAA": v2}))
    bars2 = load_bars(["AAA"], cfg, offline=True, now=NOW)
    assert snapshot_hash(bars2) != snap1

    restored = load_snapshot(snap1, cfg.snapshot_dir)
    pd.testing.assert_frame_equal(restored["AAA"], bars1["AAA"])
    objects = sorted(p.name for p in (cfg.snapshot_dir / "objects").iterdir())
    assert len(objects) == 2  # both versions kept, content-addressed
    # recording again never rewrites an object or a manifest
    obj = object_path(cfg.snapshot_dir, objects[0].removesuffix(".parquet"))
    mtime = obj.stat().st_mtime_ns
    assert record_snapshot(bars1, cfg.snapshot_dir, "evaluate") == snap1
    assert obj.stat().st_mtime_ns == mtime


def test_snapshot_manifest_lists_every_input(tmp_path):
    frames = {"AAA": make_bars(n=40), "SPY": make_bars(n=40, seed=1), "__cash__": make_bars(n=40)}
    sid = record_snapshot(frames, tmp_path, "evaluate", extra={"cut_before": "2025-12-04"})
    from trader.data.snapshots import read_manifest

    m = read_manifest(sid, tmp_path)
    assert set(m["inputs"]) == {"AAA", "SPY", "__cash__"} and m["cut_before"] == "2025-12-04"


def test_model_id_covers_context_inputs_but_experiment_hash_ignores_storage_paths(universe):
    cfg = Config()
    context = {"spy": "SPY", "vix": "^VIX"}
    ds = make_dataset("AAA", universe, cfg, context)
    assert set(ds.input_hashes) == {"AAA", "SPY", "^VIX"}
    base = model_id(ds, cfg, code="c0")
    shocked = dict(universe)
    shocked["^VIX"] = universe["^VIX"] * 1.001  # only a context series changed
    assert model_id(make_dataset("AAA", shocked, cfg, context), cfg, code="c0") != base
    assert model_id(ds, cfg, code="c1") != base  # code is part of the id
    moved = Config(data={"cache_dir": "elsewhere", "snapshot_dir": "also/elsewhere"})
    assert moved.experiment_hash() == cfg.experiment_hash()


# --------------------------------------------------------------------------- quality


def test_bad_bars_are_dropped_or_flagged():
    b = frame("2020-03-02", "2020-06-30")
    b.loc["2020-04-20", ["open", "low", "close"]] = -37.63  # CL=F, 2020-04-20
    b.loc["2020-05-05", "high"] = b.loc["2020-05-05", "close"] * 0.9  # high below close
    b.loc["2020-05-12", ["open", "high", "low", "close"]] *= 1.8  # +80% jump
    b.loc["2020-06-01":"2020-06-05", "volume"] = 12345.0  # feed repeating a value
    clean, q = clean_bars(validate_bars(b), "CL=F")
    assert T("2020-04-20") not in clean.index
    assert q.dropped["non_positive"] == ["2020-04-20"]
    assert "2020-05-05" in q.flagged["ohlc_inconsistent"]
    assert "2020-05-12" in q.flagged["jump"]
    assert q.flagged["stale_volume"] == [f"2020-06-0{d}" for d in range(1, 6)]
    assert clean_bars(clean, "CL=F")[1].dropped == {}  # idempotent


def test_rate_series_keep_non_positive_values_as_flags():
    assert "^IRX" in RATE_TICKERS
    b = frame("2020-03-02", "2020-04-30") * 0.01
    b.loc["2020-03-31", ["open", "high", "low", "close"]] = -0.01
    clean, q = clean_bars(validate_bars(b), "^IRX")
    assert len(clean) == len(b) and q.flagged["non_positive_rate"] == ["2020-03-31"]
    assert flag_bars(clean, "^IRX").get("jump") is None  # yields are not prices


def test_partial_bar_fixture_is_dropped(tmp_path):
    b = frame("2026-11-02", "2026-12-04")
    sunday = b.iloc[[-1]].set_axis([T("2026-12-06")])  # the CL=F/DX-Y.NYB Sunday print
    intraday = b.iloc[[-1]].set_axis([T("2026-12-07")])  # Monday, downloaded at 14:00 ET
    raw = pd.concat([b, sunday, intraday])
    as_of = T("2026-12-07 14:00", tz=ET)
    assert last_closed_session(as_of) == T("2026-12-04")
    assert last_closed_session(T("2026-12-07 16:45", tz=ET)) == T("2026-12-07")
    clean, q = clean_bars(validate_bars(raw), "CL=F", as_of)
    assert q.dropped["weekend"] == ["2026-12-06"] and q.dropped["unclosed"] == ["2026-12-07"]
    assert clean.index[-1] == T("2026-12-04")
    # a legacy cache file holding the partial bar is cleaned on read, using downloaded_at
    cfg = cfg_for(tmp_path, start=date(2026, 11, 2))
    seed_cache(
        cfg, "CL=F", validate_bars(raw), requested_start=date(2026, 11, 2),
        downloaded_at=as_of.tz_convert("UTC").to_pydatetime(),
    )  # fmt: skip
    got = load_bars(["CL=F"], cfg, offline=True, now=T("2026-12-07 15:00", tz=ET))
    assert got["CL=F"].index[-1] == T("2026-12-04")
