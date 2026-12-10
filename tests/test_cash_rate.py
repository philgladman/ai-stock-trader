"""T-bill cash rate (FRED DTB3) from fixtures: no network."""

from __future__ import annotations

import io
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd
import pytest

import trader.data.rates as rates
from tests.conftest import nyse_sessions
from trader.data.rates import (
    CashRate,
    cash_returns,
    crosscheck,
    discount_to_bey,
    load_cash_rate,
    parse_fred_csv,
    read_rate,
    write_rate,
)

FRED_CSV = """observation_date,DTB3
2024-01-02,5.20
2024-01-03,5.21
2024-01-04,
2024-01-05,5.19
2024-01-08,5.18
"""


def test_discount_to_bond_equivalent_yield():
    # 91-day bill at a 5.00% discount: price 0.987361, BEY 365 * d / (360 - 91 d).
    assert discount_to_bey(5.0) == pytest.approx(0.0513434, rel=1e-6)
    assert discount_to_bey(0.0) == 0.0
    assert discount_to_bey(4.0) > 0.04  # BEY is always above the discount rate


def test_parse_fred_csv_handles_missing_values():
    s = parse_fred_csv(FRED_CSV)
    assert s.name == "DTB3" and len(s) == 5
    assert np.isnan(s.loc["2024-01-04"]) and s.loc["2024-01-08"] == 5.18
    old = parse_fred_csv(FRED_CSV.replace("2024-01-04,\n", "2024-01-04,.\n"))  # older FRED format
    assert np.isnan(old.loc["2024-01-04"])


def test_cash_returns_are_lagged_one_session_and_accrue_calendar_days():
    idx = nyse_sessions("2024-01-02", 6)  # Jan 2,3,4,5,8,9
    rate = pd.Series([2.0, 2.0, 8.0, 8.0, 8.0, 8.0], index=idx)  # jump on Jan 4
    r = cash_returns(rate, idx)
    bey2, bey8 = discount_to_bey(2.0), discount_to_bey(8.0)
    assert r.iloc[0] == 0.0
    assert r.loc["2024-01-03"] == pytest.approx(bey2 / 365)
    # Period (Jan 3, Jan 4] still earns the Jan 3 rate: the jump is not used early.
    assert r.loc["2024-01-04"] == pytest.approx(bey2 / 365)
    assert r.loc["2024-01-05"] == pytest.approx(bey8 / 365)
    # Friday -> Monday earns three calendar days.
    assert r.loc["2024-01-08"] == pytest.approx(3 * bey8 / 365)


def test_bond_market_holiday_reuses_last_rate():
    idx = nyse_sessions("2024-01-02", 5)
    rate = parse_fred_csv(FRED_CSV)  # Jan 4 missing
    r = cash_returns(rate, idx)
    assert r.loc["2024-01-05"] == pytest.approx(discount_to_bey(5.21) / 365)  # Jan 4 <- Jan 3


@pytest.mark.parametrize("obs", [0, 2])
def test_cash_returns_reject_stale_or_not_yet_published_rates(obs):
    idx = nyse_sessions("2024-01-02", 5)
    rate = pd.Series(5.0, index=idx[[obs]])
    with pytest.raises(ValueError, match="cash"):
        cash_returns(rate, idx, max_ffill=1)


def test_cash_staleness_counts_sessions_before_the_window():
    idx = nyse_sessions("2024-01-02", 5)
    observations = pd.Series(5.0, index=idx[1:])
    stale = pd.concat([pd.Series(2.0, index=[pd.Timestamp("2023-12-28")]), observations])
    with pytest.raises(ValueError, match="cash"):
        cash_returns(stale, idx, max_ffill=1)

    recent = pd.concat([pd.Series(2.0, index=[pd.Timestamp("2023-12-29")]), observations])
    assert cash_returns(recent, idx, max_ffill=1).iloc[1] == pytest.approx(
        discount_to_bey(2.0) / 365
    )


def test_cash_returns_do_not_require_a_rate_after_the_last_relevant_observation():
    idx = nyse_sessions("2024-01-02", 5)
    rate = pd.Series(5.0, index=idx[:-1])
    returns = cash_returns(rate, idx, max_ffill=0)
    assert returns.iloc[0] == 0.0
    assert returns.iloc[-1] == pytest.approx(3 * discount_to_bey(5.0) / 365)


def test_cash_rate_does_not_invent_returns_for_missing_dates():
    idx = nyse_sessions("2024-01-02", 5)
    cash = CashRate(pd.Series(0.01, index=idx.delete(2)), "fixture:DTB3")
    with pytest.raises(ValueError, match="cash"):
        cash.on(idx)


def test_crosscheck_flags_gaps_over_tolerance():
    idx = nyse_sessions("2024-01-02", 4)
    a = pd.Series([5.00, 5.00, 5.00, 5.00], index=idx)
    b = pd.Series([5.05, 4.98, 5.20, 5.00], index=idx)
    c = crosscheck(a, b, idx, tolerance_bps=10)
    assert c["n_compared"] == 4 and c["n_over_tolerance"] == 1
    assert c["max_abs_diff_bps"] == pytest.approx(20.0)


def test_cache_roundtrip_and_offline_load(tmp_path):
    rate = parse_fred_csv(FRED_CSV)
    meta = write_rate(rates.fred_cache_path(tmp_path), rate, "fred")
    assert meta["last_date"] == "2024-01-08" and meta["source"] == "fred"
    back, m2 = read_rate(rates.fred_cache_path(tmp_path))
    pd.testing.assert_series_equal(back, rate, check_freq=False)
    assert m2["units"].startswith("percent")
    idx = nyse_sessions("2024-01-02", 5)
    cr = load_cash_rate(idx, tmp_path, offline=True)
    assert cr.source == "fred:DTB3" and len(cr.returns) == 5 and cr.returns.iloc[1] > 0


def test_research_rate_request_and_cached_observations_stop_before_cutoff(tmp_path, monkeypatch):
    cut = pd.Timestamp("2024-01-05")
    idx = nyse_sessions("2024-01-02", 3)
    path = rates.fred_cache_path(tmp_path)
    write_rate(path, parse_fred_csv(FRED_CSV), "fred")
    before = path.read_bytes()
    calls = []

    def fake_urlopen(url, timeout):
        calls.append(parse_qs(urlsplit(url).query))
        return io.BytesIO(FRED_CSV.encode())

    monkeypatch.setattr(rates.urllib.request, "urlopen", fake_urlopen)
    result = load_cash_rate(idx, tmp_path, cut_before=cut)
    assert calls and calls[0]["coed"] == ["2024-01-04"]
    assert result.source == "fred:DTB3"
    assert (result.returns.index < cut).all()

    cached, _ = read_rate(path, cut_before=cut)
    assert (cached.index < cut).all()
    pd.testing.assert_series_equal(
        load_cash_rate(idx, tmp_path, offline=True, cut_before=cut).returns, result.returns
    )
    assert path.read_bytes() == before


def test_fred_failure_uses_cache_then_irx(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("no network")

    monkeypatch.setattr(rates, "download_fred", boom)
    idx = nyse_sessions("2024-01-02", 5)
    irx = pd.Series(5.0, index=idx)
    cr = load_cash_rate(idx, tmp_path, irx=irx)  # no cache yet -> ^IRX fallback
    assert cr.source == "yahoo:^IRX"
    write_rate(rates.fred_cache_path(tmp_path), parse_fred_csv(FRED_CSV), "fred")
    cr = load_cash_rate(idx, tmp_path, irx=irx)  # cache wins over ^IRX
    assert cr.source == "fred:DTB3" and cr.crosscheck is not None
    with pytest.raises(FileNotFoundError):
        load_cash_rate(idx, tmp_path / "empty")


def test_incomplete_dtb3_uses_only_a_full_coverage_fallback(tmp_path):
    idx = nyse_sessions("2024-01-02", 5)
    write_rate(rates.fred_cache_path(tmp_path), pd.Series(5.0, index=idx[2:]), "fred")
    irx = pd.Series(4.0, index=idx[:-1])
    cash = load_cash_rate(idx, tmp_path, offline=True, irx=irx, max_ffill=0)
    assert cash.source == "yahoo:^IRX"
    assert cash.returns.iloc[-1] == pytest.approx(3 * discount_to_bey(4.0) / 365)

    with pytest.raises(ValueError, match="cash"):
        load_cash_rate(idx, tmp_path, offline=True, irx=irx.iloc[1:], max_ffill=0)
