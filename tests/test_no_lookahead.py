"""Features at t must depend only on bars dated <= t, and not on the download start."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trader.features.build import build_features
from trader.features.technical import technical_features

CTX = {"spy": "SPY", "vix": "^VIX", "oil": "CL=F"}
CHECK_POINTS = [300, 450, 600, 899]


def _features(universe, end=None, start=None):
    sl = slice(start, end)
    target = universe["AAA"].loc[sl]
    ctx = {a: universe[t].loc[sl] for a, t in CTX.items()}
    return build_features(target, ctx, columns=None)


@pytest.mark.parametrize("pos", CHECK_POINTS)
def test_features_at_t_ignore_future_bars(universe, pos):
    full = _features(universe)
    t = full.index[pos]
    truncated = _features(universe, end=t)
    pd.testing.assert_series_equal(full.loc[t], truncated.loc[t], check_names=False)


def test_perturbing_future_does_not_change_past_features(universe):
    base = _features(universe)
    t = base.index[500]
    shocked = {k: v.copy() for k, v in universe.items()}
    for k in shocked:
        after = shocked[k].index > t
        shocked[k].loc[after, ["open", "high", "low", "close"]] *= 3.0
        shocked[k].loc[after, "volume"] *= 10
    moved = _features(shocked)
    pd.testing.assert_frame_equal(base.loc[:t], moved.loc[:t])


def test_features_do_not_depend_on_download_start(universe):
    """Catches cumulative features (the old cumulative vwap_ratio / obv) whose value
    depends on how much history was downloaded. EWM-based ones converge quickly."""
    full = _features(universe)
    late = _features(universe, start=universe["AAA"].index[150])
    common = late.index[400:]
    np.testing.assert_allclose(
        full.loc[common].to_numpy(), late.loc[common].to_numpy(), rtol=1e-6, atol=1e-6
    )


def test_cumulative_vwap_would_fail_start_invariance(bars):
    """Meta-test: the old cumulative VWAP is exactly what the test above rejects."""

    def cumulative_vwap_ratio(b):
        tp = (b.high + b.low + b.close) / 3
        return b.close / ((tp * b.volume).cumsum() / b.volume.cumsum())

    full, late = cumulative_vwap_ratio(bars), cumulative_vwap_ratio(bars.iloc[150:])
    common = late.index[400:]
    assert not np.allclose(full.loc[common], late.loc[common], rtol=1e-6)


def test_leaky_feature_is_detected_by_truncation_check(bars):
    """Meta-test: a feature that peeks one bar ahead fails the truncation check."""

    def leaky(b):
        return b.close.shift(-1) / b.close

    t = bars.index[400]
    assert leaky(bars).loc[t] != leaky(bars.loc[:t]).loc[t]  # NaN != value


def test_technical_features_have_no_future_shift(bars):
    f = technical_features(bars)
    # Changing only the last bar may change only the last row.
    b2 = bars.copy()
    b2.iloc[-1, :4] *= 1.5
    f2 = technical_features(b2)
    pd.testing.assert_frame_equal(f.iloc[:-1], f2.iloc[:-1])


def test_unknown_feature_fails_loudly(universe):
    with pytest.raises(KeyError):
        build_features(universe["AAA"], {}, columns=["vix_zscore"])


def test_context_alignment_only_forward_fills(universe):
    ctx = {"oil": universe["CL=F"]}
    f = build_features(universe["AAA"], ctx, columns=["oil_1d_pct_change"], max_ffill=5)
    missing_days = universe["AAA"].index.difference(universe["CL=F"].index)
    d = missing_days[50]
    prev = universe["CL=F"].index[universe["CL=F"].index < d][-1]
    native = universe["CL=F"]["close"].pct_change()
    assert f.loc[d, "oil_1d_pct_change"] == pytest.approx(native.loc[prev])
