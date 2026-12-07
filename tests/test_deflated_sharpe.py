from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from trader.backtest.metrics import (
    deflated_sharpe,
    expected_max_sharpe,
    probabilistic_sharpe,
)


def test_psr_matches_closed_form_for_normal_returns():
    sr, n = 0.1, 253
    assert probabilistic_sharpe(sr, n, 0.0, 3.0) == pytest.approx(
        norm.cdf(sr * np.sqrt(n - 1) / np.sqrt(1 + 0.5 * sr**2))
    )
    assert probabilistic_sharpe(0.0, n) == pytest.approx(0.5)


def test_psr_penalises_negative_skew_and_fat_tails():
    base = probabilistic_sharpe(0.08, 500, 0.0, 3.0)
    assert probabilistic_sharpe(0.08, 500, -1.0, 3.0) < base
    assert probabilistic_sharpe(0.08, 500, 0.0, 10.0) < base
    assert probabilistic_sharpe(0.08, 2000, 0.0, 3.0) > base  # more data, more confidence


def test_expected_max_sharpe_matches_monte_carlo():
    rng = np.random.default_rng(0)
    for n_trials, var in [(10, 0.01), (100, 0.0025), (1000, 0.0004)]:
        draws = rng.normal(0, np.sqrt(var), size=(20_000, n_trials)).max(axis=1)
        assert expected_max_sharpe(n_trials, var) == pytest.approx(draws.mean(), rel=0.05)


def test_single_trial_has_no_deflation():
    assert expected_max_sharpe(1, 0.01) == 0.0
    r = np.random.default_rng(1).normal(0.001, 0.01, 750)
    d = deflated_sharpe(r, n_trials=1, var_sr=0.01)
    assert d["dsr"] == pytest.approx(d["psr"])


def test_dsr_decreases_with_more_trials():
    r = np.random.default_rng(2).normal(0.0008, 0.01, 1000)
    vals = [deflated_sharpe(r, n, var_sr=0.0025)["dsr"] for n in (1, 5, 50, 500)]
    assert all(a > b for a, b in zip(vals, vals[1:], strict=False))
    assert 0 <= vals[-1] <= 1


def test_strong_real_edge_survives_deflation_and_noise_does_not():
    rng = np.random.default_rng(3)
    strong = rng.normal(0.003, 0.01, 2500)  # per-day SR ~0.3 (annual ~4.8)
    noise = rng.normal(0.0, 0.01, 2500)
    assert deflated_sharpe(strong, 100, 0.0025)["dsr"] > 0.99
    assert deflated_sharpe(noise, 100, 0.0025)["dsr"] < 0.5


def test_degenerate_series():
    assert np.isnan(deflated_sharpe(np.zeros(100), 10, 0.01)["dsr"])
    assert np.isnan(deflated_sharpe(np.array([0.01, 0.02]), 10, 0.01)["dsr"])
