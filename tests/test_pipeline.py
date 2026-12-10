"""End-to-end smoke test on synthetic data (no network)."""

from __future__ import annotations

import json

import pytest

from trader.config import Config
from trader.dataset import make_dataset
from trader.evaluate import evaluate_config, score_holdout, train_and_save, walk_forward
from trader.holdout_guard import FrozenCandidateRequiredError

COLUMNS = [
    "ret_5d",
    "rsi_14",
    "vwap_ratio_20",
    "spy_20d_pct_change",
    "vix_zscore",
    "oil_5d_pct_change",
]
CONTEXT = {"spy": "SPY", "vix": "^VIX", "oil": "CL=F"}


@pytest.fixture
def cfg(tmp_path):
    return Config(
        tickers=["AAA"],
        labels={"horizon": 10},
        cv={"n_splits": 3, "holdout_bars": 120},
        backtest={"n_random": 5},
        features={"context": CONTEXT, "columns": COLUMNS},
        artifacts_dir=tmp_path,
        tracking={"enabled": False},  # covered in test_tracking.py
    )


def test_walk_forward_end_to_end(universe, cfg, cash):
    ds = make_dataset("AAA", universe, cfg, CONTEXT)
    res = walk_forward(ds, cfg, universe["SPY"], cash)
    s = res["summary"]
    assert s["folds"] == 3
    for f in res["folds"]:
        assert f["gap_bars"] >= cfg.embargo
        assert "excess_vs_bh" in f and "excess_vs_bench" in f
    for k in ("excess_vs_bh", "excess_vs_bench", "excess_vs_cash", "random_p_value"):
        assert k in s
    assert s["random_draws"] == 5 and 0 < s["random_p_value"] <= 1
    assert s["cash_source"] == "fixture:DTB3" and s["oos_cash_total_return"] > 0
    assert s["oos_sessions"] == sum(f["n_test"] for f in res["folds"])
    assert "locked" in s["holdout_period"]


@pytest.mark.parametrize("force", [False, True])
def test_holdout_library_scoring_is_refused_without_a_claim(cfg, force, tmp_path):
    with pytest.raises(FrozenCandidateRequiredError, match="frozen Phase 2 candidate runner"):
        score_holdout({}, cfg, force=force)
    assert list(tmp_path.iterdir()) == []


def test_dtb3_config_requires_a_cash_series(universe, cfg):
    with pytest.raises(ValueError, match="cash"):
        evaluate_config(cfg, universe, CONTEXT)


def test_train_writes_model_card(universe, cfg):
    ds = make_dataset("AAA", universe, cfg, CONTEXT)
    out = train_and_save(ds, cfg)
    card = json.loads((out / "model_card.json").read_text())
    assert card["features"] == COLUMNS and card["approved"] is False
    assert card["train_period"][1] < str(ds.X.index[-cfg.cv.holdout_bars].date())
