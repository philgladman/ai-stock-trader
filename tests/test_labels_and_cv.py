from __future__ import annotations

import numpy as np
import pytest

from trader.config import Config, LabelConfig
from trader.cv import holdout_bounds, walk_forward_plan
from trader.labels import BUY, SELL, forward_return, label_end_positions, make_labels


def test_label_is_open_to_open_over_holding_period(bars):
    cfg = LabelConfig(horizon=5, buy_threshold=0.01, sell_threshold=-0.01)
    fwd = forward_return(bars["open"], 5)
    t = 100
    assert fwd.iloc[t] == pytest.approx(bars["open"].iloc[t + 6] / bars["open"].iloc[t + 1] - 1)
    y = make_labels(bars, cfg)
    assert y.iloc[-cfg.span :].isna().all()
    assert y.iloc[: -cfg.span].notna().all()
    assert set(y.dropna().unique()) <= {BUY, 0, SELL}


def test_label_end_matches_last_price_used(bars):
    cfg = LabelConfig(horizon=5)
    y = make_labels(bars, cfg)
    end = label_end_positions(len(bars), cfg)
    t = 200
    shocked = bars.copy()
    shocked.iloc[end[t] + 1 :, :4] *= 5  # prices after label_end must not matter
    assert make_labels(shocked, cfg).iloc[t] == y.iloc[t]
    shocked = bars.copy()
    shocked.iloc[end[t], 0] *= 5  # ...but the price at label_end must
    assert forward_return(shocked["open"], 5).iloc[t] != forward_return(bars["open"], 5).iloc[t]


def test_embargo_smaller_than_label_span_is_rejected():
    with pytest.raises(ValueError, match="embargo"):
        Config(labels={"horizon": 20}, cv={"embargo": 10})
    assert Config(labels={"horizon": 20}).embargo == 21


@pytest.mark.parametrize("horizon,holdout", [(5, 100), (20, 252), (20, 0)])
def test_walk_forward_is_purged_embargoed_and_never_touches_holdout(horizon, holdout):
    n = 2000
    cfg = LabelConfig(horizon=horizon)
    label_end = label_end_positions(n, cfg)
    has_label = label_end < n
    embargo = cfg.span
    plan = walk_forward_plan(n, label_end, has_label, 5, 0.6, embargo, holdout)
    dev_end, holdout_start = holdout_bounds(n, holdout, embargo)
    assert len(plan.folds) == 5
    prev_test_end = -1
    for f in plan.folds:
        test_start = f.test[0]
        assert f.train.max() < test_start
        assert test_start - f.train.max() >= embargo
        assert label_end[f.train].max() < test_start  # purge: no label sees test prices
        assert f.test[0] > prev_test_end  # folds are ordered and disjoint
        prev_test_end = f.test[-1]
        assert f.test.max() < dev_end
        if holdout:
            assert not np.intersect1d(f.train, plan.holdout).size
            assert not np.intersect1d(f.test, plan.holdout).size
            assert label_end[f.train].max() < holdout_start
    if holdout:
        assert plan.holdout[0] - prev_test_end > embargo
        assert len(plan.holdout) == holdout
