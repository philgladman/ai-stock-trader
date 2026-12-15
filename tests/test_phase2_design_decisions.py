"""Phase 2 design decisions (dollar volume, rebalance reset, end-of-life labels).

Synthetic fixtures only. The rationale for each decision lives in the README's Phase 2
section; these tests pin the mechanics the decisions rely on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.test_phase2_runner import GRID, _cash, _market, world  # noqa: F401
from trader.backtest.costs import Costs
from trader.panel.bundle import load_bundle
from trader.panel.portfolio import run_portfolio
from trader.panel.signals import (
    LABEL,
    Rebalance,
    build_panel,
    median_traded_dollar_volume,
    training_mask,
)


def _volume_bars(n=40, split_at=20, ratio=4.0, dividend_factor=1.0, dollars=400e6):
    """Bars whose true traded dollars are constant while a split changes shares and price."""
    index = pd.DatetimeIndex(GRID[:n])
    raw_close = np.full(n, 400.0)
    raw_close[split_at:] = 400.0 / ratio
    # Real shares traded give `dollars` a day. The cache's volume is split-adjusted: every
    # day before the split is multiplied by the split ratio.
    shares = dollars / raw_close
    volume = shares.copy()
    volume[:split_at] *= ratio
    split = np.ones(n)
    split[split_at] = ratio
    return pd.DataFrame(
        {
            "raw_close": raw_close,
            "close": raw_close * dividend_factor,  # dividend-adjusted close
            "volume": volume,
            "split": split,
        },
        index=index,
    )


def test_dollar_volume_is_dollars_actually_traded_across_a_split():
    bars = _volume_bars()
    trad = np.ones(len(bars), dtype=bool)
    out = median_traded_dollar_volume(bars, trad, 5)
    assert np.isnan(out[:4]).all()
    assert out[4:] == pytest.approx(400e6)
    # raw close times the cache's split-adjusted volume would overstate older days 4x
    naive = (bars["raw_close"] * bars["volume"]).rolling(5).median().to_numpy()
    assert naive[10] == pytest.approx(4 * 400e6)


def test_dollar_volume_ignores_dividend_adjustment():
    bars = _volume_bars(dividend_factor=0.7, dollars=12e6)  # e.g. a large special dividend
    trad = np.ones(len(bars), dtype=bool)
    new = median_traded_dollar_volume(bars, trad, 10)
    old = (bars["close"] * bars["volume"]).rolling(10).median().to_numpy()
    threshold = 10e6  # the locked liquidity floor
    assert new[-1] == pytest.approx(12e6) and new[-1] >= threshold
    assert old[-1] == pytest.approx(8.4e6) and old[-1] < threshold


def test_dollar_volume_window_counts_only_priced_bars_and_keeps_alignment():
    bars = _volume_bars(dollars=50e6)
    trad = np.ones(len(bars), dtype=bool)
    trad[[8, 9, 10]] = False
    bars.loc[bars.index[[8, 9, 10]], ["raw_close", "volume"]] = np.nan
    out = median_traded_dollar_volume(bars, trad, 5)
    assert len(out) == len(bars)
    assert np.isnan(out[:4]).all() and out[4] == pytest.approx(50e6)
    assert out[11] == pytest.approx(50e6)  # window spans the gap, three bars skipped


# ------------------------------------------------------------------ rebalance reset


def test_rebalance_resets_to_equal_weight_trading_only_the_difference():
    n = 8
    open_ = np.full((n, 2), 100.0)
    close = np.full((n, 2), 100.0)
    open_[4:, 0], close[4:, 0] = 200.0, 200.0  # s0 doubles before the second rebalance
    market = _market(n, 2, open_=open_, close=close)
    plan = [Rebalance(0, 1, ("s0", "s1")), Rebalance(3, 4, ("s0", "s1"))]
    res = run_portfolio(
        market, plan, 6, Costs(0, 0), _cash(market, 6), top_k=2, initial_cash=1000.0
    )
    # entries 1000, then s0 trimmed from 1000 to 750 and s1 topped up from 500 to 750
    assert res.entries_filled == 2 and res.resizes_filled == 2
    assert res.exits_filled == 2  # only the final time exit
    assert res.traded_notional == pytest.approx(1000.0 + 250.0 + 250.0 + 1500.0)
    resize = res.fills[res.fills["reason"] == "resize"]
    assert list(resize["security_id"]) == ["s0"]
    assert res.equity.iloc[-1] == pytest.approx(1500.0)


def test_rebalance_resize_is_charged_costs_on_the_traded_difference_only():
    n = 8
    open_ = np.full((n, 2), 100.0)
    close = np.full((n, 2), 100.0)
    open_[4:, 0], close[4:, 0] = 200.0, 200.0
    market = _market(n, 2, open_=open_, close=close)
    with_reset = [Rebalance(0, 1, ("s0", "s1")), Rebalance(3, 4, ("s0", "s1"))]
    entry_only = [Rebalance(0, 1, ("s0", "s1"))]

    def final(plan, costs):
        run = run_portfolio(market, plan, 6, costs, _cash(market, 6), top_k=2, initial_cash=1000.0)
        return float(run.equity.iloc[-1])

    reset_cost = (final(with_reset, Costs(0, 0)) - final(with_reset, Costs(5, 5))) - (
        final(entry_only, Costs(0, 0)) - final(entry_only, Costs(5, 5))
    )
    # 250 sold and 250 bought at 10 bps per side: about 0.50, not the cost of 1500 of trades
    assert reset_cost == pytest.approx(0.5, rel=0.15)


# ------------------------------------------------------------ end-of-life labels


def test_rows_near_the_end_of_a_names_life_have_no_label_and_are_never_trained_on(world):  # noqa: F811
    spec = world["spec"]
    data = load_bundle(world["bundle"], spec)
    panel = build_panel(data, spec)
    last_bar = int(np.flatnonzero(data.bars["sec-02"]["tradable"].to_numpy(bool))[-1])
    rows = panel.rows.xs("sec-02", level="security_id")
    labelled = rows[rows[LABEL].notna()]
    assert len(labelled) > 100
    # entry is the next open and exit open is `horizon` sessions later: a row needs bars
    # through decision + 1 + horizon, so the final stretch of the name's life is unlabelled
    assert int(labelled["pos"].max()) <= last_bar - 1 - spec.horizon
    tail = rows[rows["pos"] > last_bar - 1 - spec.horizon]
    assert len(tail) > 0 and tail[LABEL].isna().all()
    # no refit, however late, trains on an unlabelled row
    refit = last_bar + 200
    mask = training_mask(panel.rows, refit, spec)
    assert not mask[panel.rows[LABEL].isna().to_numpy()].any()
