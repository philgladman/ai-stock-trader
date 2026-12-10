"""Event loop over daily bars.

Timing rules (the core of "no look-ahead" in execution):

* ``signals[t]`` is known only after the close of bar t.
* An order decided at close t fills at the **open of t+1** (with slippage and
  commission). A signal on the last bar is never filled.
* Time exit: a position entered at open e is sold at open e+horizon, which is
  exactly the holding period the label measures.
* At the end of the window an open position is sold at the final close, net of
  costs, only if that session has a tradable bar. Otherwise it remains open.
* Rows are sessions: an entry due on a session without a bar is skipped and an
  exit is carried to the next bar (``trader.backtest.ledger``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from trader.backtest.costs import Costs
from trader.backtest.ledger import (
    buy_and_hold_plan,
    plan_from_signals,
    run_ledger,
    tradable_mask,
)


@dataclass
class BacktestResult:
    equity: pd.Series
    exposure: pd.Series
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def total_return(self) -> float:
        return float(self.equity.iloc[-1] / self.equity.iloc[0] - 1)


def run_backtest(
    signals: pd.Series,
    bars: pd.DataFrame,
    horizon: int,
    costs: Costs,
    exit_rule: str = "time",
    initial_cash: float = 10_000.0,
    position_fraction: float = 1.0,
) -> BacktestResult:
    """Simulate ``signals`` on ``bars`` alone (no cash rate): a one-window ledger.

    Uses the same plan and fills as :mod:`trader.backtest.ledger`, including the
    missing-session policy and raw-price execution when ``bars`` carries raw
    prices, so per-window diagnostics and the continuous ledger cannot disagree.
    """
    if not signals.index.equals(bars.index):
        raise ValueError("signals and bars must share the same index")
    plan = plan_from_signals(signals, horizon, exit_rule, tradable_mask(bars))
    res = run_ledger(
        bars, plan, costs, initial_cash=initial_cash, position_fraction=position_fraction
    )
    return BacktestResult(equity=res.equity, exposure=res.exposure, trades=res.trades)


def buy_and_hold(
    bars: pd.DataFrame, costs: Costs, initial_cash: float = 10_000.0
) -> BacktestResult:
    """Benchmark with the same timing as the strategy: decide at the first close,
    buy at the next open with a bar, and sell at a tradable final close."""
    plan = buy_and_hold_plan(len(bars), tradable_mask(bars))
    res = run_ledger(bars, plan, costs, initial_cash=initial_cash)
    return BacktestResult(equity=res.equity, exposure=res.exposure, trades=res.trades)
