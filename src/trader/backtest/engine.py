"""Event loop over daily bars.

Timing rules (the core of "no look-ahead" in execution):

* ``signals[t]`` is known only after the close of bar t.
* An order decided at close t fills at the **open of t+1** (with slippage and
  commission). A signal on the last bar is never filled.
* Time exit: a position entered at open e is sold at open e+horizon, which is
  exactly the holding period the label measures.
* At the end of the window any open position is valued and sold at the last
  close, net of costs, so results include the cost of exiting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from trader.backtest.costs import Costs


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
    if not signals.index.equals(bars.index):
        raise ValueError("signals and bars must share the same index")
    opens = bars["open"].to_numpy(dtype=float)
    closes = bars["close"].to_numpy(dtype=float)
    sig = signals.fillna(0).to_numpy()
    n = len(bars)

    cash, shares = float(initial_cash), 0.0
    entry_i, entry_cost = -1, 0.0
    pending: str | None = None
    equity = np.empty(n)
    exposed = np.zeros(n, dtype=bool)
    trades: list[dict] = []

    def _sell(i: int, raw_price: float, reason: str) -> None:
        nonlocal cash, shares
        px = costs.sell_price(raw_price)
        proceeds = shares * px - costs.commission(shares * px)
        trades.append(
            {
                "entry_date": bars.index[entry_i],
                "exit_date": bars.index[i],
                "return": proceeds / entry_cost - 1,
                "bars_held": i - entry_i,
                "exit_reason": reason,
            }
        )
        cash += proceeds
        shares = 0.0

    for i in range(n):
        # 1) fill orders decided at the previous close, at this bar's open
        if pending == "buy" and shares == 0:
            px = costs.buy_price(opens[i])
            budget = cash * position_fraction
            qty = budget / (px * (1 + costs.commission_bps / 1e4))
            fee = costs.commission(qty * px)
            cash -= qty * px + fee
            shares, entry_i, entry_cost = qty, i, qty * px + fee
        elif pending in ("time", "signal") and shares > 0:
            _sell(i, opens[i], pending)
        pending = None

        # 2) mark to market at the close
        equity[i] = cash + shares * closes[i]
        exposed[i] = shares > 0

        # 3) decide at the close (order fills next open)
        if i == n - 1:
            break
        if shares > 0:
            held_at_next_open = i + 1 - entry_i
            if exit_rule in ("time", "time_or_signal") and held_at_next_open >= horizon:
                pending = "time"
            elif exit_rule in ("signal", "time_or_signal") and sig[i] == -1:
                pending = "signal"
        elif sig[i] == 1:
            pending = "buy"

    if shares > 0:
        _sell(n - 1, closes[-1], "end_of_window")
        equity[-1] = cash

    return BacktestResult(
        equity=pd.Series(equity, index=bars.index, name="equity"),
        exposure=pd.Series(exposed, index=bars.index, name="exposure"),
        trades=pd.DataFrame(trades),
    )


def buy_and_hold(
    bars: pd.DataFrame, costs: Costs, initial_cash: float = 10_000.0
) -> BacktestResult:
    """Benchmark with the same timing as the strategy: decide at the first close,
    buy at the next open, sell at the last close, paying the same costs."""
    sig = pd.Series(0.0, index=bars.index)
    sig.iloc[0] = 1
    return run_backtest(
        sig, bars, horizon=len(bars) + 1, costs=costs, exit_rule="time", initial_cash=initial_cash
    )


def random_entry_signals(n: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    return (rng.random(n) < rate).astype(float)
