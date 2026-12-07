"""One continuous portfolio ledger for a whole out-of-sample period.

Walk-forward folds only decide *which model* makes each dated prediction. The
predictions are then replayed through a single account: positions and cash
carry across fold boundaries, costs are charged only on real trades, idle cash
earns the T-bill rate, and there is one daily equity curve. Per-fold backtests
are diagnostics only; compounding separately simulated folds (each starting in
cash and liquidated at its last close) drops the returns between folds.

A *plan* is the list of round trips: ``(entry, exit)`` session positions where
the order fills at the **open** of that session (decided at the previous
close). ``exit`` is ``None`` for a position still open at the end, which is
sold at the last close, net of costs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from trader.backtest.costs import Costs

Trade = tuple[int, int | None]


@dataclass
class LedgerResult:
    equity: pd.Series
    exposure: pd.Series
    cash_returns: pd.Series
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    traded_notional: float = 0.0

    @property
    def total_return(self) -> float:
        return float(self.equity.iloc[-1] / self.equity.iloc[0] - 1)

    @property
    def returns(self) -> pd.Series:
        return self.equity.pct_change().iloc[1:]

    @property
    def excess_returns(self) -> pd.Series:
        """Daily return over cash (what Sharpe, PSR and DSR are measured on)."""
        return self.returns - self.cash_returns.iloc[1:]


def plan_from_signals(
    signals: pd.Series | np.ndarray, horizon: int, exit_rule: str = "time"
) -> list[Trade]:
    """Round trips implied by dated BUY(1)/SELL(-1)/HOLD(0) signals.

    Same decision rules as :func:`trader.backtest.engine.run_backtest`: decide at
    close i, fill at open i+1; time exit after ``horizon`` sessions; no decision
    on the last session.
    """
    if exit_rule not in ("time", "signal", "time_or_signal"):
        raise ValueError(f"unknown exit_rule {exit_rule!r}")
    sig = np.nan_to_num(np.asarray(signals, dtype=float), nan=0.0)
    n = len(sig)
    plan: list[Trade] = []
    entry: int | None = None
    for i in range(n - 1):
        if entry is not None:
            held_at_next_open = i + 1 - entry
            if (exit_rule in ("time", "time_or_signal") and held_at_next_open >= horizon) or (
                exit_rule in ("signal", "time_or_signal") and sig[i] == -1
            ):
                plan.append((entry, i + 1))
                entry = None
        elif sig[i] == 1:  # flat at this close (incl. sold at this open): buy next open
            entry = i + 1
    if entry is not None:
        plan.append((entry, None))
    return plan


def run_ledger(
    bars: pd.DataFrame,
    plan: list[Trade],
    costs: Costs,
    cash_returns: pd.Series | np.ndarray | None = None,
    initial_cash: float = 10_000.0,
    position_fraction: float = 1.0,
) -> LedgerResult:
    """Replay ``plan`` on ``bars`` in one account.

    ``cash_returns[i]`` is the simple return earned by cash over (i-1, i]; it is
    applied before the open of session i (so the first value is ignored).
    """
    n = len(bars)
    opens = bars["open"].to_numpy(dtype=float).tolist()
    closes = bars["close"].to_numpy(dtype=float).tolist()
    if cash_returns is None:
        rf = [0.0] * n
    else:
        rf = np.nan_to_num(np.asarray(cash_returns, dtype=float), nan=0.0).tolist()
        if len(rf) != n:
            raise ValueError("cash_returns must have one value per bar")
    entries: dict[int, int] = {}
    exits: dict[int, int] = {}
    last = -1
    for k, (e, x) in enumerate(plan):
        if e <= last or e < 1 or e > n - 1 or (x is not None and not e < x <= n - 1):
            raise ValueError(f"invalid or overlapping trade {k}: {(e, x)} for {n} bars")
        entries[e] = k
        if x is not None:
            exits[x] = k
        last = x if x is not None else n

    buy_mult = 1 + costs.slippage_bps / 1e4
    sell_mult = 1 - costs.slippage_bps / 1e4
    comm = costs.commission_bps / 1e4
    cash, shares = float(initial_cash), 0.0
    entry_cost, entry_i = 0.0, -1
    notional = 0.0
    equity = [0.0] * n
    exposed = [False] * n
    trades: list[dict] = []
    index = bars.index

    def _sell(i: int, raw: float, reason: str) -> None:
        nonlocal cash, shares, notional
        value = shares * raw * sell_mult
        proceeds = value - value * comm
        notional += value
        trades.append(
            {
                "entry_date": index[entry_i],
                "exit_date": index[i],
                "return": proceeds / entry_cost - 1,
                "bars_held": i - entry_i,
                "exit_reason": reason,
            }
        )
        cash += proceeds
        shares = 0.0

    for i in range(n):
        if i:
            cash *= 1.0 + rf[i]
        if i in exits and shares > 0:
            _sell(i, opens[i], "exit")
        if i in entries:
            px = opens[i] * buy_mult
            qty = cash * position_fraction / (px * (1 + comm))
            cost = qty * px * (1 + comm)
            cash -= cost
            notional += qty * px
            shares, entry_i, entry_cost = qty, i, cost
        equity[i] = cash + shares * closes[i]
        exposed[i] = shares > 0
    if shares > 0:
        _sell(n - 1, closes[-1], "end_of_window")
        equity[-1] = cash

    return LedgerResult(
        equity=pd.Series(equity, index=index, name="equity"),
        exposure=pd.Series(exposed, index=index, name="exposure"),
        cash_returns=pd.Series(rf, index=index, name="cash_return"),
        trades=pd.DataFrame(trades),
        traded_notional=notional,
    )


def buy_and_hold_plan(n: int) -> list[Trade]:
    """Decide at the first close, buy at the next open, hold to the last close."""
    return [(1, None)] if n >= 2 else []


# ---------------------------------------------------------------------------
# Random portfolios matched on exposure and turnover
# ---------------------------------------------------------------------------


def _lengths(plan: list[Trade], n: int) -> list[int]:
    """Sessions held at the close for each round trip (open-at-end runs to the last bar)."""
    return [(x if x is not None else n) - e for e, x in plan]


def random_plan(plan: list[Trade], n: int, rng: np.random.Generator) -> list[Trade]:
    """Same round trips (count and holding lengths), placed at random.

    Exposure (sessions held) and turnover (number of buys and sells, each of the
    same size relative to equity) match the candidate exactly; only timing is
    random. Holding lengths are shuffled and the free sessions are spread over
    the gaps uniformly (stars and bars), keeping one session between a sell and
    the next buy as the real decision rules require.
    """
    if not plan:
        return []
    lengths = rng.permutation(_lengths(plan, n))
    k = len(lengths)
    free = (n - 1) - int(lengths.sum()) - (k - 1)
    if free < 0:
        raise ValueError("candidate plan does not fit the window")
    cuts = np.sort(rng.choice(free + k, size=k, replace=False))
    gaps = cuts - np.arange(k)  # k non-decreasing values in [0, free]
    extra = np.diff(np.concatenate([[0], gaps]))  # extra slack before each trade
    out: list[Trade] = []
    pos = 1
    for j in range(k):
        e = pos + int(extra[j])
        x = e + int(lengths[j])
        out.append((e, x if x <= n - 1 else None))
        pos = x + 1
    return out


def random_portfolio_test(
    bars: pd.DataFrame,
    plan: list[Trade],
    costs: Costs,
    statistic: Callable[[LedgerResult], float],
    cash_returns: pd.Series | np.ndarray | None = None,
    n_draws: int = 1000,
    seed: int = 20261207,
    initial_cash: float = 10_000.0,
    position_fraction: float = 1.0,
) -> dict[str, float]:
    """Rank the candidate's ``statistic`` among ``n_draws`` matched random plans.

    p = (1 + draws at or above the candidate) / (n_draws + 1); percentile is the
    share of draws strictly below the candidate.
    """
    n = len(bars)
    cand = statistic(run_ledger(bars, plan, costs, cash_returns, initial_cash, position_fraction))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_draws)
    rets = np.empty(n_draws)
    for d in range(n_draws):
        res = run_ledger(
            bars, random_plan(plan, n, rng), costs, cash_returns, initial_cash, position_fraction
        )
        draws[d] = statistic(res)
        rets[d] = res.total_return
    valid = draws[np.isfinite(draws)]
    at_or_above = int((valid >= cand).sum())
    return {
        "statistic": cand,
        "p_value": (1 + at_or_above) / (len(valid) + 1),
        "percentile": float((valid < cand).mean()) if len(valid) else float("nan"),
        "median": float(np.median(valid)) if len(valid) else float("nan"),
        "q05": float(np.quantile(valid, 0.05)) if len(valid) else float("nan"),
        "q95": float(np.quantile(valid, 0.95)) if len(valid) else float("nan"),
        "mean_total_return": float(rets.mean()) if n_draws else float("nan"),
        "n_draws": float(len(valid)),
    }
