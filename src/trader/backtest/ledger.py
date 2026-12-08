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

Rows are exchange sessions. A session without a bar (``tradable`` False) never
fills an order; the pre-registered missing-session policy applies
(``missing_sessions`` in phase2.yaml): an entry due on such a session is
skipped (a single ticker has no next-ranked name to take its place) and an exit
is carried to the next session with a bar. Every such event is logged and
returned. Positions are marked at the last available close meanwhile.

Execution uses **raw** traded prices when the bars carry them (``raw_open``,
``raw_close``, ``dividend``, ``split`` from ``trader.data.yahoo``): shares are
bought at the raw open and multiplied on a split's ex-date, and a holder at the
previous close has the dividend reinvested in the same stock at the ex-date
open, as a dividend reinvestment plan would (no costs). That keeps a held
position's return equal to the adjusted (total-return) series up to the
reinvestment price, so buy-and-hold is not penalised for idle dividend cash.
Without raw columns, execution falls back to the adjusted prices (``basis``
says which).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from trader.backtest.costs import Costs

log = logging.getLogger(__name__)

Trade = tuple[int, int | None]


@dataclass
class LedgerResult:
    equity: pd.Series
    exposure: pd.Series
    cash_returns: pd.Series
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    traded_notional: float = 0.0
    basis: str = "adjusted"  # execution prices: "raw" (with dividends/splits) or "adjusted"
    dividends_received: float = 0.0
    events: list[dict] = field(default_factory=list)  # missing-session events, if recorded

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


RAW_EXEC_COLUMNS = ("raw_open", "raw_close", "dividend", "split")


@dataclass(frozen=True)
class ExecutionPrices:
    opens: list[float]
    closes: list[float]  # last available close on sessions without a bar (marking only)
    dividends: list[float]
    splits: list[float]
    tradable: list[bool]
    basis: str  # "raw" or "adjusted"


def tradable_mask(bars: pd.DataFrame) -> np.ndarray:
    """Sessions with a bar: the ``tradable`` column, else non-missing open and close."""
    if "tradable" in bars.columns:
        return bars["tradable"].to_numpy(dtype=bool)
    return bars[["open", "close"]].notna().all(axis=1).to_numpy()


def execution_prices(bars: pd.DataFrame) -> ExecutionPrices:
    """Prices orders fill at: raw (with dividends and splits) when available."""
    trad = tradable_mask(bars)
    raw = all(c in bars.columns for c in RAW_EXEC_COLUMNS) and bool(
        bars.loc[trad, ["raw_open", "raw_close"]].notna().all().all()
    )
    if raw:
        o, c = bars["raw_open"], bars["raw_close"]
        div = bars["dividend"].fillna(0.0)
        spl = bars["split"].where(bars["split"] > 0, 1.0).fillna(1.0)
    else:
        o, c = bars["open"], bars["close"]
        div = pd.Series(0.0, index=bars.index)
        spl = pd.Series(1.0, index=bars.index)
    return ExecutionPrices(
        opens=o.to_numpy(dtype=float).tolist(),
        closes=c.ffill().to_numpy(dtype=float).tolist(),
        dividends=div.to_numpy(dtype=float).tolist(),
        splits=spl.to_numpy(dtype=float).tolist(),
        tradable=trad.tolist(),
        basis="raw" if raw else "adjusted",
    )


def _event(events: list[dict] | None, index: Any, i: int, kind: str, detail: str) -> None:
    rec = {"date": str(pd.Timestamp(index[i]).date()) if index is not None else i, "event": kind}
    rec["detail"] = detail
    log.info("missing session: %s %s (%s)", rec["date"], kind, detail)
    if events is not None:
        events.append(rec)


def plan_from_signals(
    signals: pd.Series | np.ndarray,
    horizon: int,
    exit_rule: str = "time",
    tradable: np.ndarray | None = None,
    events: list[dict] | None = None,
) -> list[Trade]:
    """Round trips implied by dated BUY(1)/SELL(-1)/HOLD(0) signals.

    Decide at close i, fill at open i+1; time exit after ``horizon`` sessions;
    no decision on the last session. With ``tradable``, an entry due on a
    session without a bar is skipped and an exit due on one is carried to the
    next session with a bar (each appended to ``events``).
    """
    if exit_rule not in ("time", "signal", "time_or_signal"):
        raise ValueError(f"unknown exit_rule {exit_rule!r}")
    index = signals.index if isinstance(signals, pd.Series) else None
    sig = np.nan_to_num(np.asarray(signals, dtype=float), nan=0.0)
    n = len(sig)
    trad = np.ones(n, dtype=bool) if tradable is None else np.asarray(tradable, dtype=bool)
    if len(trad) != n:
        raise ValueError("tradable must have one value per signal")
    plan: list[Trade] = []
    entry: int | None = None
    exit_due = False
    for i in range(n - 1):
        if entry is not None:
            held_at_next_open = i + 1 - entry
            if (exit_rule in ("time", "time_or_signal") and held_at_next_open >= horizon) or (
                exit_rule in ("signal", "time_or_signal") and sig[i] == -1
            ):
                exit_due = True
            if exit_due:
                if trad[i + 1]:
                    plan.append((entry, i + 1))
                    entry, exit_due = None, False
                else:
                    _event(events, index, i + 1, "exit_carried", "no bar; exit at next open")
        elif sig[i] == 1 and trad[i]:  # flat at this close (incl. sold at this open)
            if trad[i + 1]:
                entry = i + 1
            else:
                _event(events, index, i + 1, "entry_skipped", "no bar on the entry session")
    if entry is not None:
        plan.append((entry, None))
    return plan


def apply_session_policy(
    plan: list[Trade],
    tradable: np.ndarray,
    events: list[dict] | None = None,
    index: Any = None,
) -> list[Trade]:
    """Apply the missing-session policy to an arbitrary plan (e.g. a random one)."""
    trad = np.asarray(tradable, dtype=bool)
    n = len(trad)
    out: list[Trade] = []
    last = -1
    for e, x in plan:
        if not trad[e]:
            _event(events, index, e, "entry_skipped", "no bar on the entry session")
            continue
        if e <= last:
            _event(events, index, e, "entry_skipped", "previous exit was carried past it")
            continue
        if x is not None and not trad[x]:
            nxt = next((k for k in range(x + 1, n) if trad[k]), None)
            _event(events, index, x, "exit_carried", "no bar; exit at next open")
            x = nxt
        out.append((e, x))
        last = x if x is not None else n
    return out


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
    Orders fill at raw prices when ``bars`` has them (see module docstring).
    """
    n = len(bars)
    px = execution_prices(bars)
    opens, closes, divs, splits, trad = px.opens, px.closes, px.dividends, px.splits, px.tradable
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
        if not trad[e] or (x is not None and not trad[x]):
            raise ValueError(f"trade {k}: {(e, x)} fills on a session without a bar")
        entries[e] = k
        if x is not None:
            exits[x] = k
        last = x if x is not None else n

    buy_mult = 1 + costs.slippage_bps / 1e4
    sell_mult = 1 - costs.slippage_bps / 1e4
    comm = costs.commission_bps / 1e4
    cash, shares = float(initial_cash), 0.0
    entry_cost, entry_i, trade_income = 0.0, -1, 0.0
    notional = 0.0
    dividends_received = 0.0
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
                "return": (proceeds + trade_income) / entry_cost - 1,
                "bars_held": i - entry_i,
                "exit_reason": reason,
            }
        )
        cash += proceeds
        shares = 0.0

    for i in range(n):
        if i:
            cash *= 1.0 + rf[i]
        if shares > 0:  # corporate actions for a position held at the previous close
            if splits[i] != 1.0:
                shares *= splits[i]
            if divs[i]:
                paid = shares * divs[i]
                dividends_received += paid
                if trad[i]:  # reinvested at the ex-date open, as a DRIP would (no costs)
                    shares += paid / opens[i]
                else:
                    cash += paid
                    trade_income += paid
        if i in exits and shares > 0:
            _sell(i, opens[i], "exit")
        if i in entries:
            fill = opens[i] * buy_mult
            qty = cash * position_fraction / (fill * (1 + comm))
            cost = qty * fill * (1 + comm)
            cash -= cost
            notional += qty * fill
            shares, entry_i, entry_cost, trade_income = qty, i, cost, 0.0
        equity[i] = cash + (shares * closes[i] if shares else 0.0)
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
        basis=px.basis,
        dividends_received=dividends_received,
    )


def buy_and_hold_plan(n: int, tradable: np.ndarray | None = None) -> list[Trade]:
    """Decide at the first close, buy at the next open with a bar, hold to the last close."""
    if n < 2:
        return []
    if tradable is None:
        return [(1, None)]
    first = next((k for k in range(1, n) if tradable[k]), None)
    return [(first, None)] if first is not None else []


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
    trad = tradable_mask(bars)
    cand = statistic(run_ledger(bars, plan, costs, cash_returns, initial_cash, position_fraction))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_draws)
    rets = np.empty(n_draws)
    for d in range(n_draws):
        rp = random_plan(plan, n, rng)
        if not trad.all():  # same missing-session policy as the candidate
            rp = apply_session_policy(rp, trad)
        res = run_ledger(bars, rp, costs, cash_returns, initial_cash, position_fraction)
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
