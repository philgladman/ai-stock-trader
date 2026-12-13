"""One multi-asset portfolio ledger for the Phase 2 panel.

Conventions follow ``trader.backtest.ledger``:

* orders decided at the close of a rebalance session fill at the next **open** on
  **raw** prices; slippage moves the fill and commission is charged on notional
  (5 + 5 bps per side by default, locked ``costs``);
* a holder at the previous close receives splits on the ex-date (shares multiplied)
  and dividends reinvested at the ex-date open (no costs), or in cash when that
  session has no bar;
* uninvested cash accrues the lagged DTB3 return of each session (missing or stale
  coverage raises in ``trader.data.rates.cash_returns``);
* a session without a bar never fills: a dropped name's exit is carried to its next
  open with a bar, and the position is marked at its last close adjusted for known
  actions meanwhile.

At each execution session every selected name is traded to an equal ``1 / top_k``
share of the portfolio value at that open (only the difference is traded for a name
already held); names no longer selected are sold. Buys are scaled down if cash would
go negative (leverage 1). After the last holding period every position is sold at the
open (time exit). A held security whose bars end before the ledger does (delisted,
acquired or unmapped) is liquidated at its last close: in the base run at that
price, in the stress run with the locked haircut (30%) on the proceeds.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from trader.backtest.costs import Costs
from trader.panel.bundle import PanelData
from trader.panel.signals import Rebalance


def _idx(mask: np.ndarray) -> list[int]:
    return [int(j) for j in np.flatnonzero(mask)]


@dataclass(frozen=True)
class Market:
    """Dense session x security execution arrays (raw basis)."""

    sessions: pd.DatetimeIndex
    securities: tuple[str, ...]
    open: np.ndarray
    close: np.ndarray
    dividend: np.ndarray
    split: np.ndarray
    tradable: np.ndarray
    mark: np.ndarray  # close, or the last close adjusted for later actions
    last_bar: np.ndarray  # last position with a bar (-1 if none)

    @classmethod
    def from_panel(cls, data: PanelData) -> Market:
        ids = tuple(data.securities)

        def stack(column: str) -> np.ndarray:
            return np.column_stack([data.bars[s][column].to_numpy(dtype=float) for s in ids])

        tradable = np.column_stack([data.bars[s]["tradable"].to_numpy(dtype=bool) for s in ids])
        return cls.build(
            data.sessions,
            ids,
            stack("raw_open"),
            stack("raw_close"),
            stack("dividend"),
            stack("split"),
            tradable,
        )

    @classmethod
    def build(
        cls,
        sessions: pd.DatetimeIndex,
        securities: tuple[str, ...],
        open_: np.ndarray,
        close: np.ndarray,
        dividend: np.ndarray,
        split: np.ndarray,
        tradable: np.ndarray,
    ) -> Market:
        div = np.where(np.isfinite(dividend) & (dividend > 0), dividend, 0.0)
        spl = np.where(np.isfinite(split) & (split > 0), split, 1.0)
        trad = tradable & np.isfinite(open_) & (open_ > 0) & np.isfinite(close) & (close > 0)
        mark = np.full(close.shape, np.nan)
        prev = np.full(close.shape[1], np.nan)
        for t in range(close.shape[0]):
            with np.errstate(invalid="ignore"):
                cur = np.where(trad[t], close[t], prev / spl[t] - div[t])
                cur[~(cur > 0)] = np.nan
            mark[t] = cur
            prev = cur
        n = trad.shape[0]
        last = np.where(trad.any(axis=0), n - 1 - np.argmax(trad[::-1], axis=0), -1)
        return cls(sessions, securities, open_, close, div, spl, trad, mark, last)


@dataclass
class PortfolioResult:
    equity: pd.Series
    cash_returns: pd.Series
    fills: pd.DataFrame
    holdings: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    entries_filled: int = 0
    exits_filled: int = 0
    resizes_filled: int = 0
    delisted: int = 0
    traded_notional: float = 0.0
    dividends_received: float = 0.0
    terminal_unresolved: int = 0
    turnover: list[float] = field(default_factory=list)  # one-way, per execution session
    names_per_period: list[int] = field(default_factory=list)

    @property
    def total_return(self) -> float:
        return float(self.equity.iloc[-1] / self.equity.iloc[0] - 1)

    @property
    def returns(self) -> pd.Series:
        return self.equity.pct_change().iloc[1:]

    @property
    def excess_returns(self) -> pd.Series:
        return self.returns - self.cash_returns.iloc[1:]


def run_portfolio(
    market: Market,
    rebalances: Sequence[Rebalance],
    end_pos: int,
    costs: Costs,
    cash_returns: pd.Series,
    *,
    top_k: int,
    initial_cash: float = 1_000_000.0,
    delisting_haircut: float = 0.0,
    record: bool = True,
) -> PortfolioResult:
    """Replay ``rebalances`` from the first decision to the time exit at ``end_pos``.

    ``cash_returns`` is indexed by the ledger sessions (first decision .. end_pos);
    its first value is ignored (no accrual before the first session).
    """
    if not rebalances:
        raise ValueError("no rebalances")
    start = rebalances[0].decision_pos
    index = market.sessions[start : end_pos + 1]
    if not pd.DatetimeIndex(cash_returns.index).equals(index):
        raise ValueError("cash_returns must cover exactly the ledger sessions")
    rf = cash_returns.to_numpy(dtype=float)
    if not np.isfinite(rf[1:]).all():
        raise ValueError("cash_returns must cover every accrued session")
    col = {s: j for j, s in enumerate(market.securities)}
    targets: dict[int, list[int]] = {}
    for rb in rebalances:
        if not start <= rb.decision_pos < rb.exec_pos < end_pos or rb.exec_pos in targets:
            raise ValueError(f"invalid rebalance at position {rb.decision_pos}")
        targets[rb.exec_pos] = [col[s] for s in rb.names]
    targets[end_pos] = []  # time exit after the last holding period

    n_sec = len(market.securities)
    shares = np.zeros(n_sec)
    pending = np.zeros(n_sec, dtype=bool)
    cash = float(initial_cash)
    buy_mult = 1 + costs.slippage_bps / 1e4
    sell_mult = 1 - costs.slippage_bps / 1e4
    comm = costs.commission_bps / 1e4
    res = PortfolioResult(pd.Series(dtype=float), pd.Series(dtype=float), pd.DataFrame())
    fills: list[dict[str, Any]] = []
    equity = np.zeros(len(index))
    opens, trad, mark = market.open, market.tradable, market.mark

    def event(t: int, kind: str, j: int, detail: str = "") -> None:
        if record:
            res.events.append(
                {
                    "date": str(market.sessions[t].date()),
                    "event": kind,
                    "security_id": market.securities[j],
                    "detail": detail,
                }
            )

    def fill(t: int, j: int, side: str, qty: float, price: float, reason: str) -> None:
        if record:
            fills.append(
                {
                    "date": market.sessions[t],
                    "security_id": market.securities[j],
                    "side": side,
                    "shares": qty,
                    "price": price,
                    "reason": reason,
                }
            )

    def sell(t: int, j: int, qty: float, reason: str) -> float:
        nonlocal cash
        value = qty * opens[t, j] * sell_mult
        cash += value * (1 - comm)
        shares[j] -= qty
        if shares[j] <= 1e-12:
            shares[j] = 0.0
        res.traded_notional += value
        fill(t, j, "sell", qty, opens[t, j] * sell_mult, reason)
        return value

    for k, t in enumerate(range(start, end_pos + 1)):
        if k:
            cash *= 1.0 + rf[k]
        held = shares > 0
        # Bars ended before this session: liquidate at the last close (stress: haircut).
        gone = _idx(held & (market.last_bar < t))
        for j in gone:
            last = int(market.last_bar[j])
            value = shares[j] * market.close[last, j] * sell_mult
            cash += value * (1 - comm) * (1 - delisting_haircut)
            res.traded_notional += value
            fill(t, j, "sell", float(shares[j]), market.close[last, j] * sell_mult, "delisted")
            event(t, "delisted", j, f"last bar {market.sessions[last].date()}")
            shares[j] = 0.0
            pending[j] = False
            res.delisted += 1
            res.exits_filled += 1
        held = shares > 0
        # Corporate actions for positions held at the previous close.
        shares[held] *= market.split[t, held]
        paid = np.where(held, shares * market.dividend[t], 0.0)
        if paid.any():
            res.dividends_received += float(paid.sum())
            drip = held & trad[t] & (paid > 0)
            shares[drip] += paid[drip] / opens[t, drip]
            cash += float(paid[held & ~trad[t]].sum())
        # Carried exits fill at the first open with a bar.
        for j in _idx(pending & trad[t] & (shares > 0)):
            sell(t, j, float(shares[j]), "exit_carried")
            pending[j] = False
            res.exits_filled += 1
        if t in targets:
            want = targets[t]
            wanted = np.zeros(n_sec, dtype=bool)
            wanted[want] = True
            pending &= ~wanted
            session_notional = 0.0
            for j in _idx((shares > 0) & ~wanted):
                if trad[t, j]:
                    session_notional += sell(t, j, float(shares[j]), "exit")
                    res.exits_filled += 1
                else:
                    pending[j] = True
                    event(t, "exit_carried", j, "no bar; exit at next open")
            px = np.where(trad[t], opens[t], mark[t])
            value = cash + float(np.nansum(shares * px))
            target_value = value / top_k
            buys: list[tuple[int, float]] = []
            for j in want:
                if not trad[t, j]:
                    event(t, "resize_skipped", j, "no bar on the execution session")
                    continue
                diff = target_value / opens[t, j] - shares[j]
                if diff < 0:
                    session_notional += sell(t, j, -diff, "resize")
                    res.resizes_filled += 1
                elif diff > 0:
                    buys.append((j, diff))
            need = sum(q * opens[t, j] * buy_mult * (1 + comm) for j, q in buys)
            scale = min(1.0, cash / need) if need > 0 else 1.0
            for j, q in buys:
                qty = q * scale
                price = opens[t, j] * buy_mult
                cash -= qty * price * (1 + comm)
                res.traded_notional += qty * price
                session_notional += qty * price
                if shares[j] > 0:
                    res.resizes_filled += 1
                else:
                    res.entries_filled += 1
                shares[j] += qty
                fill(t, j, "buy", qty, price, "entry")
            cash = max(cash, 0.0) if abs(cash) < 1e-6 else cash
            if t != end_pos:
                res.turnover.append(session_notional / value if value > 0 else float("nan"))
                res.names_per_period.append(int((shares > 0).sum()))
                if record:
                    res.holdings.append(
                        {
                            "date": str(market.sessions[t].date()),
                            "names": [market.securities[j] for j in _idx(shares > 0)],
                            "invested": float(np.nansum(shares * px)) / value if value else 0.0,
                        }
                    )
        marks = np.where(shares > 0, mark[t], 0.0)
        stale = (shares > 0) & ~np.isfinite(marks)
        for j in _idx(stale):
            event(t, "mark_unavailable", j, "valued at zero")
        equity[k] = cash + float(np.nansum(shares * np.where(stale, 0.0, marks)))
    for j in _idx(shares > 0):
        event(end_pos, "terminal_unresolved", j, "no bar; position remains open")
        res.terminal_unresolved += 1
    res.equity = pd.Series(equity, index=index, name="equity")
    res.cash_returns = pd.Series(rf, index=index, name="cash_return")
    res.cash_returns.iloc[0] = 0.0
    res.fills = pd.DataFrame(fills)
    return res
