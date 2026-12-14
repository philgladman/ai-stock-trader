"""End-to-end Phase 2 panel run on a prepared bundle (exploratory only).

``run_phase2_panel`` loads and verifies the bundle, builds the panel, refits annually,
selects the top K every 20 sessions with replacement, replays one portfolio ledger
(base, delisting-stressed and stress-cost variants) and compares it with SPY (and RSP
when present) bought and held on the same sessions through the same ledger, all-cash,
and matched random portfolios. It never reads the holdout, never appends a trial and
never logs to MLflow: the report says ``registered: false`` and its gate preview is
informational until the candidate's config, code and input hashes are pinned in
``prereg/phase2.yaml`` and the repo owner enables registered scoring.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trader.backtest.costs import Costs
from trader.backtest.ledger import buy_and_hold_plan, run_ledger, tradable_mask
from trader.backtest.metrics import (
    TRADING_DAYS,
    cagr,
    deflated_sharpe,
    max_drawdown,
    sharpe_of_returns,
)
from trader.data.rates import annualised, cash_returns
from trader.panel.bundle import PanelData, load_bundle
from trader.panel.portfolio import Market, PortfolioResult, run_portfolio
from trader.panel.signals import (
    Panel,
    Rebalance,
    Signals,
    annual_refits,
    build_panel,
    rebalance_positions,
    selections,
)
from trader.panel.spec import Phase2Spec

STATUS = (
    "Exploratory Phase 2 panel run: not a registered trial. The holdout was not read, "
    "no trial was appended and the gate preview does not authorize anything."
)


@dataclass
class PanelRun:
    report: dict[str, Any]
    panel: Panel
    signals: Signals
    rebalances: list[Rebalance]
    base: PortfolioResult
    stressed: PortfolioResult


def _sharpe(res: PortfolioResult) -> float:
    return sharpe_of_returns(res.excess_returns)


def _block(prefix: str, equity: pd.Series, excess: pd.Series) -> dict[str, float]:
    return {
        f"{prefix}_total_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        f"{prefix}_cagr": cagr(equity),
        f"{prefix}_sharpe": sharpe_of_returns(excess),
        f"{prefix}_max_drawdown": max_drawdown(equity),
    }


def matched_random_rebalances(
    candidate: list[Rebalance], tradable: pd.DataFrame, rng: np.random.Generator
) -> list[Rebalance]:
    """Random names from each date's eligible pool, matched on dates, holding periods,
    names held and turnover: as many names are kept from the previous random holdings
    as the candidate kept, and the rest are drawn fresh, all tradable on entry."""
    out: list[Rebalance] = []
    previous: set[str] = set()
    prior: set[str] = set()
    for rb in candidate:
        names = set(rb.names)
        n_keep = len(names & prior)
        prior = names
        exec_ok = tradable.iloc[rb.exec_pos]
        pool = [s for s in rb.pool if bool(exec_ok.get(s, False))]
        keepable = sorted(previous.intersection(pool))
        kept = list(rng.permutation(keepable)[: min(n_keep, len(keepable))]) if keepable else []
        fresh = [s for s in rng.permutation(sorted(set(pool) - set(kept)))]
        chosen = [str(s) for s in kept] + [str(s) for s in fresh[: len(names) - len(kept)]]
        previous = set(chosen)
        out.append(Rebalance(rb.decision_pos, rb.exec_pos, tuple(chosen), rb.pool))
    return out


def random_portfolio_test(
    market: Market,
    candidate: list[Rebalance],
    candidate_stat: float,
    end_pos: int,
    costs: Costs,
    rf: pd.Series,
    tradable: pd.DataFrame,
    spec: Phase2Spec,
    n_draws: int,
) -> dict[str, float]:
    rng = np.random.default_rng(spec.random_seed)
    draws = []
    for _ in range(n_draws):
        plan = matched_random_rebalances(candidate, tradable, rng)
        res = run_portfolio(
            market,
            plan,
            end_pos,
            costs,
            rf,
            top_k=spec.top_k,
            initial_cash=spec.initial_cash,
            record=False,
        )
        value = _sharpe(res)
        if np.isfinite(value):
            draws.append(value)
    valid = np.asarray(draws)
    complete = n_draws > 0 and len(valid) == n_draws and np.isfinite(candidate_stat)
    return {
        "statistic": candidate_stat,
        "p_value": (1 + int((valid >= candidate_stat).sum())) / (len(valid) + 1)
        if complete
        else float("nan"),
        "percentile": float((valid < candidate_stat).mean()) if complete else float("nan"),
        "median": float(np.median(valid)) if len(valid) else float("nan"),
        "q05": float(np.quantile(valid, 0.05)) if len(valid) else float("nan"),
        "q95": float(np.quantile(valid, 0.95)) if len(valid) else float("nan"),
        "n_draws": float(len(valid)),
    }


def benchmark(
    bars: pd.DataFrame, index: pd.DatetimeIndex, costs: Costs, rf: pd.Series, cash: float
) -> PortfolioResult | None:
    """Buy and hold on exactly the ledger sessions (decide first close, sell last close)."""
    aligned = bars.reindex(index)
    trad = tradable_mask(aligned)
    if not trad[0] or not trad[-1]:
        return None
    res = run_ledger(aligned, buy_and_hold_plan(len(index), trad), costs, rf, initial_cash=cash)
    out = PortfolioResult(res.equity, res.cash_returns, res.trades)
    out.entries_filled, out.exits_filled = res.entries_filled, res.exits_filled
    return out


def _exploratory_dsr(excess: pd.Series, label: str) -> dict[str, Any]:
    """Headline DSR deflated by every logged trial; Phase 2-only DSR is secondary."""
    from trader.trials import EXPLORATORY, collect_trials, dsr_inputs

    sr = sharpe_of_returns(excess)
    inputs = dsr_inputs(collect_trials(), {(label, "PANEL"): sr}, EXPLORATORY)
    all_ = deflated_sharpe(excess, inputs["n_all"], inputs["var_all"])
    p2 = deflated_sharpe(excess, inputs["n_phase2"], inputs["var_phase2"])
    return {
        "dsr": all_["dsr"],
        "dsr_headline": "all_trials",
        "n_trials_all": inputs["n_all"],
        "dsr_all_trials": all_["dsr"],
        "n_trials_phase2": inputs["n_phase2"],
        "dsr_phase2_only": p2["dsr"],
        "psr": all_.get("psr", float("nan")),
    }


def run_panel(
    data: PanelData, spec: Phase2Spec, n_random: int | None = None, dsr: bool = True
) -> PanelRun:
    """Run every locked Phase 2 mechanic on already-loaded panel inputs."""
    panel = build_panel(data, spec)
    decisions = rebalance_positions(data.sessions, spec)
    signals = annual_refits(panel, decisions, spec)
    rebalances = selections(panel, signals, spec)
    end_pos = decisions[-1] + 1 + spec.horizon
    index = data.sessions[decisions[0] : end_pos + 1]
    rf = cash_returns(data.rate, index, spec.max_ffill, calendar=spec.calendar)
    costs = Costs(spec.commission_bps, spec.slippage_bps)
    stress_costs = Costs(spec.stress_bps / 2, spec.stress_bps / 2)
    market = Market.from_panel(data)
    kw: dict[str, Any] = {"top_k": spec.top_k, "initial_cash": spec.initial_cash}
    base = run_portfolio(market, rebalances, end_pos, costs, rf, **kw)
    stressed = run_portfolio(
        market, rebalances, end_pos, costs, rf, delisting_haircut=spec.delisting_haircut, **kw
    )
    cost_stressed = run_portfolio(market, rebalances, end_pos, stress_costs, rf, **kw)
    cash_only = rf.copy()
    cash_only.iloc[0] = 0.0
    cash_total = float(np.prod(1 + cash_only.to_numpy()) - 1)
    years = (len(index) - 1) / TRADING_DAYS
    report: dict[str, Any] = {
        "status": STATUS,
        "registered": False,
        "bundle_id": data.bundle_id,
        "oos_start": str(index[0].date()),
        "oos_end": str(index[-1].date()),
        "oos_sessions": len(index),
        "rebalances": len(rebalances),
        "refits": signals.refits,
        "top_k": spec.top_k,
        "execution_prices": "raw",
        "min_names_held": min(base.names_per_period),
        "mean_pool_size": float(np.mean([len(rb.pool) for rb in rebalances])),
        "entries_replaced": sum(len(rb.replaced) for rb in rebalances),
        "entries_filled": base.entries_filled,
        "exits_filled": base.exits_filled,
        "resizes_filled": base.resizes_filled,
        "delisted_positions": base.delisted,
        "exits_carried": sum(e["event"] == "exit_carried" for e in base.events),
        "terminal_unresolved": base.terminal_unresolved,
        "dividends_received": base.dividends_received,
        "turnover_per_rebalance": float(np.nanmean(base.turnover)),
        "turnover_per_year": base.traded_notional / float(base.equity.mean()) / years
        if years > 0
        else float("nan"),
        **_block("oos_strat", base.equity, base.excess_returns),
        **_block("oos_strat_delisting_stress", stressed.equity, stressed.excess_returns),
        **_block("oos_strat_cost_stress", cost_stressed.equity, cost_stressed.excess_returns),
        "oos_cash_total_return": cash_total,
        "cash_source": "fred:DTB3",
        "cash_yield": annualised(rf),
        "excess_vs_cash": base.total_return - cash_total,
    }
    for symbol in spec.benchmarks:
        bars = data.context.get(symbol)
        bench = benchmark(bars, index, costs, rf, spec.initial_cash) if bars is not None else None
        prefix = f"oos_{symbol.lower().lstrip('^')}"
        report[f"{prefix}_available"] = bench is not None
        if bench is not None:
            report.update(_block(prefix, bench.equity, bench.excess_returns))
            report[f"excess_vs_{symbol.lower()}"] = base.total_return - bench.total_return
    if dsr:
        report.update(_exploratory_dsr(base.excess_returns, f"phase2-panel:{data.bundle_id}"))
    draws = spec.n_random if n_random is None else n_random
    rp = random_portfolio_test(
        market, rebalances, _sharpe(base), end_pos, costs, rf, panel.tradable, spec, draws
    )
    report.update(
        {
            "random_statistic": "net_sharpe_vs_cash",
            "random_p_value": rp["p_value"],
            "random_percentile": rp["percentile"],
            "random_median_sharpe": rp["median"],
            "random_draws": int(rp["n_draws"]),
            "random_requested": draws,
        }
    )
    report["gate_preview"] = {
        "note": "informational; the registered gate runs only after the candidate is frozen",
        "dsr_phase2_only_at_least_min": bool(report.get("dsr_phase2_only", np.nan) >= spec.dsr_min),
        "beats_spy": bool(report.get("excess_vs_spy", np.nan) > 0),
        "random_p_below_max": bool(rp["p_value"] < spec.random_p_max),
    }
    return PanelRun(report, panel, signals, rebalances, base, stressed)


def run_phase2_panel(
    bundle: Path, spec: Phase2Spec | None = None, n_random: int | None = None
) -> PanelRun:
    """Library entry point: verified bundle -> exploratory Phase 2 panel report."""
    spec = spec or Phase2Spec.from_prereg()
    spec.validate()
    data = load_bundle(Path(bundle), spec)
    return run_panel(data, replace(spec), n_random=n_random)
