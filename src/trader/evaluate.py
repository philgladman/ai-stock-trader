"""Walk-forward research evaluation and development-period model training."""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from trader.backtest.costs import Costs
from trader.backtest.engine import BacktestResult, buy_and_hold, run_backtest
from trader.backtest.ledger import (
    LedgerResult,
    buy_and_hold_plan,
    plan_from_signals,
    random_portfolio_test,
    run_ledger,
    tradable_mask,
)
from trader.backtest.metrics import (
    TRADING_DAYS,
    cagr,
    deflated_sharpe,
    max_drawdown,
    performance,
    sharpe_of_returns,
)
from trader.config import Config
from trader.cv import (
    dev_end_by_date,
    holdout_bounds,
    purged_train_indices,
    walk_forward_plan,
)
from trader.data.calendar import before_date, before_date_mask, local_session_dates
from trader.data.rates import CashRate, annualised, zero_cash
from trader.data.store import bars_hash
from trader.dataset import Dataset, make_dataset
from trader.holdout_guard import FrozenCandidateRequiredError
from trader.labels import BUY, HOLD
from trader.models import make_model
from trader.prereg import code_hash, load_prereg
from trader.redact import redact
from trader.tracking import RunLogger, tracked_run
from trader.trials import (
    EXPLORATORY,
    PHASE2,
    append_trial,
    collect_trials,
    dsr_inputs,
    new_trial_record,
)

log = logging.getLogger(__name__)


@dataclass
class WindowResult:
    """One fold simulated on its own: diagnostics only."""

    metrics: dict[str, Any]
    strategy: BacktestResult
    buy_hold: BacktestResult
    predictions: pd.Series


def _costs(cfg: Config) -> Costs:
    return Costs(cfg.backtest.commission_bps, cfg.backtest.slippage_bps)


def _fit_predict(
    ds: Dataset, train: np.ndarray, test: np.ndarray, cfg: Config
) -> tuple[Any, pd.Series]:
    model = make_model(cfg.model.name, cfg.model.params, cfg.model.random_state)
    model.fit(ds.X.iloc[train], ds.y.iloc[train].astype(int))
    pred = pd.Series(model.predict(ds.X.iloc[test]).astype(float), index=ds.X.index[test])
    # No bar on the decision session: no decision (eligibility needs a bar that day).
    pred[~ds.tradable[test]] = float(HOLD)
    return model, pred


def _score_window(
    ds: Dataset,
    train: np.ndarray,
    test: np.ndarray,
    cfg: Config,
    benchmark_bars: pd.DataFrame | None,
) -> WindowResult:
    bt = cfg.backtest
    costs = _costs(cfg)
    _, pred = _fit_predict(ds, train, test, cfg)
    bars = ds.bars.iloc[test]
    strat = run_backtest(
        pred,
        bars,
        horizon=cfg.labels.horizon,
        costs=costs,
        exit_rule=bt.exit_rule,
        initial_cash=bt.initial_cash,
        position_fraction=bt.position_fraction,
    )
    bh = buy_and_hold(bars, costs, bt.initial_cash)

    m: dict[str, Any] = {
        "train_start": str(ds.X.index[train[0]].date()),
        "train_end": str(ds.X.index[train[-1]].date()),
        "test_start": str(bars.index[0].date()),
        "test_end": str(bars.index[-1].date()),
        "n_train": len(train),
        "n_test": len(test),
        "gap_bars": int(test[0] - train[-1]),
    }
    perf = performance(strat)
    m.update({f"strat_{k}": v for k, v in perf.items()})
    bh_perf = performance(bh)
    m.update({f"bh_{k}": bh_perf[k] for k in ("total_return", "sharpe", "max_drawdown")})
    m["excess_vs_bh"] = perf["total_return"] - bh_perf["total_return"]

    bb = _benchmark_window(benchmark_bars, bars.index)
    if bb is not None:
        m["bench_total_return"] = buy_and_hold(bb, costs, bt.initial_cash).total_return
        m["excess_vs_bench"] = perf["total_return"] - m["bench_total_return"]

    m["buy_rate"] = float((pred == BUY).mean())

    known = ds.y.iloc[test].notna().to_numpy()
    yt, yp = ds.y.iloc[test].to_numpy()[known], pred.to_numpy()[known]
    m["accuracy"] = float((yt == yp).mean()) if known.any() else float("nan")
    m["buy_precision"] = float((yt[yp == BUY] == BUY).mean()) if (yp == BUY).any() else float("nan")
    m["test_buy_base_rate"] = float((yt == BUY).mean()) if known.any() else float("nan")
    return WindowResult(m, strat, bh, pred)


def _cash_for(cash: CashRate | None, index: pd.Index) -> pd.Series:
    return (cash or zero_cash(pd.DatetimeIndex(index))).on(index)


def _sharpe(res: LedgerResult) -> float:
    return sharpe_of_returns(res.excess_returns)


def _benchmark_window(benchmark_bars: pd.DataFrame | None, index: pd.Index) -> pd.DataFrame | None:
    if benchmark_bars is None or len(index) < 2:
        return None
    aligned = benchmark_bars.reindex(index)
    tradable = tradable_mask(aligned)
    if not tradable[0] or not tradable[-1]:
        log.warning("benchmark unavailable: missing a bar at the evaluation boundary")
        return None
    return aligned


def continuous_report(
    bars: pd.DataFrame,
    signals: pd.Series,
    cfg: Config,
    benchmark_bars: pd.DataFrame | None = None,
    cash: CashRate | None = None,
) -> tuple[dict[str, Any], LedgerResult]:
    """Replay dated predictions through one ledger and compare with baselines.

    Candidate, target buy-and-hold, SPY buy-and-hold, all-cash and the random
    portfolios all run through :func:`run_ledger` with the same costs, fills and
    cash rate. Sharpe is net of costs and measured against cash.
    """
    bt = cfg.backtest
    costs = _costs(cfg)
    n = len(bars)
    _require_cash(cfg, cash)
    rf = _cash_for(cash, bars.index)
    trad = tradable_mask(bars)
    events: list[dict] = []
    plan = plan_from_signals(
        signals.reindex(bars.index), cfg.labels.horizon, bt.exit_rule, trad, events
    )
    kw: dict[str, Any] = {"initial_cash": bt.initial_cash}
    strat = run_ledger(bars, plan, costs, rf, position_fraction=bt.position_fraction, **kw)
    strat.events = sorted(events + strat.events, key=lambda event: event["date"])
    bh = run_ledger(bars, buy_and_hold_plan(n, trad), costs, rf, **kw)
    cash_only = run_ledger(bars, [], costs, rf, **kw)

    def _block(prefix: str, res: LedgerResult) -> dict[str, float]:
        return {
            f"{prefix}_total_return": res.total_return,
            f"{prefix}_cagr": cagr(res.equity),
            f"{prefix}_sharpe": _sharpe(res),
            f"{prefix}_max_dd": max_drawdown(res.equity),
        }

    years = (n - 1) / TRADING_DAYS
    m: dict[str, Any] = {
        "oos_start": str(bars.index[0].date()),
        "oos_end": str(bars.index[-1].date()),
        "oos_sessions": n,
        "oos_sessions_without_bar": int((~trad).sum()),
        "missing_session_policy": "skip entry / carry exit to next open",
        "entries_skipped": sum(e["event"] == "entry_skipped" for e in events),
        "exits_carried": sum(e["event"] == "exit_carried" for e in events),
        "terminal_shares": strat.terminal_shares,
        "entries_filled": strat.entries_filled,
        "exits_filled": strat.exits_filled,
        "execution_prices": strat.basis,
        "dividends_received": strat.dividends_received,
        **_block("oos_strat", strat),
        **_block("oos_bh", bh),
        "oos_cash_total_return": cash_only.total_return,
        "cash_yield": annualised(rf),
        "excess_vs_bh": strat.total_return - bh.total_return,
        "excess_vs_cash": strat.total_return - cash_only.total_return,
        "mean_exposure": float(strat.exposure.mean()),
        "total_trades": len(strat.trades),
        "hit_rate": float((strat.trades["return"] > 0).mean())
        if len(strat.trades)
        else float("nan"),
        "turnover_per_year": (
            strat.traded_notional / float(strat.equity.mean()) / years
            if years > 0
            else float("nan")
        ),
    }
    bb = _benchmark_window(benchmark_bars, bars.index)
    m["benchmark_available"] = bb is not None
    if bb is not None:
        spy = run_ledger(bb, buy_and_hold_plan(n, tradable_mask(bb)), costs, rf, **kw)
        m.update(
            {
                "oos_bench_total_return": spy.total_return,
                "oos_bench_cagr": cagr(spy.equity),
                "oos_bench_sharpe": _sharpe(spy),
                "excess_vs_bench": strat.total_return - spy.total_return,
            }
        )
    elif benchmark_bars is not None:
        for metric in (
            "oos_bench_total_return",
            "oos_bench_cagr",
            "oos_bench_sharpe",
            "excess_vs_bench",
        ):
            m[metric] = float("nan")
    if bt.n_random > 0 and plan:
        rp = random_portfolio_test(
            bars,
            plan,
            costs,
            _sharpe,
            rf,
            n_draws=bt.n_random,
            seed=bt.seed,
            position_fraction=bt.position_fraction,
            **kw,
        )
        m.update(
            {
                "random_p_value": rp["p_value"],
                "random_percentile": rp["percentile"],
                "random_median_sharpe": rp["median"],
                "random_mean_return": rp["mean_total_return"],
                "excess_vs_random": strat.total_return - rp["mean_total_return"],
                "random_draws": int(rp["n_draws"]),
                "random_requested": bt.n_random,
            }
        )
    if cash is not None:
        m["cash_source"] = cash.source
        if cash.crosscheck:
            m["cash_crosscheck_over_tol"] = cash.crosscheck["n_over_tolerance"]
            m["cash_crosscheck_max_bps"] = cash.crosscheck["max_abs_diff_bps"]
    return m, strat


def walk_forward(
    ds: Dataset,
    cfg: Config,
    benchmark_bars: pd.DataFrame | None = None,
    cash: CashRate | None = None,
) -> dict:
    """Purged walk-forward. Folds pick the model for each date; results come from
    one continuous ledger over the whole out-of-sample period."""
    pre = load_prereg()
    cut = pd.Timestamp(pre.holdout_start)
    dates = _require_research_dataset(ds, cut, "walk-forward beyond the pinned development period")
    dev_end, holdout_start = _dataset_bounds(ds, cfg)
    pinned_dev_end = dev_end_by_date(dates, pd.Timestamp(pre.dev_oos_end))
    bounds = (min(dev_end, pinned_dev_end), holdout_start)
    if benchmark_bars is not None:
        benchmark_bars = before_date(benchmark_bars, cut)
    if cash is not None:
        covered = before_date(cash.returns, cut)
        if len(covered) != len(cash.returns):
            cash = CashRate(covered, cash.source)
    plan = walk_forward_plan(
        len(ds.X),
        ds.label_end,
        ds.has_label,
        cfg.cv.n_splits,
        cfg.cv.min_train_fraction,
        cfg.embargo,
        cfg.cv.holdout_bars,
        bounds=bounds,
    )
    windows = [_score_window(ds, f.train, f.test, cfg, benchmark_bars) for f in plan.folds]
    folds = [{"fold": i + 1, **w.metrics} for i, w in enumerate(windows)]
    df = pd.DataFrame(folds)
    test_idx = np.concatenate([f.test for f in plan.folds])
    if not (np.diff(test_idx) == 1).all():
        raise RuntimeError("walk-forward test windows must be contiguous for one ledger")
    oos_bars = ds.bars.iloc[test_idx]
    signals = pd.concat([w.predictions for w in windows])
    report, strat = continuous_report(oos_bars, signals, cfg, benchmark_bars, cash)
    summary = {
        "ticker": ds.ticker,
        "folds": len(folds),
        "dev_period": f"{ds.X.index[0].date()} -> {ds.X.index[plan.dev_end - 1].date()}",
        "holdout_period": _holdout_label(ds, plan),
        **report,
        # Per-fold numbers: diagnostics only (each fold simulated on its own).
        "folds_beating_bh": int((df["excess_vs_bh"] > 0).sum()),
        "mean_fold_excess_vs_bh": float(df["excess_vs_bh"].mean()),
    }
    return {
        "summary": summary,
        "folds": folds,
        "oos_returns": strat.excess_returns,
        "session_events": strat.events,
    }


def _holdout_label(ds: Dataset, plan: Any) -> str:
    if ds.bounds is not None:
        pre = load_prereg()
        gap = len(ds.X) - plan.dev_end
        return (
            f"{pre.holdout_start} -> {pre.holdout_end} (pinned by pre-registration; "
            f"{gap} embargo sessions before it)"
        )
    if len(plan.holdout):
        return f"{ds.X.index[plan.holdout[0]].date()} -> {ds.X.index[-1].date()} (locked)"
    return "none"


def research_dataset(
    ticker: str, bars: dict[str, pd.DataFrame], cfg: Config, context: dict[str, str]
) -> Dataset:
    """Dataset for research paths: nothing dated on or after the pinned holdout start,
    development ending on the pre-registered dev end (then the embargo)."""
    pre = load_prereg()
    ds = make_dataset(ticker, bars, cfg, context, data_end=pd.Timestamp(pre.holdout_start))
    dev_end = dev_end_by_date(pd.DatetimeIndex(ds.X.index), pd.Timestamp(pre.dev_oos_end))
    ds.bounds = (dev_end, len(ds.X))
    return ds


def _require_research_dataset(ds: Dataset, cut: pd.Timestamp, operation: str) -> pd.DatetimeIndex:
    for index in (ds.X.index, ds.y.index, ds.bars.index, *(f.index for f in ds.inputs.values())):
        if not before_date_mask(index, cut).all():
            raise FrozenCandidateRequiredError(operation)
    if not ds.X.index.equals(ds.y.index) or not ds.X.index.equals(ds.bars.index):
        raise ValueError("research features, labels and bars must share the same index")
    dates = local_session_dates(ds.X.index)
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("research dates must be unique and chronological")
    if ds.label_end.shape != (len(dates),) or not np.issubdtype(ds.label_end.dtype, np.integer):
        raise ValueError("research label endpoints must be integer positions on the date index")
    decisions = np.flatnonzero(ds.has_label)
    endpoints = ds.label_end[decisions]
    if (endpoints <= decisions).any() or (endpoints >= len(dates)).any():
        raise FrozenCandidateRequiredError(operation)
    return dates


def _dataset_bounds(ds: Dataset, cfg: Config) -> tuple[int, int]:
    bounds = ds.bounds
    if bounds is None:
        bounds = holdout_bounds(len(ds.X), cfg.cv.holdout_bars, cfg.embargo)
    dev_end, holdout_start = bounds
    if not 0 <= dev_end <= holdout_start <= len(ds.X):
        raise ValueError("invalid research dataset bounds")
    return bounds


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def trials_path(cfg: Config | None = None) -> Path:
    """The fixed runtime trial ledger (``<repo>/ledgers/trials.jsonl``).

    ``cfg`` is ignored: the ledger used to live under ``artifacts_dir``, which the
    config could move (audit C1).
    """
    from trader.prereg import trial_paths

    return trial_paths().runtime


def apply_deflated_sharpe(cfg: Config, results: list[dict], trial_class: str = EXPLORATORY) -> int:
    """Add both DSRs and pick the headline.

    * ``dsr_phase2_only``: N = Phase 2 trials (at least 1), variance floored.
    * ``dsr_all_trials``: N = every logged trial, retired exploratory ones included.

    The headline ``dsr``/``n_trials``/``sr0_annual`` is the Phase 2-only DSR only for a
    registered Phase 2 trial (``trial_class == "phase2"``).
    Every other run is exploratory and gets the all-trials-deflated DSR as its headline,
    so an undeflated N = 1 DSR is never the headline of an exploratory run.
    Returns the headline N.
    """
    inputs = dsr_inputs(
        collect_trials(),
        {
            (cfg.experiment_hash(), r["summary"]["ticker"]): r["summary"]["oos_strat_sharpe"]
            for r in results
        },
        trial_class,
    )
    phase2_run = trial_class == PHASE2
    for r in results:
        p2 = deflated_sharpe(r["oos_returns"], inputs["n_phase2"], inputs["var_phase2"])
        all_ = deflated_sharpe(r["oos_returns"], inputs["n_all"], inputs["var_all"])
        head = p2 if phase2_run else all_
        r["summary"].update(
            {
                "trial_class": PHASE2 if phase2_run else EXPLORATORY,
                "dsr_headline": "phase2_only" if phase2_run else "all_trials",
                "n_trials": inputs["n_phase2"] if phase2_run else inputs["n_all"],
                "psr": p2.get("psr", float("nan")),
                "dsr": head["dsr"],
                "sr0_annual": head.get("sr0_annual", float("nan")),
                "n_trials_phase2": inputs["n_phase2"],
                "dsr_phase2_only": p2["dsr"],
                "sr0_phase2_annual": p2.get("sr0_annual", float("nan")),
                "n_trials_all": inputs["n_all"],
                "dsr_all_trials": all_["dsr"],
                "sr0_all_annual": all_.get("sr0_annual", float("nan")),
            }
        )
    return int(inputs["n_phase2"] if phase2_run else inputs["n_all"])


def _require_cash(cfg: Config, cash: CashRate | None) -> None:
    if cfg.backtest.cash == "dtb3" and cash is None:
        raise ValueError(
            "backtest.cash is 'dtb3' but no cash series was passed; load it with "
            "trader.data.rates.load_cash_rate (or set backtest.cash: zero)"
        )


def evaluate_config(
    cfg: Config,
    bars: dict[str, pd.DataFrame],
    context: dict[str, str],
    data_snapshot: str | None = None,
    cash: CashRate | None = None,
    trial_class: str = EXPLORATORY,
) -> tuple[list[dict], int, RunLogger]:
    """Walk-forward exploratory evaluation on data before the pinned holdout."""
    if trial_class != EXPLORATORY:
        raise FrozenCandidateRequiredError("non-exploratory evaluate_config")
    _require_cash(cfg, cash)
    cut = pd.Timestamp(load_prereg().holdout_start)
    bars = {ticker: before_date(frame, cut) for ticker, frame in bars.items()}
    bench = bars.get(cfg.benchmark) if cfg.benchmark else None
    with tracked_run(cfg, "evaluate", git_sha=_git_sha(), data_snapshot=data_snapshot) as run:
        results = []
        for t in cfg.tickers:
            ds = research_dataset(t, bars, cfg, context)
            results.append(walk_forward(ds, cfg, bench if t != cfg.benchmark else None, cash))
        n_trials = apply_deflated_sharpe(cfg, results, trial_class)
        for r in results:
            r.pop("oos_returns", None)
            run.folds(r["summary"]["ticker"], r["folds"])
            run.summary(r["summary"]["ticker"], r["summary"])
        run.tags({"n_trials": n_trials})
        run.json(results, "results.json")
        trial_no = append_trial(
            new_trial_record(cfg, results, trial_class, run.run_id, data_snapshot)
        )
        run.tags({"trial_number": trial_no, "trial_class": trial_class})
    return results, trial_no, run


def holdout_dataset(
    ticker: str, bars: dict[str, pd.DataFrame], cfg: Config, context: dict[str, str]
) -> Dataset:
    """Reject legacy holdout dataset construction outside the frozen runner."""
    raise FrozenCandidateRequiredError("holdout_dataset")


def score_holdout(
    datasets: dict[str, Dataset],
    cfg: Config,
    benchmark_bars: pd.DataFrame | None = None,
    force: bool = False,
    data_snapshot: str | None = None,
    cash: CashRate | None = None,
) -> dict:
    """Reject legacy single-ticker holdout scoring outside the frozen runner."""
    raise FrozenCandidateRequiredError("score_holdout")


def model_id(ds: Dataset, cfg: Config, code: str | None = None) -> str:
    """Identity of a trained model: config + code + every input series.

    The experiment hash alone is not enough: the same config refit after a data
    refresh, or on a different context series, is a different model.
    """
    payload = {
        "experiment": cfg.experiment_hash(),
        "code": code if code is not None else code_hash(),
        "inputs": ds.input_hashes,
    }
    blob = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def train_and_save(ds: Dataset, cfg: Config, include_holdout: bool = False) -> Path:
    """Fit on purged development rows and save model + card.

    The model is saved under ``models/<ticker>/<model_id>`` where the id covers
    the config, the code and the content of every input series (context included),
    so a refit on refreshed data never overwrites an older model.

    Research callers pass a dataset from :func:`research_dataset`, which excludes
    data from the pinned holdout. Training with the holdout requires the frozen
    candidate runner.
    """
    if include_holdout:
        raise FrozenCandidateRequiredError("train_and_save(include_holdout=True)")
    pre = load_prereg()
    cut = pd.Timestamp(pre.holdout_start)
    operation = "training beyond the pinned development period"
    dates = _require_research_dataset(ds, cut, operation)
    dev_end, holdout_start = _dataset_bounds(ds, cfg)
    train = purged_train_indices(dev_end, holdout_start, ds.label_end, cfg.embargo, ds.has_label)
    if len(train) == 0:
        raise ValueError("no labeled development rows are available for training")
    if (dates[train] > pd.Timestamp(pre.dev_oos_end)).any():
        raise FrozenCandidateRequiredError(operation)
    model = make_model(cfg.model.name, cfg.model.params, cfg.model.random_state)
    model.fit(ds.X.iloc[train], ds.y.iloc[train].astype(int))
    code = code_hash()
    mid = model_id(ds, cfg, code)
    out = Path(cfg.artifacts_dir) / "models" / ds.ticker / mid
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    card = {
        "ticker": ds.ticker,
        "model_id": mid,
        "experiment": cfg.experiment_hash(),
        "code_hash": code,
        "inputs": ds.input_hashes,
        "data_snapshot": ds.input_snapshot,
        "git_sha": _git_sha(),
        "created": datetime.now(UTC).isoformat(),
        "features": list(ds.X.columns),
        "labels": cfg.labels.model_dump(),
        "model": cfg.model.model_dump(),
        "train_period": [str(ds.X.index[train[0]].date()), str(ds.X.index[train[-1]].date())],
        "includes_holdout": False,
        "bars_hash": bars_hash(ds.bars),
        "approved": False,
    }
    with tracked_run(cfg, "train", git_sha=card["git_sha"], bars_hash=card["bars_hash"]) as run:
        card["mlflow_run_id"] = run.run_id
        run.json(card, "model_card.json")
    (out / "model_card.json").write_text(json.dumps(redact(card), indent=2, default=str))
    return out
