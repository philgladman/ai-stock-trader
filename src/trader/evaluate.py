"""Walk-forward evaluation, locked-holdout scoring and model training."""

from __future__ import annotations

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
from trader.cv import holdout_bounds, purged_train_indices, walk_forward_plan
from trader.data.rates import CashRate, annualised, zero_cash
from trader.data.store import bars_hash
from trader.dataset import Dataset, make_dataset
from trader.labels import BUY
from trader.models import make_model
from trader.tracking import RunLogger, tracked_run

log = logging.getLogger(__name__)


@dataclass
class WindowResult:
    """One fold (or the holdout window) simulated on its own: diagnostics only."""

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
    return model, pred


def score_window(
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

    if benchmark_bars is not None:
        bb = benchmark_bars.reindex(bars.index).dropna(subset=["open", "close"])
        if len(bb) > 1:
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
    rf = _cash_for(cash, bars.index)
    plan = plan_from_signals(signals.reindex(bars.index), cfg.labels.horizon, bt.exit_rule)
    kw: dict[str, Any] = {"initial_cash": bt.initial_cash}
    strat = run_ledger(bars, plan, costs, rf, position_fraction=bt.position_fraction, **kw)
    bh = run_ledger(bars, buy_and_hold_plan(n), costs, rf, **kw)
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
    if benchmark_bars is not None:
        bb = benchmark_bars.reindex(bars.index)
        if bb[["open", "close"]].isna().any().any():
            log.warning("benchmark has %d missing sessions; dropped", int(bb["close"].isna().sum()))
            bb = bb.dropna(subset=["open", "close"])
        if len(bb) > 1:
            spy = run_ledger(bb, buy_and_hold_plan(len(bb)), costs, _cash_for(cash, bb.index), **kw)
            m.update(
                {
                    "oos_bench_total_return": spy.total_return,
                    "oos_bench_cagr": cagr(spy.equity),
                    "oos_bench_sharpe": _sharpe(spy),
                    "excess_vs_bench": strat.total_return - spy.total_return,
                }
            )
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
    plan = walk_forward_plan(
        len(ds.X),
        ds.label_end,
        ds.has_label,
        cfg.cv.n_splits,
        cfg.cv.min_train_fraction,
        cfg.embargo,
        cfg.cv.holdout_bars,
    )
    windows = [score_window(ds, f.train, f.test, cfg, benchmark_bars) for f in plan.folds]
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
        "holdout_period": (
            f"{ds.X.index[plan.holdout[0]].date()} -> {ds.X.index[-1].date()} (locked)"
            if len(plan.holdout)
            else "none"
        ),
        **report,
        # Per-fold numbers: diagnostics only (each fold simulated on its own).
        "folds_beating_bh": int((df["excess_vs_bh"] > 0).sum()),
        "mean_fold_excess_vs_bh": float(df["excess_vs_bh"].mean()),
    }
    return {"summary": summary, "folds": folds, "oos_returns": strat.excess_returns}


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def _append_jsonl(path: Path, record: dict) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(record, default=str) + "\n")
    with open(path) as fh:
        return sum(1 for _ in fh)


def trials_path(cfg: Config) -> Path:
    return Path(cfg.artifacts_dir) / "trials.jsonl"


def log_trial(
    cfg: Config,
    results: list[dict],
    mlflow_run_id: str | None = None,
    data_snapshot: str | None = None,
) -> int:
    """Record every evaluated configuration. The trial count is what a deflated
    Sharpe ratio needs: the more configs you try, the higher the bar."""
    record = {
        "time": datetime.now(UTC).isoformat(),
        "experiment": cfg.experiment_hash(),
        "git_sha": _git_sha(),
        "data_snapshot": data_snapshot,
        "mlflow_run_id": mlflow_run_id,
        "config": cfg.model_dump(mode="json"),
        "summaries": [r["summary"] for r in results],
    }
    return _append_jsonl(trials_path(cfg), record)


def trial_sharpes(path: Path) -> dict[tuple[str, str], float]:
    """Latest annualised OOS Sharpe per distinct (experiment, ticker) in the trial log.

    Each distinct pair is one strategy tried; re-running an identical config
    on the same ticker is not a new trial.
    """
    out: dict[tuple[str, str], float] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        for s in rec.get("summaries", []):
            sr = s.get("oos_strat_sharpe")
            if sr is not None and np.isfinite(sr):
                out[(rec["experiment"], s["ticker"])] = float(sr)
    return out


def apply_deflated_sharpe(cfg: Config, results: list[dict]) -> int:
    """Add DSR to each summary, counting prior trials plus this run's. Returns N."""
    trials = trial_sharpes(trials_path(cfg))
    for r in results:
        trials[(cfg.experiment_hash(), r["summary"]["ticker"])] = r["summary"]["oos_strat_sharpe"]
    n_trials = len(trials)
    per_period = np.array(list(trials.values())) / np.sqrt(TRADING_DAYS)
    var_sr = float(per_period.var(ddof=1)) if len(per_period) > 1 else 0.0
    for r in results:
        d = deflated_sharpe(r["oos_returns"], n_trials, var_sr)
        r["summary"].update(
            {
                "n_trials": n_trials,
                "psr": d.get("psr", float("nan")),
                "dsr": d["dsr"],
                "sr0_annual": d.get("sr0_annual", float("nan")),
            }
        )
    return n_trials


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
) -> tuple[list[dict], int, RunLogger]:
    """Walk-forward every ticker, add DSR, log to MLflow and the trial log."""
    _require_cash(cfg, cash)
    bench = bars.get(cfg.benchmark) if cfg.benchmark else None
    with tracked_run(cfg, "evaluate", git_sha=_git_sha(), data_snapshot=data_snapshot) as run:
        results = []
        for t in cfg.tickers:
            ds = make_dataset(t, bars, cfg, context)
            results.append(walk_forward(ds, cfg, bench if t != cfg.benchmark else None, cash))
        n_trials = apply_deflated_sharpe(cfg, results)
        for r in results:
            r.pop("oos_returns", None)
            run.folds(r["summary"]["ticker"], r["folds"])
            run.summary(r["summary"]["ticker"], r["summary"])
        run.tags({"n_trials": n_trials})
        run.json(results, "results.json")
        trial_no = log_trial(cfg, results, run.run_id, data_snapshot)
        run.tags({"trial_number": trial_no})
    return results, trial_no, run


def score_holdout(
    ds: Dataset,
    cfg: Config,
    benchmark_bars: pd.DataFrame | None = None,
    force: bool = False,
    data_snapshot: str | None = None,
    cash: CashRate | None = None,
) -> dict:
    """Train on the purged development set, score the locked holdout once."""
    _require_cash(cfg, cash)
    n = len(ds.X)
    dev_end, holdout_start = holdout_bounds(n, cfg.cv.holdout_bars, cfg.embargo)
    if holdout_start >= n:
        raise ValueError("cv.holdout_bars is 0; nothing to score")
    key = {"ticker": ds.ticker, "holdout_start": str(ds.X.index[holdout_start].date())}
    log_path = Path(cfg.artifacts_dir) / "holdout_log.jsonl"
    prior = []
    if log_path.exists():
        prior = [
            r
            for r in map(json.loads, log_path.read_text().splitlines())
            if all(r.get(k) == v for k, v in key.items())
        ]
    if prior and not force:
        raise RuntimeError(
            f"holdout for {key} was already scored {len(prior)}x "
            f"(experiments {[r['experiment'] for r in prior]}). Re-scoring after changes turns "
            "the holdout into a selection set. Pass --force only if you accept that."
        )
    train = purged_train_indices(dev_end, holdout_start, ds.label_end, cfg.embargo, ds.has_label)
    test = np.arange(holdout_start, n)
    with tracked_run(
        cfg,
        "holdout",
        git_sha=_git_sha(),
        data_snapshot=data_snapshot,
        holdout_ticker=ds.ticker,
        holdout_start=key["holdout_start"],
        prior_scores=len(prior),
        forced=bool(prior),
    ) as run:
        w = score_window(ds, train, test, cfg, benchmark_bars)
        ledger, _ = continuous_report(ds.bars.iloc[test], w.predictions, cfg, benchmark_bars, cash)
        run.summary(f"{ds.ticker}/holdout", ledger)
        record = {
            **key,
            "time": datetime.now(UTC).isoformat(),
            "experiment": cfg.experiment_hash(),
            "git_sha": _git_sha(),
            "data_snapshot": data_snapshot,
            "mlflow_run_id": run.run_id,
            "prior_scores": len(prior),
            "metrics": ledger,
            "window_diagnostics": w.metrics,
        }
        run.json(record, "holdout.json")
        # Write the guard record last-but-inside the run: if scoring crashed, no record.
        _append_jsonl(log_path, record)
    return record


def train_and_save(ds: Dataset, cfg: Config, include_holdout: bool = False) -> Path:
    """Fit on purged development rows (or all labelled rows) and save model + card."""
    n = len(ds.X)
    dev_end, holdout_start = holdout_bounds(n, cfg.cv.holdout_bars, cfg.embargo)
    if include_holdout:
        train = np.flatnonzero(ds.has_label)
    else:
        train = purged_train_indices(
            dev_end, holdout_start, ds.label_end, cfg.embargo, ds.has_label
        )
    model = make_model(cfg.model.name, cfg.model.params, cfg.model.random_state)
    model.fit(ds.X.iloc[train], ds.y.iloc[train].astype(int))
    out = Path(cfg.artifacts_dir) / "models" / ds.ticker / cfg.experiment_hash()
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    card = {
        "ticker": ds.ticker,
        "experiment": cfg.experiment_hash(),
        "git_sha": _git_sha(),
        "created": datetime.now(UTC).isoformat(),
        "features": list(ds.X.columns),
        "labels": cfg.labels.model_dump(),
        "model": cfg.model.model_dump(),
        "train_period": [str(ds.X.index[train[0]].date()), str(ds.X.index[train[-1]].date())],
        "includes_holdout": include_holdout,
        "bars_hash": bars_hash(ds.bars),
        "approved": False,
    }
    with tracked_run(cfg, "train", git_sha=card["git_sha"], bars_hash=card["bars_hash"]) as run:
        card["mlflow_run_id"] = run.run_id
        run.json(card, "model_card.json")
    (out / "model_card.json").write_text(json.dumps(card, indent=2, default=str))
    return out
