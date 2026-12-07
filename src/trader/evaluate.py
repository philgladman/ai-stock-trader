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
from trader.backtest.engine import BacktestResult, buy_and_hold, random_entry_signals, run_backtest
from trader.backtest.metrics import (
    TRADING_DAYS,
    cagr,
    deflated_sharpe,
    max_drawdown,
    performance,
    sharpe,
)
from trader.config import Config
from trader.cv import holdout_bounds, purged_train_indices, walk_forward_plan
from trader.data.store import bars_hash
from trader.dataset import Dataset, make_dataset
from trader.labels import BUY
from trader.models import make_model
from trader.tracking import RunLogger, tracked_run

log = logging.getLogger(__name__)


@dataclass
class WindowResult:
    metrics: dict[str, Any]
    strategy: BacktestResult
    buy_hold: BacktestResult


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
    perf = performance(strat, bt.risk_free_rate)
    m.update({f"strat_{k}": v for k, v in perf.items()})
    bh_perf = performance(bh, bt.risk_free_rate)
    m.update({f"bh_{k}": bh_perf[k] for k in ("total_return", "sharpe", "max_drawdown")})
    m["excess_vs_bh"] = perf["total_return"] - bh_perf["total_return"]

    if benchmark_bars is not None:
        bb = benchmark_bars.reindex(bars.index).dropna(subset=["open", "close"])
        if len(bb) > 1:
            m["bench_total_return"] = buy_and_hold(bb, costs, bt.initial_cash).total_return
            m["excess_vs_bench"] = perf["total_return"] - m["bench_total_return"]

    buy_rate = float((pred == BUY).mean())
    m["buy_rate"] = buy_rate
    if bt.n_random > 0:
        rng = np.random.default_rng(bt.seed)
        rand = np.array(
            [
                run_backtest(
                    pd.Series(random_entry_signals(len(bars), buy_rate, rng), index=bars.index),
                    bars,
                    horizon=cfg.labels.horizon,
                    costs=costs,
                    exit_rule="time",
                    initial_cash=bt.initial_cash,
                    position_fraction=bt.position_fraction,
                ).total_return
                for _ in range(bt.n_random)
            ]
        )
        m["random_mean_return"] = float(rand.mean())
        m["excess_vs_random"] = perf["total_return"] - float(rand.mean())
        m["pct_random_beaten"] = float((perf["total_return"] > rand).mean())

    known = ds.y.iloc[test].notna().to_numpy()
    yt, yp = ds.y.iloc[test].to_numpy()[known], pred.to_numpy()[known]
    m["accuracy"] = float((yt == yp).mean()) if known.any() else float("nan")
    m["buy_precision"] = float((yt[yp == BUY] == BUY).mean()) if (yp == BUY).any() else float("nan")
    m["test_buy_base_rate"] = float((yt == BUY).mean()) if known.any() else float("nan")
    return WindowResult(m, strat, bh)


def _stitch(results: list[BacktestResult]) -> pd.Series:
    rets = pd.concat([r.equity.pct_change().fillna(0.0) for r in results])
    return (1 + rets).cumprod()


def walk_forward(ds: Dataset, cfg: Config, benchmark_bars: pd.DataFrame | None = None) -> dict:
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
    s_eq, b_eq = _stitch([w.strategy for w in windows]), _stitch([w.buy_hold for w in windows])
    rf = cfg.backtest.risk_free_rate
    summary = {
        "ticker": ds.ticker,
        "folds": len(folds),
        "dev_period": f"{ds.X.index[0].date()} -> {ds.X.index[plan.dev_end - 1].date()}",
        "holdout_period": (
            f"{ds.X.index[plan.holdout[0]].date()} -> {ds.X.index[-1].date()} (locked)"
            if len(plan.holdout)
            else "none"
        ),
        "mean_excess_vs_bh": float(df["excess_vs_bh"].mean()),
        "folds_beating_bh": int((df["excess_vs_bh"] > 0).sum()),
        "oos_strat_cagr": cagr(s_eq),
        "oos_bh_cagr": cagr(b_eq),
        "oos_strat_sharpe": sharpe(s_eq, rf),
        "oos_bh_sharpe": sharpe(b_eq, rf),
        "oos_strat_max_dd": max_drawdown(s_eq),
        "oos_bh_max_dd": max_drawdown(b_eq),
        "mean_exposure": float(df["strat_exposure"].mean()),
        "total_trades": int(df["strat_n_trades"].sum()),
        "hit_rate": float(df["strat_hit_rate"].mean()),
    }
    if "excess_vs_random" in df:
        summary["mean_excess_vs_random"] = float(df["excess_vs_random"].mean())
    if "excess_vs_bench" in df:
        summary["mean_excess_vs_bench"] = float(df["excess_vs_bench"].mean())
    return {"summary": summary, "folds": folds, "oos_returns": s_eq.pct_change().dropna()}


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


def evaluate_config(
    cfg: Config,
    bars: dict[str, pd.DataFrame],
    context: dict[str, str],
    data_snapshot: str | None = None,
) -> tuple[list[dict], int, RunLogger]:
    """Walk-forward every ticker, add DSR, log to MLflow and the trial log."""
    bench = bars.get(cfg.benchmark) if cfg.benchmark else None
    with tracked_run(cfg, "evaluate", git_sha=_git_sha(), data_snapshot=data_snapshot) as run:
        results = []
        for t in cfg.tickers:
            ds = make_dataset(t, bars, cfg, context)
            results.append(walk_forward(ds, cfg, bench if t != cfg.benchmark else None))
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
) -> dict:
    """Train on the purged development set, score the locked holdout once."""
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
        run.summary(f"{ds.ticker}/holdout", w.metrics)
        record = {
            **key,
            "time": datetime.now(UTC).isoformat(),
            "experiment": cfg.experiment_hash(),
            "git_sha": _git_sha(),
            "data_snapshot": data_snapshot,
            "mlflow_run_id": run.run_id,
            "prior_scores": len(prior),
            "metrics": w.metrics,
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
