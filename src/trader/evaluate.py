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
from trader.backtest.metrics import cagr, max_drawdown, performance, sharpe
from trader.config import Config
from trader.cv import holdout_bounds, purged_train_indices, walk_forward_plan
from trader.data.store import bars_hash
from trader.dataset import Dataset
from trader.labels import BUY
from trader.models import make_model

log = logging.getLogger(__name__)


@dataclass
class WindowResult:
    metrics: dict[str, Any]
    strategy: BacktestResult
    buy_hold: BacktestResult


def _costs(cfg: Config) -> Costs:
    return Costs(cfg.backtest.commission_bps, cfg.backtest.slippage_bps)


def _fit_predict(ds: Dataset, train: np.ndarray, test: np.ndarray, cfg: Config):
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
    run = dict(horizon=cfg.labels.horizon, costs=costs, initial_cash=bt.initial_cash)
    strat = run_backtest(
        pred, bars, exit_rule=bt.exit_rule, position_fraction=bt.position_fraction, **run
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
                    exit_rule="time",
                    position_fraction=bt.position_fraction,
                    **run,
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
    return {"summary": summary, "folds": folds}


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


def log_trial(cfg: Config, results: list[dict]) -> int:
    """Record every evaluated configuration. The trial count is what a deflated
    Sharpe ratio needs: the more configs you try, the higher the bar."""
    record = {
        "time": datetime.now(UTC).isoformat(),
        "experiment": cfg.experiment_hash(),
        "git_sha": _git_sha(),
        "config": cfg.model_dump(mode="json"),
        "summaries": [r["summary"] for r in results],
    }
    return _append_jsonl(Path(cfg.artifacts_dir) / "trials.jsonl", record)


def score_holdout(
    ds: Dataset, cfg: Config, benchmark_bars: pd.DataFrame | None = None, force: bool = False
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
    w = score_window(ds, train, test, cfg, benchmark_bars)
    record = {
        **key,
        "time": datetime.now(UTC).isoformat(),
        "experiment": cfg.experiment_hash(),
        "git_sha": _git_sha(),
        "prior_scores": len(prior),
        "metrics": w.metrics,
    }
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
    (out / "model_card.json").write_text(json.dumps(card, indent=2, default=str))
    return out
