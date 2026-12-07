"""Command-line entry point: ``trader <command>``.

Replaces the old scripts:
  build_historical_features.py -> trader download / trader features
  train_signal_models.py       -> trader evaluate (walk-forward) / trader train
  backtest_saved_models.py     -> trader evaluate (it scored in-sample rows; removed)
  market_context_features.py   -> data.source: alpaca (trader.data.alpaca)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from trader.config import Config, load_config
from trader.data.store import cache_info, load_bars, snapshot_hash
from trader.dataset import make_dataset
from trader.features.build import required_context
from trader.tracking import resolve_uri


def _load(cfg: Config, args: argparse.Namespace) -> tuple[dict, dict]:
    context = required_context(cfg.features.columns, cfg.features.context)
    tickers = list(cfg.tickers) + list(context.values())
    if cfg.benchmark:
        tickers.append(cfg.benchmark)
    bars = load_bars(
        tickers,
        cfg.data,
        refresh=getattr(args, "refresh", False),
        offline=args.offline,
        trading_mode=cfg.trading.mode,
    )
    return bars, context


def _config(args: argparse.Namespace) -> Config:
    overrides = {}
    if getattr(args, "tickers", None):
        overrides["tickers"] = args.tickers
    cfg = load_config(args.config, **overrides)
    if getattr(args, "model", None):
        cfg.model.name = args.model
    if getattr(args, "no_tracking", False):
        cfg.tracking.enabled = False
    return cfg


def _fmt(df: pd.DataFrame, pct_cols: list[str]) -> str:
    out = df.copy()
    for c in pct_cols:
        if c in out:
            out[c] = out[c].map(lambda v: f"{v * 100:+.2f}%" if pd.notna(v) else "n/a")
    return out.to_string(index=False, float_format=lambda v: f"{v:.2f}")


def cmd_download(args: argparse.Namespace) -> int:
    cfg = _config(args)
    args.refresh = True
    bars, _ = _load(cfg, args)
    for m in cache_info(bars, cfg.data):
        print(
            f"{m['ticker']:10s} {m['rows']:5d} bars  {m['first_date']} -> {m['last_date']}  "
            f"downloaded {m['downloaded_at']}  hash {m['content_hash']}  {m['path']}"
        )
    print(f"snapshot {snapshot_hash(bars)}")
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    cfg = _config(args)
    bars, context = _load(cfg, args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in cfg.tickers:
        ds = make_dataset(t, bars, cfg, context)
        frame = ds.X.assign(close=ds.bars["close"], label=ds.y)
        path = out_dir / f"{t.lower()}_features.csv"
        frame.to_csv(path)
        print(f"wrote {path} {frame.shape}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from trader.evaluate import evaluate_config, trials_path

    cfg = _config(args)
    bars, context = _load(cfg, args)
    snapshot = snapshot_hash(bars)
    results, trial_no, run = evaluate_config(cfg, bars, context, snapshot)
    for res in results:
        t = res["summary"]["ticker"]
        folds = pd.DataFrame(res["folds"])
        cols = [
            "fold", "test_start", "test_end", "gap_bars", "strat_total_return", "bh_total_return",
            "excess_vs_bh", "excess_vs_bench", "excess_vs_random", "strat_sharpe", "bh_sharpe",
            "strat_max_drawdown", "strat_n_trades", "strat_hit_rate", "buy_rate", "accuracy",
        ]  # fmt: skip
        cols = [c for c in cols if c in folds]
        pct = [c for c in cols if c not in ("fold", "test_start", "test_end", "gap_bars",
                                            "strat_n_trades", "strat_sharpe", "bh_sharpe")]  # fmt: skip
        print(f"\n=== {t}: purged walk-forward ({cfg.model.name}, embargo {cfg.embargo} bars, "
              f"{cfg.backtest.commission_bps + cfg.backtest.slippage_bps:g} bps/side) ===")  # fmt: skip
        print(_fmt(folds[cols], pct))
    summary = pd.DataFrame([r["summary"] for r in results])
    print("\n=== Summary (out-of-sample, development period only) ===")
    scols = [c for c in summary.columns if c not in ("dev_period", "holdout_period")]
    pct = [c for c in scols if any(k in c for k in ("excess", "cagr", "max_dd", "exposure", "hit"))]
    print(_fmt(summary[scols], pct))
    print(
        "\nholdout (not scored):",
        "; ".join(f"{s['ticker']} {s['holdout_period']}" for s in summary.to_dict("records")),
    )
    n_trials = int(summary["n_trials"].iloc[0])
    print(f"\ntrial #{trial_no} logged to {trials_path(cfg)} (experiment {cfg.experiment_hash()}, "
          f"data snapshot {snapshot}). DSR counts {n_trials} distinct config x ticker trials.")  # fmt: skip
    if run.active:
        print(f"MLflow run {run.run_id} ({resolve_uri(cfg)})")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2, default=str))
    return 0


def cmd_holdout(args: argparse.Namespace) -> int:
    from trader.evaluate import score_holdout

    cfg = _config(args)
    bars, context = _load(cfg, args)
    bench = bars.get(cfg.benchmark) if cfg.benchmark else None
    for t in cfg.tickers:
        ds = make_dataset(t, bars, cfg, context)
        rec = score_holdout(
            ds,
            cfg,
            bench if t != cfg.benchmark else None,
            force=args.force,
            data_snapshot=snapshot_hash(bars),
        )
        print(json.dumps(rec, indent=2, default=str))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from trader.evaluate import train_and_save

    cfg = _config(args)
    bars, context = _load(cfg, args)
    for t in cfg.tickers:
        ds = make_dataset(t, bars, cfg, context)
        print("saved", train_and_save(ds, cfg, include_holdout=args.include_holdout))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="trader", description=(__doc__ or "trader").splitlines()[0])
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser) -> argparse.ArgumentParser:
        sp.add_argument("-c", "--config", default="configs/default.yaml")
        sp.add_argument("--tickers", nargs="+", help="override config tickers")
        sp.add_argument("--offline", action="store_true", help="use cached bars only")
        sp.add_argument("--no-tracking", action="store_true", help="skip MLflow logging")
        return sp

    common(
        sub.add_parser("download", help="download/refresh raw bars into the cache")
    ).set_defaults(func=cmd_download)
    sp = common(sub.add_parser("features", help="write the feature matrix per ticker to CSV"))
    sp.add_argument("--out", default="data/features")
    sp.set_defaults(func=cmd_features)
    sp = common(sub.add_parser("evaluate", help="purged walk-forward on the development period"))
    sp.add_argument("--model", help="override model.name")
    sp.add_argument("--json", help="also write full results to this JSON file")
    sp.set_defaults(func=cmd_evaluate)
    sp = common(sub.add_parser("holdout", help="score the locked holdout ONCE per config"))
    sp.add_argument("--model", help="override model.name")
    sp.add_argument("--force", action="store_true", help="re-score an already-scored holdout")
    sp.set_defaults(func=cmd_holdout)
    sp = common(sub.add_parser("train", help="fit on the development period and save model + card"))
    sp.add_argument("--model", help="override model.name")
    sp.add_argument("--include-holdout", action="store_true", help="only after holdout is scored")
    sp.set_defaults(func=cmd_train)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
