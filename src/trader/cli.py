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
from trader.data.quality import flag_bars
from trader.data.rates import IRX, CashRate, load_cash_rate
from trader.data.snapshots import record_snapshot
from trader.data.store import DownloadError, cache_info, load_bars, load_bars_report
from trader.dataset import make_dataset
from trader.features.build import required_context
from trader.prereg import load_prereg
from trader.redact import redact
from trader.tracking import display_uri


def _load(cfg: Config, args: argparse.Namespace) -> tuple[dict, dict]:
    if cfg.data.source == "alpaca":
        logging.getLogger(__name__).warning(
            "data.source alpaca uses the free IEX feed (a small share of consolidated "
            "volume, history from 2016) and is cached separately under alpaca_iex/; "
            "research and the pre-registration use Yahoo (audit L7)"
        )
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


def before_holdout(frames: dict, end: pd.Timestamp) -> dict:
    """Drop rows dated on or after ``end`` (the pinned holdout start)."""
    return {t: f.loc[f.index < end] for t, f in frames.items()}


def _cash(
    cfg: Config,
    args: argparse.Namespace,
    bars: dict,
    end: pd.Timestamp | None = None,
) -> CashRate | None:
    """FRED DTB3 cash returns on the sessions spanned by ``bars`` (None if disabled).

    ``end`` cuts the sessions (research paths pass the pinned holdout start).
    """
    if cfg.backtest.cash != "dtb3":
        return None
    from trader.data.calendar import sessions

    if end is not None:
        bars = before_holdout(bars, end)

    first = min(b.index[0] for b in bars.values() if len(b))
    last = max(b.index[-1] for b in bars.values() if len(b))
    irx = None
    if cfg.data.source == "yahoo":  # cross-check / fallback; never fatal
        try:
            irx = load_bars([IRX], cfg.data, offline=args.offline)[IRX]["close"]
        except Exception as exc:
            logging.getLogger(__name__).warning("no ^IRX cross-check: %s", exc)
    return load_cash_rate(
        sessions(first, last, cfg.data.calendar),
        cfg.data.cache_dir,
        offline=args.offline,
        irx=irx,
        tolerance_bps=cfg.backtest.cash_crosscheck_bps,
        max_ffill=cfg.data.max_ffill_days,
    )


def _snapshot(
    cfg: Config,
    bars: dict,
    cash: CashRate | None,
    kind: str,
    cut_before: pd.Timestamp | None = None,
) -> str:
    """Record every input of a run as an immutable snapshot; return its id.

    The id is ``snapshot_hash`` over the frames (unchanged from earlier
    versions); the manifest under ``data.snapshot_dir`` lets the exact frames be
    restored with ``trader.data.snapshots.load_snapshot``.
    """
    frames = dict(bars)
    if cash is not None:
        frames["__cash__"] = cash.returns.to_frame()
    quality = {
        t: {k: len(v) for k, v in flag_bars(f, t).items()} for t, f in bars.items() if len(f)
    }
    extra = {
        "source": cfg.data.source,
        "cut_before": str(cut_before.date()) if cut_before is not None else None,
    }
    return record_snapshot(frames, cfg.data.snapshot_dir, kind, quality=quality, extra=extra)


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
    if "random_p_value" in out:  # resolves to 1/(n+1); two decimals would print 0.00
        out["random_p_value"] = out["random_p_value"].map(lambda v: f"{v:.3f}")
    return out.to_string(index=False, float_format=lambda v: f"{v:.2f}")


def cmd_download(args: argparse.Namespace) -> int:
    cfg = _config(args)
    context = required_context(cfg.features.columns, cfg.features.context)
    tickers = list(cfg.tickers) + list(context.values())
    if cfg.benchmark:
        tickers.append(cfg.benchmark)
    try:
        bars, report = load_bars_report(
            tickers, cfg.data, refresh=True, offline=args.offline, trading_mode=cfg.trading.mode
        )
    except DownloadError as exc:
        for t, why in sorted(exc.failures.items()):
            print(f"FAILED {t:10s} {why}")
        print(f"{len(exc.failures)} ticker(s) failed; the others were cached", file=sys.stderr)
        return 1
    for m in cache_info(bars, cfg.data):
        q = report.quality.get(m["ticker"])
        print(
            f"{m['ticker']:10s} {m['rows']:5d} bars  {m['first_date']} -> {m['last_date']}  "
            f"downloaded {m['downloaded_at']}  hash {m['content_hash']}  "
            f"{q.line() if q else ''}  {m['path']}"
        )
    for w in report.warnings:
        print(f"WARNING {w}")
    print(f"snapshot {_snapshot(cfg, bars, None, 'download')}")
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    cfg = _config(args)
    bars, context = _load(cfg, args)
    bars = before_holdout(bars, pd.Timestamp(load_prereg().holdout_start))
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
    holdout_start = pd.Timestamp(load_prereg().holdout_start)
    bars = before_holdout(bars, holdout_start)
    cash = _cash(cfg, args, bars, end=holdout_start)
    snapshot = _snapshot(cfg, bars, cash, "evaluate", cut_before=holdout_start)
    trial_class = "phase2" if args.phase2 else "exploratory"
    results, trial_no, run = evaluate_config(cfg, bars, context, snapshot, cash, trial_class)
    for res in results:
        t = res["summary"]["ticker"]
        folds = pd.DataFrame(res["folds"])
        cols = [
            "fold", "test_start", "test_end", "gap_bars", "strat_total_return", "bh_total_return",
            "excess_vs_bh", "excess_vs_bench", "strat_sharpe", "bh_sharpe",
            "strat_max_drawdown", "strat_n_trades", "strat_hit_rate", "buy_rate", "accuracy",
        ]  # fmt: skip
        cols = [c for c in cols if c in folds]
        pct = [c for c in cols if c not in ("fold", "test_start", "test_end", "gap_bars",
                                            "strat_n_trades", "strat_sharpe", "bh_sharpe")]  # fmt: skip
        print(f"\n=== {t}: per-fold diagnostics, each fold simulated on its own "
              f"({cfg.model.name}, embargo {cfg.embargo} bars, "
              f"{cfg.backtest.commission_bps + cfg.backtest.slippage_bps:g} bps/side) ===")  # fmt: skip
        print(_fmt(folds[cols], pct))
    summary = pd.DataFrame([r["summary"] for r in results])
    first = summary.iloc[0]
    print(
        f"\n=== Continuous out-of-sample ledger {first['oos_start']} -> {first['oos_end']} "
        f"({int(first['oos_sessions'])} sessions; dev period only; cash "
        f"{first.get('cash_source', 'zero')} at {first['cash_yield'] * 100:.2f}%/yr) ==="
    )
    main = [
        "ticker", "oos_strat_total_return", "oos_bh_total_return", "oos_bench_total_return",
        "oos_cash_total_return", "excess_vs_bh", "excess_vs_bench", "oos_strat_cagr",
        "oos_bh_cagr", "oos_strat_sharpe", "oos_bh_sharpe", "oos_bench_sharpe",
        "oos_strat_max_dd", "oos_bh_max_dd", "mean_exposure", "total_trades",
    ]  # fmt: skip
    stats = [
        "ticker", "random_p_value", "random_percentile", "random_median_sharpe",
        "excess_vs_random", "turnover_per_year", "hit_rate", "n_trials", "psr", "dsr",
        "sr0_annual", "dsr_headline", "n_trials_phase2", "dsr_phase2_only", "n_trials_all", "dsr_all_trials", "folds_beating_bh", "mean_fold_excess_vs_bh",
    ]  # fmt: skip
    for cols in (main, stats):
        cols = [c for c in cols if c in summary]
        pct = [c for c in cols if any(k in c for k in ("return", "excess", "cagr", "max_dd",
                                                       "exposure", "hit", "percentile"))]  # fmt: skip
        print(_fmt(summary[cols], pct))
        print()
    print("Sharpe is net of costs and in excess of cash. Per-fold numbers are diagnostics only.")
    if "execution_prices" in summary:
        basis = ", ".join(
            f"{r['ticker']}={r['execution_prices']}" for r in summary.to_dict("records")
        )
        print(
            f"Execution prices: {basis} (features use adjusted prices). Missing sessions: "
            f"{int(summary['oos_sessions_without_bar'].sum())} without a bar, "
            f"{int(summary['entries_skipped'].sum())} entries skipped, "
            f"{int(summary['exits_carried'].sum())} exits carried to the next open."
        )
    if "random_draws" in summary:
        print(f"Random portfolios: {int(first['random_draws'])} draws matched on exposure and "
              f"turnover (seed {cfg.backtest.seed}); p = (1 + draws >= candidate) / (n + 1).")  # fmt: skip
    if "cash_crosscheck_over_tol" in summary:
        print(f"Cash cross-check vs ^IRX: {int(first['cash_crosscheck_over_tol'])} sessions over "
              f"{cfg.backtest.cash_crosscheck_bps:g} bps (max {first['cash_crosscheck_max_bps']:.1f} bps).")  # fmt: skip
    print(
        "\nholdout (not scored):",
        "; ".join(f"{s['ticker']} {s['holdout_period']}" for s in summary.to_dict("records")),
    )
    n_trials = int(summary["n_trials"].iloc[0])
    n_all = int(summary["n_trials_all"].iloc[0])
    mode = str(summary["dsr_headline"].iloc[0]) if "dsr_headline" in summary else "all_trials"
    if mode == "phase2_only":
        dsr_note = (
            f"Registered Phase 2 trial: headline DSR counts {n_trials} Phase 2 trial(s); "
            f"dsr_all_trials counts all {n_all} logged trials."
        )
    else:
        dsr_note = (
            f"Exploratory run: headline DSR is dsr_all_trials, deflated by all {n_all} logged "
            "trials including the retired exploratory ones; dsr_phase2_only is secondary "
            f"({int(summary['n_trials_phase2'].iloc[0])} Phase 2 trial(s))."
        )
    print(f"\ntrial #{trial_no} logged to {trials_path()} (experiment {cfg.experiment_hash()}, "
          f"data snapshot {snapshot}). {dsr_note}")  # fmt: skip
    if run.active:
        print(f"MLflow run {run.run_id} ({display_uri(cfg)})")
    if args.json:
        Path(args.json).write_text(json.dumps(redact(results), indent=2, default=str))
    return 0


def cmd_holdout(args: argparse.Namespace) -> int:
    from trader.evaluate import holdout_dataset, score_holdout

    cfg = _config(args)
    bars, context = _load(cfg, args)
    end = pd.Timestamp(load_prereg().holdout_end) + pd.Timedelta(days=1)
    bars = before_holdout(bars, end)
    cash = _cash(cfg, args, bars, end=end)
    bench = bars.get(cfg.benchmark) if cfg.benchmark else None
    datasets = {t: holdout_dataset(t, bars, cfg, context) for t in cfg.tickers}
    rec = score_holdout(
        datasets,
        cfg,
        bench,
        force=args.force,
        data_snapshot=_snapshot(cfg, bars, cash, "holdout", cut_before=end),
        cash=cash,
    )
    print(json.dumps(redact(rec), indent=2, default=str))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from trader.evaluate import holdout_dataset, research_dataset, train_and_save

    cfg = _config(args)
    bars, context = _load(cfg, args)
    for t in cfg.tickers:
        if args.include_holdout:
            ds = holdout_dataset(t, bars, cfg, context)
        else:
            ds = research_dataset(t, bars, cfg, context)
        snap = record_snapshot(ds.inputs, cfg.data.snapshot_dir, "train", extra={"ticker": t})
        out = train_and_save(ds, cfg, include_holdout=args.include_holdout)
        print("saved", out, f"(inputs snapshot {snap})")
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
    sp.add_argument(
        "--phase2",
        action="store_true",
        help="log this run as a Phase 2 panel trial (counts towards the headline DSR)",
    )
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
