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
from trader.data.calendar import sessions
from trader.data.quality import flag_bars
from trader.data.rates import IRX, CashRate, load_cash_rate
from trader.data.snapshots import record_snapshot
from trader.data.store import DownloadError, cache_info, load_bars, load_bars_report
from trader.dataset import make_dataset
from trader.features.build import required_context
from trader.holdout_guard import FrozenCandidateRequiredError
from trader.prereg import load_prereg
from trader.redact import redact
from trader.tracking import display_uri


def _load(cfg: Config, args: argparse.Namespace, cut_before: pd.Timestamp) -> tuple[dict, dict]:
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
        cut_before=cut_before,
    )
    return bars, context


def _cash(
    cfg: Config,
    args: argparse.Namespace,
    bars: dict,
    cut_before: pd.Timestamp,
) -> CashRate | None:
    """FRED DTB3 cash returns on the research sessions spanned by ``bars``."""
    if cfg.backtest.cash != "dtb3":
        return None
    first = min(b.index[0] for b in bars.values() if len(b))
    last = max(b.index[-1] for b in bars.values() if len(b))
    irx = None
    if cfg.data.source == "yahoo":  # cross-check / fallback; never fatal
        try:
            irx = load_bars([IRX], cfg.data, offline=args.offline, cut_before=cut_before)[IRX][
                "close"
            ]
        except Exception as exc:
            logging.getLogger(__name__).warning("no ^IRX cross-check: %s", type(exc).__name__)
    return load_cash_rate(
        sessions(first, last, cfg.data.calendar),
        cfg.data.cache_dir,
        offline=args.offline,
        irx=irx,
        tolerance_bps=cfg.backtest.cash_crosscheck_bps,
        max_ffill=cfg.data.max_ffill_days,
        calendar=cfg.data.calendar,
        cut_before=cut_before,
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
        out["random_p_value"] = out["random_p_value"].map(
            lambda v: f"{v:.3f}" if pd.notna(v) else "n/a"
        )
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
    bars, context = _load(cfg, args, pd.Timestamp(load_prereg().holdout_start))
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
    if args.phase2:
        raise FrozenCandidateRequiredError("trader evaluate --phase2")

    from trader.evaluate import evaluate_config, trials_path

    cfg = _config(args)
    holdout_start = pd.Timestamp(load_prereg().holdout_start)
    bars, context = _load(cfg, args, holdout_start)
    cash = _cash(cfg, args, bars, cut_before=holdout_start)
    snapshot = _snapshot(cfg, bars, cash, "evaluate", cut_before=holdout_start)
    results, trial_no, run = evaluate_config(cfg, bars, context, snapshot, cash)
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
    print(
        "Headline Sharpe is net of costs and in excess of cash. "
        "Per-fold diagnostics use zero cash yield."
    )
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
        unresolved = int((summary["terminal_shares"] > 0).sum())
        if unresolved:
            print(f"{unresolved} ticker(s) have positions still open at the final session.")
    for row in summary.to_dict("records"):
        if pd.notna(row.get("random_draws")):
            print(
                f"{row['ticker']} random portfolios: {int(row['random_draws'])}/"
                f"{int(row['random_requested'])} finite matched draws "
                f"(seed {cfg.backtest.seed})."
            )
    if "cash_crosscheck_over_tol" in summary:
        print(f"Cash cross-check vs ^IRX: {int(first['cash_crosscheck_over_tol'])} sessions over "
              f"{cfg.backtest.cash_crosscheck_bps:g} bps (max {first['cash_crosscheck_max_bps']:.1f} bps).")  # fmt: skip
    print(
        "\nholdout (not scored):",
        "; ".join(f"{s['ticker']} {s['holdout_period']}" for s in summary.to_dict("records")),
    )
    n_all = int(summary["n_trials_all"].iloc[0])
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
    raise FrozenCandidateRequiredError("trader holdout")


def cmd_train(args: argparse.Namespace) -> int:
    if args.include_holdout:
        raise FrozenCandidateRequiredError("trader train --include-holdout")

    from trader.evaluate import research_dataset, train_and_save

    cfg = _config(args)
    holdout_start = pd.Timestamp(load_prereg().holdout_start)
    bars, context = _load(cfg, args, holdout_start)
    for t in cfg.tickers:
        ds = research_dataset(t, bars, cfg, context)
        snap = record_snapshot(
            ds.inputs,
            cfg.data.snapshot_dir,
            "train",
            extra={"ticker": t, "cut_before": holdout_start.date().isoformat()},
        )
        out = train_and_save(ds, cfg)
        print("saved", out, f"(inputs snapshot {snap})")
    return 0


def _print_phase2_findings(report: dict) -> None:
    for key in ("blockers", "diagnostics"):
        for issue in report[key]:
            labels = " ".join(v for v in (issue.get("security_id"), issue.get("symbol")) if v)
            identity = f" ({labels})" if labels else ""
            print(f"{key[:-1]} {issue['code']}{identity}: {issue['message']}")
    for limitation in report["limitations"]:
        print(limitation)


def cmd_preflight_phase2(args: argparse.Namespace) -> int:
    from trader.preflight import run_preflight

    report = run_preflight(args.universe, args.cache_dir)
    if args.json:
        print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    else:
        window = report["window"]
        print(f"Phase 2 local data checks: {report['status']}")
        print(
            f"Development OOS {window['first_oos_decision']} through {window['dev_oos_end']}. "
            f"Input dates strictly before {window['cut_before']}."
        )
        rank = report["coverage"].get("rank")
        if rank is not None:
            print(
                f"Rebalance coverage: at least {rank['minimum_mapped_executable']} "
                f"mapped executable members at every check (top K = {window['top_k']})."
            )
        _print_phase2_findings(report)
    return 1 if report["blockers"] else 0


def cmd_prepare_phase2(args: argparse.Namespace) -> int:
    from trader.prepare import prepare_phase2

    report = prepare_phase2(args.universe, args.source_cache, args.output, args.yahoo_reference)
    if args.json:
        print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    else:
        print(f"Phase 2 development bundle: {report['status']}")
        if report["status"] == "prepared":
            print(f"Bundle ID: {report['bundle_id']}")
        _print_phase2_findings(report)
    return 1 if report["blockers"] else 0


def cmd_phase2_dev(args: argparse.Namespace) -> int:
    from trader.panel.registered import RegisteredRunRefused, run_registered_phase2_dev

    try:
        report = run_registered_phase2_dev(args.bundle, tracking=not args.no_tracking)
    except RegisteredRunRefused as exc:
        print(f"registered Phase 2 dev run refused: {exc}", file=sys.stderr)
        return 2
    g = report["gates"]
    verdict = "PASS" if g["passed"] else "FAIL"
    print(f"Registered Phase 2 dev trial #{report['trial_number']} on bundle {report['bundle_id']}")
    print(
        f"OOS {report['oos_start']} -> {report['oos_end']}: strategy "
        f"{report['oos_strat_total_return'] * 100:+.2f}%, SPY "
        f"{report.get('oos_spy_total_return', float('nan')) * 100:+.2f}%, cash "
        f"{report['oos_cash_total_return'] * 100:+.2f}%"
    )
    print(
        f"DSR (phase2 only, headline) {report['dsr']:.3f}; all trials {report['dsr_all_trials']:.3f}; "
        f"random-portfolio p {report['random_p_value']:.3f} ({report['random_draws']} draws)"
    )
    for name in ("dsr_at_least_min", "beats_spy", "random_p_below_max"):
        print(f"  gate {name}: {'pass' if g[name] else 'fail'}")
    print(f"gates: {verdict}. The holdout was not read, claimed or scored.")
    if report["mlflow_run_id"]:
        print(f"MLflow run {report['mlflow_run_id']}")
    for warning in report["warnings"]:
        print(f"WARNING {warning}")
    print("Back up the ledgers and MLflow store: trader backup create --upload")
    if args.json:
        try:
            Path(args.json).write_text(json.dumps(report, indent=2, default=str))
        except OSError as exc:
            print(
                f"trial #{report['trial_number']} WAS registered in ledgers/trials.jsonl, "
                f"but writing {args.json} failed: {exc}",
                file=sys.stderr,
            )
            return 1
    return 0


def _backup_root(args: argparse.Namespace) -> Path:
    if args.root is not None:
        return Path(args.root)
    from trader.prereg import repo_root

    return repo_root() or Path.cwd()


def cmd_backup(args: argparse.Namespace) -> int:
    from trader import backup

    try:
        if args.backup_action == "verify":
            manifest = backup.verify_snapshot(args.archive, args.manifest)
            totals = manifest["totals"]
            print(
                f"OK {args.archive}: {totals['files']} files, "
                f"{totals['trial_ledger_lines']} trial lines, "
                f"{totals['holdout_log_lines']} holdout-log lines"
            )
            return 0
        if args.backup_action == "restore":
            written = backup.restore_snapshot(args.archive, args.to, args.manifest)
            print(f"Restored {len(written)} files to {args.to}")
            return 0
        if args.backup_action == "list-remote":
            dest, _ = backup.drive_destination(args.remote, args.drive_path, args.folder_id)
            for name in backup.list_remote(
                remote=args.remote, drive_path=args.drive_path, folder_id=args.folder_id
            ):
                print(name)
            print(f"# {dest}", file=sys.stderr)
            return 0
        root = _backup_root(args)
        snap = backup.create_snapshot(root, Path(args.out), label=args.label)
        backup.verify_snapshot(snap.archive, snap.manifest_path)
        m = snap.manifest
        print(f"Snapshot {snap.name}")
        print(f"  archive:  {snap.archive} (sha256 {m['archive']['sha256']})")
        print(f"  manifest: {snap.manifest_path}")
        print(
            f"  files: {m['totals']['files']}, trial lines: {m['totals']['trial_ledger_lines']}, "
            f"holdout-log lines: {m['totals']['holdout_log_lines']}"
        )
        if m["missing"]:
            print(f"  not present (recorded as missing): {', '.join(m['missing'])}")
        if args.upload:
            dest = backup.upload_snapshot(
                snap.archive,
                snap.manifest_path,
                remote=args.remote,
                drive_path=args.drive_path,
                folder_id=args.folder_id,
            )
            print(f"  uploaded and verified in {dest}")
        return 0
    except backup.BackupError as exc:
        print(f"backup failed: {exc}", file=sys.stderr)
        return 1


def _add_backup_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    bp = sub.add_parser(
        "backup",
        help="snapshot the trial/holdout ledgers and MLflow store for Google Drive",
        description=(
            "Snapshot ledgers/trials.jsonl, ledgers/holdout_log.jsonl, mlruns/ and the "
            "committed trial ledger into a timestamped archive with a SHA-256 manifest. "
            "Never overwrites an earlier snapshot."
        ),
    )
    actions = bp.add_subparsers(dest="backup_action", required=True)

    def drive_opts(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--remote", help="rclone remote name (env TRADER_BACKUP_RCLONE_REMOTE, default gdrive)"
        )
        sp.add_argument(
            "--drive-path",
            help="folder under the remote (env TRADER_BACKUP_DRIVE_PATH, default ai-stock-trader/backups)",
        )
        sp.add_argument(
            "--folder-id",
            help="Drive folder id, overrides --drive-path (env TRADER_BACKUP_DRIVE_FOLDER_ID)",
        )

    sp = actions.add_parser("create", help="write a new snapshot (optionally upload it)")
    sp.add_argument(
        "--root", type=Path, help="repo root holding ledgers/ and mlruns/ (default: this checkout)"
    )
    sp.add_argument(
        "--out",
        type=Path,
        default=Path("backups"),
        help="local snapshot directory (default backups/)",
    )
    sp.add_argument("--label", help="optional letters/digits suffix for the snapshot name")
    sp.add_argument(
        "--upload", action="store_true", help="upload to Google Drive with rclone and verify"
    )
    drive_opts(sp)
    sp.set_defaults(func=cmd_backup)

    sp = actions.add_parser("verify", help="check a snapshot archive against its manifest")
    sp.add_argument("archive", type=Path)
    sp.add_argument(
        "--manifest", type=Path, help="sidecar manifest (default: alongside the archive)"
    )
    sp.set_defaults(func=cmd_backup)

    sp = actions.add_parser("restore", help="verify and extract a snapshot into a new directory")
    sp.add_argument("archive", type=Path)
    sp.add_argument("--to", type=Path, required=True, help="new directory to extract into")
    sp.add_argument("--manifest", type=Path)
    sp.set_defaults(func=cmd_backup)

    sp = actions.add_parser("list-remote", help="list snapshots in the Drive backup folder")
    drive_opts(sp)
    sp.set_defaults(func=cmd_backup)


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
        help="requires the frozen Phase 2 candidate runner (unavailable)",
    )
    sp.set_defaults(func=cmd_evaluate)
    sp = common(sub.add_parser("holdout", help="score the locked holdout (unavailable)"))
    sp.add_argument("--model", help="override model.name")
    sp.add_argument("--force", action="store_true", help="does not bypass the disabled runner")
    sp.set_defaults(func=cmd_holdout)
    sp = common(sub.add_parser("train", help="fit on the development period and save model + card"))
    sp.add_argument("--model", help="override model.name")
    sp.add_argument(
        "--include-holdout",
        action="store_true",
        help="requires the frozen Phase 2 candidate runner (unavailable)",
    )
    sp.set_defaults(func=cmd_train)
    sp = sub.add_parser(
        "preflight-phase2",
        help="check local development data coverage for the locked Phase 2 design",
        description="Read-only offline checks of local Phase 2 development inputs.",
        epilog=(
            "Universe JSON: schema_version=1, membership and yahoo_symbols sections. Each section "
            "declares source, version or reference, coverage_start, coverage_end, and intervals. "
            "Rows carry security_id, start, and end; Yahoo rows also carry symbol. Dates are "
            "YYYY-MM-DD, starts inclusive and ends exclusive. A null row end uses the section's "
            "coverage end. Supply development-only declarations and use stable security IDs."
        ),
    )
    sp.add_argument("--universe", type=Path, required=True, help="versioned local universe JSON")
    sp.add_argument("--cache-dir", type=Path, default=Path("data/raw"), help="local raw cache root")
    sp.add_argument("--json", action="store_true", help="print a strict JSON report")
    sp.set_defaults(func=cmd_preflight_phase2)
    sp = sub.add_parser(
        "prepare-phase2",
        help="package locally checked Phase 2 development inputs",
        description="Prepare an offline, bounded bundle from supplied Yahoo and FRED caches.",
        epilog=(
            "Use the same universe JSON as preflight-phase2. The Yahoo reference should identify "
            "the supplied acquisition of as-traded prices and actions. Both source and staged "
            "inputs must pass identical preflight checks before publication."
        ),
    )
    sp.add_argument("--universe", type=Path, required=True, help="versioned local universe JSON")
    sp.add_argument("--source-cache", type=Path, required=True, help="vetted local raw cache root")
    sp.add_argument(
        "--output", type=Path, required=True, help="new bundle directory under an existing parent"
    )
    sp.add_argument(
        "--yahoo-reference", required=True, help="credential-free reference for the Yahoo inputs"
    )
    sp.add_argument("--json", action="store_true", help="print a strict JSON report")
    sp.set_defaults(func=cmd_prepare_phase2)
    sp = sub.add_parser(
        "phase2-dev",
        help="run and register the locked Phase 2 candidate on a development bundle",
        description=(
            "Registered Phase 2 development trial: checks the pinned phase2.yaml hashes and a "
            "clean git tree, refuses a second Phase 2 trial, runs the locked panel, appends the "
            "trial to ledgers/trials.jsonl and logs it to MLflow. Never touches the holdout."
        ),
    )
    sp.add_argument("--bundle", type=Path, required=True, help="bundle from trader prepare-phase2")
    sp.add_argument("--json", type=Path, help="also write the full report to this JSON file")
    sp.add_argument("--no-tracking", action="store_true", help="skip MLflow logging")
    sp.set_defaults(func=cmd_phase2_dev)
    _add_backup_parser(sub)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    try:
        return args.func(args)
    except FrozenCandidateRequiredError as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
