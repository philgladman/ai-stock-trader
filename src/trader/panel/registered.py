"""Registered Phase 2 development run of the locked candidate.

Unlike the exploratory ``run_phase2_panel``, this is the one registered Phase 2 trial
(``prereg/phase2.yaml`` ``trials.target_n: 1``). Before anything runs it requires a
clean git tree, the live ``code_hash()`` and ``Phase2Spec.config_hash()`` to equal the
hashes pinned in ``phase2.yaml``, and no Phase 2 trial in the ledgers yet. It runs the
locked panel on a verified bundle with the locked number of random portfolios, scores
the trial as ``phase2`` (headline DSR ``dsr_phase2_only``) and evaluates the three
locked pass gates. The trial is appended to the runtime ledger ``ledgers/trials.jsonl``
first, so the ledger stays the source of truth if MLflow logging fails afterwards.
It never reads, claims or scores the holdout.
"""

from __future__ import annotations

import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from trader.backtest.metrics import deflated_sharpe, sharpe_of_returns
from trader.panel.runner import run_phase2_panel
from trader.panel.spec import Phase2Spec
from trader.prereg import code_hash, load_prereg, read_jsonl, run_manifest, trial_paths
from trader.redact import redact
from trader.trials import PHASE2, append_trial, collect_trials, dsr_inputs

TICKER = "PANEL"
STATUS = (
    "Registered Phase 2 development trial. The holdout was not read, claimed or scored; "
    "a holdout confirmation needs a dev pass and the repo owner's approval."
)


class RegisteredRunRefused(RuntimeError):
    """A pre-flight guard refused the registered run; nothing was written."""


def _check_preflight(spec: Phase2Spec) -> dict[str, Any]:
    manifest = run_manifest()
    if manifest["git_dirty"]:
        raise RegisteredRunRefused(
            "the git working tree has uncommitted changes; commit them first"
        )
    pinned = load_prereg().raw["candidate"]
    for name, value in {"code_hash": code_hash(), "config_hash": spec.config_hash()}.items():
        if value != pinned[name]:
            raise RegisteredRunRefused(
                f"{name} {value} does not match candidate.{name} {pinned[name]} in phase2.yaml"
            )
    paths = trial_paths()
    if any(r.get("trial_class") == PHASE2 for p in (paths.committed, paths.runtime)
           for r in read_jsonl(p)):  # fmt: skip
        raise RegisteredRunRefused("a Phase 2 trial is already in the trial ledger (target_n: 1)")
    return manifest


def _gates(report: dict[str, Any], spec: Phase2Spec) -> dict[str, Any]:
    gates = {
        "dsr_at_least_min": bool(report["dsr"] >= spec.dsr_min),
        "beats_spy": bool(report.get("excess_vs_spy", np.nan) > 0),
        "random_p_below_max": bool(report["random_p_value"] < spec.random_p_max),
    }
    return {**gates, "passed": all(gates.values())}


def _log_mlflow(report: dict[str, Any], spec: Phase2Spec) -> str | None:
    from trader.tracking import tracked_panel_run

    with tracked_panel_run(
        "phase2-dev",
        asdict(spec),
        bundle_id=report["bundle_id"],
        code_hash=report["code_hash"],
        config_hash=report["config_hash"],
        trial_class=PHASE2,
        trial_number=report["trial_number"],
        git_sha=report["manifest"]["git_sha"],
    ) as run:
        run.summary(TICKER, report)
        run.json(report, "phase2_dev_report.json")
        return run.run_id


def run_registered_phase2_dev(
    bundle: Path, *, tracking: bool = True, n_random: int | None = None
) -> dict[str, Any]:
    """Run and register the locked Phase 2 candidate on the development bundle.

    ``n_random`` only shortens the random-portfolio draws in synthetic tests; the CLI
    never sets it, so a registered run uses the locked ``spec.n_random``.
    """
    spec = Phase2Spec.from_prereg()
    manifest = _check_preflight(spec)
    run = run_phase2_panel(bundle, spec, n_random=n_random)
    excess = run.base.excess_returns
    inputs = dsr_inputs(
        collect_trials(), {(spec.config_hash(), TICKER): sharpe_of_returns(excess)}, PHASE2
    )
    p2 = deflated_sharpe(excess, inputs["n_phase2"], inputs["var_phase2"])
    every = deflated_sharpe(excess, inputs["n_all"], inputs["var_all"])
    report = {
        **run.report,
        "status": STATUS,
        "registered": True,
        "trial_class": PHASE2,
        "code_hash": manifest["code_hash"],
        "config_hash": spec.config_hash(),
        "manifest": manifest,
        "dsr_headline": "phase2_only",
        "n_trials": inputs["n_phase2"],
        "dsr": p2["dsr"],
        "n_trials_phase2": inputs["n_phase2"],
        "dsr_phase2_only": p2["dsr"],
        "n_trials_all": inputs["n_all"],
        "dsr_all_trials": every["dsr"],
    }
    report.pop("gate_preview")
    report["gates"] = _gates(report, spec)
    report["trial_number"] = append_trial(
        {
            "record": "trial",
            "time": datetime.now(UTC).isoformat(),
            "trial_class": PHASE2,
            "experiment": spec.config_hash(),
            "code_hash": manifest["code_hash"],
            "git_sha": manifest["git_sha"],
            "manifest": manifest,
            "bundle_id": report["bundle_id"],
            "gates": report["gates"],
            "summaries": [
                {**report, "ticker": TICKER, "oos_strat_sharpe": sharpe_of_returns(excess)}
            ],
        }
    )
    report["mlflow_run_id"] = None
    report["warnings"] = []
    if tracking:
        try:
            report["mlflow_run_id"] = _log_mlflow(report, spec)
        except Exception as exc:  # the ledger record is already durable
            warning = (
                f"trial #{report['trial_number']} is in the ledger, but MLflow logging failed: "
                f"{type(exc).__name__}: {exc}"
            )
            report["warnings"].append(warning)
            print(f"WARNING {warning}", file=sys.stderr)
    return redact(report)
