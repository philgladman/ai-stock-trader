"""Registered Phase 2 development runner on synthetic bundles (temp ledgers and MLflow)."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest

import trader.panel.registered as registered
import trader.panel.spec as spec_mod
from tests.test_phase2_runner import _prereg
from trader import cli
from trader.panel.registered import RegisteredRunRefused, run_registered_phase2_dev
from trader.panel.spec import Phase2Spec
from trader.prereg import code_hash, read_jsonl, trial_paths

pytest_plugins = ["tests.test_phase2_runner"]  # synthetic bundle fixture "world"

N_RANDOM = 19


def _pin(monkeypatch, *, dsr_min=None, p_max=None, **changes):
    """Serve a synthetic-window pre-registration whose candidate hashes are pinned."""
    pre = _prereg()
    raw = deepcopy(pre.raw)
    if dsr_min is not None:
        raw["pass_bar"]["dsr_min"] = dsr_min
    if p_max is not None:
        raw["pass_bar"]["random_portfolios"]["p_max"] = p_max
    pinned = replace(pre, raw=raw)
    raw["candidate"]["config_hash"] = Phase2Spec.from_prereg(pinned).config_hash()
    raw["candidate"]["code_hash"] = code_hash()
    raw["candidate"].update(changes)
    pinned = replace(pre, raw=raw)
    for mod in (registered, spec_mod):
        monkeypatch.setattr(mod, "load_prereg", lambda path=None: pinned)
    # Keep synthetic runs fast without a public n_random override on the registered runner.
    real = registered.run_phase2_panel
    monkeypatch.setattr(
        registered, "run_phase2_panel", lambda bundle, spec: real(bundle, spec, n_random=N_RANDOM)
    )
    return pinned


@pytest.fixture
def locked(monkeypatch):
    return _pin(monkeypatch)


def _ledger():
    return read_jsonl(trial_paths().runtime)


def _run(world, **kw):
    return run_registered_phase2_dev(world["bundle"], **kw)


def _holdout_untouched(ledgers):
    assert not (ledgers / "holdout_log.jsonl").exists()


@pytest.mark.parametrize("field", ["code_hash", "config_hash"])
def test_lock_mismatch_is_refused_without_a_trial(world, monkeypatch, isolated_ledgers, field):
    _pin(monkeypatch, **{field: "0" * 16})
    with pytest.raises(RegisteredRunRefused, match=field):
        _run(world)
    assert _ledger() == []
    _holdout_untouched(isolated_ledgers)


def test_dirty_git_tree_is_refused_without_a_trial(world, locked, monkeypatch):
    real = registered.run_manifest
    monkeypatch.setattr(registered, "run_manifest", lambda: {**real(), "git_dirty": True})
    with pytest.raises(RegisteredRunRefused, match="uncommitted"):
        _run(world)
    assert _ledger() == []


def test_registered_run_logs_a_phase2_trial_once(world, locked, isolated_ledgers):
    import mlflow

    rep = _run(world)
    assert rep["registered"] is True and rep["trial_class"] == "phase2"
    assert rep["dsr_headline"] == "phase2_only" and rep["dsr"] == rep["dsr_phase2_only"]
    assert rep["n_trials_phase2"] == 1 and rep["n_trials_all"] >= 34
    assert "gate_preview" not in rep and rep["random_requested"] == N_RANDOM
    g = rep["gates"]
    assert g["dsr_at_least_min"] == (rep["dsr"] >= 0.95)
    assert g["beats_spy"] == (rep["excess_vs_spy"] > 0)
    assert g["random_p_below_max"] == (rep["random_p_value"] < 0.05)
    assert g["passed"] == all(g[k] for k in g if k != "passed")
    (rec,) = _ledger()
    assert rec["trial_class"] == "phase2" and rec["experiment"] == rep["config_hash"]
    assert rec["code_hash"] == rec["manifest"]["code_hash"] == code_hash()
    assert rec["bundle_id"] == rep["bundle_id"] and rec["gates"] == g
    assert [s["ticker"] for s in rec["summaries"]] == ["PANEL"]
    assert rep["trial_number"] == 15

    client = mlflow.MlflowClient()
    tags = client.get_run(rep["mlflow_run_id"]).data.tags
    assert tags["kind"] == "phase2-dev" and tags["trial_class"] == "phase2"
    assert tags["trial_number"] == "15" and tags["bundle_id"] == rep["bundle_id"]
    assert tags["code_hash"] == code_hash() and tags["config_hash"] == rep["config_hash"]
    assert "PANEL/dsr" in client.get_run(rep["mlflow_run_id"]).data.metrics
    assert "phase2_dev_report.json" in [a.path for a in client.list_artifacts(rep["mlflow_run_id"])]
    _holdout_untouched(isolated_ledgers)

    with pytest.raises(RegisteredRunRefused, match="already"):
        _run(world)
    assert len(_ledger()) == 1
    _holdout_untouched(isolated_ledgers)


@pytest.mark.parametrize(("dsr_min", "p_max", "passed"), [(0.0, 1.0, True), (1.01, 0.0, False)])
def test_gate_verdicts(world, monkeypatch, dsr_min, p_max, passed):
    _pin(monkeypatch, dsr_min=dsr_min, p_max=p_max)
    rep = _run(world, tracking=False)
    assert rep["gates"]["passed"] is passed
    assert rep["mlflow_run_id"] is None and len(_ledger()) == 1


def test_mlflow_failure_keeps_the_ledger_record(world, locked, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(registered, "_log_mlflow", boom)
    rep = _run(world)
    assert len(_ledger()) == 1 and rep["registered"] is True and rep["mlflow_run_id"] is None
    assert rep["warnings"] == [
        f"trial #{rep['trial_number']} is in the ledger, but MLflow logging failed: "
        "RuntimeError: store unavailable"
    ]


def test_cli_runs_registered_trial_and_refuses_bad_input(
    world, locked, monkeypatch, capsys, tmp_path
):
    out = tmp_path / "report.json"
    args = ["phase2-dev", "--bundle", str(world["bundle"]), "--no-tracking"]
    assert cli.main([*args, "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "trial #15" in printed and "gates: " in printed
    assert "trader backup create --upload" in printed
    assert '"registered": true' in out.read_text()
    assert cli.main(args) == 2 and "already" in capsys.readouterr().err
    for refused in (["holdout"], ["evaluate", "--phase2"], ["train", "--include-holdout"]):
        assert cli.main(refused) == 2


def test_cli_reports_a_failed_json_write_after_the_trial_was_registered(
    world, locked, capsys, tmp_path
):
    out = tmp_path / "missing" / "report.json"  # parent does not exist, so the write fails
    code = cli.main(
        ["phase2-dev", "--bundle", str(world["bundle"]), "--no-tracking", "--json", str(out)]
    )
    captured = capsys.readouterr()
    assert code == 1 and "Traceback" not in captured.err
    assert "trial #15 WAS registered in ledgers/trials.jsonl" in captured.err
    assert f"writing {out} failed: " in captured.err
    assert len(_ledger()) == 1
