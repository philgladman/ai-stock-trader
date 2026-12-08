"""MLflow tracking, trial counting and the holdout guard (local SQLite, no network)."""

from __future__ import annotations

import json

import pytest

from trader.config import Config
from trader.evaluate import evaluate_config, holdout_dataset, score_holdout, trials_path

COLUMNS = ["ret_5d", "rsi_14", "spy_20d_pct_change", "vix_zscore"]
CONTEXT = {"spy": "SPY", "vix": "^VIX"}


@pytest.fixture
def cfg(tmp_path):
    return Config(
        tickers=["AAA"],
        labels={"horizon": 10},
        cv={"n_splits": 3, "holdout_bars": 120},
        backtest={"n_random": 3},
        features={"context": CONTEXT, "columns": COLUMNS},
        artifacts_dir=tmp_path / "artifacts",
        tracking={"uri": f"sqlite:///{tmp_path / 'mlruns.db'}", "experiment": "test"},
    )


def _runs(cfg):
    import mlflow

    mlflow.set_tracking_uri(cfg.tracking.uri)
    exp = mlflow.get_experiment_by_name(cfg.tracking.experiment)
    return mlflow.search_runs([exp.experiment_id], output_format="list")


def test_evaluate_logs_config_folds_summary_and_trial(universe, cfg, cash):
    results, trial_no, run = evaluate_config(cfg, universe, CONTEXT, "snap123", cash)
    assert trial_no == COMMITTED + 1 and run.active
    (r,) = _runs(cfg)
    assert r.info.run_id == run.run_id
    assert r.data.tags["kind"] == "evaluate"
    assert r.data.tags["data_snapshot"] == "snap123"
    assert r.data.tags["experiment_hash"] == cfg.experiment_hash()
    assert "git_sha" in r.data.tags
    assert r.data.params["labels.horizon"] == "10"
    assert "AAA/excess_vs_bh" in r.data.metrics and "AAA/random_p_value" in r.data.metrics
    assert "AAA/dsr" in r.data.metrics
    import mlflow

    hist = mlflow.MlflowClient().get_metric_history(run.run_id, "AAA/fold/excess_vs_bh")
    assert sorted(m.step for m in hist) == [1, 2, 3]
    rec = json.loads(trials_path(cfg).read_text().splitlines()[-1])
    assert rec["mlflow_run_id"] == run.run_id and rec["data_snapshot"] == "snap123"
    assert "oos_returns" not in results[0]


COMMITTED = 14


def test_trial_count_counts_distinct_configs(universe, cfg, cash):
    res1, _, _ = evaluate_config(cfg, universe, CONTEXT, cash=cash)
    res2, _, _ = evaluate_config(cfg, universe, CONTEXT, cash=cash)  # same config: not a new trial
    assert (
        res1[0]["summary"]["n_trials"] == res2[0]["summary"]["n_trials"] == 33 + 1
    )  # exploratory: all trials
    cfg.model.name = "logreg"
    res3, trial_no, _ = evaluate_config(cfg, universe, CONTEXT, cash=cash)
    assert trial_no == COMMITTED + 3
    s3 = res3[0]["summary"]
    # Exploratory run: the headline DSR is the all-trials-deflated one ...
    assert res1[0]["summary"]["dsr_headline"] == s3["dsr_headline"] == "all_trials"
    assert s3["n_trials"] == s3["n_trials_all"] == 33 + 2
    assert s3["dsr"] == s3["dsr_all_trials"]
    # ... and the Phase 2-only DSR (none yet, so N = 1) is a labelled secondary.
    assert s3["n_trials_phase2"] == 1
    assert 0 <= res3[0]["summary"]["dsr"] <= 1


def test_holdout_is_guarded_and_tracked(universe, cfg, cash, pinned_in_sample):
    ds = holdout_dataset("AAA", universe, cfg, CONTEXT)
    rec = score_holdout({"AAA": ds}, cfg, data_snapshot="snap", cash=cash)
    with pytest.raises(RuntimeError, match="already claimed or scored"):
        score_holdout({"AAA": ds}, cfg, cash=cash)
    runs = [r for r in _runs(cfg) if r.data.tags["kind"] == "holdout"]
    assert len(runs) == 1  # the refused attempt left no run
    assert runs[0].info.run_id == rec["mlflow_run_id"]
    assert runs[0].data.tags["holdout_start"] == "2018-02-01"
    forced = score_holdout({"AAA": ds}, cfg, force=True, cash=cash)
    assert forced["prior_scorings"] == 1
    tags = {r.info.run_id: r.data.tags for r in _runs(cfg)}
    assert tags[forced["mlflow_run_id"]]["forced"] == "True"


def test_tracking_disabled_writes_nothing(universe, cfg, cash, tmp_path):
    cfg.tracking.enabled = False
    _, _, run = evaluate_config(cfg, universe, CONTEXT, cash=cash)
    assert not run.active and run.run_id is None
    assert not (tmp_path / "mlruns.db").exists()
    assert trials_path(cfg).exists()  # trial log is kept regardless
