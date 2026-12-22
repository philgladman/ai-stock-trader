"""PR 4: pre-registration, fixed trial ledger and pinned one-shot holdout."""

from __future__ import annotations

import json
import re
import shutil
import sys
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
import pytest

from tests.conftest import make_bars
from trader.config import Config
from trader.dataset import make_dataset
from trader.evaluate import (
    holdout_dataset,
    research_dataset,
    train_and_save,
)
from trader.holdout_guard import (
    FrozenCandidateRequiredError,
    HoldoutAlreadyScoredError,
    claim_holdout,
    pinned_key,
    record_result,
    scored,
)
from trader.prereg import load_prereg
from trader.trials import EXPLORATORY, PHASE2, TrialSet, collect_trials, dsr_inputs

COMMITTED = Path("src/trader/prereg/trial_ledger.jsonl")


def _cfg(tmp_path: Path) -> Config:
    return Config(
        tickers=["AAA"],
        labels={"horizon": 10},
        cv={"n_splits": 3, "holdout_bars": 120},
        backtest={"n_random": 3},
        features={
            "context": {"spy": "SPY", "vix": "^VIX"},
            "columns": ["ret_5d", "rsi_14", "spy_20d_pct_change", "vix_zscore"],
        },
        artifacts_dir=tmp_path / "artifacts",
        tracking={"enabled": False},
    )


# --- pre-registration -------------------------------------------------------


def test_prereg_values_are_the_locked_ones():
    raw = load_prereg().raw
    assert raw["status"] == "locked"
    assert str(raw["data"]["dev_oos_end"]) == "2025-11-03"
    assert str(raw["holdout"]["start"]) == "2025-12-04"
    assert str(raw["holdout"]["end"]) == "2026-12-04"
    assert raw["holdout"]["scored_once"] is True
    assert raw["portfolio"]["top_k"] == 50
    assert raw["portfolio"]["weighting"] == "equal"
    assert raw["portfolio"]["weight_at_entry"] == 0.02
    assert raw["portfolio"]["rebalance_every_sessions"] == 20
    assert raw["label"]["horizon_sessions"] == 20
    assert raw["label"]["target"] == "cross_sectional_rank_uniform"
    assert raw["candidate"]["model"] == "hist_gradient_boosting_regressor"
    assert raw["candidate"]["refit"] == "annual_expanding"
    assert raw["missing_sessions"]["policy"] == "skip"
    assert raw["costs"]["commission_bps_per_side"] + raw["costs"]["slippage_bps_per_side"] == 10
    assert raw["costs"]["stress_bps_per_side"] == 20
    assert raw["eligibility"]["min_price_usd"] == 5.0
    assert raw["eligibility"]["min_median_dollar_volume_60d_usd"] == 10_000_000
    assert raw["eligibility"]["min_history_sessions"] == 252
    assert raw["cash"]["series"] == "FRED_DTB3"
    bar = raw["pass_bar"]
    assert bar["dsr_min"] == 0.95 and bar["beats_spy"] is True
    assert bar["random_portfolios"]["p_max"] == 0.05
    assert bar["gate_sample"] == "dev_oos"
    conf = bar["holdout_confirmation"]
    assert conf["status"] == "confirmed"
    assert str(conf["confirmed_on"]) == "2026-12-07"
    assert conf["scored_once"] is True
    assert conf["require_net_return_above_cash"] is True
    assert conf["require_above_random_median"] is True
    assert conf["failure_stops_project"] is True


HEX16 = re.compile(r"[0-9a-f]{16}")


def test_locked_candidate_hashes_are_pinned_16_hex():
    # Format only: equality with the live hashes is deliberately not asserted, because
    # any later code change is a new trial, not a CI failure.
    cand = load_prereg().raw["candidate"]
    assert HEX16.fullmatch(str(cand["config_hash"]))
    assert HEX16.fullmatch(str(cand["code_hash"]))


def test_code_hash_ignores_the_lock_fields_but_not_other_prereg_edits(tmp_path, monkeypatch):
    import trader.prereg as prereg

    text = prereg.PREREG_FILE.read_text()
    locked = prereg.code_hash()
    placeholders = re.sub(r"(?m)^(  (?:config_hash|code_hash):[ \t]+)\S+", r"\1TBD_AT_LOCK", text)
    assert placeholders != text  # the committed file carries real hashes
    edited = text.replace("top_k: 50", "top_k: 40")
    assert edited != text
    for name, content, same in [("a", placeholders, True), ("b", edited, False)]:
        pkg = tmp_path / name / "trader"
        shutil.copytree(prereg.PREREG_DIR.parent, pkg, ignore=shutil.ignore_patterns("__pycache__"))
        (pkg / "prereg" / "phase2.yaml").write_text(content)
        monkeypatch.setattr(prereg, "PREREG_DIR", pkg / "prereg")
        monkeypatch.setattr(prereg, "PREREG_FILE", pkg / "prereg" / "phase2.yaml")
        assert (prereg.code_hash() == locked) is same


def test_embargo_between_dev_end_and_holdout_is_21_sessions():
    from trader.data.calendar import sessions

    idx = sessions(pd.Timestamp("2025-01-02"), pd.Timestamp("2026-01-02"))
    between = idx[(idx > pd.Timestamp("2025-11-03")) & (idx < pd.Timestamp("2025-12-04"))]
    assert len(between) == 21


# --- committed trial log ----------------------------------------------------


def test_committed_trial_log_has_13_accidental_and_14_clean():
    recs = [json.loads(line) for line in COMMITTED.read_text().splitlines() if line.strip()]
    assert [r["trial_no"] for r in recs] == list(range(1, 15))
    by_no = {r["trial_no"]: r for r in recs}
    assert all(r["classification"] == "retired_exploratory" for r in recs[:12])
    t13 = by_no[13]
    assert t13["classification"] == "accidental_exploratory"
    assert t13["mlflow_run_id"].startswith("12d007fd")
    assert t13["cash_source"] == "yahoo:^IRX" and t13["n_random"] == 100
    t14 = by_no[14]
    assert t14["classification"] == "clean_exploratory"
    assert t14["mlflow_run_id"].startswith("4bf25491")
    assert t14["cash_source"] == "fred:DTB3" and t14["n_random"] == 1000
    assert all(r["trial_class"] == "exploratory" for r in recs)

    trials = collect_trials()
    retired = {
        (r["experiment"], s["ticker"])
        for r in recs[:12]
        for s in r["summaries"]
        if s.get("oos_strat_sharpe") is not None
    }
    assert len(retired) == 21
    assert trials.n_all == 33  # 21 retired + 6 (#13) + 6 (#14)
    assert len(trials.phase2) == 0


def test_headline_dsr_counts_phase2_only_with_the_floor():
    trials = TrialSet(
        phase2={("p", "c", "A"): 0.5, ("q", "c", "A"): 0.5},
        exploratory={("e", "legacy", f"T{i}"): float(i) for i in range(30)},
    )
    floor = load_prereg().var_sr_floor
    out = dsr_inputs(trials, {}, PHASE2)
    assert out["n_phase2"] == 2
    assert out["var_phase2"] == pytest.approx(floor)  # zero spread, floored
    assert out["n_all"] == 32
    assert out["var_all"] > floor
    assert dsr_inputs(TrialSet({}, {}), {}, EXPLORATORY)["n_phase2"] == 1


# --- fixed ledger (audit C1) ------------------------------------------------


def test_relocating_artifacts_dir_does_not_reset_the_trial_count(tmp_path):
    from trader.evaluate import evaluate_config

    cfg = _cfg(tmp_path)
    universe = {"AAA": make_bars(seed=0), "SPY": make_bars(seed=1), "^VIX": make_bars(seed=2)}
    from trader.data.rates import CashRate, cash_returns

    idx = universe["AAA"].index
    cash = CashRate(cash_returns(pd.Series(4.0, index=idx), idx), "fixture:DTB3")
    r1, n1, _ = evaluate_config(cfg, universe, cfg.features.context, cash=cash)
    shutil.rmtree(cfg.artifacts_dir, ignore_errors=True)
    cfg.artifacts_dir = tmp_path / "somewhere" / "else"
    r2, n2, _ = evaluate_config(cfg, universe, cfg.features.context, cash=cash)
    assert n2 == n1 + 1
    assert r2[0]["summary"]["n_trials_all"] == r1[0]["summary"]["n_trials_all"] == 33 + 1
    assert (tmp_path / "ledgers" / "trials.jsonl").exists()


def test_code_change_adds_a_trial(tmp_path, monkeypatch):
    import trader.trials as trials_mod

    def rec(code: str) -> dict:
        return {
            "record": "trial",
            "trial_class": PHASE2,
            "experiment": "same-config",
            "manifest": {"code_hash": code},
            "summaries": [{"ticker": "AAA", "oos_strat_sharpe": 0.3}],
        }

    paths = trials_mod.trial_paths()
    paths.runtime.parent.mkdir(parents=True, exist_ok=True)
    before = len(collect_trials().phase2)
    with open(paths.runtime, "a") as fh:
        fh.write(json.dumps(rec("code-a")) + "\n")
        fh.write(json.dumps(rec("code-a")) + "\n")  # rerun, same code: not a new trial
    assert len(collect_trials().phase2) == before + 1
    with open(paths.runtime, "a") as fh:
        fh.write(json.dumps(rec("code-b")) + "\n")  # same config, changed code: new trial
    assert len(collect_trials().phase2) == before + 2


# --- pinned holdout (audit C2, M7) ------------------------------------------


def test_refresh_cannot_reopen_the_pinned_holdout(tmp_path, pinned_in_sample):
    cfg = _cfg(tmp_path)
    base = {
        "AAA": make_bars(n=900),
        "SPY": make_bars(n=900, seed=1),
        "^VIX": make_bars(n=900, seed=2),
    }
    longer = {
        "AAA": make_bars(n=1100),
        "SPY": make_bars(n=1100, seed=1),
        "^VIX": make_bars(n=1100, seed=2),
    }
    cut = pd.Timestamp("2018-02-01")
    a = research_dataset("AAA", base, cfg, cfg.features.context)
    b = research_dataset("AAA", longer, cfg, cfg.features.context)
    assert a.X.index[-1] < cut and b.X.index[-1] < cut
    assert a.X.index.equals(b.X.index)
    assert a.bars.index[-1] < cut and b.bars.index[-1] < cut
    pd.testing.assert_frame_equal(a.X, b.X)
    assert a.bounds is not None and b.bounds is not None
    assert a.X.index[a.bounds[0] - 1] <= pd.Timestamp("2017-12-29")

    with pytest.raises(FrozenCandidateRequiredError, match="frozen Phase 2 candidate runner"):
        holdout_dataset("AAA", longer, cfg, cfg.features.context)


def test_train_include_holdout_is_refused_even_with_a_completed_claim(tmp_path, universe):
    cfg = _cfg(tmp_path)
    ds = make_dataset("AAA", universe, cfg, cfg.features.context)
    with claim_holdout(cfg.experiment_hash(), {}) as claim:
        record_result({"tickers": {"AAA": {"net_return": 0.02}}}, claim=claim)
    assert scored()
    with pytest.raises(FrozenCandidateRequiredError, match="frozen Phase 2 candidate runner"):
        train_and_save(ds, cfg, include_holdout=True)
    assert not cfg.artifacts_dir.exists()


@pytest.mark.parametrize("crossing", ["fit date", "label end"])
def test_train_refuses_dataset_bounds_that_would_reach_the_holdout(
    tmp_path, universe, pinned_in_sample, crossing
):
    cfg = _cfg(tmp_path)
    ds = make_dataset("AAA", universe, cfg, cfg.features.context)
    if crossing == "fit date":
        ds.bounds = (len(ds.X), len(ds.X))
    else:
        dev_end = ds.X.index.searchsorted(pd.Timestamp("2017-12-29"), side="right")
        decision = ds.X.index.searchsorted(pd.Timestamp("2017-12-01"))
        assert ds.has_label[decision]
        ds.label_end[decision] = ds.X.index.searchsorted(pd.Timestamp("2018-02-12"))
        ds.bounds = (dev_end, len(ds.X))

    with pytest.raises(FrozenCandidateRequiredError, match="pinned development period"):
        train_and_save(ds, cfg)

    assert not cfg.artifacts_dir.exists()


@pytest.mark.parametrize("forged_bounds", [False, True])
def test_walk_forward_refuses_holdout_dates_before_any_fit(
    tmp_path, universe, pinned_in_sample, monkeypatch, forged_bounds
):
    import trader.evaluate as ev

    cfg = _cfg(tmp_path)
    cfg.backtest.cash = "zero"
    ds = make_dataset("AAA", universe, cfg, cfg.features.context)
    assert ds.X.index[-1] >= pd.Timestamp(pinned_in_sample.holdout_start)
    if forged_bounds:
        ds.bounds = (len(ds.X), len(ds.X))

    def unexpected_fit(*args, **kwargs):
        pytest.fail("walk-forward touched the estimator for a dataset with protected dates")

    monkeypatch.setattr(ev, "_fit_predict", unexpected_fit)
    with pytest.raises(FrozenCandidateRequiredError):
        ev.walk_forward(ds, cfg)


def test_walk_forward_clamps_forged_oos_bounds_to_the_pinned_dev_end(
    tmp_path, universe, pinned_in_sample, monkeypatch
):
    import trader.evaluate as ev

    cfg = _cfg(tmp_path)
    cfg.backtest.cash = "zero"
    cfg.backtest.n_random = 0
    ds = research_dataset("AAA", universe, cfg, cfg.features.context)
    dev_end = pd.Timestamp(pinned_in_sample.dev_oos_end)
    assert dev_end < ds.X.index[-1] < pd.Timestamp(pinned_in_sample.holdout_start)
    ds.bounds = (len(ds.X), len(ds.X))

    def predict(dataset, train, test, cfg):
        assert dataset.X.index[train].max() <= dev_end
        assert dataset.X.index[test].max() <= dev_end
        return None, pd.Series(0.0, index=dataset.X.index[test])

    monkeypatch.setattr(ev, "_fit_predict", predict)
    report = ev.walk_forward(ds, cfg)
    assert report["summary"]["oos_end"] == dev_end.date().isoformat()


def test_walk_forward_refuses_a_development_label_ending_past_retained_rows(
    tmp_path, universe, pinned_in_sample, monkeypatch
):
    import trader.evaluate as ev

    cfg = _cfg(tmp_path)
    cfg.backtest.cash = "zero"
    ds = research_dataset("AAA", universe, cfg, cfg.features.context)
    assert ds.X.index.equals(ds.y.index) and ds.X.index.equals(ds.bars.index)
    assert ds.X.index[-1] < pd.Timestamp(pinned_in_sample.holdout_start)
    decision_date = ds.y.first_valid_index()
    assert decision_date is not None and decision_date <= pd.Timestamp(pinned_in_sample.dev_oos_end)
    decision = ds.X.index.get_loc(decision_date)
    assert ds.label_end[decision] < len(ds.X)
    ds.label_end[decision] = len(ds.X)

    def unexpected_fit(*args, **kwargs):
        pytest.fail("walk-forward fitted a dataset with a label beyond its retained rows")

    monkeypatch.setattr(ev, "_fit_predict", unexpected_fit)
    with pytest.raises(FrozenCandidateRequiredError, match="pinned development period"):
        ev.walk_forward(ds, cfg)


@pytest.mark.parametrize(
    "args",
    [
        ["evaluate", "--phase2", "--json", "result.json"],
        ["holdout"],
        ["holdout", "--force"],
        ["train", "--include-holdout"],
    ],
)
def test_cli_refuses_frozen_commands_before_loading_or_claiming(
    args, tmp_path, monkeypatch, capsys
):
    from trader import cli, holdout_guard

    def unexpected(*args, **kwargs):
        pytest.fail("the disabled command touched a configuration, input or output")

    monkeypatch.chdir(tmp_path)
    for name in ("_config", "_load", "_cash", "_snapshot", "record_snapshot"):
        monkeypatch.setattr(cli, name, unexpected)
    monkeypatch.setattr(holdout_guard, "claim_holdout", unexpected)

    assert cli.main(args) == 2
    output = capsys.readouterr()
    assert "requires the frozen Phase 2 candidate runner" in output.err
    assert output.out == ""
    assert list(tmp_path.iterdir()) == []


def test_interrupted_claim_remains_consumed_but_unscored(tmp_path):
    log = tmp_path / "holdout.jsonl"
    with (
        pytest.raises(RuntimeError, match="simulated interruption"),
        claim_holdout("exp", {}, path=log),
    ):
        raise RuntimeError("simulated interruption")

    assert not scored(log)
    with pytest.raises(HoldoutAlreadyScoredError), claim_holdout("other", {}, path=log):
        pytest.fail("the interrupted claim must still consume the one-shot holdout")


@pytest.mark.parametrize("force", [False, True])
def test_only_an_unforced_completed_claim_is_scored(tmp_path, force):
    log = tmp_path / "holdout.jsonl"
    with claim_holdout("exp", {}, force=force, path=log) as claim:
        assert claim["forced"] is force
        assert not scored(log)
        record_result({"tickers": {"AAA": {"net_return": 0.02}}}, path=log, claim=claim)

    claim_record, result_record = [json.loads(line) for line in log.read_text().splitlines()]
    assert claim_record["claim_id"] == result_record["claim_id"]
    assert claim_record["experiment"] == result_record["experiment"] == "exp"
    assert result_record["forced"] is force
    assert scored(log) is not force


@pytest.mark.parametrize(
    "overrides",
    [
        {"claim_id": None},
        {"claim_id": "a-different-claim"},
        {"experiment": "a-different-experiment"},
        {"holdout_start": "1999-01-01"},
    ],
)
def test_unrelated_result_does_not_confirm_a_claim(tmp_path, overrides):
    log = tmp_path / "holdout.jsonl"
    with claim_holdout("exp", {}, path=log) as claim:
        result = {
            "record": "result",
            **pinned_key(),
            "experiment": "exp",
            "forced": False,
            "claim_id": claim["claim_id"],
            "tickers": {"AAA": {"net_return": 0.02}},
        } | overrides
        with log.open("a") as fh:
            fh.write(json.dumps(result) + "\n")

    assert not scored(log)


def _try_claim(root: str, start_flag: str, out: str) -> None:
    import time

    import trader.prereg as prereg
    from trader.holdout_guard import HoldoutAlreadyScoredError, claim_holdout

    prereg.repo_root = lambda start=None: Path(root)  # type: ignore[assignment]
    while not Path(start_flag).exists():
        time.sleep(0.01)
    try:
        with claim_holdout("exp", {}):
            time.sleep(0.3)
        Path(out).write_text("claimed")
    except HoldoutAlreadyScoredError:
        Path(out).write_text("refused")


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl")
def test_concurrent_scoring_lets_only_one_run_through(isolated_ledgers):
    ctx = get_context("spawn")
    flag = isolated_ledgers.parent / "go"
    outs = [isolated_ledgers.parent / f"out{i}" for i in range(4)]
    procs = [
        ctx.Process(target=_try_claim, args=(str(isolated_ledgers.parent), str(flag), str(o)))
        for o in outs
    ]
    for p in procs:
        p.start()
    flag.write_text("go")
    for p in procs:
        p.join(30)
    results = [o.read_text() for o in outs]
    assert results.count("claimed") == 1, results
    assert results.count("refused") == 3, results


def test_full_dataset_without_cut_still_builds_for_shadow_logging():
    """make_dataset's default is unchanged: the out-of-repo prediction logger relies on it."""
    cfg = _cfg(Path("/tmp"))
    universe = {"AAA": make_bars(), "SPY": make_bars(seed=1), "^VIX": make_bars(seed=2)}
    ds = make_dataset("AAA", universe, cfg, cfg.features.context)
    assert ds.X.index[-1] == universe["AAA"].index[-1]
    assert ds.bounds is None


def test_exploratory_headline_dsr_is_all_trials_deflated(tmp_path):
    from trader.evaluate import evaluate_config

    cfg = _cfg(tmp_path)
    universe = {"AAA": make_bars(), "SPY": make_bars(seed=1), "^VIX": make_bars(seed=2)}
    from trader.data.rates import CashRate, cash_returns

    idx = universe["AAA"].index
    cash = CashRate(cash_returns(pd.Series(4.0, index=idx), idx), "fixture:DTB3")

    (expl,), _, _ = evaluate_config(cfg, universe, cfg.features.context, cash=cash)
    s = expl["summary"]
    assert s["trial_class"] == "exploratory" and s["dsr_headline"] == "all_trials"
    assert s["n_trials"] == s["n_trials_all"] >= 33
    assert s["dsr"] == s["dsr_all_trials"]
    assert s["dsr"] < s["dsr_phase2_only"]  # deflated by the 33 committed exploratory trials


@pytest.mark.parametrize("trial_class", [PHASE2, "unknown"])
def test_evaluate_config_refuses_non_exploratory_before_writing(tmp_path, trial_class):
    from trader.evaluate import evaluate_config

    cfg = _cfg(tmp_path)
    with pytest.raises(FrozenCandidateRequiredError, match="frozen Phase 2 candidate runner"):
        evaluate_config(cfg, {}, {}, trial_class=trial_class)
    assert list(tmp_path.iterdir()) == []
