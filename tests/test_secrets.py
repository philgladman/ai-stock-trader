"""Secrets never reach repr, config.json, the trial ledger or stdout (audit R5),
and the committed offline fixture evaluates end to end (audit R7)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import pytest
import yaml

from trader.alpaca_auth import PAPER_API_KEY_ID, PAPER_API_SECRET_KEY, resolve_credentials
from trader.config import Config
from trader.data.store import fetch_batched
from trader.redact import MASK, redact, redact_text, redact_uri
from trader.tracking import display_uri, tracked_run

FIXTURE = Path(__file__).parent / "fixtures" / "offline_eval"
FAKE_PASSWORD = "FAKE-PASSWORD-7f3a9c"
FAKE_TOKEN = "FAKE-TOKEN-b41e02"
FAKE_ALPACA_SECRET = "FAKE-ALPACA-SECRET-c0ffee"
FAKE_USER = "FAKE-USER-8305d1"
SECRET_URI = f"https://{FAKE_USER}:{FAKE_PASSWORD}@mlflow.invalid/api?token={FAKE_TOKEN}&x=1"
FAKES = (FAKE_PASSWORD, FAKE_TOKEN, FAKE_ALPACA_SECRET, FAKE_USER)


def _clean(text: str) -> None:
    for fake in FAKES:
        assert fake not in text


# --- redaction units --------------------------------------------------------


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        (SECRET_URI, f"https://{MASK}@mlflow.invalid/api?token={MASK}&x=1"),
        (f"https://{FAKE_USER}@host/x", f"https://{MASK}@host/x"),
        ("https://:pw@host/x", f"https://{MASK}@host/x"),
        ("databricks://profile", "databricks://profile"),
        ("sqlite:////tmp/mlruns/mlflow.db", "sqlite:////tmp/mlruns/mlflow.db"),
        ("http://host:5000/?sig=abc&experiment=1", f"http://host:5000/?sig={MASK}&experiment=1"),
    ],
)
def test_redact_uri(uri, expected):
    assert redact_uri(uri) == expected


def test_redact_walks_nested_dumps_and_free_text():
    dump = {
        "tracking": {"uri": SECRET_URI, "enabled": True},
        "alpaca_api_secret_key": FAKE_ALPACA_SECRET,
        "rows": [{"password": FAKE_PASSWORD}, "ok"],
        "turnover": 1.5,  # not a secret, despite containing a substring of nothing secret
        "note": f"pushed to postgresql://u:{FAKE_PASSWORD}@db/x",
    }
    out = redact(dump)
    _clean(json.dumps(out))
    assert out["turnover"] == 1.5 and out["rows"][1] == "ok"
    assert out["alpaca_api_secret_key"] == MASK
    assert redact_text(f"see mysql://a:{FAKE_PASSWORD}@h") == f"see mysql://{MASK}@h"


def test_redact_masks_query_credentials_in_embedded_urls():
    msg = f"cache server (https://host/x?X-Amz-Signature={FAKE_TOKEN}&experiment=1), retrying"
    assert redact_text(msg) == (
        f"cache server (https://host/x?X-Amz-Signature={MASK}&experiment=1), retrying"
    )


def test_vendor_error_bodies_never_reach_logs_or_failures(caplog):
    def fetch(tickers):
        raise ConnectionError(f"provider echoed {FAKE_ALPACA_SECRET} and {SECRET_URI}")

    frames, failures = fetch_batched(["AAA"], fetch, retries=2, sleep=lambda _: None)

    assert frames == {} and failures == {"AAA": "ConnectionError"}
    assert "ConnectionError" in caplog.text
    _clean(caplog.text + json.dumps(failures))


# --- repr -------------------------------------------------------------------


def test_alpaca_credentials_repr_hides_secrets():
    creds = resolve_credentials(
        "paper", {PAPER_API_KEY_ID: "PKFAKEKEYID123", PAPER_API_SECRET_KEY: FAKE_ALPACA_SECRET}
    )
    assert creds.secret_key == FAKE_ALPACA_SECRET  # still usable
    for text in (repr(creds), str(creds), f"{creds}", f"{[creds]}"):
        _clean(text)
        assert "PKFAKEKEYID123" not in text


def test_config_repr_and_safe_dump_hide_tracking_credentials():
    cfg = Config(tracking={"uri": SECRET_URI})
    _clean(repr(cfg))
    _clean(repr(cfg.tracking))
    _clean(json.dumps(cfg.safe_dump()))
    _clean(display_uri(cfg))
    assert cfg.tracking.uri == SECRET_URI  # the real value is still used to connect


def test_model_parameters_are_safe_in_repr_and_dumps():
    cfg = Config(
        model={"params": {"api_token": FAKE_TOKEN, "endpoint": SECRET_URI, "max_iter": 37}}
    )
    for representation in (repr(cfg.model), repr(cfg), json.dumps(cfg.safe_dump())):
        _clean(representation)
    assert cfg.safe_dump()["model"]["params"]["max_iter"] == 37
    assert cfg.model.params["api_token"] == FAKE_TOKEN  # fit still receives the original value


def test_mlflow_model_parameters_and_tags_are_redacted(tmp_path):
    import mlflow

    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    cfg = Config(
        tracking={"uri": uri, "experiment": "parameter-redaction"},
        model={"params": {"api_token": FAKE_TOKEN, "endpoint": SECRET_URI}},
    )
    with tracked_run(cfg, "evaluate", note=f"provider endpoint {SECRET_URI}") as run:
        rec = mlflow.MlflowClient(tracking_uri=uri).get_run(run.run_id)

    _clean(json.dumps(rec.data.params) + json.dumps(rec.data.tags))
    assert rec.data.params["model.params.api_token"] == MASK
    assert rec.data.params["model.params.endpoint"].startswith(f"https://{MASK}@")
    assert rec.data.tags["note"].startswith(f"provider endpoint https://{MASK}@")


# --- end to end: CLI evaluate on the offline fixture -------------------------


def _fixture_config(tmp_path: Path, **extra) -> Path:
    raw = yaml.safe_load((FIXTURE / "config.yaml").read_text())
    raw["data"]["cache_dir"] = str(FIXTURE / "raw")
    raw.update(extra)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_fake_secret_never_reaches_stdout_config_json_or_trials(
    tmp_path, monkeypatch, capsys, caplog, isolated_ledgers
):
    import mlflow

    from trader.cli import main

    # Connect to a local SQLite store, but keep the secret URI in the config so
    # every dump and print path sees it.
    store = f"sqlite:///{tmp_path / 'mlflow.db'}"
    real_set = mlflow.set_tracking_uri
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda _uri: real_set(store))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(PAPER_API_SECRET_KEY, FAKE_ALPACA_SECRET)
    cfg_path = _fixture_config(tmp_path, tracking={"uri": SECRET_URI, "experiment": "secret-test"})
    out_json = tmp_path / "results.json"
    caplog.set_level(logging.INFO)

    assert main(["evaluate", "-c", str(cfg_path), "--offline", "--json", str(out_json)]) == 0

    stdout = capsys.readouterr().out
    _clean(stdout)
    assert f"{MASK}@mlflow.invalid" in stdout  # the URI is shown, redacted
    _clean(caplog.text)
    _clean(out_json.read_text())
    trials = (isolated_ledgers / "trials.jsonl").read_text()
    _clean(trials)
    assert f"{MASK}@mlflow.invalid" in trials

    client = mlflow.MlflowClient(tracking_uri=store)
    exp = client.get_experiment_by_name("secret-test")
    (run,) = client.search_runs([exp.experiment_id])
    _clean(json.dumps(run.data.params) + json.dumps(run.data.tags))
    local = client.download_artifacts(run.info.run_id, "config.json", str(tmp_path))
    config_json = Path(local).read_text()
    _clean(config_json)
    assert json.loads(config_json)["tracking"]["uri"].startswith(f"https://{MASK}@")


def test_offline_fixture_evaluates_before_the_pinned_holdout(tmp_path, monkeypatch, capsys):
    """The same run the Docker job does inside the image."""
    from trader import cli
    from trader.data.store import read_bars

    cut = pd.Timestamp("2025-12-04")
    path = FIXTURE / "raw" / "yahoo" / "1d" / "AAA.parquet"
    assert cut in read_bars(path).bars.index  # the immutable fixture crosses the fence
    before = path.read_bytes()
    market_requests = []
    cash_requests = []
    load_bars, load_cash = cli.load_bars, cli.load_cash_rate

    def fenced_bars(tickers, *args, **kwargs):
        assert pd.Timestamp(kwargs["cut_before"]) == cut
        market_requests.append(set(tickers))
        frames = load_bars(tickers, *args, **kwargs)
        assert all((frame.index < cut).all() for frame in frames.values())
        return frames

    def fenced_cash(sessions, *args, **kwargs):
        assert pd.Timestamp(kwargs["cut_before"]) == cut
        assert (sessions < cut).all()
        cash_requests.append(True)
        return load_cash(sessions, *args, **kwargs)

    monkeypatch.setattr(cli, "load_bars", fenced_bars)
    monkeypatch.setattr(cli, "load_cash_rate", fenced_cash)
    monkeypatch.chdir(tmp_path)
    cfg_path = _fixture_config(tmp_path)
    out_json = tmp_path / "results.json"
    assert cli.main(["evaluate", "-c", str(cfg_path), "--offline", "--no-tracking",
                     "--json", str(out_json)]) == 0  # fmt: skip
    assert market_requests == [{"AAA", "SPY", "^VIX"}, {"^IRX"}]
    assert cash_requests == [True]
    assert path.read_bytes() == before
    (res,) = json.loads(out_json.read_text())
    s = res["summary"]
    assert s["dsr_headline"] == "all_trials" and s["cash_source"] == "fred:DTB3"
    assert pd.Timestamp(s["oos_end"]) <= pd.Timestamp("2025-11-03")
    assert "holdout (not scored)" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["features", "train"])
def test_other_research_commands_bound_cached_market_inputs(command, tmp_path, monkeypatch):
    from trader import cli

    cut = pd.Timestamp("2025-12-04")
    load_bars = cli.load_bars
    requests = []

    def fenced_bars(tickers, *args, **kwargs):
        assert pd.Timestamp(kwargs["cut_before"]) == cut
        frames = load_bars(tickers, *args, **kwargs)
        assert all((frame.index < cut).all() for frame in frames.values())
        requests.append(set(tickers))
        return frames

    monkeypatch.setattr(cli, "load_bars", fenced_bars)
    monkeypatch.chdir(tmp_path)
    cfg_path = _fixture_config(tmp_path)

    assert cli.main([command, "-c", str(cfg_path), "--offline", "--no-tracking"]) == 0
    assert requests == [{"AAA", "SPY", "^VIX"}]
