"""Paper is the default; live needs config + ALPACA_ALLOW_LIVE, and its own keys."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from trader.alpaca_auth import (
    ALLOW_LIVE,
    LIVE_API_KEY_ID,
    LIVE_API_SECRET_KEY,
    LIVE_TRADING_URL,
    PAPER_API_KEY_ID,
    PAPER_API_SECRET_KEY,
    PAPER_TRADING_URL,
    LiveTradingNotEnabledError,
    MissingAlpacaCredentialsError,
    live_opt_in_enabled,
    resolve_credentials,
)
from trader.config import DEFAULT_FEATURES, LEGACY_20_FEATURES, Config, load_config

PAPER_ENV = {
    PAPER_API_KEY_ID: "PKPAPER",
    PAPER_API_SECRET_KEY: "paper-secret",
}
LIVE_ENV = {
    LIVE_API_KEY_ID: "AKLIVE",
    LIVE_API_SECRET_KEY: "live-secret",
    ALLOW_LIVE: "1",
}


def test_default_trading_mode_is_paper():
    assert Config().trading.mode == "paper"
    assert load_config("configs/default.yaml").trading.mode == "paper"


def test_default_features_are_preregistered_not_legacy():
    cfg = Config()
    assert cfg.features.columns == DEFAULT_FEATURES
    assert cfg.features.columns != LEGACY_20_FEATURES
    legacy = load_config("configs/legacy_test_selected.yaml")
    assert legacy.features.columns == LEGACY_20_FEATURES


def test_legacy_config_is_labelled_optimistic():
    text = Path("configs/legacy_test_selected.yaml").read_text().upper()
    assert "OPTIMISTIC" in text and "TEST-SET" in text


def test_paper_uses_paper_keys_and_ignores_live(monkeypatch):
    env = {**PAPER_ENV, **LIVE_ENV}
    creds = resolve_credentials("paper", env)
    assert creds.mode == "paper"
    assert creds.key_id == "PKPAPER"
    assert creds.secret_key == "paper-secret"
    assert creds.trading_url == PAPER_TRADING_URL
    # Live opt-in in the environment must not leak live keys into paper mode.
    assert creds.key_id != env[LIVE_API_KEY_ID]


def test_paper_fails_if_paper_keys_missing_even_when_live_keys_present():
    with pytest.raises(MissingAlpacaCredentialsError, match=PAPER_API_KEY_ID):
        resolve_credentials("paper", dict(LIVE_ENV))


def test_live_without_opt_in_fails_even_with_live_keys():
    env = {**PAPER_ENV, LIVE_API_KEY_ID: "AKLIVE", LIVE_API_SECRET_KEY: "live-secret"}
    with pytest.raises(LiveTradingNotEnabledError, match=ALLOW_LIVE):
        resolve_credentials("live", env)
    assert live_opt_in_enabled(env) is False


@pytest.mark.parametrize("flag", ["1", "true", "YES", "On", " True "])
def test_live_with_opt_in_uses_live_keys(flag):
    env = {**PAPER_ENV, **LIVE_ENV, ALLOW_LIVE: flag}
    creds = resolve_credentials("live", env)
    assert creds.mode == "live"
    assert creds.key_id == "AKLIVE"
    assert creds.secret_key == "live-secret"
    assert creds.trading_url == LIVE_TRADING_URL


@pytest.mark.parametrize("flag", ["", "0", "false", "no", "off"])
def test_live_rejects_falsey_opt_in(flag):
    env = {**LIVE_ENV, ALLOW_LIVE: flag}
    with pytest.raises(LiveTradingNotEnabledError):
        resolve_credentials("live", env)


def test_live_with_opt_in_but_only_paper_keys_fails():
    env = {**PAPER_ENV, ALLOW_LIVE: "1"}
    with pytest.raises(MissingAlpacaCredentialsError, match=LIVE_API_KEY_ID):
        resolve_credentials("live", env)


def test_deprecated_names_are_mentioned_but_not_used():
    env = {"ALPACA_API_KEY": "old", "ALPACA_SECRET_KEY": "old-secret"}
    with pytest.raises(MissingAlpacaCredentialsError, match="no longer read"):
        resolve_credentials("paper", env)


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown trading mode"):
        resolve_credentials("staging", dict(PAPER_ENV))
    with pytest.raises(ValidationError):
        Config.model_validate({"trading": {"mode": "prod"}})


def test_resolve_credentials_reads_os_environ(monkeypatch):
    for k in list(PAPER_ENV):
        monkeypatch.setenv(k, PAPER_ENV[k])
    monkeypatch.delenv(ALLOW_LIVE, raising=False)
    creds = resolve_credentials("paper")
    assert creds.key_id == "PKPAPER"
