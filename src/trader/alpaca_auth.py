"""Resolve Alpaca credentials for the selected trading mode.

Paper and live keys are never interchangeable. Live mode requires *two* opt-ins:
``trading.mode: live`` in config and ``ALPACA_ALLOW_LIVE=1`` in the environment.
A missing or unrecognised allow flag fails loudly, even if live keys are present.

Env var names match the paper keys Scout stored (API Key ID / Secret Key), with
a live pair of the same shape:

* ``ALPACA_PAPER_API_KEY_ID`` / ``ALPACA_PAPER_API_SECRET_KEY``
* ``ALPACA_LIVE_API_KEY_ID`` / ``ALPACA_LIVE_API_SECRET_KEY``
* ``ALPACA_ALLOW_LIVE`` — required for live; accepted values: 1, true, yes, on
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

PAPER_API_KEY_ID = "ALPACA_PAPER_API_KEY_ID"
PAPER_API_SECRET_KEY = "ALPACA_PAPER_API_SECRET_KEY"
LIVE_API_KEY_ID = "ALPACA_LIVE_API_KEY_ID"
LIVE_API_SECRET_KEY = "ALPACA_LIVE_API_SECRET_KEY"
ALLOW_LIVE = "ALPACA_ALLOW_LIVE"

PAPER_TRADING_URL = "https://paper-api.alpaca.markets"
LIVE_TRADING_URL = "https://api.alpaca.markets"

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_DEPRECATED = ("ALPACA_API_KEY", "ALPACA_SECRET_KEY")


class LiveTradingNotEnabledError(RuntimeError):
    """Raised when live mode is requested without the env-var opt-in."""


class MissingAlpacaCredentialsError(RuntimeError):
    """Raised when the env vars for the selected mode are absent."""


@dataclass(frozen=True)
class AlpacaCredentials:
    """Resolved keys. ``repr()`` never shows the secret (or the full key id), so a
    logged or printed object cannot leak them (audit R5)."""

    mode: str
    key_id: str = field(repr=False)
    secret_key: str = field(repr=False)
    trading_url: str

    def __repr__(self) -> str:
        masked = f"{self.key_id[:2]}***" if self.key_id else "***"
        return (
            f"AlpacaCredentials(mode={self.mode!r}, key_id={masked!r}, "
            f"secret_key='***', trading_url={self.trading_url!r})"
        )


def live_opt_in_enabled(env: dict[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    return source.get(ALLOW_LIVE, "").strip().lower() in _TRUTHY


def resolve_credentials(mode: str, env: dict[str, str] | None = None) -> AlpacaCredentials:
    """Return credentials for ``mode`` ('paper' or 'live').

    ``env`` defaults to ``os.environ`` and is injectable for tests.
    """
    source: dict[str, str] = dict(os.environ if env is None else env)
    if mode == "paper":
        key_id, secret = _require(source, PAPER_API_KEY_ID, PAPER_API_SECRET_KEY)
        return AlpacaCredentials("paper", key_id, secret, PAPER_TRADING_URL)
    if mode == "live":
        if not live_opt_in_enabled(source):
            raise LiveTradingNotEnabledError(
                "live mode is requested in config, but the environment opt-in is missing. "
                f"Set {ALLOW_LIVE}=1 (or true/yes/on) *and* trading.mode: live. "
                "Paper is the default; live keys are not used unless both are set."
            )
        key_id, secret = _require(source, LIVE_API_KEY_ID, LIVE_API_SECRET_KEY)
        return AlpacaCredentials("live", key_id, secret, LIVE_TRADING_URL)
    raise ValueError(f"unknown trading mode {mode!r}; expected 'paper' or 'live'")


def _require(env: dict[str, str], key_name: str, secret_name: str) -> tuple[str, str]:
    key_id = env.get(key_name, "").strip()
    secret = env.get(secret_name, "").strip()
    missing = [n for n, v in ((key_name, key_id), (secret_name, secret)) if not v]
    if missing:
        hint = ""
        present_old = [n for n in _DEPRECATED if env.get(n)]
        if present_old:
            hint = (
                f" Found deprecated {', '.join(present_old)}; those names are no longer "
                "read. Use the paper/live-specific variables in .env.example."
            )
        raise MissingAlpacaCredentialsError(
            "missing Alpaca credentials: " + ", ".join(missing) + "." + hint
        )
    return key_id, secret
