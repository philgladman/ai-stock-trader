"""MLflow experiment tracking (local SQLite store by default).

Every ``trader evaluate``, ``trader holdout`` and ``trader train`` run becomes an
MLflow run with: the flattened config as params; tags for git SHA, experiment
hash, data snapshot hash, run kind and trial count; per-fold metrics
(``<TICKER>/fold/<metric>`` with ``step`` = fold number); summary metrics
(``<TICKER>/<metric>``); and the full config and results as JSON artifacts.

The fixed ledgers (``ledgers/trials.jsonl``, ``ledgers/holdout_log.jsonl`` and the
committed ``src/trader/prereg/trial_ledger.jsonl``) stay the source of truth for the
trial count and the holdout guard; each record stores the MLflow run id so the two
can be cross-referenced. Everything sent to MLflow is redacted first
(:mod:`trader.redact`); the tracking URI itself is never logged.
"""

from __future__ import annotations

import logging
import math
import numbers
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from trader import __version__
from trader.config import Config
from trader.redact import redact, redact_uri

log = logging.getLogger(__name__)

_KEY_OK = re.compile(r"[^A-Za-z0-9_\-./ ]")


def display_uri(cfg: Config) -> str:
    """The tracking URI with any credentials redacted, for printing and logging."""
    return redact_uri(resolve_uri(cfg))


def resolve_uri(cfg: Config) -> str:
    if cfg.tracking.uri:
        return cfg.tracking.uri
    env = os.environ.get("MLFLOW_TRACKING_URI")
    if env:
        return env
    return f"sqlite:///{(Path(cfg.tracking.dir) / 'mlflow.db').resolve()}"


def _flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping):
            out.update(_flatten(v, f"{key}."))
        else:
            out[key] = str(v)[:6000]
    return out


def _key(name: str) -> str:
    return _KEY_OK.sub("_", name)


def _numeric(metrics: Mapping[str, Any]) -> dict[str, float]:
    out = {}
    for k, v in metrics.items():
        if isinstance(v, numbers.Real) and math.isfinite(float(v)):
            out[k] = float(v)
    return out


class RunLogger:
    """Thin wrapper; a disabled logger accepts the same calls and does nothing."""

    def __init__(self, mlflow: Any | None = None, run_id: str | None = None) -> None:
        self._mlflow = mlflow
        self.run_id = run_id

    @property
    def active(self) -> bool:
        return self._mlflow is not None

    def tags(self, tags: Mapping[str, Any]) -> None:
        if self._mlflow:
            safe = redact({k: str(v) for k, v in tags.items() if v is not None})
            self._mlflow.set_tags(safe)

    def summary(self, ticker: str, metrics: Mapping[str, Any]) -> None:
        if self._mlflow:
            vals = _numeric(metrics)
            self._mlflow.log_metrics({_key(f"{ticker}/{k}"): v for k, v in vals.items()})

    def folds(self, ticker: str, folds: list[Mapping[str, Any]]) -> None:
        if not self._mlflow:
            return
        for f in folds:
            step = int(f.get("fold", 0))
            vals = _numeric({k: v for k, v in f.items() if k != "fold"})
            self._mlflow.log_metrics(
                {_key(f"{ticker}/fold/{k}"): v for k, v in vals.items()}, step=step
            )

    def json(self, obj: Any, name: str) -> None:
        if self._mlflow:
            self._mlflow.log_dict(redact(obj), name)


@contextmanager
def tracked_run(cfg: Config, kind: str, **tags: Any) -> Iterator[RunLogger]:
    """Open an MLflow run for ``kind`` (evaluate | holdout | train)."""
    if not cfg.tracking.enabled:
        yield RunLogger()
        return
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    uri = resolve_uri(cfg)
    default_store = not cfg.tracking.uri and not os.environ.get("MLFLOW_TRACKING_URI")
    if default_store:
        Path(cfg.tracking.dir).mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(cfg.tracking.experiment)
    if exp is not None:
        exp_id = exp.experiment_id
    else:
        artifact_location = None
        if uri.startswith("sqlite:///"):
            # Keep artifacts next to a local SQLite store (MLflow would otherwise
            # default to ./mlruns relative to the current directory).
            db_path = Path(uri.removeprefix("sqlite:///"))
            artifact_location = (db_path.parent / "artifacts").resolve().as_uri()
        exp_id = client.create_experiment(
            cfg.tracking.experiment, artifact_location=artifact_location
        )
    run_name = f"{kind}-{cfg.experiment_hash()}"
    with mlflow.start_run(experiment_id=exp_id, run_name=run_name) as run:
        logger = RunLogger(mlflow, run.info.run_id)
        safe_config = cfg.safe_dump()
        mlflow.log_params(_flatten({k: v for k, v in safe_config.items() if k != "tracking"}))
        logger.tags(
            {
                "kind": kind,
                "experiment_hash": cfg.experiment_hash(),
                "trader_version": __version__,
                "tickers": ",".join(cfg.tickers),
                **tags,
            }
        )
        logger.json(safe_config, "config.json")
        yield logger
