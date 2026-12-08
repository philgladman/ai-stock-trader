"""One-shot guard for the pre-registered holdout.

The holdout is pinned by date in the pre-registration (2025-12-04 to 2026-12-04),
so a data refresh cannot move it. Every scoring attempt is recorded in the fixed
ledger ``<repo>/ledgers/holdout_log.jsonl``:

1. take an exclusive ``flock`` on ``holdout_log.lock`` (concurrent runs serialise);
2. refuse if a claim or result for the pinned holdout already exists (unless the
   caller passes ``force``, which is recorded as forced);
3. append a *claim* record before any scoring happens, so a crash mid-scoring
   still counts as a scoring;
4. append the *result* record afterwards.
"""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trader.prereg import load_prereg, read_jsonl, trial_paths
from trader.redact import redact


class HoldoutAlreadyScoredError(RuntimeError):
    pass


def holdout_log_path(root: Path | None = None) -> Path:
    return trial_paths(root).runtime.parent / "holdout_log.jsonl"


def pinned_key() -> dict[str, str]:
    pre = load_prereg()
    return {
        "holdout_start": pre.holdout_start.isoformat(),
        "holdout_end": pre.holdout_end.isoformat(),
    }


def prior_scorings(path: Path) -> list[dict[str, Any]]:
    key = pinned_key()
    # A claim counts even if the run died before writing its result: the
    # holdout may have been read, so it is not "unseen" any more.
    return [
        r
        for r in read_jsonl(path)
        if r.get("record") == "claim" and all(r.get(k) == v for k, v in key.items())
    ]


def _append(path: Path, record: dict[str, Any]) -> None:
    with open(path, "a") as fh:
        fh.write(json.dumps(redact(record), default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def scored(path: Path | None = None) -> bool:
    return bool(prior_scorings(path or holdout_log_path()))


@contextmanager
def claim_holdout(
    experiment: str, manifest: dict[str, Any], force: bool = False, path: Path | None = None
) -> Iterator[dict[str, Any]]:
    """Claim the pinned holdout before scoring; yields the claim record."""
    log_path = path or holdout_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = log_path.with_suffix(".lock")
    with open(lock_path, "a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            prior = prior_scorings(log_path)
            if prior and not force:
                raise HoldoutAlreadyScoredError(
                    f"the pinned holdout {pinned_key()} was already claimed or scored "
                    f"{len(prior)}x (experiments {sorted({str(r.get('experiment')) for r in prior})}). "
                    "It is scored once. --force records a forced re-scoring; it does not undo it."
                )
            claim = {
                "record": "claim",
                **pinned_key(),
                "time": datetime.now(UTC).isoformat(),
                "experiment": experiment,
                "manifest": manifest,
                "prior_scorings": len(prior),
                "forced": bool(prior),
            }
            _append(log_path, claim)
            yield claim
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def record_result(result: dict[str, Any], path: Path | None = None) -> None:
    log_path = path or holdout_log_path()
    _append(log_path, {"record": "result", **pinned_key(), **result})
