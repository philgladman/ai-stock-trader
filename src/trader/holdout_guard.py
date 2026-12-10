"""One-shot guard for the pre-registered holdout.

The holdout is pinned by date in the pre-registration (2025-12-04 to 2026-12-04),
so a data refresh cannot move it. Every scoring attempt is recorded in the fixed
ledger ``<repo>/ledgers/holdout_log.jsonl``:

1. take an exclusive ``flock`` on ``holdout_log.lock`` (concurrent runs serialise);
2. refuse if a claim or result for the pinned holdout already exists (unless the
   caller passes ``force``, which is recorded as forced);
3. append a *claim* record before any scoring happens, so a crash mid-scoring
   still consumes the holdout;
4. append the *result* correlated to its claim once scoring completes. An
   unforced claim and its result are both required for a completed scoring.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from trader.prereg import load_prereg, read_jsonl, trial_paths
from trader.redact import redact


class HoldoutAlreadyScoredError(RuntimeError):
    pass


class FrozenCandidateRequiredError(RuntimeError):
    def __init__(self, operation: str) -> None:
        super().__init__(
            f"{operation} requires the frozen Phase 2 candidate runner, which is unavailable"
        )


def holdout_log_path(root: Path | None = None) -> Path:
    return trial_paths(root).runtime.parent / "holdout_log.jsonl"


def pinned_key() -> dict[str, str]:
    pre = load_prereg()
    return {
        "holdout_start": pre.holdout_start.isoformat(),
        "holdout_end": pre.holdout_end.isoformat(),
    }


def _pinned_records(path: Path) -> list[dict[str, Any]]:
    key = pinned_key()
    return [r for r in read_jsonl(path) if all(r.get(k) == v for k, v in key.items())]


def prior_scorings(path: Path) -> list[dict[str, Any]]:
    """Attempts that consumed the holdout, including crashes and legacy records."""
    records = _pinned_records(path)
    claims = [r for r in records if r.get("record") == "claim"]
    return claims or [r for r in records if r.get("record") == "result"]


def _append(path: Path, record: dict[str, Any]) -> None:
    with open(path, "a") as fh:
        fh.write(json.dumps(redact(record), default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def scored(path: Path | None = None) -> bool:
    """Has an unforced claim been followed by its correlated result?"""
    unforced: set[tuple[str, str]] = set()
    for record in _pinned_records(path or holdout_log_path()):
        claim_id, experiment = record.get("claim_id"), record.get("experiment")
        if not isinstance(claim_id, str) or not claim_id or not isinstance(experiment, str):
            continue
        if record.get("forced") is not False:
            continue
        key = (claim_id, experiment)
        if record.get("record") == "claim":
            unforced.add(key)
        elif record.get("record") == "result" and key in unforced:
            return True
    return False


@contextmanager
def claim_holdout(
    experiment: str, manifest: dict[str, Any], force: bool = False, path: Path | None = None
) -> Iterator[dict[str, Any]]:
    """Claim the pinned holdout before scoring; yields the claim record."""
    import fcntl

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
                "claim_id": uuid4().hex,
                "time": datetime.now(UTC).isoformat(),
                "experiment": experiment,
                "manifest": manifest,
                "prior_scorings": len(prior),
                "forced": force,
            }
            _append(log_path, claim)
            yield claim
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def record_result(
    result: dict[str, Any], path: Path | None = None, *, claim: dict[str, Any]
) -> None:
    """Append the result while the caller still holds the claim's file lock."""
    log_path = path or holdout_log_path()
    claim_id = claim.get("claim_id")
    if not isinstance(claim_id, str) or not claim_id:
        raise ValueError("a holdout result requires a claim_id")
    records = [r for r in _pinned_records(log_path) if r.get("claim_id") == claim_id]
    claims = [r for r in records if r.get("record") == "claim"]
    if len(claims) != 1 or claims[0].get("experiment") != claim.get("experiment"):
        raise ValueError("no matching claim for this holdout result")
    if any(r.get("record") == "result" for r in records):
        raise ValueError("this holdout claim already has a result")
    saved_claim = claims[0]
    _append(
        log_path,
        {
            **result,
            "record": "result",
            **pinned_key(),
            "claim_id": claim_id,
            "experiment": saved_claim["experiment"],
            "forced": saved_claim["forced"],
            "manifest": saved_claim["manifest"],
            "prior_scorings": saved_claim["prior_scorings"],
            "time": datetime.now(UTC).isoformat(),
        },
    )
