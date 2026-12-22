"""Phase 2 pre-registration, the fixed trial ledger and the run manifest.

* ``phase2.yaml``: the locked Phase 2 values, including the holdout dates.
* ``trial_ledger.jsonl``: the committed trial record before the lock (trials #1-#14,
  with accidental #13 and clean #14 classified). New trials are appended to the
  fixed runtime ledger ``<repo>/ledgers/trials.jsonl`` (gitignored, backed up), never
  to a path the config can move (``artifacts_dir``).
* :func:`run_manifest`: git SHA, dirty-tree flag, ``src/trader`` code hash, lock-file
  hash and Python version, recorded on every trial and holdout record.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PREREG_DIR = Path(__file__).resolve().parent
PREREG_FILE = PREREG_DIR / "phase2.yaml"
COMMITTED_TRIALS = PREREG_DIR / "trial_ledger.jsonl"
RUNTIME_LEDGER_DIR = "ledgers"


@dataclass(frozen=True)
class Prereg:
    path: Path
    sha256: str
    raw: dict[str, Any]

    @property
    def holdout_start(self) -> date:
        return _as_date(self.raw["holdout"]["start"])

    @property
    def holdout_end(self) -> date:
        return _as_date(self.raw["holdout"]["end"])

    @property
    def dev_oos_end(self) -> date:
        return _as_date(self.raw["data"]["dev_oos_end"])

    @property
    def var_sr_floor(self) -> float:
        """Cross-trial Sharpe variance floor, per period (daily)."""
        annual_sd = float(self.raw["trials"]["var_sr_floor_annual_sd"])
        return annual_sd**2 / 252.0


def _as_date(v: Any) -> date:
    return v if isinstance(v, date) else date.fromisoformat(str(v))


@lru_cache(maxsize=4)
def load_prereg(path: str | Path | None = None) -> Prereg:
    p = Path(path) if path is not None else PREREG_FILE
    blob = p.read_bytes()
    raw = yaml.safe_load(blob) or {}
    pre = Prereg(p, hashlib.sha256(blob).hexdigest(), raw)
    if not pre.dev_oos_end < pre.holdout_start <= pre.holdout_end:
        raise ValueError(f"{p}: need dev_oos_end < holdout.start <= holdout.end")
    return pre


def repo_root(start: Path | None = None) -> Path | None:
    """The git checkout that contains ``src/trader`` (None for an installed wheel)."""
    here = (start or PREREG_DIR).resolve()
    for cand in [here, *here.parents]:
        if (cand / ".git").exists() and (cand / "src" / "trader").is_dir():
            return cand
    return None


# ``candidate.config_hash`` / ``candidate.code_hash`` in phase2.yaml are written at lock
# time, so they are hashed as their pre-lock placeholder and cannot change the hash.
_LOCK_VALUES = re.compile(rb"(?m)^(  (?:config_hash|code_hash):[ \t]+)\S+")


def _hashed_bytes(path: Path) -> bytes:
    blob = path.read_bytes()
    if path == PREREG_FILE:
        blob = _LOCK_VALUES.sub(rb"\1TBD_AT_LOCK", blob)
    return blob


def code_hash() -> str:
    """Hash of the ``src/trader`` sources and the pre-registration: the code part of a
    trial key. The committed trial ledger is data, not code, so it is left out. The two
    lock-time hash fields in ``phase2.yaml`` are hashed as ``TBD_AT_LOCK``."""
    pkg = PREREG_DIR.parent
    files = [
        p
        for p in pkg.rglob("*")
        if p.suffix in (".py", ".yaml") and p.is_file() and "__pycache__" not in p.parts
    ]
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.relative_to(pkg).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(_hashed_bytes(f)).digest())
    return h.hexdigest()[:16]


def _git(root: Path, *args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def run_manifest() -> dict[str, Any]:
    root = repo_root()
    sha = _git(root, "rev-parse", "HEAD") if root else None
    dirty: bool | None = None
    lock_hash = None
    if root is not None:
        status = _git(root, "status", "--porcelain", "--untracked-files=no")
        dirty = bool(status) if status is not None else None
        lock = root / "requirements.txt"
        if lock.is_file():
            lock_hash = hashlib.sha256(lock.read_bytes()).hexdigest()[:16]
    try:
        version = importlib.metadata.version("ai-stock-trader")
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {
        "git_sha": sha,
        "git_dirty": dirty,
        "code_hash": code_hash(),
        "lock_sha256": lock_hash,
        "python": platform.python_version(),
        "trader_version": version,
        "prereg_sha256": load_prereg().sha256[:16],
        "platform": sys.platform,
    }


@dataclass(frozen=True)
class TrialPaths:
    committed: Path
    runtime: Path


def trial_paths(root: Path | None = None) -> TrialPaths:
    """Fixed ledger locations. Deliberately independent of ``Config.artifacts_dir``."""
    base = root or repo_root() or Path.cwd()
    return TrialPaths(COMMITTED_TRIALS, base / RUNTIME_LEDGER_DIR / "trials.jsonl")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
