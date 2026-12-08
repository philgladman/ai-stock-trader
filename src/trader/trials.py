"""Fixed, append-only trial ledger and trial counting for the deflated Sharpe ratio.

The ledger has two parts:

* the committed record ``src/trader/prereg/trial_ledger.jsonl`` (trials #1-#14,
  logged before the Phase 2 pre-registration was locked), and
* the runtime ledger ``<repo>/ledgers/trials.jsonl``. Its location does not depend
  on ``artifacts_dir``, so pointing a config at a fresh folder cannot reset the count.

A *trial* is one distinct ``(experiment hash, code hash, ticker)``. The code hash
covers ``src/trader`` and the pre-registration, so a code change under the same
config is a new trial (audit H1). Records written before the code hash existed
count as their own code version.

Trial classes:

* ``phase2``: Phase 2 panel runs after the lock. None exist yet.
* ``exploratory``: everything else, i.e. the single-ticker research so far,
  including accidental trial #13 and the clean run #14.

Two DSRs are computed. ``dsr_phase2_only`` counts Phase 2 trials only, with N at
least 1 and the cross-trial Sharpe variance floored at the pre-registered value
(annualised SD 0.36). ``dsr_all_trials`` counts every class, including retired ones.

The headline ``dsr`` is ``dsr_phase2_only`` only for a registered Phase 2 trial
(``trial_class == "phase2"``). Every other run is exploratory, and its headline is
the all-trials-deflated ``dsr_all_trials``, so an undeflated N = 1 DSR is never
the headline of an exploratory run.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from trader.prereg import load_prereg, read_jsonl, run_manifest, trial_paths
from trader.redact import redact

PHASE2 = "phase2"
EXPLORATORY = "exploratory"
LEGACY_CODE = "legacy"


@dataclass
class TrialSet:
    phase2: dict[tuple[str, str, str], float]
    exploratory: dict[tuple[str, str, str], float]

    @property
    def n_phase2(self) -> int:
        return max(1, len(self.phase2))

    @property
    def n_all(self) -> int:
        return len(self.phase2) + len(self.exploratory)


def _code_of(rec: dict[str, Any]) -> str:
    return str((rec.get("manifest") or {}).get("code_hash") or rec.get("code_hash") or LEGACY_CODE)


def _class_of(rec: dict[str, Any]) -> str:
    return PHASE2 if rec.get("trial_class") == PHASE2 else EXPLORATORY


def collect_trials(paths: Any = None) -> TrialSet:
    p = paths or trial_paths()
    out = TrialSet({}, {})
    for rec in [*read_jsonl(p.committed), *read_jsonl(p.runtime)]:
        target = out.phase2 if _class_of(rec) == PHASE2 else out.exploratory
        for s in rec.get("summaries", []):
            sr = s.get("oos_strat_sharpe")
            if sr is not None and np.isfinite(sr):
                target[(rec["experiment"], _code_of(rec), s["ticker"])] = float(sr)
    return out


def append_trial(record: dict[str, Any], paths: Any = None) -> int:
    """Append one record to the runtime ledger; return its trial number (committed + runtime)."""
    p = paths or trial_paths()
    p.runtime.parent.mkdir(parents=True, exist_ok=True)
    with open(p.runtime, "a") as fh:
        fh.write(json.dumps(redact(record), default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return len(read_jsonl(p.committed)) + len(read_jsonl(p.runtime))


def new_trial_record(
    cfg: Any,
    results: list[dict],
    trial_class: str,
    mlflow_run_id: str | None,
    data_snapshot: str | None,
) -> dict[str, Any]:
    manifest = run_manifest()
    return {
        "record": "trial",
        "time": datetime.now(UTC).isoformat(),
        "trial_class": trial_class,
        "experiment": cfg.experiment_hash(),
        "git_sha": manifest["git_sha"],
        "manifest": manifest,
        "data_snapshot": data_snapshot,
        "mlflow_run_id": mlflow_run_id,
        "config": cfg.safe_dump(),
        "summaries": [r["summary"] for r in results],
    }


def _var(values: list[float]) -> float:
    arr = np.asarray(values, dtype=float) / np.sqrt(252.0)
    return float(arr.var(ddof=1)) if len(arr) > 1 else 0.0


def dsr_inputs(trials: TrialSet, current: dict[tuple[str, str], float], trial_class: str) -> dict:
    """N and cross-trial variance for the headline DSR and the all-trials DSR."""
    floor = load_prereg().var_sr_floor
    phase2 = dict(trials.phase2)
    exploratory = dict(trials.exploratory)
    code = run_manifest()["code_hash"]
    for (exp, ticker), sr in current.items():
        (phase2 if trial_class == PHASE2 else exploratory)[(exp, code, ticker)] = sr
    n2 = max(1, len(phase2))
    n_all = len(phase2) + len(exploratory)
    var2 = max(_var(list(phase2.values())), floor) if n2 > 1 else 0.0
    var_all = max(_var([*phase2.values(), *exploratory.values()]), floor) if n_all > 1 else 0.0
    return {
        "n_phase2": n2,
        "var_phase2": var2,
        "n_all": n_all,
        "var_all": var_all,
        "n_exploratory": len(exploratory),
    }
