"""Content-addressed, immutable data snapshots.

Layout::

    <snapshot_dir>/objects/<content_hash>.parquet   one frame, named by its hash
    <snapshot_dir>/manifests/<snapshot_id>.json     inputs of one run -> objects

An object's file name is the hash of its contents, so a file is written once and
never replaced: refreshing the bar cache adds new objects next to the old ones.
A manifest lists every input a run used (target tickers, context series, the
benchmark and the cash series) with its object hash, so ``load_snapshot`` gives
back exactly the frames that produced a result, after any number of refreshes.
``snapshot_id`` is the same value ``snapshot_hash`` has always produced, so ids
already written to trial and prediction ledgers keep their meaning.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from trader import __version__


def bars_hash(bars: pd.DataFrame) -> str:
    """Content hash of a frame (index included); detects silently re-adjusted history."""
    h = hashlib.sha256(pd.util.hash_pandas_object(bars, index=True).to_numpy().tobytes())
    return h.hexdigest()[:16]


def snapshot_hash(bars: dict[str, pd.DataFrame]) -> str:
    """One hash over every input's content hash (order-independent)."""
    blob = "|".join(f"{t}:{bars_hash(b)}" for t, b in sorted(bars.items()))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def object_path(snapshot_dir: Path, content_hash: str) -> Path:
    return Path(snapshot_dir) / "objects" / f"{content_hash}.parquet"


def manifest_path(snapshot_dir: Path, snapshot_id: str) -> Path:
    return Path(snapshot_dir) / "manifests" / f"{snapshot_id}.json"


def _write_once(path: Path, write: Any) -> bool:
    """Write via a temp file and hard-link into place; never replace an existing file."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        write(tmp)
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
    finally:
        tmp.unlink(missing_ok=True)
    return True


def store_object(frame: pd.DataFrame, snapshot_dir: Path) -> str:
    """Store ``frame`` under its content hash (no-op if already stored); return the hash."""
    h = bars_hash(frame)
    _write_once(
        object_path(snapshot_dir, h),
        lambda p: pq.write_table(pa.Table.from_pandas(frame, preserve_index=True), p),
    )
    return h


def read_object(snapshot_dir: Path, content_hash: str) -> pd.DataFrame:
    frame = pq.read_table(object_path(snapshot_dir, content_hash)).to_pandas()
    if bars_hash(frame) != content_hash:
        raise ValueError(f"snapshot object {content_hash} is corrupt (hash mismatch)")
    return frame


def record_snapshot(
    frames: dict[str, pd.DataFrame],
    snapshot_dir: Path,
    kind: str,
    quality: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    """Store every frame and a manifest for the set; return the snapshot id.

    Recording the same inputs twice is a no-op: the id and objects are the same
    and the first manifest is kept.
    """
    snapshot_id = snapshot_hash(frames)
    inputs: dict[str, Any] = {}
    for name, frame in sorted(frames.items()):
        idx = frame.index
        inputs[name] = {
            "object": store_object(frame, snapshot_dir),
            "rows": len(frame),
            "first_date": str(pd.Timestamp(idx[0]).date()) if len(frame) else None,
            "last_date": str(pd.Timestamp(idx[-1]).date()) if len(frame) else None,
        }
    manifest = {
        "snapshot_id": snapshot_id,
        "kind": kind,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "trader_version": __version__,
        "inputs": inputs,
        "quality": quality or {},
        **(extra or {}),
    }
    _write_once(
        manifest_path(snapshot_dir, snapshot_id),
        lambda p: p.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n"),
    )
    return snapshot_id


def read_manifest(snapshot_id: str, snapshot_dir: Path) -> dict[str, Any]:
    path = manifest_path(snapshot_dir, snapshot_id)
    if not path.exists():
        raise FileNotFoundError(f"no snapshot manifest {snapshot_id} under {snapshot_dir}")
    out: dict[str, Any] = json.loads(path.read_text())
    return out


def load_snapshot(snapshot_id: str, snapshot_dir: Path) -> dict[str, pd.DataFrame]:
    """The exact frames recorded under ``snapshot_id`` (hashes verified)."""
    manifest = read_manifest(snapshot_id, snapshot_dir)
    frames = {
        name: read_object(snapshot_dir, entry["object"])
        for name, entry in manifest["inputs"].items()
    }
    if snapshot_hash(frames) != snapshot_id:
        raise ValueError(f"snapshot {snapshot_id} does not reproduce its id")
    return frames
