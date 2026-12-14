"""Timestamped, verifiable snapshots of the experiment records, for backup to Google Drive.

The records are the git-ignored runtime ledgers `ledgers/trials.jsonl` and
`ledgers/holdout_log.jsonl`, the MLflow store `mlruns/` (`mlflow.db` and
`artifacts/`) and the committed trial record `src/trader/prereg/trial_ledger.jsonl`.

A snapshot is a `.tar.gz` archive plus a `.manifest.json` sidecar that lists the
SHA-256 and size of every archived file and of the archive. Snapshots are named by
their UTC creation time and are never overwritten: publication uses exclusive hard
links, so an existing snapshot with the same name makes the command fail instead.

`mlflow.db` is copied with SQLite's online backup API, so the copy is consistent
even if a run is writing to it. Ledgers are append-only; if one grows while it is
being copied, the snapshot keeps the complete lines it saw and records that.

Uploading uses `rclone` (`rclone copyto --ignore-existing`), which never replaces
a file already in Drive. After upload the files are downloaded again and verified.
Nothing here deletes local or remote snapshots.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import sqlite3
import subprocess
import tarfile
import tempfile
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

SCHEMA_VERSION = 1
ARCHIVE_SUFFIX = ".tar.gz"
MANIFEST_SUFFIX = ".manifest.json"

DEFAULT_REMOTE = "gdrive"
DEFAULT_DRIVE_PATH = "ai-stock-trader/backups"
ENV_REMOTE = "TRADER_BACKUP_RCLONE_REMOTE"
ENV_DRIVE_PATH = "TRADER_BACKUP_DRIVE_PATH"
ENV_FOLDER_ID = "TRADER_BACKUP_DRIVE_FOLDER_ID"

LEDGER_FILES = ("ledgers/trials.jsonl", "ledgers/holdout_log.jsonl")
COMMITTED_LEDGER = "src/trader/prereg/trial_ledger.jsonl"
MLFLOW_DIR = "mlruns"
MLFLOW_DB = "mlruns/mlflow.db"

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class BackupError(RuntimeError):
    """A snapshot could not be created, verified or uploaded safely."""


@dataclass
class Snapshot:
    name: str
    archive: Path
    manifest_path: Path
    manifest: dict[str, Any] = field(default_factory=dict)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_tree(base: Path, rel_dir: str) -> list[str]:
    root = base / rel_dir
    if not root.is_dir():
        return []
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise BackupError(f"refusing to back up symlink {p}")
        if p.is_file():
            out.append(p.relative_to(base).as_posix())
    return out


def _copy_sqlite(src: Path, dst: Path) -> None:
    with (
        closing(
            sqlite3.connect(f"{src.resolve().as_uri()}?mode=ro", uri=True, timeout=30)
        ) as src_db,
        closing(sqlite3.connect(dst)) as dst_db,
    ):
        src_db.backup(dst_db)
    # The copy may carry WAL mode; switch it so the file stands alone.
    with closing(sqlite3.connect(dst)) as dst_db:
        dst_db.execute("PRAGMA journal_mode=DELETE")
    for extra in (dst.with_name(dst.name + "-wal"), dst.with_name(dst.name + "-shm")):
        extra.unlink(missing_ok=True)


def _read_ledger(path: Path) -> tuple[bytes, bool]:
    """Bytes of an append-only ledger, trimmed to the last complete line if a write is in flight."""
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n")
        return (data[: cut + 1] if cut >= 0 else b""), True
    return data, False


def _count_lines(data: bytes) -> int:
    return sum(1 for line in data.splitlines() if line.strip())


def _git_head(root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _publish(tmp: Path, final: Path) -> None:
    """Move `tmp` to `final` without ever replacing an existing file."""
    try:
        os.link(tmp, final)
    except FileExistsError as exc:
        raise BackupError(f"{final} already exists; refusing to overwrite a snapshot") from exc
    tmp.unlink(missing_ok=True)


def _add_bytes(tar: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(arcname)
    info.size = len(data)
    info.mtime = 0
    info.mode = 0o644
    tar.addfile(info, io.BytesIO(data))


def create_snapshot(
    root: Path, out_dir: Path, *, now: datetime | None = None, label: str | None = None
) -> Snapshot:
    """Write a new timestamped snapshot of the records under `root` into `out_dir`."""
    root = root.resolve()
    created = (now or datetime.now(UTC)).astimezone(UTC)
    name = f"records-{created.strftime('%Y%m%dT%H%M%SZ')}"
    if label:
        if not re.fullmatch(r"[A-Za-z0-9]+", label):
            raise BackupError("label may only contain letters and digits")
        name += f"-{label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"{name}{ARCHIVE_SUFFIX}"
    manifest_path = out_dir / f"{name}{MANIFEST_SUFFIX}"
    for p in (archive, manifest_path):
        if p.exists():
            raise BackupError(f"{p} already exists; refusing to overwrite a snapshot")

    entries: list[dict[str, Any]] = []
    missing: list[str] = []
    contents: dict[str, bytes] = {}

    for rel in (*LEDGER_FILES, COMMITTED_LEDGER):
        src = root / rel
        if not src.is_file():
            missing.append(rel)
            continue
        if rel == COMMITTED_LEDGER:
            data, trimmed = src.read_bytes(), False
        else:
            data, trimmed = _read_ledger(src)
        contents[rel] = data
        entries.append(
            {
                "path": rel,
                "sha256": sha256_bytes(data),
                "size": len(data),
                "lines": _count_lines(data),
                "trimmed_partial_last_line": trimmed,
            }
        )

    with tempfile.TemporaryDirectory(prefix=".snapshot-", dir=out_dir) as tmpdir:
        stage = Path(tmpdir)
        db = root / MLFLOW_DB
        if db.is_file():
            staged_db = stage / "mlflow.db"
            _copy_sqlite(db, staged_db)
            contents[MLFLOW_DB] = staged_db.read_bytes()
        elif (root / MLFLOW_DIR).is_dir():
            missing.append(MLFLOW_DB)
        else:
            missing.append(MLFLOW_DIR)

        for rel in _collect_tree(root, MLFLOW_DIR):
            if rel == MLFLOW_DB or rel.startswith(MLFLOW_DB + "-"):
                continue  # -wal/-shm are folded into the consistent copy
            contents[rel] = (root / rel).read_bytes()

        listed = {e["path"] for e in entries}
        for rel in sorted(contents):
            if rel not in listed:
                data = contents[rel]
                entries.append({"path": rel, "sha256": sha256_bytes(data), "size": len(data)})
        if not contents:
            raise BackupError(f"nothing to back up under {root}")
        entries.sort(key=lambda e: str(e["path"]))

        def lines_of(path: str) -> int:
            return next((int(e.get("lines", 0)) for e in entries if e["path"] == path), 0)

        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "snapshot": name,
            "created_at_utc": created.isoformat(),
            "git_head": _git_head(root),
            "host": platform.node(),
            "files": entries,
            "missing": sorted(missing),
            "totals": {
                "files": len(entries),
                "bytes": sum(int(e["size"]) for e in entries),
                "trial_ledger_lines": lines_of(LEDGER_FILES[0]),
                "holdout_log_lines": lines_of(LEDGER_FILES[1]),
            },
        }
        manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()

        tmp_archive = stage / "archive.tar.gz"
        with tarfile.open(tmp_archive, "w:gz") as tar:
            for rel in sorted(contents):
                _add_bytes(tar, f"{name}/{rel}", contents[rel])
            _add_bytes(tar, f"{name}/manifest.json", manifest_bytes)
        manifest["archive"] = {
            "name": archive.name,
            "sha256": sha256_file(tmp_archive),
            "size": tmp_archive.stat().st_size,
        }

        tmp_manifest = stage / "manifest.json"
        tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        _publish(tmp_archive, archive)
        _publish(tmp_manifest, manifest_path)

    return Snapshot(name, archive, manifest_path, manifest)


def _sidecar_for(archive: Path) -> Path:
    if not archive.name.endswith(ARCHIVE_SUFFIX):
        raise BackupError(f"{archive}: expected a *{ARCHIVE_SUFFIX} archive")
    return archive.with_name(archive.name[: -len(ARCHIVE_SUFFIX)] + MANIFEST_SUFFIX)


def _safe_member(member: str, prefix: str) -> str:
    p = PurePosixPath(member)
    if p.is_absolute() or ".." in p.parts or not p.parts or p.parts[0] != prefix:
        raise BackupError(f"unsafe archive member {member!r}")
    return PurePosixPath(*p.parts[1:]).as_posix() if len(p.parts) > 1 else ""


def verify_snapshot(archive: Path, manifest_path: Path | None = None) -> dict[str, Any]:
    """Check an archive against its manifest. Raises `BackupError` on any mismatch."""
    archive = Path(archive)
    manifest_path = Path(manifest_path) if manifest_path is not None else _sidecar_for(archive)
    if not archive.is_file() or not manifest_path.is_file():
        raise BackupError(f"missing {archive} or {manifest_path}")
    manifest: dict[str, Any] = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise BackupError(f"{manifest_path}: unsupported schema_version")
    expected_sha = manifest.get("archive", {}).get("sha256")
    actual = sha256_file(archive)
    if actual != expected_sha:
        raise BackupError(f"{archive}: sha256 {actual} != manifest {expected_sha}")

    prefix = str(manifest["snapshot"])
    expected = {str(e["path"]): e for e in manifest["files"]}
    seen: set[str] = set()
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar.getmembers():
            if not m.isfile():
                raise BackupError(f"{archive}: unexpected non-file member {m.name!r}")
            rel = _safe_member(m.name, prefix)
            fh = tar.extractfile(m)
            data = fh.read() if fh else b""
            if rel == "manifest.json":
                inner = json.loads(data)
                if {e["path"]: e["sha256"] for e in inner["files"]} != {
                    k: v["sha256"] for k, v in expected.items()
                }:
                    raise BackupError(f"{archive}: embedded manifest differs from sidecar")
                continue
            if rel not in expected:
                raise BackupError(f"{archive}: {rel} is not in the manifest")
            if sha256_bytes(data) != expected[rel]["sha256"] or len(data) != expected[rel]["size"]:
                raise BackupError(f"{archive}: {rel} does not match its manifest sha256")
            seen.add(rel)
    lost = sorted(set(expected) - seen)
    if lost:
        raise BackupError(f"{archive}: manifest files missing from archive: {lost}")
    return manifest


def restore_snapshot(archive: Path, dest: Path, manifest_path: Path | None = None) -> list[str]:
    """Verify, then extract into a new directory `dest` (never over live records)."""
    manifest = verify_snapshot(archive, manifest_path)
    dest = Path(dest)
    if dest.exists():
        raise BackupError(f"{dest} already exists; restore into a new directory")
    prefix = str(manifest["snapshot"])
    dest.mkdir(parents=True)
    written = []
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar.getmembers():
            rel = _safe_member(m.name, prefix)
            if not rel:
                continue
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            fh = tar.extractfile(m)
            with target.open("xb") as out:
                out.write(fh.read() if fh else b"")
            written.append(rel)
    return sorted(written)


def drive_destination(
    remote: str | None = None, drive_path: str | None = None, folder_id: str | None = None
) -> tuple[str, list[str]]:
    """rclone destination and extra flags. A folder id wins over a path."""
    remote = (remote or os.environ.get(ENV_REMOTE) or DEFAULT_REMOTE).rstrip(":")
    folder_id = folder_id or os.environ.get(ENV_FOLDER_ID) or None
    path = (drive_path or os.environ.get(ENV_DRIVE_PATH) or DEFAULT_DRIVE_PATH).strip("/")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", remote):
        raise BackupError(f"invalid rclone remote name {remote!r}")
    if folder_id:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", folder_id):
            raise BackupError("invalid Drive folder id")
        return f"{remote}:", ["--drive-root-folder-id", folder_id]
    if ":" in path or ".." in PurePosixPath(path).parts:
        raise BackupError(f"invalid Drive path {path!r}")
    return f"{remote}:{path}", []


def _rclone(
    args: list[str], runner: Runner | None, rclone_bin: str
) -> subprocess.CompletedProcess[str]:
    run = runner or subprocess.run
    try:
        return run([rclone_bin, *args], capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise BackupError("rclone is not installed; see README 'Record backups'") from exc


def upload_snapshot(
    archive: Path,
    manifest_path: Path,
    *,
    remote: str | None = None,
    drive_path: str | None = None,
    folder_id: str | None = None,
    runner: Runner | None = None,
    rclone_bin: str = "rclone",
) -> str:
    """Upload archive + manifest without replacing anything in Drive, then read back and verify."""
    archive, manifest_path = Path(archive), Path(manifest_path)
    verify_snapshot(archive, manifest_path)
    dest, flags = drive_destination(remote, drive_path, folder_id)
    for local in (archive, manifest_path):
        res = _rclone(
            ["copyto", str(local), f"{dest}/{local.name}", "--ignore-existing", *flags],
            runner,
            rclone_bin,
        )
        if res.returncode != 0:
            raise BackupError(f"rclone upload of {local.name} failed: {res.stderr.strip()}")
    with tempfile.TemporaryDirectory(prefix="backup-readback-") as tmp:
        res = _rclone(
            [
                "copy",
                dest,
                tmp,
                "--include",
                archive.name,
                "--include",
                manifest_path.name,
                *flags,
            ],
            runner,
            rclone_bin,
        )
        if res.returncode != 0:
            raise BackupError(f"rclone read-back failed: {res.stderr.strip()}")
        back_archive = Path(tmp) / archive.name
        back_manifest = Path(tmp) / manifest_path.name
        if not back_archive.is_file() or not back_manifest.is_file():
            raise BackupError(f"{dest}: uploaded snapshot not found on read-back")
        if sha256_file(back_archive) != sha256_file(archive) or sha256_file(
            back_manifest
        ) != sha256_file(manifest_path):
            raise BackupError(
                f"{dest}/{archive.name}: the copy in Drive differs from the local snapshot "
                "(a different file with that name may already be there)"
            )
        verify_snapshot(back_archive, back_manifest)
    return dest


def list_remote(
    *,
    remote: str | None = None,
    drive_path: str | None = None,
    folder_id: str | None = None,
    runner: Runner | None = None,
    rclone_bin: str = "rclone",
) -> list[str]:
    dest, flags = drive_destination(remote, drive_path, folder_id)
    res = _rclone(["lsf", dest, "--files-only", *flags], runner, rclone_bin)
    if res.returncode != 0:
        raise BackupError(f"rclone listing of {dest} failed: {res.stderr.strip()}")
    return sorted(line.strip() for line in res.stdout.splitlines() if line.strip())
