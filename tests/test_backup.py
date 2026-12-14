"""Snapshots of the experiment records: creation, manifests, verification, upload (no network)."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import tarfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from trader import backup
from trader.cli import main

T0 = datetime(2026, 12, 14, 15, 30, 0, tzinfo=UTC)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    (r / "ledgers").mkdir(parents=True)
    (r / "ledgers" / "trials.jsonl").write_text('{"trial": 1}\n{"trial": 2}\n')
    (r / "ledgers" / "holdout_log.jsonl").write_text('{"claim": 1}\n')
    (r / "src" / "trader" / "prereg").mkdir(parents=True)
    (r / "src" / "trader" / "prereg" / "trial_ledger.jsonl").write_text('{"trial": 0}\n')
    art = r / "mlruns" / "artifacts" / "abc" / "artifacts"
    art.mkdir(parents=True)
    (art / "results.json").write_text('{"sharpe": 1.0}')
    db = sqlite3.connect(r / "mlruns" / "mlflow.db")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE runs (id TEXT)")
    db.execute("INSERT INTO runs VALUES ('abc')")
    db.commit()
    db.close()
    return r


def test_snapshot_contents_and_manifest(root: Path, tmp_path: Path) -> None:
    snap = backup.create_snapshot(root, tmp_path / "out", now=T0)
    assert snap.name == "records-20261214T153000Z"
    assert snap.archive.name == "records-20261214T153000Z.tar.gz"
    m = backup.verify_snapshot(snap.archive)
    paths = {e["path"] for e in m["files"]}
    assert paths == {
        "ledgers/trials.jsonl",
        "ledgers/holdout_log.jsonl",
        "src/trader/prereg/trial_ledger.jsonl",
        "mlruns/mlflow.db",
        "mlruns/artifacts/abc/artifacts/results.json",
    }
    assert m["missing"] == []
    assert m["totals"]["trial_ledger_lines"] == 2
    assert m["totals"]["holdout_log_lines"] == 1
    assert m["archive"]["sha256"] == backup.sha256_file(snap.archive)
    for e in m["files"]:
        assert len(e["sha256"]) == 64


def test_sqlite_copy_is_consistent_and_standalone(root: Path, tmp_path: Path) -> None:
    writer = sqlite3.connect(root / "mlruns" / "mlflow.db")
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("INSERT INTO runs VALUES ('def')")
    writer.commit()  # row lives in the WAL until checkpoint
    try:
        snap = backup.create_snapshot(root, tmp_path / "out", now=T0)
    finally:
        writer.close()
    restored = tmp_path / "restore"
    names = backup.restore_snapshot(snap.archive, restored)
    assert "mlruns/mlflow.db" in names
    assert not (restored / "mlruns" / "mlflow.db-wal").exists()
    db = sqlite3.connect(restored / "mlruns" / "mlflow.db")
    try:
        assert sorted(r[0] for r in db.execute("SELECT id FROM runs")) == ["abc", "def"]
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    finally:
        db.close()


def test_missing_ledgers_are_recorded(root: Path, tmp_path: Path) -> None:
    shutil.rmtree(root / "ledgers")
    snap = backup.create_snapshot(root, tmp_path / "out", now=T0)
    assert snap.manifest["missing"] == ["ledgers/holdout_log.jsonl", "ledgers/trials.jsonl"]
    backup.verify_snapshot(snap.archive)


def test_partial_last_ledger_line_is_trimmed(root: Path, tmp_path: Path) -> None:
    with (root / "ledgers" / "trials.jsonl").open("a") as fh:
        fh.write('{"trial": 3')  # write in flight
    snap = backup.create_snapshot(root, tmp_path / "out", now=T0)
    entry = next(e for e in snap.manifest["files"] if e["path"] == "ledgers/trials.jsonl")
    assert entry["trimmed_partial_last_line"] is True
    assert entry["lines"] == 2
    restored = tmp_path / "restore"
    backup.restore_snapshot(snap.archive, restored)
    assert (restored / "ledgers" / "trials.jsonl").read_text() == '{"trial": 1}\n{"trial": 2}\n'


def test_never_overwrites_existing_snapshot(root: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    snap = backup.create_snapshot(root, out, now=T0)
    before = snap.archive.read_bytes(), snap.manifest_path.read_bytes()
    (root / "ledgers" / "trials.jsonl").write_text('{"trial": 9}\n')
    with pytest.raises(backup.BackupError, match="refusing to overwrite"):
        backup.create_snapshot(root, out, now=T0)
    assert (snap.archive.read_bytes(), snap.manifest_path.read_bytes()) == before
    later = backup.create_snapshot(root, out, now=T0, label="b")
    assert later.name == "records-20261214T153000Z-b"
    assert len(list(out.glob("records-*"))) == 4


def test_nothing_to_back_up(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(backup.BackupError, match="nothing to back up"):
        backup.create_snapshot(empty, tmp_path / "out", now=T0)


def test_symlink_is_refused(root: Path, tmp_path: Path) -> None:
    (root / "mlruns" / "link").symlink_to(root / "ledgers" / "trials.jsonl")
    with pytest.raises(backup.BackupError, match="symlink"):
        backup.create_snapshot(root, tmp_path / "out", now=T0)


def test_verify_detects_tampered_archive(root: Path, tmp_path: Path) -> None:
    snap = backup.create_snapshot(root, tmp_path / "out", now=T0)
    data = bytearray(snap.archive.read_bytes())
    data[-5] ^= 0xFF
    snap.archive.write_bytes(bytes(data))
    with pytest.raises((backup.BackupError, tarfile.TarError, OSError, EOFError)):
        backup.verify_snapshot(snap.archive)


def test_verify_detects_changed_file_inside_archive(root: Path, tmp_path: Path) -> None:
    snap = backup.create_snapshot(root, tmp_path / "out", now=T0)
    # Rebuild the archive with one file altered, then update the manifest's archive hash so
    # only the per-file check can catch it.
    rebuilt = tmp_path / "rebuilt"
    with tarfile.open(snap.archive, "r:gz") as tar:
        tar.extractall(rebuilt, filter="data")
    target = rebuilt / snap.name / "ledgers" / "trials.jsonl"
    target.write_text('{"trial": 1}\n')
    with tarfile.open(snap.archive, "w:gz") as tar:
        for f in sorted((rebuilt / snap.name).rglob("*")):
            if f.is_file():
                tar.add(f, arcname=f.relative_to(rebuilt).as_posix())
    m = json.loads(snap.manifest_path.read_text())
    m["archive"]["sha256"] = backup.sha256_file(snap.archive)
    snap.manifest_path.write_text(json.dumps(m))
    with pytest.raises(backup.BackupError, match="does not match"):
        backup.verify_snapshot(snap.archive)


def test_verify_detects_edited_manifest(root: Path, tmp_path: Path) -> None:
    snap = backup.create_snapshot(root, tmp_path / "out", now=T0)
    m = json.loads(snap.manifest_path.read_text())
    m["archive"]["sha256"] = "0" * 64
    snap.manifest_path.write_text(json.dumps(m))
    with pytest.raises(backup.BackupError, match="sha256"):
        backup.verify_snapshot(snap.archive)


def test_restore_refuses_existing_directory(root: Path, tmp_path: Path) -> None:
    snap = backup.create_snapshot(root, tmp_path / "out", now=T0)
    dest = tmp_path / "live"
    dest.mkdir()
    with pytest.raises(backup.BackupError, match="already exists"):
        backup.restore_snapshot(snap.archive, dest)


def test_drive_destination_config(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (backup.ENV_REMOTE, backup.ENV_DRIVE_PATH, backup.ENV_FOLDER_ID):
        monkeypatch.delenv(var, raising=False)
    assert backup.drive_destination() == ("gdrive:ai-stock-trader/backups", [])
    monkeypatch.setenv(backup.ENV_REMOTE, "mydrive")
    monkeypatch.setenv(backup.ENV_DRIVE_PATH, "/other/place/")
    assert backup.drive_destination() == ("mydrive:other/place", [])
    monkeypatch.setenv(backup.ENV_FOLDER_ID, "abc_123-XYZ")
    assert backup.drive_destination() == ("mydrive:", ["--drive-root-folder-id", "abc_123-XYZ"])
    assert backup.drive_destination(folder_id="zzz")[1] == ["--drive-root-folder-id", "zzz"]
    with pytest.raises(backup.BackupError):
        backup.drive_destination(remote="bad remote")
    with pytest.raises(backup.BackupError):
        backup.drive_destination(folder_id="../x")


class FakeDrive:
    """In-memory stand-in for rclone against a Drive folder."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.calls: list[list[str]] = []

    def __call__(self, cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        self.calls.append(cmd)
        args = [a for a in cmd[1:] if not a.startswith("--drive-root-folder-id")]
        op = args[0]
        if op == "copyto":
            src, dst = Path(args[1]), args[2].rsplit("/", 1)[1]
            if "--ignore-existing" in args and dst in self.files:
                return subprocess.CompletedProcess(cmd, 0, "", "")
            self.files[dst] = src.read_bytes()
        elif op == "copy":
            src, dst = args[1], Path(args[2])
            includes = [args[i + 1] for i, a in enumerate(args) if a == "--include"]
            dst.mkdir(parents=True, exist_ok=True)
            for name in includes:
                if name in self.files:
                    (dst / name).write_bytes(self.files[name])
            assert src
        elif op == "lsf":
            return subprocess.CompletedProcess(cmd, 0, "\n".join(self.files) + "\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")


def test_upload_reads_back_and_never_replaces(root: Path, tmp_path: Path) -> None:
    snap = backup.create_snapshot(root, tmp_path / "out", now=T0)
    drive = FakeDrive()
    dest = backup.upload_snapshot(
        snap.archive, snap.manifest_path, runner=drive, folder_id="folder123"
    )
    assert dest == "gdrive:"
    assert set(drive.files) == {snap.archive.name, snap.manifest_path.name}
    uploads = [c for c in drive.calls if c[1] == "copyto"]
    assert all("--ignore-existing" in c for c in uploads)
    assert all(c[-2:] == ["--drive-root-folder-id", "folder123"] for c in uploads)
    assert backup.list_remote(runner=drive) == sorted(drive.files)

    # A different file already stored under the same name is kept, and the mismatch is reported.
    drive.files[snap.archive.name] = b"older snapshot"
    with pytest.raises(backup.BackupError, match="differs"):
        backup.upload_snapshot(snap.archive, snap.manifest_path, runner=drive)
    assert drive.files[snap.archive.name] == b"older snapshot"


def test_upload_reports_missing_rclone(root: Path, tmp_path: Path) -> None:
    snap = backup.create_snapshot(root, tmp_path / "out", now=T0)
    with pytest.raises(backup.BackupError, match="rclone is not installed"):
        backup.upload_snapshot(
            snap.archive, snap.manifest_path, rclone_bin="rclone-does-not-exist-xyz"
        )


def test_cli_create_verify_restore(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert main(["backup", "create", "--root", str(root), "--out", str(out)]) == 0
    archive = next(out.glob("*.tar.gz"))
    assert main(["backup", "verify", str(archive)]) == 0
    assert main(["backup", "restore", str(archive), "--to", str(tmp_path / "r")]) == 0
    assert (tmp_path / "r" / "ledgers" / "trials.jsonl").is_file()
    archive.write_bytes(b"corrupt")
    assert main(["backup", "verify", str(archive)]) == 1
    assert "backup failed" in capsys.readouterr().err
