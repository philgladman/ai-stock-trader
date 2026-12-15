"""Package bounded, locally checked inputs for Phase 2 development."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from trader.data.calendar import local_session_dates
from trader.data.rates import DTB3, fred_cache_path, read_rate, write_rate
from trader.data.store import cache_path, read_bars, write_bars
from trader.data.universe import UniverseManifest, parse_manifest
from trader.preflight import Issue, normalize_development_bars, run_preflight
from trader.prereg import repo_root
from trader.redact import redact_text

UNIVERSE_FILE = "universe.json"
PREFLIGHT_FILE = "preflight.json"
BUNDLE_FILE = "bundle.json"
RAW_DIR = "raw"

_LIMITATIONS = (
    "A prepared bundle records reproducible local inputs; it does not independently verify "
    "universe provenance, as-traded price identity, or a historical vendor vintage.",
    "The Yahoo reference is supplied by the caller. No providers were contacted.",
)


class PrepareError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _safe_reference(value: str) -> bool:
    return 0 < len(value) <= 2048 and value.isprintable() and redact_text(value) == value


def _manifest_payload(path: Path) -> bytes:
    try:
        payload = path.read_bytes()
        manifest = parse_manifest(payload)
    except (OSError, ValueError):
        raise PrepareError(
            "invalid_manifest", "The universe manifest could not be validated."
        ) from None
    for stream in (manifest.membership, manifest.yahoo_symbols):
        if any(
            not _safe_reference(value)
            for value in (stream.source, stream.version, stream.reference)
            if value is not None
        ):
            raise PrepareError(
                "unsafe_manifest_provenance",
                "Use public, credential-free text for manifest provenance.",
            )
    return payload


def _paths(source_cache: Path, output: Path) -> tuple[Path, Path]:
    # Keep the destination name unresolved so an existing dangling symlink also
    # fails the existence check. Resolve its parent and the source for containment.
    source = source_cache.resolve()
    dest = output.parent.resolve() / output.name
    if source.is_relative_to(dest) or dest.is_relative_to(source):
        raise PrepareError("overlapping_paths", "Source cache and output must be separate trees.")
    roots = {Path.cwd(), repo_root() or Path.cwd()}
    for root in roots:
        shared = (root / "data" / "raw").resolve()
        if shared.is_relative_to(dest) or dest.is_relative_to(shared):
            raise PrepareError(
                "shared_cache_output", "Output must be separate from the shared raw cache."
            )
    if os.path.lexists(dest):
        raise PrepareError(
            "output_exists", "The output path already exists; choose a new directory."
        )
    if not source.is_dir():
        raise PrepareError("invalid_source_cache", "Source cache must be an existing directory.")
    if not dest.parent.is_dir():
        raise PrepareError("invalid_output", "The output must have an existing parent directory.")
    return source, dest


def _fetched_at(meta: dict[str, Any]) -> datetime:
    value = meta.get("downloaded_at")
    if not isinstance(value, str):
        raise ValueError("missing source acquisition time")
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("source acquisition time has no timezone")
    return stamp


def _requested_date(meta: dict[str, Any], key: str) -> date | None:
    value = meta.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("invalid source request date")
    return date.fromisoformat(value)


def _price_slice[FrameT: (pd.DataFrame, pd.Series)](data: FrameT, start: date, cut: date) -> FrameT:
    dates = local_session_dates(data.index)
    return data.loc[(dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(cut))]


def _stage_inputs(
    source: Path, dest: Path, report: dict[str, Any]
) -> tuple[list[Path], dict[str, dict[str, Any]]]:
    window = report["window"]
    cut = date.fromisoformat(window["cut_before"])
    start = date.fromisoformat(window["price_start"])
    files: list[Path] = []
    provenance: dict[str, dict[str, Any]] = {}
    for key in sorted(report["input_fingerprints"]):
        if not key.startswith("yahoo:"):
            continue
        symbol = key.removeprefix("yahoo:")
        path = cache_path(dest, "yahoo", symbol)
        fetched = read_bars(cache_path(source, "yahoo", symbol), cut_before=cut)
        frame, quality, downloaded_at = normalize_development_bars(fetched, symbol, start, cut)
        write_bars(
            path,
            frame,
            symbol,
            "yahoo",
            requested_start=_requested_date(fetched.meta, "requested_start"),
            requested_end=_requested_date(fetched.meta, "requested_end"),
            quality=quality,
            downloaded_at=downloaded_at,
            origin=fetched.meta.get("origin"),
            origin_detail=fetched.meta.get("origin_detail"),
            adjustments=fetched.meta.get("adjustments"),
        )
        files.append(path)
        series = {
            key: fetched.meta[key]
            for key in ("origin", "origin_detail", "adjustments")
            if fetched.meta.get(key) is not None
        }
        if series:
            provenance[symbol] = series

    if f"fred:{DTB3}" not in report["input_fingerprints"]:
        raise ValueError("source preflight did not verify FRED cash")
    rates, meta = read_rate(fred_cache_path(source), cut_before=cut)
    if (
        meta.get("source") != "fred"
        or meta.get("series") != DTB3
        or meta.get("units") != "percent, discount basis"
    ):
        raise ValueError("source rate identity changed")
    path = fred_cache_path(dest)
    write_rate(path, _price_slice(rates, start, cut), "fred", downloaded_at=_fetched_at(meta))
    files.append(path)
    return files, provenance


def _has_precut_bars(source: Path, symbol: str, start: date, cut: date) -> bool:
    try:
        frame = read_bars(cache_path(source, "yahoo", symbol), cut_before=cut).bars
        close = _price_slice(frame, start, cut)["close"].to_numpy(dtype=float)
    except (OSError, KeyError, ValueError, TypeError, NotImplementedError):
        return False
    return bool(((close > 0) & (close < float("inf"))).any())


def _omitted_symbols(
    universe: UniverseManifest, staged: set[str], source: Path, window: dict[str, Any]
) -> list[Issue]:
    """Name every declared symbol that preparation did not stage, with the reason."""
    start = date.fromisoformat(window["price_start"])
    cut = date.fromisoformat(window["cut_before"])
    owners: dict[str, set[str]] = {}
    for row in universe.yahoo_symbols.intervals:
        owners.setdefault(row.symbol, set()).add(row.security_id)
    omitted: list[Issue] = []
    for symbol in sorted(owners.keys() - staged):
        ids = ", ".join(sorted(owners[symbol]))
        if _has_precut_bars(source, symbol, start, cut):
            omitted.append(
                {
                    "code": "omitted_not_development_member",
                    "message": (
                        f"Symbol {symbol} ({ids}) has pre-holdout bars but its security is not a "
                        f"member in the development window, so it is not in the bundle."
                    ),
                    "symbol": symbol,
                }
            )
        else:
            omitted.append(
                {
                    "code": "omitted_no_precut_bars",
                    "message": (
                        f"Symbol {symbol} ({ids}) has no usable bars from {start} up to the "
                        f"holdout cut {cut} in the source cache, so it is not in the bundle."
                    ),
                    "symbol": symbol,
                }
            )
    return omitted


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _same_inputs(source: dict[str, Any], staged: dict[str, Any]) -> bool:
    return (
        staged["status"] == "passed"
        and source["prereg_sha256"] == staged["prereg_sha256"]
        and source["window"] == staged["window"]
        and source["universe"]["sha256"] == staged["universe"]["sha256"]
        and source["input_fingerprints"] == staged["input_fingerprints"]
    )


def _publish(stage: Path, output: Path) -> None:
    if os.name == "nt":
        # Windows rename already refuses all existing destinations.
        stage.rename(output)
        return

    import fcntl

    # Cooperating preparers share this short publication lock. Its descriptor
    # closes on a crash, without leaving a stale lock file in the data directory.
    fd = os.open(output.parent, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if os.path.lexists(output):
            raise FileExistsError
        stage.rename(output)
    finally:
        os.close(fd)


def prepare_phase2(
    universe_path: Path, source_cache: Path, output: Path, yahoo_reference: str
) -> dict[str, Any]:
    """Return a blocked or prepared report; publish only a verified bundle."""
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "blocked",
        "blockers": [],
        "diagnostics": [],
        "preflight": None,
        "limitations": list(_LIMITATIONS),
    }
    try:
        reference = yahoo_reference.strip()
        if not _safe_reference(reference):
            raise PrepareError(
                "invalid_reference", "Supply a credential-free Yahoo source reference."
            )
        source, dest = _paths(source_cache, output)
        payload = _manifest_payload(universe_path)
        universe_sha = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory(prefix=f".{dest.name}.stage-", dir=dest.parent) as folder:
            stage = Path(folder)
            manifest_path = stage / UNIVERSE_FILE
            manifest_path.write_bytes(payload)
            checked = run_preflight(manifest_path, source)
            report["preflight"] = checked
            report["diagnostics"] = checked["diagnostics"]
            if checked["status"] != "passed":
                report["blockers"] = checked["blockers"]
                return report
            if checked["universe"]["sha256"] != universe_sha:
                raise PrepareError(
                    "fingerprint_mismatch", "The checked manifest changed during preparation."
                )

            try:
                files, provenance = _stage_inputs(source, stage / RAW_DIR, checked)
            except (OSError, AttributeError, KeyError, ValueError, TypeError, NotImplementedError):
                raise PrepareError(
                    "staging_failed",
                    "Could not stage bounded inputs from the checked source cache.",
                ) from None
            staged = run_preflight(manifest_path, stage / RAW_DIR)
            if not _same_inputs(checked, staged):
                raise PrepareError(
                    "fingerprint_mismatch", "Staged preflight does not match the checked source."
                )
            preflight_path = stage / PREFLIGHT_FILE
            preflight_path.write_bytes(_json_bytes(staged))
            file_hashes = {
                path.relative_to(stage).as_posix(): _sha256_file(path)
                for path in sorted([manifest_path, preflight_path, *files])
            }
            if file_hashes[UNIVERSE_FILE] != universe_sha:
                raise PrepareError(
                    "fingerprint_mismatch", "The staged manifest changed during preparation."
                )
            omitted = _omitted_symbols(
                parse_manifest(payload),
                {
                    key.removeprefix("yahoo:")
                    for key in checked["input_fingerprints"]
                    if key.startswith("yahoo:")
                },
                source,
                checked["window"],
            )
            report["diagnostics"] = [*checked["diagnostics"], *omitted]
            identity = {
                "schema_version": 1,
                "yahoo_reference": reference,
                "prereg_sha256": checked["prereg_sha256"],
                "universe_sha256": universe_sha,
                "window": checked["window"],
                "input_fingerprints": checked["input_fingerprints"],
                "source_diagnostics": checked["diagnostics"],
                "series_provenance": dict(sorted(provenance.items())),
                "omitted_symbols": [
                    {"symbol": item["symbol"], "code": item["code"]} for item in omitted
                ],
                "files": file_hashes,
            }
            bundle_id = hashlib.sha256(_json_bytes(identity)).hexdigest()
            (stage / BUNDLE_FILE).write_bytes(
                _json_bytes({**identity, "bundle_id": bundle_id, "limitations": _LIMITATIONS})
            )
            try:
                _publish(stage, dest)
            except FileExistsError:
                raise PrepareError(
                    "output_exists", "The output path already exists; choose a new directory."
                ) from None
    except PrepareError as exc:
        report["blockers"].append({"code": exc.code, "message": str(exc)})
        return report
    except (OSError, RuntimeError):
        report["blockers"].append(
            {
                "code": "prepare_io_failed",
                "message": "Could not prepare or publish the local bundle.",
            }
        )
        return report

    report.update(status="prepared", bundle_id=bundle_id)
    return report
