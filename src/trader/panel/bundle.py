"""Load a verified ``trader prepare-phase2`` bundle as one session panel.

Every file listed in ``bundle.json`` is checked against its SHA-256 and the bundle id
is recomputed before anything is used. Reads are bounded before the holdout start
(``cut``) and re-checked after loading. Each security's prices are stitched from its
effective-dated Yahoo symbols onto the NYSE session grid; a session outside every
mapped interval, or without a bar, is a NaN row with ``tradable`` False (never
forward-filled). Context series (SPY, ^VIX, RSP when present) and FRED DTB3 are read
from the same bundle.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trader.data.calendar import before_date, sessions
from trader.data.prices import RAW_COLUMNS, tradable_mask
from trader.data.rates import DTB3, fred_cache_path, read_rate
from trader.data.store import BAR_COLUMNS, cache_path, read_bars, validate_bars
from trader.data.universe import (
    MembershipInterval,
    UniverseManifest,
    effective_end,
    group_intervals,
    parse_manifest,
)
from trader.panel.spec import Phase2Spec
from trader.prepare import BUNDLE_FILE, RAW_DIR, UNIVERSE_FILE, _json_bytes

PANEL_COLUMNS = [*BAR_COLUMNS, *RAW_COLUMNS]


class BundleError(ValueError):
    """The prepared bundle is missing, altered or inconsistent with the spec."""


@dataclass
class PanelData:
    sessions: pd.DatetimeIndex  # every pre-holdout NYSE session from window start
    bars: dict[str, pd.DataFrame]  # security_id -> stitched frame on ``sessions``
    member: pd.DataFrame  # sessions x security_id, point-in-time membership
    context: dict[str, pd.DataFrame]  # Yahoo symbol -> bars (SPY, ^VIX, RSP if present)
    rate: pd.Series  # DTB3, percent, discount basis
    bundle_id: str | None = None
    diagnostics: list[dict[str, Any]] = field(default_factory=list)

    @property
    def securities(self) -> list[str]:
        return [str(c) for c in self.member.columns]


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_bundle(path: Path, spec: Phase2Spec) -> dict[str, Any]:
    """Check file hashes, the bundle id and the window; return ``bundle.json``."""
    try:
        bundle: dict[str, Any] = json.loads((path / BUNDLE_FILE).read_text())
    except (OSError, ValueError):
        raise BundleError("bundle.json is missing or invalid") from None
    files = bundle.get("files")
    if not isinstance(files, dict) or UNIVERSE_FILE not in files:
        raise BundleError("bundle.json lists no files")
    for relative, digest in sorted(files.items()):
        target = (path / relative).resolve()
        if not target.is_relative_to(path.resolve()) or not target.is_file():
            raise BundleError(f"bundle file {relative} is missing")
        if _sha256(target) != digest:
            raise BundleError(f"bundle file {relative} does not match its checksum")
    identity = {k: v for k, v in bundle.items() if k not in ("bundle_id", "limitations")}
    if hashlib.sha256(_json_bytes(identity)).hexdigest() != bundle.get("bundle_id"):
        raise BundleError("bundle id does not match its contents")
    window = bundle.get("window") or {}
    expected = {
        "cut_before": spec.cut.isoformat(),
        "first_oos_decision": spec.first_oos.isoformat(),
        "dev_oos_end": spec.dev_oos_end.isoformat(),
        "price_start": spec.window_start.isoformat(),
    }
    for key, value in expected.items():
        if window.get(key) != value:
            raise BundleError(f"bundle window {key}={window.get(key)!r}, spec needs {value!r}")
    return bundle


def _active(rows: list[MembershipInterval], end: date, index: pd.DatetimeIndex) -> np.ndarray:
    mask = np.zeros(len(index), dtype=bool)
    for row in rows:
        stop = row.end if row.end is not None else end
        mask |= (index >= pd.Timestamp(row.start)) & (index < pd.Timestamp(stop))
    return mask


def _read_symbol(raw: Path, symbol: str, spec: Phase2Spec) -> pd.DataFrame | None:
    path = cache_path(raw, "yahoo", symbol)
    if not path.is_file():
        return None
    frame = read_bars(path, cut_before=spec.cut).bars
    return validate_bars(before_date(frame, spec.cut), symbol)


def stitch(
    manifest: UniverseManifest, frames: dict[str, pd.DataFrame], grid: pd.DatetimeIndex
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Per-security frames on ``grid`` from effective-dated symbols, plus membership."""
    symbols = group_intervals(manifest.yahoo_symbols.intervals)
    members = group_intervals(manifest.membership.intervals)
    bars: dict[str, pd.DataFrame] = {}
    member: dict[str, np.ndarray] = {}
    for security_id, rows in members.items():
        values = np.full((len(grid), len(PANEL_COLUMNS)), np.nan)
        for mapping in symbols.get(security_id, []):
            source = frames.get(mapping.symbol)
            if source is None:
                continue
            end = effective_end(mapping, manifest.yahoo_symbols)
            days = (grid >= pd.Timestamp(mapping.start)) & (grid < pd.Timestamp(end))
            aligned = source.reindex(columns=PANEL_COLUMNS).reindex(grid)
            values[days] = aligned.to_numpy(dtype=float)[days]
        out = pd.DataFrame(values, index=grid, columns=PANEL_COLUMNS)
        out["dividend"] = out["dividend"].fillna(0.0)
        out["split"] = out["split"].fillna(1.0)
        out.index.name = "date"
        out["tradable"] = tradable_mask(out)
        bars[security_id] = out
        member[security_id] = _active(list(rows), manifest.membership.coverage_end, grid)
    return bars, pd.DataFrame(member, index=grid)


def load_bundle(path: Path, spec: Phase2Spec | None = None) -> PanelData:
    """Verified, bounded panel inputs from a prepared Phase 2 bundle."""
    spec = spec or Phase2Spec.from_prereg()
    path = Path(path)
    bundle = verify_bundle(path, spec)
    manifest = parse_manifest((path / UNIVERSE_FILE).read_bytes())
    raw = path / RAW_DIR
    grid = sessions(
        pd.Timestamp(spec.window_start), pd.Timestamp(spec.cut - timedelta(days=1)), spec.calendar
    )
    diagnostics: list[dict[str, Any]] = []
    frames: dict[str, pd.DataFrame] = {}
    for symbol in sorted({row.symbol for row in manifest.yahoo_symbols.intervals}):
        frame = _read_symbol(raw, symbol, spec)
        if frame is None:
            diagnostics.append({"code": "symbol_not_in_bundle", "symbol": symbol})
        else:
            frames[symbol] = frame
    bars, member = stitch(manifest, frames, grid)
    required = {*spec.context_map.values(), "SPY"}
    context: dict[str, pd.DataFrame] = {}
    for symbol in sorted({*required, *spec.benchmarks}):
        frame = _read_symbol(raw, symbol, spec)
        if frame is not None:
            context[symbol] = frame
        elif symbol in required:
            raise BundleError(f"required context series {symbol} is not in the bundle")
        else:
            diagnostics.append({"code": "optional_benchmark_missing", "symbol": symbol})
    rate, meta = read_rate(fred_cache_path(raw), cut_before=spec.cut)
    if meta.get("series") != DTB3 or meta.get("source") != "fred":
        raise BundleError("the bundle's cash series is not FRED DTB3")
    data = PanelData(
        grid,
        bars,
        member,
        context,
        before_date(rate, spec.cut),
        str(bundle["bundle_id"]),
        diagnostics,
    )
    assert_before_cut(data, spec)
    return data


def assert_before_cut(data: PanelData, spec: Phase2Spec) -> None:
    """Refuse any panel input dated on or after the holdout start."""
    cut = pd.Timestamp(spec.cut)
    frames: list[pd.DataFrame | pd.Series] = [
        *data.bars.values(),
        *data.context.values(),
        data.rate,
        data.member,
    ]
    for frame in frames:
        if len(frame) and pd.DatetimeIndex(frame.index).max() >= cut:
            raise BundleError("panel input reaches the holdout start")
