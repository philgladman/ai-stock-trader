"""Offline input coverage checks for the locked Phase 2 development window."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, NotRequired, TypedDict

import numpy as np
import pandas as pd

from trader.config import DEFAULT_CONTEXT, DEFAULT_FEATURES, DataConfig
from trader.data.availability import same_session
from trader.data.calendar import align_to_calendar, before_date, sessions
from trader.data.prices import has_raw, tradable_mask
from trader.data.quality import QualityReport, clean_bars
from trader.data.rates import DTB3, cash_returns, fred_cache_path, read_rate
from trader.data.snapshots import bars_hash
from trader.data.store import INTERVAL, ORIGINS, BarFile, cache_path, read_bars, validate_bars
from trader.data.universe import (
    Declaration,
    MembershipInterval,
    UniverseManifest,
    declaration_sha256,
    effective_end,
    group_intervals,
    load_manifest,
    overlaps,
)
from trader.features.cross_asset import context_features
from trader.prereg import Prereg, load_prereg
from trader.redact import redact_text

# A gap between two usable bars this long (calendar days, about two months) is reported.
MULTI_MONTH_GAP_DAYS = 60
# A rise of at least this ratio across a multi-month gap, with no split action and no
# adjustment, is reported as a suspected unadjusted reverse split (a vendor that dropped the
# split often also dropped the months around it). Other large jumps are the quality
# report's ``jump`` flag.
REVERSE_SPLIT_RATIO = 3.0
# Adjusted over raw one-session return: about 1.0 means no split adjustment was applied.
UNADJUSTED_TOLERANCE = 0.05
MAX_LISTED = 3


class Issue(TypedDict):
    code: str
    message: str
    security_id: NotRequired[str]
    symbol: NotRequired[str]


@dataclass
class Findings:
    blockers: list[Issue] = field(default_factory=list)
    diagnostics: list[Issue] = field(default_factory=list)

    def add(
        self,
        code: str,
        message: str,
        *,
        blocking: bool = True,
        security_id: str | None = None,
        symbol: str | None = None,
    ) -> None:
        finding: Issue = {"code": code, "message": message}
        if security_id is not None:
            finding["security_id"] = security_id
        if symbol is not None:
            finding["symbol"] = symbol
        (self.blockers if blocking else self.diagnostics).append(finding)


@dataclass(frozen=True)
class Window:
    start: date
    first_oos: date
    dev_end: date
    cut: date
    top_k: int
    rebalance_every: int
    min_history: int
    horizon: int
    price_dates: pd.DatetimeIndex
    oos_dates: pd.DatetimeIndex

    @classmethod
    def from_prereg(cls, pre: Prereg) -> Window:
        data = pre.raw["data"]
        start, last = (date.fromisoformat(str(value)) for value in data["window"])
        first = date.fromisoformat(str(data["first_oos_decision"]))
        latest = min(last, pre.holdout_start - timedelta(days=1))
        return cls(
            start,
            first,
            pre.dev_oos_end,
            pre.holdout_start,
            int(pre.raw["portfolio"]["top_k"]),
            int(pre.raw["portfolio"]["rebalance_every_sessions"]),
            int(pre.raw["eligibility"]["min_history_sessions"]),
            int(pre.raw["label"]["horizon_sessions"]),
            sessions(pd.Timestamp(start), pd.Timestamp(latest)),
            sessions(pd.Timestamp(first), pd.Timestamp(pre.dev_oos_end)),
        )

    def summary(self) -> dict[str, Any]:
        return {
            "price_start": self.start.isoformat(),
            "last_pre_holdout_session": _day(self.price_dates[-1]),
            "first_oos_decision": self.first_oos.isoformat(),
            "dev_oos_end": self.dev_end.isoformat(),
            "cut_before": self.cut.isoformat(),
            "price_sessions": len(self.price_dates),
            "dev_oos_sessions": len(self.oos_dates),
            "embargo_sessions": int((self.price_dates > pd.Timestamp(self.dev_end)).sum()),
            "label_horizon_sessions": self.horizon,
            "rebalance_every_sessions": self.rebalance_every,
            "top_k": self.top_k,
        }


def _day(value: pd.Timestamp) -> str:
    return value.date().isoformat()


def _date_summary(index: pd.DatetimeIndex) -> dict[str, Any]:
    return {
        "sessions": len(index),
        "first": _day(index[0]) if len(index) else None,
        "last": _day(index[-1]) if len(index) else None,
    }


def _fingerprint(frame: pd.DataFrame) -> str:
    schema_and_values = {
        "index": (frame.index.name, str(frame.index.dtype)),
        "columns": list(zip(frame.columns, map(str, frame.dtypes), strict=True)),
        "bars_hash": bars_hash(frame),
    }
    encoded = json.dumps(schema_and_values, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _stream_summary(declaration: Declaration) -> dict[str, Any]:
    return {
        "source": redact_text(declaration.source),
        "version": redact_text(declaration.version) if declaration.version is not None else None,
        "reference": redact_text(declaration.reference)
        if declaration.reference is not None
        else None,
        "coverage_start": declaration.coverage_start.isoformat(),
        "coverage_end": declaration.coverage_end.isoformat(),
        "sha256": declaration_sha256(declaration),
    }


def _validate_declaration(
    declaration: Declaration,
    intervals: list[MembershipInterval],
    stream: str,
    window: Window,
    findings: Findings,
) -> None:
    required_through = (
        window.price_dates[-1].date() if stream == "yahoo_symbols" else window.dev_end
    )
    if declaration.coverage_start > window.start or not (
        required_through < declaration.coverage_end <= window.cut
    ):
        findings.add(
            "declaration_coverage",
            f"{stream} must declare coverage from price start through {required_through}, "
            "without extending past the holdout cutoff.",
        )
    for security_id, rows in group_intervals(intervals).items():
        if any(
            row.start >= declaration.coverage_end
            or effective_end(row, declaration) > declaration.coverage_end
            for row in rows
        ):
            findings.add(
                "declaration_coverage",
                f"{stream} has intervals outside its declared end.",
                security_id=security_id,
            )
        if overlaps(rows, declaration):
            findings.add(
                "overlapping_intervals",
                f"{stream} contains overlapping intervals for this security.",
                security_id=security_id,
            )


def _validate_symbol_starts(manifest: UniverseManifest, window: Window, findings: Findings) -> None:
    """A symbol interval may start before its membership (warm-up history), never after.

    A symbol that starts after a membership interval began leaves the first sessions of that
    stretch without a price series, so it is rejected by name rather than as a missing mapping.
    """
    mapped = group_intervals(manifest.yahoo_symbols.intervals)
    first_day = pd.Timestamp(window.start)
    for security_id, rows in group_intervals(manifest.membership.intervals).items():
        symbols = mapped.get(security_id)
        if not symbols:
            continue
        for row in rows:
            start = max(
                pd.Timestamp(row.start), pd.Timestamp(manifest.membership.coverage_start), first_day
            )
            end = min(
                pd.Timestamp(effective_end(row, manifest.membership)),
                pd.Timestamp(window.dev_end) + pd.Timedelta(days=1),
            )
            if start >= end:
                continue
            if any(
                pd.Timestamp(item.start) <= start
                and start < pd.Timestamp(effective_end(item, manifest.yahoo_symbols))
                for item in symbols
            ):
                continue
            later = sorted(
                pd.Timestamp(item.start)
                for item in symbols
                if start < pd.Timestamp(item.start) < end
            )
            if later:
                findings.add(
                    "symbol_interval_starts_late",
                    f"A symbol interval starts {_day(later[0])}, after membership starts "
                    f"{_day(start)}. A symbol interval may start earlier than its membership "
                    "(to supply warm-up history) but never later.",
                    security_id=security_id,
                )


def _validate_cache_keys(
    manifest: UniverseManifest, context: set[str], cache_dir: Path, findings: Findings
) -> None:
    keys: dict[Path, set[tuple[str | None, str]]] = {}
    for row in manifest.yahoo_symbols.intervals:
        key = cache_path(cache_dir, "yahoo", row.symbol)
        keys.setdefault(key, set()).add((row.security_id, row.symbol))
    for symbol in context:
        keys.setdefault(cache_path(cache_dir, "yahoo", symbol), set()).add((None, symbol))
    for key, owners in sorted(keys.items()):
        if len(owners) > 1:
            aliases = ", ".join(
                sorted(f"{security_id or 'context'}={sym}" for security_id, sym in owners)
            )
            findings.add("cache_collision", f"{key.name} is ambiguous across {aliases}.")


def _active_on(
    interval: MembershipInterval, declaration: Declaration, index: pd.DatetimeIndex
) -> np.ndarray:
    start = pd.Timestamp(max(interval.start, declaration.coverage_start))
    end = pd.Timestamp(effective_end(interval, declaration))
    return (index >= start) & (index < end)


def _member_schedule(
    manifest: UniverseManifest, window: Window, findings: Findings
) -> dict[str, dict[str, np.ndarray]]:
    index = window.price_dates
    mapped = group_intervals(manifest.yahoo_symbols.intervals)
    any_member = np.zeros(len(index), dtype=bool)
    development = index <= pd.Timestamp(window.dev_end)
    required: dict[str, dict[str, np.ndarray]] = {}
    for security_id, rows in group_intervals(manifest.membership.intervals).items():
        active = np.zeros(len(index), dtype=bool)
        for row in rows:
            active |= _active_on(row, manifest.membership, index)
        active &= development
        if not active.any():
            continue
        any_member |= active
        has_symbol = np.zeros(len(index), dtype=bool)
        symbol_days: dict[str, np.ndarray] = {}
        for mapping in mapped.get(security_id, []):
            days = active & _active_on(mapping, manifest.yahoo_symbols, index)
            if days.any():
                has_symbol |= days
                symbol_days.setdefault(mapping.symbol, np.zeros(len(index), dtype=bool))
                symbol_days[mapping.symbol] |= days
        if (active & ~has_symbol).any():
            missing = index[active & ~has_symbol]
            findings.add(
                "missing_mapping",
                f"{len(missing)} active sessions lack a Yahoo symbol (first {_day(missing[0])}).",
                security_id=security_id,
            )
        required[security_id] = symbol_days
    unpopulated = index[(index <= pd.Timestamp(window.dev_end)) & ~any_member]
    if len(unpopulated):
        findings.add(
            "missing_membership",
            f"No member is declared on {len(unpopulated)} development sessions "
            f"(first {_day(unpopulated[0])}).",
        )
    return required


def normalize_development_bars(
    source: BarFile, symbol: str, start: date, cut: date
) -> tuple[pd.DataFrame, QualityReport, datetime]:
    """Validate the cache receipt and return the same bounded frame checked by preflight."""
    if not isinstance(source.meta, dict) or any(
        source.meta.get(key) != value
        for key, value in {"ticker": symbol, "source": "yahoo", "interval": INTERVAL}.items()
    ):
        raise ValueError("Yahoo cache identity or interval does not match")
    stamp = source.meta.get("downloaded_at")
    if not isinstance(stamp, str):
        raise ValueError("missing download timestamp")
    fetched_at = datetime.fromisoformat(stamp)
    if fetched_at.tzinfo is None:
        raise ValueError("invalid download timestamp")
    bounded = before_date(source.bars, cut)
    frame = validate_bars(bounded, symbol).loc[pd.Timestamp(start) :]
    as_of = min(pd.Timestamp(fetched_at), pd.Timestamp(cut, tz="America/New_York"))
    frame, quality = clean_bars(frame, symbol, as_of=as_of)
    return frame, quality, fetched_at


def _series_provenance(meta: dict[str, Any]) -> dict[str, Any]:
    """The origin and adjustment records of a cache file, or ValueError if malformed."""
    found: dict[str, Any] = {}
    origin = meta.get("origin")
    if origin is not None:
        if origin not in ORIGINS:
            raise ValueError("unknown series origin")
        found["origin"] = origin
    detail = meta.get("origin_detail")
    if detail is not None:
        if not isinstance(detail, str):
            raise ValueError("invalid origin detail")
        found["origin_detail"] = redact_text(detail)
    adjustments = meta.get("adjustments")
    if adjustments is not None:
        if not isinstance(adjustments, list) or not all(isinstance(a, dict) for a in adjustments):
            raise ValueError("invalid adjustment records")
        found["adjustments"] = adjustments
    return found


def _series_diagnostics(
    frame: pd.DataFrame,
    usable: np.ndarray,
    raw: bool,
    symbol: str,
    security_id: str | None,
    findings: Findings,
) -> None:
    """Report multi-month gaps and unadjusted reverse splits (diagnostics only)."""
    px = frame.loc[usable]
    if len(px) < 2:
        return
    index = px.index
    days = np.diff(index.to_numpy().astype("datetime64[D]")).astype(int)
    gaps = np.flatnonzero(days >= MULTI_MONTH_GAP_DAYS)
    if len(gaps):
        listed = "; ".join(
            f"{_day(index[i])} to {_day(index[i + 1])} ({int(days[i])} days)"
            for i in gaps[:MAX_LISTED]
        )
        findings.add(
            "multi_month_gap",
            f"Gaps of at least {MULTI_MONTH_GAP_DAYS} calendar days between usable bars "
            f"({len(gaps)}): {listed}.",
            blocking=False,
            security_id=security_id,
            symbol=symbol,
        )
    if not raw:
        return
    close = px["close"].to_numpy(dtype=float)
    traded = px["raw_close"].to_numpy(dtype=float)
    split = px["split"].to_numpy(dtype=float)[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_ratio = traded[1:] / traded[:-1]
        adjusted_over_raw = (close[1:] / close[:-1]) / raw_ratio
    recorded = (split > 0) & (split < 1) & (raw_ratio > 1) & (adjusted_over_raw > (1 + split) / 2)
    suspected = (
        (split == 1)
        & (days >= MULTI_MONTH_GAP_DAYS)
        & (raw_ratio >= REVERSE_SPLIT_RATIO)
        & (np.abs(adjusted_over_raw - 1) <= UNADJUSTED_TOLERANCE)
    )
    hits = np.flatnonzero(recorded | suspected)
    if len(hits):
        listed = "; ".join(
            f"{_day(index[i + 1])} (price x{raw_ratio[i]:.2f}, "
            f"{'split recorded but not applied to adjusted prices' if recorded[i] else 'no split recorded, after a gap'})"
            for i in hits[:MAX_LISTED]
        )
        findings.add(
            "unadjusted_reverse_split",
            f"Reverse splits missing from the adjusted prices ({len(hits)}): {listed}.",
            blocking=False,
            security_id=security_id,
            symbol=symbol,
        )


def _inspect_bars(
    symbol: str,
    cache_dir: Path,
    window: Window,
    findings: Findings,
    *,
    require_raw: bool,
    security_id: str | None = None,
    blocking: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]] | None:
    def issue(code: str, message: str, *, optional: bool = False) -> None:
        findings.add(
            code,
            message,
            symbol=symbol,
            security_id=security_id,
            blocking=blocking and not optional,
        )

    path = cache_path(cache_dir, "yahoo", symbol)
    try:
        source = read_bars(path, cut_before=window.cut)
        frame, quality, _ = normalize_development_bars(source, symbol, window.start, window.cut)
        raw = has_raw(frame)
        usable = tradable_mask(frame) if require_raw else _close_mask(frame)
        provenance = _series_provenance(source.meta)
    except FileNotFoundError:
        issue("missing_cache", "Yahoo cache file is absent.")
        return None
    except (OSError, KeyError, TypeError, ValueError, NotImplementedError):
        issue(
            "invalid_cache",
            "Yahoo cache data or its identity and download time could not be validated.",
        )
        return None
    if require_raw and not raw:
        issue("adjusted_only", "Yahoo cache has no raw execution prices and actions.")
        return None
    if require_raw:
        divs = frame["dividend"].to_numpy(dtype=float)
        splits = frame["split"].to_numpy(dtype=float)
        invalid = usable & (~np.isfinite(divs) | (divs < 0) | ~np.isfinite(splits) | (splits <= 0))
        if invalid.any():
            issue(
                "invalid_actions",
                f"{int(invalid.sum())} priced sessions have an unknown dividend or split.",
            )
            return None
    if not quality.clean:
        counts = {
            **{f"dropped_{name}": len(dates) for name, dates in quality.dropped.items()},
            **{name: len(dates) for name, dates in quality.flagged.items()},
        }
        issue(
            "bar_quality",
            "Bar quality findings: "
            + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
            + ".",
            optional=True,
        )
    if not usable.any():
        issue("invalid_cache", "No usable pre-holdout prices.")
        return None
    _series_diagnostics(frame, usable, raw, symbol, security_id, findings)
    return frame, usable, provenance


def _close_mask(frame: pd.DataFrame) -> np.ndarray:
    close = frame["close"].to_numpy(dtype=float)
    return np.isfinite(close) & (close > 0)


def _context_checks(
    symbol: str,
    frame: pd.DataFrame,
    price_days: np.ndarray,
    benchmarks: set[str],
    window: Window,
    findings: Findings,
) -> dict[str, Any]:
    detail: dict[str, Any] = {}
    index = window.price_dates
    if symbol in benchmarks:
        bench_gaps = window.oos_dates[~price_days[index.get_indexer(window.oos_dates)]]
        detail["benchmark_gaps"] = _date_summary(bench_gaps)
        if len(bench_gaps.intersection(window.oos_dates[[0, -1]])):
            findings.add(
                "context_coverage",
                "Benchmark requires priced development OOS boundaries.",
                symbol=symbol,
                blocking=symbol == "SPY",
            )
        interior = bench_gaps.difference(window.oos_dates[[0, -1]])
        if len(interior):
            findings.add(
                "context_interior_gaps",
                f"{len(interior)} interior benchmark sessions lack a fill price.",
                symbol=symbol,
                blocking=False,
            )
    for alias, ticker in DEFAULT_CONTEXT.items():
        if symbol != ticker:
            continue
        closes = frame.loc[frame.index.isin(index) & _close_mask(frame), "close"]
        columns = [name for name in DEFAULT_FEATURES if name.startswith(f"{alias}_")]
        gaps = window.oos_dates
        if not closes.empty:
            aligned = align_to_calendar(
                context_features(closes, alias)[columns],
                index,
                max_ffill=DataConfig().max_ffill_days,
                same_day=same_session(symbol),
            ).reindex(window.oos_dates)
            ready = np.isfinite(aligned.to_numpy(dtype=float)).all(axis=1)
            gaps = window.oos_dates[~ready]
        detail["decision_context_gaps"] = _date_summary(gaps)
        if len(gaps):
            findings.add(
                "context_coverage",
                f"Required as-of context is unavailable on {len(gaps)} development decisions "
                f"(first {_day(gaps[0])}).",
                symbol=symbol,
            )
    return detail


def _inspect_cash(
    cache_dir: Path, window: Window, findings: Findings
) -> tuple[dict[str, Any], dict[str, str]]:
    try:
        observations, meta = read_rate(fred_cache_path(cache_dir), cut_before=window.cut)
        if (
            meta.get("series") != DTB3
            or meta.get("source") != "fred"
            or meta.get("units") != "percent, discount basis"
        ):
            raise ValueError("DTB3 identity mismatch")
        observations = before_date(observations, window.cut).loc[pd.Timestamp(window.start) :]
        if not observations.index.is_unique or not observations.index.is_monotonic_increasing:
            raise ValueError("invalid DTB3 observation index")
        accrual = cash_returns(observations, window.oos_dates)
    except (OSError, AttributeError, KeyError, TypeError, ValueError, NotImplementedError):
        findings.add("cash_coverage", "A genuine FRED DTB3 cache must cover development accrual.")
        return {"available": False, "source": "fred:DTB3"}, {}
    return {
        "available": True,
        "source": "fred:DTB3",
        "accrual": _date_summary(window.oos_dates),
    }, {
        "fred:DTB3": _fingerprint(observations.to_frame()),
        "cash:DTB3": _fingerprint(accrual.to_frame()),
    }


def _member_gaps(
    security_id: str,
    symbol: str,
    index: pd.DatetimeIndex,
    active: np.ndarray,
    priced: np.ndarray,
    findings: Findings,
) -> None:
    present = index[active & priced]
    if not len(present):
        findings.add(
            "missing_member_prices",
            "No usable prices in the active membership interval.",
            security_id=security_id,
            symbol=symbol,
        )
        return
    for code, gap in (
        ("late_member_prices", index < present[0]),
        ("member_interior_gaps", (index >= present[0]) & (index <= present[-1])),
        ("ended_member_prices", index > present[-1]),
    ):
        missing = index[active & gap & ~priced]
        if len(missing):
            findings.add(
                code,
                f"{len(missing)} active sessions lack a price (first {_day(missing[0])}).",
                blocking=False,
                security_id=security_id,
                symbol=symbol,
            )


def _rank_coverage(
    required: dict[str, dict[str, np.ndarray]],
    priced: dict[str, np.ndarray],
    universe: UniverseManifest,
    window: Window,
    findings: Findings,
) -> dict[str, Any]:
    index = window.price_dates
    rebalances = window.oos_dates[:: window.rebalance_every]
    rebalance_idx = index.get_indexer(rebalances)
    upper_bound = np.zeros(len(rebalances), dtype=int)
    mappings = group_intervals(universe.yahoo_symbols.intervals)
    development = (index >= pd.Timestamp(window.first_oos)) & (
        index <= pd.Timestamp(window.dev_end)
    )
    for security_id, symbol_days in required.items():
        executable = np.zeros(len(index), dtype=bool)
        active_oos = np.zeros(len(index), dtype=bool)
        for symbol, active in sorted(symbol_days.items()):
            active_oos |= active & development
            if symbol not in priced:
                continue
            available = priced[symbol]
            _member_gaps(security_id, symbol, index, active, available, findings)
            executable |= active & available
        upper_bound += executable[rebalance_idx]
        if active_oos.any():
            active_dates = np.flatnonzero(active_oos)
            first, last = int(active_dates[0]), int(active_dates[-1])
            history = np.zeros(len(index), dtype=bool)
            for row in mappings[security_id]:
                if row.symbol in priced:
                    history |= priced[row.symbol] & _active_on(row, universe.yahoo_symbols, index)
            known = int(history[:first].sum())
            if known < window.min_history:
                findings.add(
                    "late_warmup",
                    f"Only {known} mapped priced sessions before first active OOS session "
                    f"{_day(index[first])}; the registered history minimum is {window.min_history}.",
                    blocking=False,
                    security_id=security_id,
                )
            after_decision = slice(last + 1, last + window.horizon + 2)
            late = index[after_decision][~history[after_decision]]
            if len(late):
                findings.add(
                    "label_tail_gaps",
                    f"{len(late)} mapped sessions lack usable prices after the last active "
                    f"OOS decision (first {_day(late[0])}).",
                    blocking=False,
                    security_id=security_id,
                )
    below = rebalances[upper_bound < window.top_k]
    if len(below):
        findings.add(
            "insufficient_rank_candidates",
            f"Fewer than {window.top_k} mapped members have usable prices on "
            f"{len(below)} rebalance dates (first {_day(below[0])}).",
        )
    return {
        "decision_dates": _date_summary(rebalances),
        "minimum_mapped_executable": int(upper_bound.min()) if len(upper_bound) else None,
        "dates_below_top_k": _date_summary(below),
    }


def _coverage(
    universe: UniverseManifest,
    cache_dir: Path,
    window: Window,
    pre: Prereg,
    findings: Findings,
    report: dict[str, Any],
) -> None:
    mandatory_context = set(DEFAULT_CONTEXT.values())
    benchmarks = set(pre.raw["report_only"]["benchmarks"])
    optional_context = benchmarks - mandatory_context
    _validate_declaration(
        universe.membership, universe.membership.intervals, "membership", window, findings
    )
    _validate_declaration(
        universe.yahoo_symbols,
        list(universe.yahoo_symbols.intervals),
        "yahoo_symbols",
        window,
        findings,
    )
    _validate_cache_keys(universe, mandatory_context | optional_context, cache_dir, findings)
    _validate_symbol_starts(universe, window, findings)
    if findings.blockers:
        return
    required = _member_schedule(universe, window, findings)
    if findings.blockers:
        return
    member_symbols = {symbol for mappings in required.values() for symbol in mappings}
    owners = {
        row.symbol: row.security_id
        for row in universe.yahoo_symbols.intervals
        if row.security_id in required
        and _active_on(row, universe.yahoo_symbols, window.price_dates).any()
    }
    report["universe"]["required_symbols"] = sorted(member_symbols)
    report["universe"]["member_security_count"] = len(required)
    report["universe"]["supporting_symbols"] = sorted(owners.keys() - member_symbols)
    priced: dict[str, np.ndarray] = {}
    symbol_checks: dict[str, Any] = {}
    fingerprints: dict[str, str] = report["input_fingerprints"]
    for symbol in sorted(owners.keys() | mandatory_context | optional_context):
        blocking = symbol in member_symbols or symbol in mandatory_context
        inspection = _inspect_bars(
            symbol,
            cache_dir,
            window,
            findings,
            require_raw=symbol != "^VIX",
            security_id=owners.get(symbol),
            blocking=blocking,
        )
        if inspection is None:
            symbol_checks[symbol] = {"available": False}
            continue
        frame, usable, provenance = inspection
        dates = window.price_dates.intersection(pd.DatetimeIndex(frame.index[usable]))
        priced[symbol] = window.price_dates.isin(dates)
        fingerprints[f"yahoo:{symbol}"] = _fingerprint(frame)
        symbol_checks[symbol] = {
            "available": True,
            "prices": _date_summary(dates),
            **provenance,
        }
        if symbol in mandatory_context or symbol in optional_context:
            symbol_checks[symbol].update(
                _context_checks(symbol, frame, priced[symbol], benchmarks, window, findings)
            )
    cash, cash_hashes = _inspect_cash(cache_dir, window, findings)
    fingerprints.update(cash_hashes)
    report["coverage"] = {
        "symbols": symbol_checks,
        "rank": _rank_coverage(required, priced, universe, window, findings),
        "cash": cash,
    }


def run_preflight(universe_path: Path, cache_dir: Path) -> dict[str, Any]:
    """Report local coverage without a download, snapshot, model fit, or trial."""
    pre = load_prereg()
    window = Window.from_prereg(pre)
    findings = Findings()
    report: dict[str, Any] = {
        "schema_version": 1,
        "prereg_sha256": pre.sha256,
        "window": window.summary(),
        "universe": None,
        "coverage": {},
        "input_fingerprints": {},
        "blockers": findings.blockers,
        "diagnostics": findings.diagnostics,
        "limitations": [
            "Declared provenance and local rows do not certify point-in-time membership or historical vendor vintages.",
            "The rank count is an upper bound from mapped members with usable prices, not an eligibility or label check.",
            "A pass covers these local checks only; it does not freeze a candidate or confirm a strategy.",
        ],
    }
    try:
        universe, manifest_hash = load_manifest(universe_path)
    except OSError:
        findings.add("invalid_manifest", "Universe manifest could not be read.")
    except ValueError:
        findings.add(
            "invalid_manifest", "Universe manifest does not match the version 1 JSON contract."
        )
    else:
        report["universe"] = {
            "sha256": manifest_hash,
            "membership": _stream_summary(universe.membership),
            "yahoo_symbols": _stream_summary(universe.yahoo_symbols),
        }
        _coverage(universe, cache_dir, window, pre, findings, report)
    report["status"] = "blocked" if findings.blockers else "passed"
    return report
