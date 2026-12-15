"""Declared per-security overrides for assembling a Phase 2 bundle.

Every hand decision that changes what a bundle contains lives in one reviewed file
(``configs/phase2_overrides.yaml``), not in an ad-hoc script. Each entry carries a reason.

* ``adjustment_overrides``: rescale one symbol's *adjusted* OHLC before an event so the
  event-day adjusted return matches a reference (for example a spin-off a vendor
  adjusted twice). Raw prices, dividends, splits and volume are never touched, and
  the override is recorded in the cache metadata (``adjustments``).
* ``membership_exclusions``: membership stretches dropped because no usable prices exist.
* ``symbol_aliases`` / ``alias_rejections``: reviewed edits to the rename table (old ticker to the
  ticker Yahoo serves its history under).
* ``symbol_routes``: a reused ticker whose earlier stretch belongs to another security.
* ``dataset_series_ids``: the security id given to a private-dataset series whose label
  collides with a live Yahoo symbol.

This module only parses, validates and applies the declarations; it reads no market
data and has no network access.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from trader.data.prices import PRICE

Reason = Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=2048)]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
SCHEMA_VERSION = 1
DEFAULT_PATH = "configs/phase2_overrides.yaml"


class OverrideError(ValueError):
    """An override file is invalid, or an override does not fit the series it targets."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AdjustmentOverride(_Strict):
    """Scale the adjusted OHLC strictly before ``event`` by ``scale_before``."""

    symbol: Name
    event: date
    scale_before: float = Field(gt=0, allow_inf_nan=False)
    reason: Reason
    expected_event_return: float | None = Field(default=None, allow_inf_nan=False)
    tolerance: float = Field(default=0.0005, gt=0, lt=0.05)

    @model_validator(mode="after")
    def _has_effect(self) -> AdjustmentOverride:
        if self.scale_before == 1.0:
            raise ValueError("scale_before of 1.0 changes nothing")
        return self


class MembershipExclusion(_Strict):
    """Drop ``[start, end)`` from a group's membership (the group is its canonical ticker)."""

    group: Name
    start: date
    end: date
    reason: Reason

    @model_validator(mode="after")
    def _ordered(self) -> MembershipExclusion:
        if self.end <= self.start:
            raise ValueError("exclusion end must be after start")
        return self


class SymbolAlias(_Strict):
    symbol: Name
    successor: Name
    reason: Reason


class AliasRejection(_Strict):
    symbol: Name
    reason: Reason


class SymbolRoute(_Strict):
    """Membership of ``symbol`` before ``before`` belongs to the security group ``group``."""

    symbol: Name
    before: date
    group: Name
    reason: Reason


class DatasetSeriesId(_Strict):
    label: Name
    security_id: Name
    reason: Reason


class Overrides(_Strict):
    schema_version: Literal[1]
    adjustment_overrides: list[AdjustmentOverride] = []
    membership_exclusions: list[MembershipExclusion] = []
    symbol_aliases: list[SymbolAlias] = []
    alias_rejections: list[AliasRejection] = []
    symbol_routes: list[SymbolRoute] = []
    dataset_series_ids: list[DatasetSeriesId] = []

    @model_validator(mode="after")
    def _consistent(self) -> Overrides:
        def unique(name: str, keys: Iterable[object]) -> None:
            seen = list(keys)
            if len(seen) != len(set(seen)):
                raise ValueError(f"duplicate {name} entries")

        unique("adjustment_overrides", ((o.symbol, o.event) for o in self.adjustment_overrides))
        unique("symbol_aliases", (a.symbol for a in self.symbol_aliases))
        unique("alias_rejections", (a.symbol for a in self.alias_rejections))
        unique("symbol_routes", (r.symbol for r in self.symbol_routes))
        unique("dataset_series_ids", (d.label for d in self.dataset_series_ids))
        both = {a.symbol for a in self.symbol_aliases} & {a.symbol for a in self.alias_rejections}
        if both:
            raise ValueError(f"symbols both aliased and rejected: {sorted(both)}")
        by_group: dict[str, list[MembershipExclusion]] = {}
        for item in self.membership_exclusions:
            by_group.setdefault(item.group, []).append(item)
        for group, rows in by_group.items():
            rows.sort(key=lambda row: row.start)
            if any(a.end > b.start for a, b in zip(rows, rows[1:], strict=False)):
                raise ValueError(f"overlapping membership exclusions for {group}")
        return self


def parse_overrides(payload: bytes) -> Overrides:
    try:
        data = yaml.safe_load(payload)
    except yaml.YAMLError as exc:
        raise OverrideError("overrides file is not valid YAML") from exc
    if not isinstance(data, dict):
        raise OverrideError("overrides file must be a mapping")
    try:
        return Overrides.model_validate(data)
    except ValueError as exc:
        raise OverrideError(f"invalid overrides: {exc}") from exc


def load_overrides(path: Path) -> tuple[Overrides, str]:
    """Return the validated declarations and the SHA-256 of the file's bytes."""
    payload = Path(path).read_bytes()
    return parse_overrides(payload), hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------- adjustments


def _event_return(frame: pd.DataFrame, event: pd.Timestamp) -> float:
    close = frame["close"].astype(float)
    pos = int(pd.DatetimeIndex(frame.index).get_indexer(pd.DatetimeIndex([event]))[0])
    before = close.iloc[:pos].dropna()
    now = float(close.iloc[pos])
    if before.empty or not np.isfinite(now):
        raise OverrideError("no adjusted close on both sides of the event")
    return now / float(before.iloc[-1]) - 1.0


def apply_adjustment_override(
    frame: pd.DataFrame, override: AdjustmentOverride
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a rescaled copy of ``frame`` and the record to store in the cache metadata."""
    event = pd.Timestamp(override.event)
    index = pd.DatetimeIndex(frame.index)
    if event not in index:
        raise OverrideError(f"{override.symbol}: event {override.event} is not a bar in the series")
    if not (index < event).any():
        raise OverrideError(f"{override.symbol}: no bars before {override.event} to rescale")
    out = frame.copy()
    pre = index < event
    for column in PRICE:
        out.loc[pre, column] = out.loc[pre, column] * override.scale_before
    record: dict[str, Any] = {
        "kind": "scale_adjusted_before",
        "event": override.event.isoformat(),
        "scale_before": override.scale_before,
        "reason": override.reason,
        "event_return_before": _event_return(frame, event),
        "event_return_after": _event_return(out, event),
    }
    if override.expected_event_return is not None:
        gap = abs(record["event_return_after"] - override.expected_event_return)
        if gap > override.tolerance:
            raise OverrideError(
                f"{override.symbol}: event-day adjusted return {record['event_return_after']:+.4f} "
                f"is not within {override.tolerance} of the expected "
                f"{override.expected_event_return:+.4f}"
            )
        record["expected_event_return"] = override.expected_event_return
    return out, record


def apply_adjustment_overrides(
    frame: pd.DataFrame, symbol: str, overrides: Overrides
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply every override declared for ``symbol``, in event order; none leaves ``frame`` as is."""
    mine = sorted(
        (o for o in overrides.adjustment_overrides if o.symbol == symbol), key=lambda o: o.event
    )
    records: list[dict[str, Any]] = []
    for item in mine:
        frame, record = apply_adjustment_override(frame, item)
        records.append(record)
    return frame, records


# ---------------------------------------------------------------- membership and symbols


def exclude_membership(
    intervals: Iterable[tuple[date, date]], group: str, overrides: Overrides
) -> list[tuple[date, date]]:
    """Subtract the declared exclusions for ``group`` from ``[start, end)`` intervals."""
    rows = sorted(intervals)
    for item in overrides.membership_exclusions:
        if item.group != group:
            continue
        kept: list[tuple[date, date]] = []
        for start, end in rows:
            if end <= item.start or start >= item.end:
                kept.append((start, end))
                continue
            if start < item.start:
                kept.append((start, item.start))
            if end > item.end:
                kept.append((item.end, end))
        rows = kept
    return rows


def resolve_aliases(renames: Mapping[str, str], overrides: Overrides) -> dict[str, str]:
    """The reviewed rename table: the data's renames, plus declared aliases, minus rejections."""
    table = dict(renames)
    for alias in overrides.symbol_aliases:
        table[alias.symbol] = alias.successor
    for rejected in overrides.alias_rejections:
        table.pop(rejected.symbol, None)
    return table


def route_interval(
    symbol: str, start: date, end: date, default_group: str, overrides: Overrides
) -> list[tuple[str, date, date]]:
    """Split ``[start, end)`` of a reused ticker between security groups.

    Returns ``(group, start, end)`` pieces; without a declared route the whole interval goes
    to ``default_group``.
    """
    for route in overrides.symbol_routes:
        if route.symbol != symbol:
            continue
        if end <= route.before:
            return [(route.group, start, end)]
        if start >= route.before:
            return [(default_group, start, end)]
        return [(route.group, start, route.before), (default_group, route.before, end)]
    return [(default_group, start, end)]


def dataset_security_id(
    label: str, taken: Iterable[str], overrides: Overrides, *, suffix: str = "-DS"
) -> str:
    """Security id for a private-dataset series: the declared one, else ``label`` unless taken."""
    declared = {d.label: d.security_id for d in overrides.dataset_series_ids}
    taken_ids = set(taken)
    if label in declared:
        chosen = declared[label]
    else:
        chosen = label + suffix if label in taken_ids else label
    if chosen in taken_ids:
        raise OverrideError(f"security id {chosen} is already used by a live Yahoo symbol")
    return chosen


def declared_exclusion_covers(
    exclusions: Sequence[MembershipExclusion], group: str, start: date, end: date
) -> bool:
    """Whether ``[start, end)`` of ``group`` lies wholly inside one declared exclusion."""
    return any(x.group == group and x.start <= start and end <= x.end for x in exclusions)
