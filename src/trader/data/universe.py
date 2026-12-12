"""Versioned local declarations of membership and historical Yahoo symbols."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

SecurityID = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")]
YahooSymbol = Annotated[str, StringConstraints(pattern=r"^[A-Z^][A-Z0-9.^=-]{0,31}$")]
SourceText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2048)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MembershipInterval(_Strict):
    security_id: SecurityID
    start: date
    end: date | None

    @model_validator(mode="after")
    def validate_interval(self) -> MembershipInterval:
        if self.end is not None and self.end <= self.start:
            raise ValueError("interval end must be after start")
        return self


class SymbolInterval(MembershipInterval):
    symbol: YahooSymbol


class Declaration(_Strict):
    source: SourceText
    version: SourceText | None = None
    reference: SourceText | None = None
    coverage_start: date
    coverage_end: date

    @model_validator(mode="after")
    def validate_coverage(self) -> Declaration:
        if self.version is None and self.reference is None:
            raise ValueError("provenance needs a version or stable reference")
        if self.coverage_end <= self.coverage_start:
            raise ValueError("coverage end must be after start")
        return self


class Membership(Declaration):
    intervals: list[MembershipInterval]


class YahooSymbols(Declaration):
    intervals: list[SymbolInterval]


class UniverseManifest(_Strict):
    schema_version: Literal[1]
    membership: Membership
    yahoo_symbols: YahooSymbols


def _unique_keys(fields: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(fields)
    if len(obj) != len(fields):
        raise ValueError("duplicate universe manifest keys")
    return obj


def load_manifest(path: Path) -> tuple[UniverseManifest, str]:
    payload = path.read_bytes()
    return parse_manifest(payload), hashlib.sha256(payload).hexdigest()


def parse_manifest(payload: bytes) -> UniverseManifest:
    # Detect ambiguous duplicate declarations before typed JSON parsing.
    data = json.loads(payload, object_pairs_hook=_unique_keys)
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int:
        raise ValueError("manifest schema_version must be an integer")
    return UniverseManifest.model_validate_json(payload, strict=True)


def declaration_sha256(declaration: Declaration) -> str:
    """Hash the declared stream, including its provenance and interval payload."""
    body = declaration.model_dump(mode="json", serialize_as_any=True)
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def effective_end(interval: MembershipInterval, declaration: Declaration) -> date:
    return interval.end if interval.end is not None else declaration.coverage_end


def group_intervals[IntervalT: MembershipInterval](
    intervals: Iterable[IntervalT],
) -> dict[str, list[IntervalT]]:
    grouped: dict[str, list[IntervalT]] = {}
    for interval in intervals:
        grouped.setdefault(interval.security_id, []).append(interval)
    return {
        security_id: sorted(records, key=lambda row: row.start)
        for security_id, records in sorted(grouped.items())
    }


def overlaps(intervals: Sequence[MembershipInterval], declaration: Declaration) -> bool:
    return any(
        earlier.start == later.start or effective_end(earlier, declaration) > later.start
        for earlier, later in zip(intervals, intervals[1:], strict=False)
    )
