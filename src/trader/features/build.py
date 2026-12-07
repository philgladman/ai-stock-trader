"""Assemble the feature matrix for one target ticker."""

from __future__ import annotations

import pandas as pd

from trader.data.calendar import align_to_calendar
from trader.features.cross_asset import CONTEXT_SUFFIXES, context_features
from trader.features.technical import technical_features


def available_features(context_aliases: list[str]) -> list[str]:
    import numpy as np

    idx = pd.bdate_range("2000-01-03", periods=3)
    dummy = pd.DataFrame(
        {k: np.ones(3) for k in ("open", "high", "low", "close", "volume")}, index=idx
    )
    names = list(technical_features(dummy).columns)
    names += [f"{a}_{s}" for a in context_aliases for s in CONTEXT_SUFFIXES]
    return names


def build_features(
    target: pd.DataFrame,
    context: dict[str, pd.DataFrame],
    columns: list[str] | None = None,
    max_ffill: int = 5,
) -> pd.DataFrame:
    """Return features indexed by the target's session dates (``target.index``).

    ``context`` maps alias -> bars. Only the requested ``columns`` are returned
    (all available features if None); unknown names raise a ``KeyError`` so a
    renamed or missing source fails loudly instead of silently changing meaning.
    """
    parts = [technical_features(target)]
    for alias, bars in context.items():
        feats = context_features(bars["close"], alias)
        parts.append(align_to_calendar(feats, pd.DatetimeIndex(target.index), max_ffill))
    full = pd.concat(parts, axis=1)
    if columns is None:
        return full
    unknown = [c for c in columns if c not in full.columns]
    if unknown:
        raise KeyError(f"unknown feature columns {unknown}; check features.context aliases")
    return full[columns]


def required_context(columns: list[str], context: dict[str, str]) -> dict[str, str]:
    """Subset of ``context`` (alias -> ticker) actually needed by ``columns``."""
    return {a: t for a, t in context.items() if any(c.startswith(f"{a}_") for c in columns)}
