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
    same_day: dict[str, bool] | None = None,
) -> pd.DataFrame:
    """Return features indexed by the target's session dates (``target.index``).

    ``target`` may contain sessions without a bar (``tradable`` False, NaN
    prices, see ``session_rows``): technical features are computed on the bars
    that exist and those sessions get NaN features (no forward fill).
    ``context`` maps alias -> bars. ``same_day`` maps alias -> whether that
    source's value dated t is final by the decision time on t
    (``trader.data.availability``); a source that is not is joined one session
    later. Missing aliases default to True. Only the requested ``columns`` are
    returned (all available features if None); unknown names raise a
    ``KeyError`` so a renamed or missing source fails loudly instead of silently
    changing meaning.
    """
    idx = pd.DatetimeIndex(target.index)
    if "tradable" in target.columns:
        native = target.loc[target["tradable"].to_numpy(dtype=bool)]
        parts = [technical_features(native).reindex(idx)]
    else:
        parts = [technical_features(target)]
    for alias, bars in context.items():
        feats = context_features(bars["close"], alias)
        same = True if same_day is None else same_day.get(alias, True)
        parts.append(align_to_calendar(feats, idx, max_ffill, same_day=same))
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
