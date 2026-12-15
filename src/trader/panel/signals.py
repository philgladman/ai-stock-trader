"""Causal panel features, the rank label, eligibility, annual refits and selection.

Rows are (decision session, security). A decision at the close of session t fills at
the open of t+1 and the label is the open(t+1) to open(t+1+horizon) return, carried to
the next bar when the exit session has none (``trader.labels``), ranked across the
eligible members of that date: ``(rank - 0.5) / n``, uniform on (0, 1). The 14
stock-level features are ranked the same way per date; the 4 market-level ones are
used raw.

Eligibility on decision date t (locked ``eligibility``): a point-in-time member, a bar
on t, at least ``min_history`` bars up to t, raw close >= ``min_price``, and a 60-bar
median dollar volume of the dollars actually traded (see
:func:`median_traded_dollar_volume`) >= ``min_dollar_volume``. Everything uses bars dated
t or earlier.

Refits are annual and expanding: the model for every rebalance in calendar year Y is
fitted at the first rebalance p of Y on rows dated before ``p - embargo`` whose label
ends (exit open) before p. No row whose label touches a price after the decision is
ever a training row (purge + embargo, as in ``trader.cv``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from trader.config import LabelConfig
from trader.data.availability import same_session
from trader.data.prices import later_split_factor
from trader.features.build import build_features
from trader.labels import forward_return, label_ends
from trader.panel.bundle import PanelData
from trader.panel.spec import Phase2Spec

log = logging.getLogger(__name__)

LABEL = "label_rank"


@dataclass
class Panel:
    """Long (date, security_id) frame of eligible rows plus the session grid."""

    sessions: pd.DatetimeIndex
    rows: pd.DataFrame  # MultiIndex (date, security_id); features, label, pos, label_end
    tradable: pd.DataFrame  # sessions x security_id

    def on(self, pos: int) -> pd.DataFrame:
        date = self.sessions[pos]
        if date not in self.rows.index.get_level_values(0):
            return self.rows.iloc[0:0].droplevel(0)
        return pd.DataFrame(self.rows.xs(date, level=0))


@dataclass(frozen=True)
class Rebalance:
    decision_pos: int
    exec_pos: int
    names: tuple[str, ...]  # selected, in rank order, all tradable on exec_pos
    pool: tuple[str, ...] = ()  # eligible names scored on the decision date
    replaced: tuple[str, ...] = ()  # ranked above a selected name but no bar on exec_pos


@dataclass
class Signals:
    scores: dict[int, pd.Series]  # decision position -> score per eligible security
    refits: list[dict[str, Any]] = field(default_factory=list)


def make_ranker(random_state: int = 42) -> Pipeline:
    """The locked candidate: HistGradientBoostingRegressor with repo defaults (no tuning)."""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", HistGradientBoostingRegressor(random_state=random_state)),
        ]
    )


def _uniform_rank(frame: pd.DataFrame | pd.Series, by: Any) -> Any:
    grouped = frame.groupby(level=by)
    return (grouped.rank(method="average") - 0.5) / grouped.transform("count")


def median_traded_dollar_volume(bars: pd.DataFrame, trad: np.ndarray, window: int) -> np.ndarray:
    """Rolling median, over the last ``window`` bars with a price, of dollars actually traded.

    Dollars traded on a day are the raw (unadjusted) close times the shares that really
    changed hands. The cache's volume is split-adjusted (a 4-for-1 split multiplies every
    earlier day's volume by 4, as for Yahoo's ``Volume``) while ``raw_close`` is the price
    that traded, so the real share count is the cached volume divided by the product of
    the split ratios after that day. Dividend-adjusted prices are deliberately not used:
    they understate older dollars by every dividend paid since, which matters for names
    with large special dividends or spin-offs. The result is aligned to ``bars.index``
    (NaN until ``window`` priced bars exist).
    """
    shares = bars["volume"].to_numpy(dtype=float) / later_split_factor(bars["split"]).to_numpy()
    dollars = pd.Series(bars["raw_close"].to_numpy(dtype=float) * shares, index=bars.index)
    median = dollars[trad].rolling(window).median()
    return median.reindex(bars.index).to_numpy(dtype=float)


def security_rows(
    security_id: str, bars: pd.DataFrame, member: np.ndarray, data: PanelData, spec: Phase2Spec
) -> pd.DataFrame:
    """Features, raw label and eligibility for one security on the session grid."""
    trad = bars["tradable"].to_numpy(dtype=bool)
    context = {alias: data.context[t] for alias, t in spec.context}
    same_day = {alias: same_session(t) for alias, t in spec.context}
    X = build_features(bars, context, list(spec.features), spec.max_ffill, same_day)
    fwd = np.array(forward_return(bars["open"], spec.horizon, trad), dtype=float)
    fwd[~trad] = np.nan
    ends = label_ends(bars, LabelConfig(horizon=spec.horizon))
    med_dv = median_traded_dollar_volume(bars, trad, spec.dollar_volume_window)
    history = np.cumsum(trad)
    price = bars["raw_close"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        eligible = (
            member
            & trad
            & (history >= spec.min_history)
            & (price >= spec.min_price)
            & (med_dv >= spec.min_dollar_volume)
        )
    out = X.copy()
    out["fwd_return"] = fwd
    out["label_end"] = ends
    out["pos"] = np.arange(len(bars))
    out["eligible"] = eligible
    out["security_id"] = security_id
    return out


def build_panel(data: PanelData, spec: Phase2Spec) -> Panel:
    """Eligible rows with ranked features and the cross-sectional rank label."""
    parts = []
    for sid in data.securities:
        member = data.member[sid].to_numpy(dtype=bool)
        if not member.any():
            continue
        frame = security_rows(sid, data.bars[sid], member, data, spec)
        parts.append(frame.loc[frame["eligible"].to_numpy(dtype=bool)])
    tradable = pd.DataFrame(
        {sid: data.bars[sid]["tradable"].to_numpy(dtype=bool) for sid in data.securities},
        index=data.sessions,
    )
    if not parts:
        raise ValueError("no eligible panel rows")
    rows = pd.concat(parts)
    rows.index.name = "date"
    rows = rows.set_index("security_id", append=True).sort_index()
    stock = spec.stock_features
    rows[stock] = _uniform_rank(rows[stock], "date")
    rows[LABEL] = _uniform_rank(rows["fwd_return"], "date")
    return Panel(data.sessions, rows.drop(columns="eligible"), tradable)


def rebalance_positions(sessions: pd.DatetimeIndex, spec: Phase2Spec) -> list[int]:
    """Decision positions every ``rebalance_every`` sessions from ``first_oos`` to dev end."""
    first = int(sessions.searchsorted(pd.Timestamp(spec.first_oos)))
    last = int(sessions.searchsorted(pd.Timestamp(spec.dev_oos_end), side="right")) - 1
    if first >= len(sessions) or last < first:
        raise ValueError("no development decision sessions in the panel")
    decisions = list(range(first, last + 1, spec.rebalance_every))
    if decisions[-1] + 1 + spec.horizon > len(sessions) - 1:
        raise ValueError("the last holding period runs past the pre-holdout sessions")
    return decisions


def training_mask(rows: pd.DataFrame, refit_pos: int, spec: Phase2Spec) -> np.ndarray:
    """Purged and embargoed training rows for a model used from ``refit_pos`` on."""
    pos = rows["pos"].to_numpy()
    mask = (
        (pos < refit_pos - spec.embargo)
        & (rows["label_end"].to_numpy() < refit_pos)
        & rows[LABEL].notna().to_numpy()
    )
    if spec.train_stride > 1:
        mask &= pos % spec.train_stride == 0
    return mask


def annual_refits(panel: Panel, decisions: list[int], spec: Phase2Spec) -> Signals:
    """Fit once per calendar year (expanding) and score every rebalance of that year."""
    years: dict[int, list[int]] = {}
    for p in decisions:
        years.setdefault(int(panel.sessions[p].year), []).append(p)
    out = Signals({})
    for year, positions in sorted(years.items()):
        refit = positions[0]
        mask = training_mask(panel.rows, refit, spec)
        train = panel.rows.loc[mask]
        if len(train) < 2:
            raise ValueError(f"refit {year}: no training rows before {panel.sessions[refit]}")
        model = make_ranker(spec.random_state)
        model.fit(train[list(spec.features)].to_numpy(dtype=float), train[LABEL].to_numpy())
        out.refits.append(
            {
                "year": year,
                "refit_date": str(panel.sessions[refit].date()),
                "refit_pos": refit,
                "train_rows": len(train),
                "train_first": str(train.index[0][0].date()),
                "train_last": str(train.index[-1][0].date()),
                "max_train_pos": int(train["pos"].max()),
                "max_label_end": int(train["label_end"].max()),
                "decisions": len(positions),
            }
        )
        for p in positions:
            today = panel.on(p)
            if today.empty:
                out.scores[p] = pd.Series(dtype=float)
                continue
            pred = model.predict(today[list(spec.features)].to_numpy(dtype=float))
            out.scores[p] = pd.Series(pred, index=today.index.astype(str), name="score")
    return out


def select(
    scores: pd.Series, exec_tradable: pd.Series, top_k: int
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Top K by score (ties by security id); a name without a bar on the execution
    session is replaced by the next-ranked eligible name."""
    order = sorted(scores.index, key=lambda s: (-float(scores[s]), s))
    chosen: list[str] = []
    replaced: list[str] = []
    for sid in order:
        if len(chosen) == top_k:
            break
        if bool(exec_tradable.get(sid, False)):
            chosen.append(sid)
        else:
            replaced.append(sid)
            log.info("entry replaced: %s has no bar on the execution session", sid)
    return tuple(chosen), tuple(replaced)


def selections(panel: Panel, signals: Signals, spec: Phase2Spec) -> list[Rebalance]:
    out = []
    for p in sorted(signals.scores):
        scores = signals.scores[p]
        names, replaced = select(scores, panel.tradable.iloc[p + 1], spec.top_k)
        out.append(Rebalance(p, p + 1, names, tuple(sorted(scores.index)), replaced))
    return out
