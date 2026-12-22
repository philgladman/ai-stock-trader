"""Locked Phase 2 parameters as a typed, immutable spec."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

from trader.config import DEFAULT_CONTEXT, DEFAULT_FEATURES
from trader.prereg import Prereg, load_prereg

# Values the runner implements. A pre-registration naming anything else is refused
# instead of being silently run with different mechanics.
_REQUIRED: dict[tuple[str, str], Any] = {
    ("candidate", "model"): "hist_gradient_boosting_regressor",
    ("candidate", "features"): "DEFAULT_FEATURES",
    ("candidate", "refit"): "annual_expanding",
    ("label", "target"): "cross_sectional_rank_uniform",
    ("label", "fill"): "next_open",
    ("portfolio", "weighting"): "equal",
    ("portfolio", "long_only"): True,
    ("portfolio", "intra_period_trades"): False,
    ("portfolio", "buy_hold_buffer"): "none",
    ("eligibility", "point_in_time_member"): True,
    ("eligibility", "bar_on_decision_date"): True,
    ("missing_sessions", "entry"): "replace_with_next_ranked_eligible",
    ("missing_sessions", "exit"): "carry_to_next_available_open",
    ("missing_sessions", "forward_fill"): False,
    ("cash", "series"): "FRED_DTB3",
    ("cash", "lag_sessions"): 1,
    ("pass_bar", "gate_sample"): "dev_oos",
}


def _as_date(value: Any) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value))


@dataclass(frozen=True)
class Phase2Spec:
    window_start: date
    first_oos: date
    dev_oos_end: date
    cut: date  # holdout start: nothing dated on or after it is read
    embargo: int
    horizon: int
    rebalance_every: int
    top_k: int
    weight_at_entry: float
    leverage: float
    min_history: int
    min_price: float
    min_dollar_volume: float
    delisting_haircut: float
    commission_bps: float
    slippage_bps: float
    stress_bps: float
    n_random: int
    random_seed: int
    random_p_max: float
    dsr_min: float
    features: tuple[str, ...] = tuple(DEFAULT_FEATURES)
    context: tuple[tuple[str, str], ...] = tuple(DEFAULT_CONTEXT.items())
    benchmarks: tuple[str, ...] = ("SPY", "RSP")
    random_state: int = 42
    initial_cash: float = 1_000_000.0
    calendar: str = "XNYS"
    max_ffill: int = 5
    dollar_volume_window: int = 60
    train_stride: int = 1  # every session is a training row (labels overlap; purge handles it)

    @classmethod
    def from_prereg(cls, pre: Prereg | None = None) -> Phase2Spec:
        pre = pre or load_prereg()
        raw = pre.raw
        for (section, key), expected in _REQUIRED.items():
            if raw[section][key] != expected:
                raise ValueError(f"phase2 runner implements {section}.{key}={expected!r}")
        horizon = int(raw["label"]["horizon_sessions"])
        if horizon != int(raw["portfolio"]["rebalance_every_sessions"]):
            raise ValueError("phase2 runner requires horizon == rebalance cadence")
        port, elig, costs = raw["portfolio"], raw["eligibility"], raw["costs"]
        rand = raw["pass_bar"]["random_portfolios"]
        spec = cls(
            window_start=_as_date(raw["data"]["window"][0]),
            first_oos=_as_date(raw["data"]["first_oos_decision"]),
            dev_oos_end=pre.dev_oos_end,
            cut=pre.holdout_start,
            embargo=int(raw["data"]["embargo_sessions"]),
            horizon=horizon,
            rebalance_every=int(port["rebalance_every_sessions"]),
            top_k=int(port["top_k"]),
            weight_at_entry=float(port["weight_at_entry"]),
            leverage=float(port["leverage"]),
            min_history=int(elig["min_history_sessions"]),
            min_price=float(elig["min_price_usd"]),
            min_dollar_volume=float(elig["min_median_dollar_volume_60d_usd"]),
            delisting_haircut=float(raw["missing_sessions"]["delisting_stress_haircut"]),
            commission_bps=float(costs["commission_bps_per_side"]),
            slippage_bps=float(costs["slippage_bps_per_side"]),
            stress_bps=float(costs["stress_bps_per_side"]),
            n_random=int(rand["n"]),
            random_seed=int(rand["seed"]),
            random_p_max=float(rand["p_max"]),
            dsr_min=float(raw["pass_bar"]["dsr_min"]),
            benchmarks=tuple(raw["report_only"]["benchmarks"]),
        )
        spec.validate()
        return spec

    def validate(self) -> None:
        if self.embargo < self.horizon + 1:
            raise ValueError("embargo must be >= label span (horizon + 1)")
        if not self.window_start < self.first_oos <= self.dev_oos_end < self.cut:
            raise ValueError("need window_start < first_oos <= dev_oos_end < cut")
        if self.top_k < 1 or not 0 <= self.delisting_haircut <= 1 or self.leverage != 1.0:
            raise ValueError("invalid top_k, haircut or leverage")

    def config_hash(self) -> str:
        """First 16 hex chars of SHA-256 over the spec as sorted JSON (dates ISO)."""
        blob = json.dumps(asdict(self), sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    @property
    def weight(self) -> float:
        """Equal target weight per name: 1 / top_k (0.02 = ``weight_at_entry`` at K = 50)."""
        return 1.0 / self.top_k

    @property
    def context_map(self) -> dict[str, str]:
        return dict(self.context)

    @property
    def stock_features(self) -> list[str]:
        """Stock-level columns, ranked cross-sectionally per date."""
        prefixes = tuple(f"{alias}_" for alias, _ in self.context)
        return [c for c in self.features if not c.startswith(prefixes)]

    @property
    def market_features(self) -> list[str]:
        """Market-level columns, used raw (identical for every stock on a date)."""
        stock = set(self.stock_features)
        return [c for c in self.features if c not in stock]
