"""Typed configuration, loaded from YAML (see ``configs/``)."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

# Market context used by the default, pre-registered feature set.
DEFAULT_CONTEXT: dict[str, str] = {
    "spy": "SPY",
    "vix": "^VIX",
}

# Pre-registered technical + market-context features. Chosen a priori (no peer
# stocks, no walk-forward or holdout peeking) so the same set works for any ticker.
DEFAULT_FEATURES: list[str] = [
    "ret_5d",
    "ret_20d",
    "ma_ratio_5_20",
    "ma_ratio_50_200",
    "close_ma200_ratio",
    "macd_hist_pct",
    "rsi_14",
    "bb_pct",
    "stoch_d",
    "atr_pct",
    "realized_vol_20",
    "vol_ratio",
    "obv_flow_20",
    "vwap_ratio_20",
    "spy_20d_pct_change",
    "spy_ma200_ratio",
    "vix_level",
    "vix_zscore",
]

# The 20 columns from the original build script, with the cumulative `vwap_ratio`
# replaced by a rolling 20-day VWAP ratio. The list appears to have been chosen
# with test-set feature importance, so results on it are optimistic. Kept as
# configs/legacy_test_selected.yaml, not the default.
LEGACY_20_CONTEXT: dict[str, str] = {
    "spy": "SPY",
    "vix": "^VIX",
    "oil": "CL=F",
    "dxy": "DX-Y.NYB",
    "msft": "MSFT",
    "amzn": "AMZN",
    "tsla": "TSLA",
    "googl": "GOOGL",
    "meta": "META",
    "jpm": "JPM",
    "nflx": "NFLX",
    "dis": "DIS",
}

LEGACY_20_FEATURES: list[str] = [
    "vwap_ratio_20",
    "jpm_vol_20d",
    "googl_vol_20d",
    "meta_ma200_ratio",
    "macd_hist",
    "ma_ratio_50_200",
    "dis_ma50_ratio",
    "nflx_ma50_ratio",
    "vix_zscore",
    "msft_vol_20d",
    "tsla_vol_20d",
    "oil_5d_pct_change",
    "dxy_5d_pct_change",
    "rsi_7",
    "rsi_14",
    "stoch_d",
    "cci_20",
    "body_ratio",
    "dis_5d_pct_change",
    "amzn_vol_20d",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(_Strict):
    source: Literal["yahoo", "alpaca"] = "yahoo"
    period: str = "10y"
    start: date | None = None
    end: date | None = None
    cache_dir: Path = Path("data/raw")
    # Immutable content-addressed bar versions and per-run input manifests
    # (trader.data.snapshots). A storage location, so not part of experiment_hash.
    snapshot_dir: Path = Path("data/snapshots")
    # Exchange calendar (exchange_calendars code) that defines trading sessions.
    calendar: str = "XNYS"
    # Max consecutive target-calendar days a context series may be forward-filled
    # (e.g. futures holidays). Forward-fill only ever uses past values.
    max_ffill_days: int = Field(default=5, ge=0)


class FeatureConfig(_Strict):
    context: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_CONTEXT))
    columns: list[str] = Field(default_factory=lambda: list(DEFAULT_FEATURES))


class LabelConfig(_Strict):
    horizon: int = Field(default=20, ge=1)
    buy_threshold: float = 0.01
    sell_threshold: float = -0.005

    @model_validator(mode="after")
    def _check_thresholds(self) -> LabelConfig:
        if self.sell_threshold >= self.buy_threshold:
            raise ValueError("sell_threshold must be below buy_threshold")
        return self

    @property
    def span(self) -> int:
        """Bars after t whose prices a label at t depends on (entry open t+1 .. exit open t+1+h)."""
        return self.horizon + 1


class CVConfig(_Strict):
    n_splits: int = Field(default=5, ge=1)
    min_train_fraction: float = Field(default=0.6, gt=0, lt=1)
    # Gap (in bars) between the last training row and the first test row. Must be
    # >= label span; defaults to exactly the label span.
    embargo: int | None = Field(default=None, ge=0)
    # Most recent bars kept as a locked holdout, scored only by `trader holdout`.
    holdout_bars: int = Field(default=252, ge=0)


class BacktestConfig(_Strict):
    initial_cash: float = Field(default=10_000.0, gt=0)
    position_fraction: float = Field(default=1.0, gt=0, le=1)
    commission_bps: float = Field(default=5.0, ge=0)
    slippage_bps: float = Field(default=5.0, ge=0)
    exit_rule: Literal["time", "signal", "time_or_signal"] = "time"
    # Uninvested cash earns the 3-month T-bill (FRED DTB3, lagged one session);
    # Sharpe, PSR and DSR are measured against it. "zero" is for tests only.
    cash: Literal["dtb3", "zero"] = "dtb3"
    cash_crosscheck_bps: float = Field(default=10.0, ge=0)  # flag DTB3 vs ^IRX gaps
    # Random portfolios matched on exposure and turnover (same round trips and
    # holding lengths, random timing), through the same ledger. Statistic: net
    # Sharpe vs cash; p = (1 + draws >= candidate) / (n_random + 1).
    n_random: int = Field(default=1000, ge=0)
    seed: int = 20261207


class ModelConfig(_Strict):
    name: str = "hgb"
    params: dict[str, Any] = Field(default_factory=dict, repr=False)
    random_state: int = 42


class TradingConfig(_Strict):
    """Broker mode. Defaults to paper. Live requires this *and* ALPACA_ALLOW_LIVE=1."""

    mode: Literal["paper", "live"] = "paper"


class TrackingConfig(_Strict):
    """MLflow experiment tracking. ``uri`` overrides ``MLFLOW_TRACKING_URI``; if both
    are unset, runs go to a local SQLite store at ``<dir>/mlflow.db`` with artifacts
    under ``<dir>/artifacts`` (``mlruns/`` is gitignored)."""

    enabled: bool = True
    # May embed credentials (``https://user:token@host``): hidden from repr and
    # redacted in every dump (see ``Config.safe_dump``).
    uri: str | None = Field(default=None, repr=False)
    dir: Path = Path("mlruns")
    experiment: str = "ai-stock-trader"


class Config(_Strict):
    tickers: list[str] = Field(default_factory=lambda: ["AAPL"], min_length=1)
    benchmark: str | None = "SPY"
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    labels: LabelConfig = Field(default_factory=LabelConfig)
    cv: CVConfig = Field(default_factory=CVConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    trading: TradingConfig = Field(default_factory=TradingConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    artifacts_dir: Path = Path("artifacts")

    @model_validator(mode="after")
    def _check_embargo(self) -> Config:
        if self.cv.embargo is None:
            self.cv.embargo = self.labels.span
        if self.cv.embargo < self.labels.span:
            raise ValueError(
                f"cv.embargo ({self.cv.embargo}) must be >= label span "
                f"(horizon + 1 = {self.labels.span}) or training labels overlap the test window"
            )
        return self

    @property
    def embargo(self) -> int:
        assert self.cv.embargo is not None
        return self.cv.embargo

    def safe_dump(self) -> dict[str, Any]:
        """JSON-ready config with secrets redacted: use this for anything written or printed."""
        from trader.redact import redact

        out: dict[str, Any] = redact(self.model_dump(mode="json"))
        return out

    def experiment_hash(self) -> str:
        """Stable hash of everything that changes results (paths excluded)."""
        payload = self.model_dump(
            mode="json",
            exclude={
                "artifacts_dir": True,
                "tracking": True,
                "data": {"cache_dir", "snapshot_dir"},
            },
        )
        blob = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


def load_config(path: str | Path | None = None, **overrides: Any) -> Config:
    raw: dict[str, Any] = {}
    if path is not None:
        with open(path) as fh:
            raw = yaml.safe_load(fh) or {}
    raw.update({k: v for k, v in overrides.items() if v is not None})
    return Config.model_validate(raw)
