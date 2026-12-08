"""Synthetic market data so tests never touch the network."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def nyse_sessions(start: str, n: int) -> pd.DatetimeIndex:
    """First ``n`` NYSE sessions from ``start`` (exchange_calendars is offline)."""
    from trader.data.calendar import sessions

    idx = sessions(pd.Timestamp(start), pd.Timestamp(start) + pd.Timedelta(days=2 * n))
    return idx[:n]


def make_bars(
    n: int = 900,
    seed: int = 0,
    start: str = "2015-01-02",
    drift: float = 0.0003,
    calendar: str = "nyse",
):
    """Synthetic OHLCV. ``calendar='nyse'`` uses real NYSE sessions; ``'bdays'`` uses
    every weekday (includes NYSE holidays, like a futures or FX series)."""
    rng = np.random.default_rng(seed)
    idx = nyse_sessions(start, n) if calendar == "nyse" else pd.bdate_range(start, periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.015, n)))
    open_ = close * np.exp(rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n))
    vol = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx
    )


@pytest.fixture
def bars() -> pd.DataFrame:
    return make_bars()


@pytest.fixture
def universe() -> dict[str, pd.DataFrame]:
    """Target, benchmark and context assets. The 'futures' series trades on a
    different calendar (drops every 7th day) to exercise alignment."""
    spy = make_bars(seed=1)
    vix = make_bars(seed=2, drift=0.0)
    fut = make_bars(seed=3, calendar="bdays")  # trades on some NYSE holidays
    fut = fut.iloc[[i for i in range(len(fut)) if i % 7 != 3]]
    return {"AAA": make_bars(seed=0), "SPY": spy, "^VIX": vix, "CL=F": fut}


@pytest.fixture
def cash(universe):
    """Constant 4% DTB3-style fixture on the universe's sessions (no FRED call)."""
    from trader.data.rates import CashRate, cash_returns

    idx = universe["AAA"].index
    rate = pd.Series(4.0, index=idx, name="DTB3")
    return CashRate(cash_returns(rate, idx), "fixture:DTB3")


@pytest.fixture
def pinned_in_sample(tmp_path, monkeypatch):
    """Pin the holdout inside the synthetic universe (2015-01-02 + 900 sessions):
    dev ends 2017-12-29, holdout 2018-02-01 .. 2018-06-29."""
    import yaml

    import trader.prereg as prereg

    raw = yaml.safe_load(prereg.PREREG_FILE.read_text())
    raw["data"]["dev_oos_end"] = "2017-12-29"
    raw["holdout"]["start"] = "2018-02-01"
    raw["holdout"]["end"] = "2018-06-29"
    p = tmp_path / "phase2.yaml"
    p.write_text(yaml.safe_dump(raw))
    real = prereg.load_prereg.__wrapped__
    mods = [
        "trader.prereg",
        "trader.evaluate",
        "trader.holdout_guard",
        "trader.trials",
        "trader.cli",
    ]
    # Import every module first: a module imported while trader.prereg is already
    # patched would bind the patched function and keep it after the test.
    loaded = [__import__(mod, fromlist=["load_prereg"]) for mod in mods]
    for m in loaded:
        if hasattr(m, "load_prereg"):
            monkeypatch.setattr(m, "load_prereg", lambda path=None: real(p))
    return prereg.load_prereg()


@pytest.fixture(autouse=True)
def isolated_ledgers(tmp_path, monkeypatch):
    """Runtime trial and holdout ledgers go to a temp dir, never the repo's ledgers/."""
    import trader.prereg as prereg

    monkeypatch.setattr(prereg, "repo_root", lambda start=None: tmp_path)
    return tmp_path / "ledgers"


@pytest.fixture(autouse=True)
def _isolated_mlflow(tmp_path, monkeypatch):
    """Never write MLflow runs into the repo during tests."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
