"""Context features from other assets (index, sector, macro, peers).

Each context asset has an alias (``spy``, ``vix``...) and features are named
``{alias}_{feature}``. Features are computed on the asset's own calendar before
being aligned to the target's trading days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CONTEXT_SUFFIXES = [
    "1d_pct_change",
    "5d_pct_change",
    "20d_pct_change",
    "ma20_ratio",
    "ma50_ratio",
    "ma200_ratio",
    "vol_20d",
    "zscore",
    "level",
]


def context_features(close: pd.Series, alias: str) -> pd.DataFrame:
    f = pd.DataFrame(index=close.index)
    ret1 = close.pct_change(1)
    f[f"{alias}_1d_pct_change"] = ret1
    f[f"{alias}_5d_pct_change"] = close.pct_change(5)
    f[f"{alias}_20d_pct_change"] = close.pct_change(20)
    for w in (20, 50, 200):
        f[f"{alias}_ma{w}_ratio"] = close / close.rolling(w).mean()
    f[f"{alias}_vol_20d"] = ret1.rolling(20).std()
    f[f"{alias}_zscore"] = (close - close.rolling(60).mean()) / close.rolling(60).std().replace(
        0, np.nan
    )
    # Raw level: only meaningful for stationary-ish series such as ^VIX or ^TNX.
    f[f"{alias}_level"] = close
    return f
