"""Model registry. Every call returns a *fresh* pipeline (no shared fitted state)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_REGISTRY: dict[str, Callable[[int, dict[str, Any]], ClassifierMixin]] = {
    "hgb": lambda rs, p: HistGradientBoostingClassifier(random_state=rs, **p),
    "logreg": lambda rs, p: LogisticRegression(max_iter=1000, **p),
    "rf": lambda rs, p: RandomForestClassifier(random_state=rs, n_jobs=-1, **p),
    "knn": lambda rs, p: KNeighborsClassifier(**({"n_neighbors": 5} | p)),
}


def available_models() -> list[str]:
    return sorted(_REGISTRY)


def make_model(name: str, params: dict[str, Any] | None = None, random_state: int = 42) -> Pipeline:
    if name not in _REGISTRY:
        raise KeyError(f"unknown model {name!r}; choose from {available_models()}")
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", _REGISTRY[name](random_state, dict(params or {}))),
        ]
    )
