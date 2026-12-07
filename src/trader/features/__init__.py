"""Causal feature library: every value at date t uses only bars dated <= t.

The same functions serve research and (later) the daily live job, so there is a
single definition per feature name. ``tests/test_no_lookahead.py`` enforces
causality and independence from the download start date.
"""

from trader.features.build import available_features, build_features

__all__ = ["available_features", "build_features"]
