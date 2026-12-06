"""ai-stock-trader: a research harness for ML trading signals.

The package is organised by pipeline stage:

- ``trader.data``      download and cache raw daily bars, align calendars
- ``trader.features``  causal feature functions (only data at or before t)
- ``trader.labels``    forward-return labels that match how trades are filled
- ``trader.cv``        purged, embargoed walk-forward splits and a locked holdout
- ``trader.models``    model registry (fresh sklearn pipelines per fold)
- ``trader.backtest``  next-bar-open fill engine, costs, benchmarks, metrics
- ``trader.evaluate``  ties the stages together for walk-forward and holdout runs
"""

__version__ = "0.2.0"
