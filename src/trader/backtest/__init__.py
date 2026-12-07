"""Daily, long-only backtester with next-bar-open fills and explicit costs."""

from trader.backtest.engine import BacktestResult, buy_and_hold, run_backtest
from trader.backtest.metrics import performance

__all__ = ["BacktestResult", "buy_and_hold", "performance", "run_backtest"]
