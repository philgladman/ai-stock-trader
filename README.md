# Stock Trading Research

This project uses historical stock and market data to train and evaluate trading signals for AAPL. The current workflow builds a dataset, compares classifiers, and runs historical simulations. Daily prediction, independent stock research, and Alpaca order execution are planned.

## Current workflow

1. **Build historical features.** [build_historical_features.py](build_historical_features.py) requests ten years of daily Yahoo Finance data for AAPL, other stocks, and market indicators. It writes `aapl_10y_1d_20_features_macro.csv` with 20 selected features and AAPL's closing price. The feature set includes normalized moving-average ratios and a VWAP ratio based on cumulative volume and price, with no daily reset.
2. **Train and compare models.** [train_signal_models.py](train_signal_models.py) labels each row using the return 20 rows ahead. A gain of at least 1% is `BUY`, a loss of at least 0.5% is `SELL`, and the rest are `HOLD`. It compares six classifiers, including KNN, on a chronological 80/20 split. It also runs a walk-forward evaluation for HistGradientBoosting and saves fitted pipelines and `metadata.json` in `trained_models/`.
3. **Simulate trades.** The trainer's chronological and walk-forward evaluations leave no gap between training and test data. Its backtests simulate fills at the signal bar's closing price. [backtest_saved_models.py](backtest_saved_models.py) expects two keys from an earlier metadata format, `training_data_file_name` and `feature_columns`, so it cannot load the current trainer's output. It also scores the entire labeled dataset, which overlaps training data. Treat its results as exploratory.

### What `market_context_features.py` does

[market_context_features.py](market_context_features.py) is a standalone helper that uses Alpaca Market Data to fetch SPY and VIXY daily bars, cache trend and volatility features, and join them to another stock's data by date. The Yahoo downloader computes `vix_zscore` from `^VIX`, and the trainer reads it from the CSV. The helper emits the same column name with a value computed from VIXY. Keep the source and feature definitions consistent between training and daily prediction, and re-evaluate the model before switching inputs.

## Run the current research workflow

From the repository root, set up a virtual environment and run the downloader followed by the trainer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python build_historical_features.py
python train_signal_models.py
```

Press Enter at each of the downloader's three prompts. The trainer reads the CSV it creates and prints backtest results. The downloader and trainer run without Alpaca credentials. For the standalone market-data helper, Alpaca documents the SDK package as `alpaca-py`. The current [requirements file](requirements.txt) lists `alpaca`. [Alpaca Python SDK documentation](https://alpaca.markets/sdks/python/migration.html)

## Goals

- Run once per trading day without routine human input. Use a saved model and the latest completed bar to generate a `BUY`, `SELL`, or `HOLD` signal. The current model's target spans roughly 20 trading sessions even when the job runs daily.
- Produce an independent stock-research signal from information available at decision time, such as timestamped news, earnings releases, and filings. Require both signals to say `BUY` before opening a position. Define normal exits and protective exits explicitly.
- Send approved orders through Alpaca, starting with paper trading. Judge the strategy by net returns after trading costs, drawdowns, and results against buy-and-hold across multiple periods. Daily profitability remains an unproven goal.

## Roadmap

- [ ] **Fix historical validation first.** Consolidate around one backtester and align its model metadata with the trainer. Exclude training rows whose 20-row labels use test-period prices. Simulate fills at the next available price after the signal and account for slippage and fees. Compare against buying and holding AAPL over the same dates.
- [ ] **Add scheduled model predictions.** Remove the downloader's interactive prompts, reuse the same feature calculations for training and prediction, and use a saved model to score the latest completed bar after market close. Detect stale or incomplete inputs.
- [ ] **Test the research signal.** Record source timestamps and evaluate the model-plus-research buy rule against the model alone. Skip new buys when research is missing or stale. Keep protective exits available independently of that entry rule.
- [ ] **Exercise order handling in paper trading.** Add position limits, duplicate-order protection, broker-state reconciliation, a way to halt trading, and alerts for failures. Review paper-trading behavior and results before considering live orders. [Alpaca paper trading documentation](https://docs.alpaca.markets/us/docs/paper-trading)

## Proposed GitHub repository

Start the new repository with the stock-trading source, requirements, and this README, leaving the original machine-learning experiments in this repository. Keep credentials, local environments, and generated data and model artifacts out of the new repository by default.
