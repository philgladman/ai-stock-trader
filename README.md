# AI Stock Trader

Research harness for machine-learning trading signals, built so that a backtest result means something. Phase 1 (this layout) replaces the original four scripts with one package, one feature library, one backtester and a leak-free evaluation protocol. There is no LLM and no order placement yet. Those come later, and only if the harness shows an edge worth trading.

> **Status:** research only. With the honest protocol and the pre-registered default features, AAPL beat buy-and-hold in this sample, but the same setup trailed on most other tickers and the differences are not statistically meaningful (see [Baseline](#baseline-results)). Don't trade real money on it.

## Architecture

```
src/trader/
  config.py          typed config (pydantic) loaded from configs/*.yaml
  data/              store.py (Parquet cache), yahoo.py, alpaca.py (optional), calendar.py
  features/          technical.py, cross_asset.py, build.py: causal features only
  labels.py          open-to-open forward-return labels matching the fills
  cv.py              purged + embargoed walk-forward, locked holdout
  models.py          model registry; a fresh sklearn pipeline per fold
  dataset.py         features + labels + bars for one ticker
  backtest/          engine.py (next-open fills), costs.py, metrics.py
  evaluate.py        walk-forward, holdout scoring, training + model card
  cli.py             `trader` command
configs/             default.yaml (AAPL, pre-registered features), multi_ticker.yaml, legacy_test_selected.yaml (optimistic)
tests/               no-look-ahead, labels/CV, fills, end-to-end (synthetic data, no network)
```

Data flow: `download bars -> Parquet cache -> features (per asset, native calendar) -> align to target calendar -> labels -> purged walk-forward -> backtest vs benchmarks -> report + trial log`.

| Old script | Replacement |
| --- | --- |
| `build_historical_features.py` | `trader download`, `trader features`, `trader.features` |
| `train_signal_models.py` | `trader evaluate` (walk-forward), `trader train` |
| `backtest_saved_models.py` | Removed. It couldn't load current metadata and scored rows the model had trained on. Use `trader evaluate`. |
| `market_context_features.py` | `data.source: alpaca` (`trader/data/alpaca.py`), sharing the same feature code |

## Quick start

Requires Python 3.12+.

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --require-hashes -r requirements-dev.txt   # locked, hash-checked
python -m pip install --no-deps -e .

trader download                                  # fetch ~10y daily bars into data/raw/
trader evaluate                                  # AAPL walk-forward, pre-registered features
trader evaluate -c configs/multi_ticker.yaml     # same features, six tickers
trader evaluate -c configs/legacy_test_selected.yaml  # optimistic original 20 features
trader evaluate --model logreg --tickers AAPL MSFT
trader features                                  # write feature matrices to data/features/
trader train                                     # fit on the dev period, save model + model card
trader holdout                                   # score the locked holdout ONCE (see rules)
pytest && ruff check . && ruff format --check .
```

`requirements.txt` (runtime) and `requirements-dev.txt` (adds pytest and ruff) are generated from `pyproject.toml` with hashes:

```bash
uv pip compile pyproject.toml --extra alpaca --python-version 3.12 --universal --generate-hashes -o requirements.txt
uv pip compile pyproject.toml --extra alpaca --extra dev --python-version 3.12 --universal --generate-hashes -o requirements-dev.txt
```

Alpaca's SDK is `alpaca-py`. The old pin, `alpaca==1.0.0`, was an unrelated PyPI package. Copy [.env.example](.env.example) to `.env` and set the paper or live keys. `data.source: alpaca` and any later order path use:

- `ALPACA_PAPER_API_KEY_ID` and `ALPACA_PAPER_API_SECRET_KEY` when `trading.mode` is `paper` (the default)
- `ALPACA_LIVE_API_KEY_ID` and `ALPACA_LIVE_API_SECRET_KEY` only when *both* `trading.mode: live` and `ALPACA_ALLOW_LIVE=1` are set

Live mode fails loudly if either gate is missing. Paper mode never reads the live keys, even if `ALPACA_ALLOW_LIVE` is set. The generic names `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` are no longer read.

Generated data (`data/`) and results (`artifacts/`) are git-ignored.

## Honest-evaluation rules

These rules are enforced in code and covered by tests. Changing them invalidates comparisons with earlier results.

1. **Features are causal.** A feature at date t uses only bars dated t or earlier. Tests recompute features on truncated and future-shocked data and require identical values at t (`tests/test_no_lookahead.py`).
2. **Features don't depend on the download start.** Cumulative indicators are replaced with rolling ones: `vwap_ratio_20` and `obv_flow_20` instead of cumulative VWAP and OBV. The old `vwap_ratio` drifted from 1.11 to 3.09 over 10 years and acted as a clock. A test rejects any feature whose value changes when history starts later.
3. **Context assets are aligned without peeking.** Each asset's features are computed on its own calendar, then forward-filled onto the target's trading days, for at most `max_ffill_days`. Nothing is ever back-filled.
4. **Labels match execution.** The label at t is `open[t+1+h] / open[t+1] - 1`, the exact return of a trade signalled at close t, filled at the next open and time-exited h bars later. It depends on prices up to t+h+1, the label span.
5. **Purge and embargo.** In every walk-forward fold, each training label ends before the test window starts, and the gap is at least `embargo` bars. Config validation rejects `embargo < horizon + 1`.
6. **Locked holdout.** The most recent `holdout_bars` (default 252, about 12 months), plus an embargo before them, are excluded from every fold. `trader holdout` trains on the purged development set and scores the holdout once. Every scoring run is logged in `artifacts/holdout_log.jsonl`, and a second scoring of the same window is refused unless you pass `--force`. Pick features, labels and models on walk-forward results only.
7. **Realistic fills and costs.** Signals are known at the close and fill at the next open. Costs are `commission_bps` plus `slippage_bps` per side, 5 + 5 by default. A signal on the last bar is never filled. Open positions are sold at the last close, net of costs.
8. **Benchmarks.** Each fold reports results against target buy-and-hold with the same timing and costs, against SPY buy-and-hold, and against `n_random` exposure-matched random-entry runs. Beating random entry is what shows timing skill rather than just being invested.
9. **Every trial counts.** Each `trader evaluate` run appends its config and results to `artifacts/trials.jsonl`. With enough configs, something always looks good by luck, so report the trial count with any result, for example as input to a deflated Sharpe ratio.
10. **Fresh models per fold.** Pipelines (median imputer, scaler, model) are built new for every fit, and imputation statistics come from training rows only.

Known limits that remain: yfinance is unofficial and its adjusted history changes after dividends, which is why model cards store a `bars_hash`. The tickers are a hindsight universe, picked in 2026. The default feature set is pre-registered (technical plus SPY and VIX, no peer stocks). The original 20 features, in `configs/legacy_test_selected.yaml`, were chosen with test-set importance; treat those results as optimistic. Context series close at different times, but because fills happen at the next open, everything used was public before the fill.

## Baseline results

These come from `trader evaluate` on Yahoo data downloaded Dec 6, 2026, using the HistGradientBoosting model, a 20-bar horizon, an embargo of 21 bars, 10 bps per side, and 5 folds. The out-of-sample development period runs from Aug 2022 to Nov 2025. The holdout, Dec 2025 to Dec 2026, is still unscored.

### Default: pre-registered features

The default config (`trader evaluate` or `configs/multi_ticker.yaml`) uses the a-priori technical and market-context set.

| Ticker | Mean excess vs B&H per fold | Folds beating B&H | OOS CAGR (strategy / B&H) | OOS Sharpe (strategy / B&H) | Max DD (strategy / B&H) |
| --- | --- | --- | --- | --- | --- |
| AAPL | +4.23% | 4 of 5 | 25.4% / 18.0% | 1.01 / 0.74 | −30.9% / −31.3% |
| MSFT | −4.87% | 1 of 5 | 14.0% / 22.1% | 0.74 / 0.92 | −33.3% / −26.8% |
| NVDA | −18.80% | 1 of 5 | 73.8% / 108.0% | 1.39 / 1.67 | −43.8% / −41.6% |
| JPM | −12.39% | 0 of 5 | 16.9% / 37.9% | 0.82 / 1.47 | −26.4% / −25.2% |
| XOM | +0.14% | 2 of 5 | 9.3% / 9.6% | 0.51 / 0.50 | −29.9% / −21.1% |
| JNJ | −1.97% | 2 of 5 | 2.7% / 5.5% | 0.25 / 0.40 | −15.4% / −17.0% |

AAPL beat buy-and-hold in this sample; the same setup trailed on four of the other five tickers.

### Optimistic: original 20 test-set-selected features

`configs/legacy_test_selected.yaml` is not the default. Those 20 columns appear to have been chosen with test-set importance, so the numbers below are upward-biased.

| Config | Mean excess vs B&H per fold | Folds beating B&H | OOS CAGR (strategy / B&H) | OOS Sharpe (strategy / B&H) | Max DD (strategy / B&H) |
| --- | --- | --- | --- | --- | --- |
| AAPL, legacy 20, hgb | −2.14% | 1 of 5 | 14.3% / 18.0% | 0.66 / 0.74 | −35.9% / −31.3% |
| AAPL, legacy 20, logreg | −4.55% | 1 of 5 | 10.8% / 18.0% | 0.53 / 0.74 | −36.2% / −31.3% |
| AAPL, legacy 20, knn | −9.43% | 0 of 5 | 3.0% / 18.0% | 0.24 / 0.74 | −35.5% / −31.3% |

With several trials logged and about 8 trades per fold, none of these differences is statistically meaningful. Your numbers may differ slightly as Yahoo revises adjusted prices.

## Goals

- Run once per trading day without routine human input. Use a saved model and the latest completed bar to generate a `BUY`, `SELL`, or `HOLD` signal.
- Produce an independent stock-research signal from information available at decision time, such as timestamped news, earnings releases, and filings. Require both signals to say `BUY` before opening a position. Define normal exits and protective exits explicitly.
- Send approved orders through Alpaca, starting with paper trading. Judge the strategy by net returns after trading costs, drawdowns, and results against buy-and-hold across multiple periods.

## Roadmap

- [x] **Phase 1: honest harness.** Package layout, locked dependencies, causal feature library, open-to-open labels, purged and embargoed walk-forward, locked holdout, next-open backtester with costs, benchmarks and random baselines, trial log, tests, CI.
- [ ] **Phase 1b: harness extras.** Exchange-calendar alignment (`exchange_calendars`), MLflow tracking, deflated Sharpe in reports, mypy and pre-commit, a Dockerfile.
- [ ] **Phase 2: broaden and decide.** A point-in-time multi-stock universe, ranked or volatility-scaled targets, and confidence-based sizing. Make a go/no-go call against the gates. Stopping here is a valid outcome.
- [ ] **Phase 3: paper execution.** A daily job running signal, then risk engine, then `alpaca-py` orders, with idempotent `client_order_id`, reconciliation, a kill switch, alerts and a ledger. Paper keys only.
- [ ] **Phase 4: LLM research features.** Collect logged, timestamped LLM scores going forward. Evaluate them as a feature and as a buy filter.
- [ ] **Phase 5: small live.** Only after every gate passes, with a separate account, keys and config.
