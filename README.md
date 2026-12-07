# AI Stock Trader

Research harness for machine-learning trading signals, built so that a backtest result means something. Phase 1 replaced the original four scripts with one package, one feature library, one backtester and a leak-free evaluation protocol. There is no LLM and no order placement yet. Those come later, and only if the harness shows an edge worth trading.

> **Status:** research only. With the honest protocol and the pre-registered default features, AAPL beat buy-and-hold in this sample, but the same setup trailed on most other tickers and the differences are not statistically meaningful (see [Baseline](#baseline-results)). Don't trade real money on it.

## Architecture

```
src/trader/
  config.py          typed config (pydantic) loaded from configs/*.yaml
  data/              store.py (Parquet cache + provenance), calendar.py (NYSE sessions), yahoo.py, alpaca.py
  features/          technical.py, cross_asset.py, build.py: causal features only
  labels.py          open-to-open forward-return labels matching the fills
  cv.py              purged + embargoed walk-forward, locked holdout
  models.py          model registry; a fresh sklearn pipeline per fold
  dataset.py         features + labels + bars for one ticker
  backtest/          engine.py (next-open fills), costs.py, metrics.py (incl. PSR / deflated Sharpe)
  evaluate.py        walk-forward, holdout scoring, training + model card, trial log
  tracking.py        MLflow runs for evaluate / holdout / train
  cli.py             `trader` command
configs/             default.yaml (AAPL, pre-registered features), multi_ticker.yaml, legacy_test_selected.yaml (optimistic)
tests/               no-look-ahead, calendar/store, labels/CV, fills, DSR, tracking, end-to-end (synthetic, no network)
Dockerfile           slim, non-root image with `trader` as the entrypoint
```

Data flow: `download bars -> Parquet cache (+ metadata) -> conform target to NYSE sessions -> features (per asset, native calendar) -> as-of align to target sessions -> labels -> purged walk-forward -> backtest vs benchmarks -> report + DSR -> trial log + MLflow`.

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
trader evaluate --no-tracking                    # skip MLflow for a throwaway run
pytest && ruff check . && ruff format --check . && mypy
```

Optional: `pre-commit install` runs the hygiene hooks, gitleaks (on staged changes), ruff and mypy on every commit (`pre-commit run --all-files` to check everything; `pre-commit run gitleaks-history --hook-stage manual --all-files` scans the whole git history). Secret rules are gitleaks' defaults plus Alpaca key IDs and secrets (`.gitleaks.toml`).

CI (pull requests only) runs Lint, Type check and Test on Python 3.12 and 3.13 in the `lint + test` jobs; the 3.13 job also runs the pre-commit hygiene hooks (ruff and mypy are skipped there because they have their own steps) and a gitleaks secret scan of the full git history. A separate `build` job builds and smoke-tests the Docker image.

`requirements.txt` (runtime) and `requirements-dev.txt` (adds pytest, ruff, mypy, pre-commit and stubs) are generated from `pyproject.toml` with hashes:

```bash
uv pip compile pyproject.toml --extra alpaca --python-version 3.12 --universal --generate-hashes -o requirements.txt
uv pip compile pyproject.toml --extra alpaca --extra dev --python-version 3.12 --universal --generate-hashes -o requirements-dev.txt
```

Alpaca's SDK is `alpaca-py`. The old pin, `alpaca==1.0.0`, was an unrelated PyPI package. Copy [.env.example](.env.example) to `.env` and set the paper or live keys. `data.source: alpaca` and any later order path use:

- `ALPACA_PAPER_API_KEY_ID` and `ALPACA_PAPER_API_SECRET_KEY` when `trading.mode` is `paper` (the default)
- `ALPACA_LIVE_API_KEY_ID` and `ALPACA_LIVE_API_SECRET_KEY` only when *both* `trading.mode: live` and `ALPACA_ALLOW_LIVE=1` are set

Live mode fails loudly if either gate is missing. Paper mode never reads the live keys, even if `ALPACA_ALLOW_LIVE` is set. The generic names `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` are no longer read.

Generated data (`data/`), results (`artifacts/`) and the MLflow store (`mlruns/`) are git-ignored.

### Data cache

`trader download` writes one Parquet file per ticker to `data/raw/<source>/1d/<TICKER>.parquet` (for example `data/raw/yahoo/1d/AAPL.parquet`). Each file carries metadata in its Parquet schema: source, interval, adjusted, download time (UTC), row count, first and last date, a content hash and the package version. `trader download` prints it, and every evaluate run records a *data snapshot* hash over all the bars it used, so a result can be traced to the exact data. Files from the old flat layout (`data/raw/AAPL.parquet`) are ignored; run `trader download` once.

The traded ticker is conformed to the real NYSE calendar (`exchange_calendars`, `XNYS`): bars on non-session days are dropped and missing sessions are logged, never filled. Context series (SPY, VIX) keep their own calendars and are joined *as of* each NYSE session, using the last value on or before that date and going stale after `max_ffill_days` sessions.

### Experiment tracking (MLflow)

`trader evaluate`, `trader holdout` and `trader train` each log an MLflow run: the flattened config, git SHA, experiment hash, data snapshot hash, per-fold metrics (step = fold) and per-ticker summary metrics, plus `config.json` and `results.json`. The default store is a local SQLite database at `mlruns/mlflow.db` with artifacts in `mlruns/artifacts/`. (MLflow 3 no longer accepts the plain `./mlruns` file store by default.) To log elsewhere, set `tracking.uri` in the config or `MLFLOW_TRACKING_URI`; turn tracking off with `tracking.enabled: false` or `--no-tracking`.

The project depends on `mlflow-skinny`, which logs runs but has no UI. To browse runs:

```bash
pip install mlflow   # full package, adds the UI server
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --default-artifact-root mlruns/artifacts
```

`artifacts/trials.jsonl` and `artifacts/holdout_log.jsonl` remain the source of truth for trial counting and the holdout guard; each record carries its MLflow run id.

### Docker

```bash
docker build -t ai-stock-trader .
docker run --rm ai-stock-trader --help
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/artifacts:/app/artifacts" \
  -v "$PWD/mlruns:/app/mlruns" ai-stock-trader evaluate
```

The image uses `python:3.13-slim` pinned by digest, installs `requirements.txt` with `--require-hashes`, runs as a non-root user (uid 10001) and contains no secrets. For `data.source: alpaca`, pass keys at run time with `--env-file .env`. CI builds and smoke-tests the image on every PR in a separate `build` job.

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
9. **Every trial counts.** Each `trader evaluate` run appends its config, data snapshot and results to `artifacts/trials.jsonl`. With enough configs, something always looks good by luck, so every summary reports the **deflated Sharpe ratio** (Bailey & López de Prado, 2014). `n_trials` is the number of distinct (config, ticker) pairs in the log, so re-running an identical config is not a new trial. `sr0_annual` is the Sharpe a best-of-`n_trials` search would reach by luck, estimated from the spread of the logged Sharpes. `psr` is the probability that the true Sharpe is above zero, and `dsr` the probability that it is above `sr0_annual`, both adjusted for skew, fat tails and sample length. A DSR below 0.95 means the result is not distinguishable from selection luck.
10. **Fresh models per fold.** Pipelines (median imputer, scaler, model) are built new for every fit, and imputation statistics come from training rows only.

Known limits that remain: yfinance is unofficial and its adjusted history changes after dividends, which is why model cards store a `bars_hash` and runs log a data snapshot hash. Results are fragile to that: a re-download whose prices differed by at most 0.0002 moved AAPL from +4.23% (4 of 5 folds) to +3.88% (3 of 5). The tickers are a hindsight universe, picked in 2026. The default feature set is pre-registered (technical plus SPY and VIX, no peer stocks). The original 20 features, in `configs/legacy_test_selected.yaml`, were chosen with test-set importance; treat those results as optimistic. Context series close at different times, but because fills happen at the next open, everything used was public before the fill.

## Baseline results

These come from `trader evaluate` on Yahoo data downloaded Dec 6, 2026 (snapshot hashes are in the trial log), using the HistGradientBoosting model, a 20-bar horizon, an embargo of 21 bars, 10 bps per side, and 5 folds. The out-of-sample development period runs from Aug 2022 to Nov 2025. The holdout, Dec 2025 to Dec 2026, is still unscored. PSR and DSR test the strategy's own Sharpe; they say nothing about beating buy-and-hold.

### Default: pre-registered features

The default config (`trader evaluate` or `configs/multi_ticker.yaml`) uses the a-priori technical and market-context set. Run with 18 distinct trials in the log (hurdle `sr0_annual` = 0.67).

| Ticker | Mean excess vs B&H per fold | Folds beating B&H | OOS CAGR (strategy / B&H) | OOS Sharpe (strategy / B&H) | Max DD (strategy / B&H) | PSR | DSR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AAPL | +3.88% | 3 of 5 | 24.8% / 18.0% | 1.00 / 0.74 | −27.9% / −31.3% | 0.97 | 0.73 |
| MSFT | −2.82% | 1 of 5 | 17.7% / 22.1% | 0.91 / 0.92 | −33.2% / −26.8% | 0.95 | 0.67 |
| NVDA | −18.91% | 1 of 5 | 73.6% / 108.0% | 1.41 / 1.67 | −46.6% / −41.6% | 0.99 | 0.91 |
| JPM | −8.12% | 1 of 5 | 22.5% / 37.9% | 1.04 / 1.47 | −26.4% / −25.2% | 0.97 | 0.75 |
| XOM | +1.82% | 3 of 5 | 12.4% / 9.6% | 0.65 / 0.50 | −22.5% / −21.1% | 0.88 | 0.49 |
| JNJ | −3.25% | 2 of 5 | 0.8% / 5.5% | 0.13 / 0.40 | −22.2% / −17.0% | 0.59 | 0.16 |

AAPL and XOM beat buy-and-hold on average in this sample; the other four trailed. No DSR reaches 0.95.

### Optimistic: original 20 test-set-selected features

`configs/legacy_test_selected.yaml` is not the default. Those 20 columns appear to have been chosen with test-set importance, so the numbers below are upward-biased. Re-run in order hgb, logreg, knn with 19, 20 and 21 trials in the log; logreg and knn came out unchanged from Phase 1.

| Config | Mean excess vs B&H per fold | Folds beating B&H | OOS CAGR (strategy / B&H) | OOS Sharpe (strategy / B&H) | Max DD (strategy / B&H) | DSR |
| --- | --- | --- | --- | --- | --- | --- |
| AAPL, legacy 20, hgb | −3.09% | 1 of 5 | 12.9% / 18.0% | 0.61 / 0.74 | −35.9% / −31.3% | 0.46 |
| AAPL, legacy 20, logreg | −4.55% | 1 of 5 | 10.8% / 18.0% | 0.53 / 0.74 | −36.2% / −31.3% | 0.41 |
| AAPL, legacy 20, knn | −9.43% | 0 of 5 | 3.0% / 18.0% | 0.24 / 0.74 | −35.5% / −31.3% | 0.21 |

With about 8 trades per fold, none of these differences is statistically meaningful. Your numbers may differ as Yahoo revises adjusted prices.

## Goals

- Run once per trading day without routine human input. Use a saved model and the latest completed bar to generate a `BUY`, `SELL`, or `HOLD` signal.
- Produce an independent stock-research signal from information available at decision time, such as timestamped news, earnings releases, and filings. Require both signals to say `BUY` before opening a position. Define normal exits and protective exits explicitly.
- Send approved orders through Alpaca, starting with paper trading. Judge the strategy by net returns after trading costs, drawdowns, and results against buy-and-hold across multiple periods.

## Roadmap

- [x] **Phase 1: honest harness.** Package layout, locked dependencies, causal feature library, open-to-open labels, purged and embargoed walk-forward, locked holdout, next-open backtester with costs, benchmarks and random baselines, trial log, tests, CI.
- [x] **Phase 1b: harness extras.** Parquet cache with provenance metadata, NYSE calendar alignment (`exchange_calendars`), MLflow tracking, deflated Sharpe in reports, mypy and pre-commit, a Dockerfile.
- [ ] **Phase 2: broaden and decide.** A point-in-time multi-stock universe, ranked or volatility-scaled targets, and confidence-based sizing. Make a go/no-go call against the gates. Stopping here is a valid outcome.
- [ ] **Phase 3: paper execution.** A daily job running signal, then risk engine, then `alpaca-py` orders, with idempotent `client_order_id`, reconciliation, a kill switch, alerts and a ledger. Paper keys only.
- [ ] **Phase 4: LLM research features.** Collect logged, timestamped LLM scores going forward. Evaluate them as a feature and as a buy filter.
- [ ] **Phase 5: small live.** Only after every gate passes, with a separate account, keys and config.
