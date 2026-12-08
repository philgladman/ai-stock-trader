# AI Stock Trader

Research harness for machine-learning trading signals, built so that a backtest result means something. Phase 1 replaced the original four scripts with one package, one feature library, one backtester and a leak-free evaluation protocol. There is no LLM and no order placement yet. Those come later, and only if the harness shows an edge worth trading.

> **Status:** research only. All results below are **exploratory**: six hand-picked tickers, about 3.3 years of out-of-sample data each, and 30+ logged trials. No configuration passes the bar (DSR ≥ 0.95 vs cash, beats SPY, beats random portfolios at p < 0.05) on a pre-registered test (see [Baseline](#baseline-results)). Don't trade real money on it.

## Architecture

```
src/trader/
  config.py          typed config (pydantic) loaded from configs/*.yaml
  data/              store.py (range-checked Parquet cache + provenance), snapshots.py (immutable snapshots), quality.py (bar checks), calendar.py (NYSE sessions), availability.py (when each source is final), prices.py (raw prices and corporate actions), rates.py (T-bill cash rate), yahoo.py, alpaca.py
  features/          technical.py, cross_asset.py, build.py: causal features only
  labels.py          open-to-open forward-return labels matching the fills
  cv.py              purged + embargoed walk-forward, locked holdout
  models.py          model registry; a fresh sklearn pipeline per fold
  dataset.py         features + labels + bars for one ticker
  backtest/          ledger.py (one continuous OOS ledger, random portfolios), engine.py (per-window fills), costs.py, metrics.py (incl. PSR / deflated Sharpe)
  evaluate.py        walk-forward, holdout scoring, training + model card
  trials.py          fixed trial ledger and DSR trial counts
  holdout_guard.py   one-shot claim for the pinned holdout
  prereg/            locked Phase 2 pre-registration and committed trial log
  tracking.py        MLflow runs for evaluate / holdout / train
  redact.py          masks credentials in every dump, print and record
  cli.py             `trader` command
configs/             default.yaml (AAPL, pre-registered features), multi_ticker.yaml, legacy_test_selected.yaml (optimistic)
tests/               no-look-ahead, calendar/store, cash rate, labels/CV, fills, ledger + nulls, DSR, tracking, secrets redaction, end-to-end (synthetic, no network; `fixtures/offline_eval/` is the committed cache the image evaluates)
Dockerfile           slim, non-root image with `trader` as the entrypoint
```

Data flow: `download bars -> Parquet cache (+ metadata) -> every NYSE session a row (tradable flag) -> features on adjusted prices (per asset, native calendar) -> as-of align to target sessions, respecting each source's availability -> labels in sessions -> purged walk-forward (folds pick the model per date) -> one continuous OOS ledger with T-bill cash -> buy-and-hold, SPY, cash and random portfolios through the same ledger -> report + DSR -> trial log + MLflow`.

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
trader train                                     # fit on the dev period, save model + card (artifacts/models/<ticker>/<model_id>)
trader holdout                                   # score the locked holdout ONCE (see rules)
trader evaluate --no-tracking                    # skip MLflow for a throwaway run
pytest && ruff check . && ruff format --check . && mypy
```

Optional: `pre-commit install` runs the hygiene hooks, gitleaks (on staged changes), ruff and mypy on every commit (`pre-commit run --all-files` to check everything; `pre-commit run gitleaks-history --hook-stage manual --all-files` scans the whole git history). Secret rules are gitleaks' defaults plus Alpaca key IDs and secrets (`.gitleaks.toml`).

CI (pull requests only) runs Lint, Type check and Test on Python 3.12 and 3.13 in the `lint + test` jobs; the 3.13 job also runs the pre-commit hygiene hooks (ruff and mypy are skipped there because they have their own steps) a gitleaks secret scan of the full git history and a `pip-audit` scan of every lock; its pre-commit environments are cached. A separate `build` job builds the Docker image with a buildx layer cache, smoke-tests it and runs one offline `trader evaluate` inside it, with networking off, on the committed synthetic fixture in `tests/fixtures/offline_eval/`. Dependabot (`.github/dependabot.yml`) proposes weekly updates for Actions, the Docker base digest and pip.

Three locks are generated from `pyproject.toml` with hashes. Regenerate all three together:

- `requirements.txt`: the research runtime, which the Docker image installs. No broker SDK.
- `requirements-alpaca.txt`: the research runtime plus `alpaca-py`, for `data.source: alpaca`.
- `requirements-dev.txt`: everything, plus pytest, ruff, mypy, pre-commit, pip-audit and stubs.

```bash
uv pip compile pyproject.toml --python-version 3.12 --universal --generate-hashes -o requirements.txt
uv pip compile pyproject.toml --extra alpaca --python-version 3.12 --universal --generate-hashes -o requirements-alpaca.txt
uv pip compile pyproject.toml --extra alpaca --extra dev --python-version 3.12 --universal --generate-hashes -o requirements-dev.txt
```

`fastapi`, `uvicorn` and `starlette` appear in every lock because `mlflow-skinny` 3 requires them. The trader never starts a server.

Alpaca's SDK is `alpaca-py`. The old pin, `alpaca==1.0.0`, was an unrelated PyPI package. Copy [.env.example](.env.example) to `.env` and set the paper or live keys. `data.source: alpaca` and any later order path use:

- `ALPACA_PAPER_API_KEY_ID` and `ALPACA_PAPER_API_SECRET_KEY` when `trading.mode` is `paper` (the default)
- `ALPACA_LIVE_API_KEY_ID` and `ALPACA_LIVE_API_SECRET_KEY` only when *both* `trading.mode: live` and `ALPACA_ALLOW_LIVE=1` are set

Live mode fails loudly if either gate is missing. Paper mode never reads the live keys, even if `ALPACA_ALLOW_LIVE` is set. The generic names `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` are no longer read.

Generated data (`data/`), results (`artifacts/`) and the MLflow store (`mlruns/`) are git-ignored.

### Data cache

`trader download` writes one Parquet file per ticker to `data/raw/<source>/1d/<TICKER>.parquet` (for example `data/raw/yahoo/1d/AAPL.parquet`). Each file carries metadata in its Parquet schema: source, interval, adjusted, download time (UTC), the requested start and end, row count, first and last date, a content hash, the quality report and the package version. `trader download` prints it with a one-line quality summary per ticker. Files from the old flat layout (`data/raw/AAPL.parquet`) are ignored; run `trader download` once.

**Range-checked cache.** Every load checks the cache against the range the config asks for (`data.start`/`data.end`, or `data.period` counted back from today). A cache that covers it is used as is. Online, a cache that ends before the last closed session is updated incrementally: the last few sessions are fetched again, and if they differ from the cache (Yahoo re-adjusted the history after a dividend or split) the ticker is downloaded again in full rather than stitched. A cache that starts too late is downloaded in full. With `--offline`, a cache that starts too late or misses an explicit `data.end` is an error (`RangeMismatchError`); one that merely ends before the last session is used with a warning. An explicit `data.start`/`data.end` also trims the returned bars to that range.

**Batched downloads.** Tickers are fetched in batches of 20, each retried up to three times with exponential backoff; a batch that keeps failing is retried ticker by ticker. Failures are reported per ticker, and every ticker that did download is still cached. A ticker whose update failed falls back to its cache with a warning, except under `trader download` (a refresh), which exits non-zero and lists every failure.

**Immutable snapshots.** The working copy above is replaced on refresh, but every version is also kept under `data/snapshots/objects/<content_hash>.parquet`, named by its content hash and never overwritten. Each `evaluate`, `holdout`, `train` and `download` run writes a manifest, `data/snapshots/manifests/<snapshot_id>.json`, listing every input it used (target tickers, context series, the benchmark and the cash series) with its object hash, the holdout cut and per-series quality flags. `trader.data.snapshots.load_snapshot(snapshot_id, "data/snapshots")` returns exactly those frames, however often the cache has been refreshed since. The snapshot id is the same `snapshot_hash` that trial and prediction ledgers have always recorded. `data.snapshot_dir` moves the store; like `data.cache_dir`, it is not part of the experiment hash.

**Model ids.** `trader train` saves to `artifacts/models/<ticker>/<model_id>`, where the id hashes the experiment hash, the code hash and the content hash of every input series, context included. A refit on refreshed data, or with a different context series, gets a new directory instead of overwriting the old model. The model card records `model_id`, `code_hash`, the per-input hashes and the inputs' snapshot id.

**Bar quality** (`trader.data.quality`). Dropped before use: bars with a zero or negative open, high, low or close (CL=F settled at -37.63 on 2020-04-20), bars dated on a weekend (vendor partial prints), and bars dated after the last *closed* NYSE session as of the download time (close plus 30 minutes), so an intraday download never caches a partial bar. Flagged in the report but kept: high/low inconsistent with open/close, close-to-close moves above 50%, and the same non-zero volume five or more sessions in a row. Rate series (`^IRX`, `^FVX`, `^TNX`, `^TYX`) are yields, so zero or negative values there are flagged, not dropped. The checks run on download and again on every read, so caches written before them are cleaned too.

### Cash rate

Uninvested cash earns the 3-month Treasury bill rate from FRED series [DTB3](https://fred.stlouisfed.org/series/DTB3) (free, no API key). `trader evaluate` and `trader holdout` refresh it into `data/raw/fred/DTB3.parquet` (with `--offline`, the cache is used). The discount-basis rate is converted to a bond-equivalent yield and accrued on calendar days; cash held from session t-1 to t earns the rate of session t-1. Yahoo `^IRX` is a cross-check (sessions more than `backtest.cash_crosscheck_bps`, default 10 bps, apart are counted and printed) and the fallback if FRED is unreachable and nothing is cached; the report says which source was used. The cash series is part of the data snapshot hash. `backtest.cash: zero` turns it off (tests only).

### Sessions, availability and raw prices

**Every session is a row.** The traded ticker is put on the real NYSE calendar (`exchange_calendars`, `XNYS`): bars on non-session days are dropped, and a session with no bar is kept as a row with NaN prices and `tradable = False`, never filled. The horizon, holding periods and label spans count sessions, so a 5-session hold is 5 sessions even when a bar is missing. The pre-registered missing-session policy (`missing_sessions` in `phase2.yaml`) is applied and every event is logged: no decision is made on a session without a bar; an entry due on a session without a bar is **skipped** (a single-ticker run has no "next ranked eligible" name to replace it, so nothing is bought rather than buying a session later); an exit due on one is **carried to the next open** with a bar. Labels follow the same rules, and a carried exit extends the label span used for purging. Each run reports the sessions without a bar, entries skipped and exits carried. Buy-and-hold baselines buy at the first open with a bar; random portfolios get the same skip and carry rules.

**Availability.** Decisions are made at 4:30 PM ET after the close and filled at the next open. A context value dated t feeds the decision on t only if its source is final by then (`trader.data.availability`): US stocks and ETFs at 4:00 PM, `^VIX` at 4:15 PM, Cboe Treasury yields at 3:00 PM; futures (`=F`) and ICE indices such as `DX-Y.NYB` at 5:00 PM, so they are used from the next session; unknown `^` symbols are treated as late. Context series otherwise keep their own calendars and are joined *as of* each session, going stale after `max_ffill_days` sessions.

**Raw prices for execution.** The Yahoo source stores, next to the adjusted OHLC, the raw traded OHLC (`raw_open` ... `raw_close`), the dividend per share and the split ratio on their ex-dates (`trader.data.prices`). Features and labels use adjusted prices; the ledger buys and sells at raw prices, multiplies shares on a split and reinvests a dividend at the ex-date open as a dividend reinvestment plan would, so a held position earns what the adjusted series says up to the reinvestment price. Downloads check that the adjusted closes rebuilt from raw prices and actions match Yahoo's (`raw_adjusted_mismatch` in the quality report). Cache files written before this have no raw prices: online loads download them again, offline runs fall back to adjusted execution with a warning, and the report prints which basis each ticker used.

**Alpaca is not a research source.** `data.source: alpaca` uses Alpaca's free IEX feed, a small share of consolidated volume, with history from 2016. Research and the pre-registration stay on Yahoo. Alpaca bars are cached under their own alias (`data/raw/alpaca_iex/`) and research commands warn when it is selected; a proxy series from Alpaca must get its own context alias if it ever feeds a model.

### Experiment tracking (MLflow)

`trader evaluate`, `trader holdout` and `trader train` each log an MLflow run: the flattened config, git SHA, experiment hash, data snapshot hash, per-fold metrics (step = fold) and per-ticker summary metrics, plus `config.json` and `results.json`. The default store is a local SQLite database at `mlruns/mlflow.db` with artifacts in `mlruns/artifacts/`. (MLflow 3 no longer accepts the plain `./mlruns` file store by default.) To log elsewhere, set `tracking.uri` in the config or `MLFLOW_TRACKING_URI`; turn tracking off with `tracking.enabled: false` or `--no-tracking`. A `tracking.uri` may carry credentials (`https://user:token@host`): it is hidden from `repr`, the printed URI is redacted, and `config.json`, run tags, trial and holdout records, model cards and `--json` output all go through `trader.redact`, so a password or token never reaches stdout or disk. `tests/test_secrets.py` checks this with a fake secret.

The project depends on `mlflow-skinny`, which logs runs but has no UI. To browse runs:

```bash
pip install mlflow   # full package, adds the UI server
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --default-artifact-root mlruns/artifacts
```

The trial ledger and the holdout guard log are in fixed locations, independent of `artifacts_dir`: the committed trial record `src/trader/prereg/trial_ledger.jsonl` plus the runtime logs `ledgers/trials.jsonl` and `ledgers/holdout_log.jsonl` (git-ignored; back them up). Each record carries its MLflow run id and a run manifest. The old `artifacts/trials.jsonl` and `artifacts/holdout_log.jsonl` are historical only.

### Docker

```bash
docker build -t ai-stock-trader .
docker build --build-arg REQUIREMENTS=requirements-alpaca.txt -t ai-stock-trader:alpaca .   # with alpaca-py
docker run --rm ai-stock-trader --help
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/artifacts:/app/artifacts" \
  -v "$PWD/ledgers:/app/ledgers" -v "$PWD/mlruns:/app/mlruns" ai-stock-trader evaluate
```

The image uses `python:3.15-slim` pinned by digest, installs `requirements.txt` with `--require-hashes`, runs as a non-root user (uid 10001) and contains no secrets. For `data.source: alpaca`, build with `requirements-alpaca.txt` and pass keys at run time with `--env-file .env`. Mount `ledgers/` to keep the trial and holdout records. CI builds the image on every PR in the separate `build` job and runs one offline evaluation inside it.

## Honest-evaluation rules

These rules are enforced in code and covered by tests. Changing them invalidates comparisons with earlier results.

1. **Features are causal.** A feature at date t uses only bars dated t or earlier. Tests recompute features on truncated and future-shocked data and require identical values at t (`tests/test_no_lookahead.py`).
2. **Features don't depend on the download start.** Cumulative indicators are replaced with rolling ones: `vwap_ratio_20` and `obv_flow_20` instead of cumulative VWAP and OBV. The old `vwap_ratio` drifted from 1.11 to 3.09 over 10 years and acted as a clock. A test rejects any feature whose value changes when history starts later.
3. **Context assets are aligned without peeking.** Each asset's features are computed on its own calendar, then forward-filled onto the target's trading days, for at most `max_ffill_days`. Nothing is ever back-filled.
4. **Labels match execution.** The label at t is `open[t+1+h] / open[t+1] - 1`, the exact return of a trade signalled at close t, filled at the next open and time-exited h bars later. It depends on prices up to t+h+1, the label span.
5. **Purge and embargo.** In every walk-forward fold, each training label ends before the test window starts, and the gap is at least `embargo` bars. Config validation rejects `embargo < horizon + 1`.
6. **Locked holdout, pinned by date.** The holdout is 2025-12-04 to 2026-12-04, fixed in the pre-registration (`src/trader/prereg/phase2.yaml`). Development out-of-sample ends 2025-11-03, with 21 embargo sessions before the holdout. Earlier the holdout was "the last 252 cached rows", so every data refresh moved it. Research commands (`features`, `evaluate`, `train`) cut every series before 2025-12-04. `trader holdout` is the only path that reads it: it takes a file lock, writes a claim record before scoring, and refuses if the pinned holdout was already claimed or scored unless you pass `--force` (recorded as forced). `trader train --include-holdout` is refused until then. Pick features, labels and models on walk-forward results only.
7. **Realistic fills and costs.** Signals are known at the close and fill at the next open. Costs are `commission_bps` plus `slippage_bps` per side, 5 + 5 by default, charged only on real trades. A signal on the last bar is never filled. A position still open at the end of the out-of-sample period is sold at the last close, net of costs.
8. **One continuous ledger.** Walk-forward folds only decide which model makes each dated prediction. All out-of-sample predictions are replayed through one account (`trader.backtest.ledger`): positions and cash carry across fold boundaries, idle cash earns the T-bill rate, and there is one daily equity curve. Compounding separately simulated folds, each starting in cash and sold at its last close, dropped the returns between folds: AAPL buy-and-hold over 2022-08-03 to 2025-11-03 was +71.0% stitched against +64.5% for real. Per-fold numbers (`folds_beating_bh`, `mean_fold_excess_vs_bh` and the per-fold table) are diagnostics only.
9. **Benchmarks through the same ledger.** Target buy-and-hold, SPY buy-and-hold and all-cash run through the same ledger, costs and cash rate. The skill test is `n_random` (default 1,000, seed 20261207) random portfolios matched on exposure and turnover: the same number of round trips with the same holding lengths, placed at random times under the same rules. The statistic is net Sharpe vs cash, and `random_p_value` = (1 + draws at or above the candidate) / (n + 1). Beating them is what shows timing skill rather than just being invested.
10. **Every trial counts.** Each `trader evaluate` run appends its config, code hash, run manifest, data snapshot and results to the fixed trial ledger (`ledgers/trials.jsonl`; the committed history is `src/trader/prereg/trial_ledger.jsonl`). With enough configs, something always looks good by luck, so every summary reports the **deflated Sharpe ratio** (Bailey & López de Prado, 2014). A trial is one distinct (config, code hash, ticker), so re-running an identical config on identical code is not a new trial, but changing the code is. Two DSRs are computed. `dsr_phase2_only` counts Phase 2 trials only, with N at least 1 and the cross-trial Sharpe variance floored at an annualised SD of 0.36. `dsr_all_trials` counts every logged trial, including the 21 retired single-ticker trials from before the continuous ledger and trials #13 and #14; its cross-trial variance uses all of those Sharpes, floored the same way. The headline `dsr` depends on the run: only a registered Phase 2 trial (`trader evaluate --phase2`, logged with `trial_class: phase2`) gets `dsr_phase2_only` as its headline. Every other run is exploratory, and its headline `dsr` is the all-trials-deflated `dsr_all_trials`; `dsr_phase2_only` is then a labelled secondary column. An undeflated N = 1 DSR is never the headline of an exploratory run. The summary records which one is the headline in `dsr_headline`. All Sharpe ratios are net of costs and in excess of cash. A DSR below 0.95 means the result is not distinguishable from selection luck.
11. **Fresh models per fold.** Pipelines (median imputer, scaler, model) are built new for every fit, and imputation statistics come from training rows only.

Known limits that remain: yfinance is unofficial and its adjusted history changes after dividends, which is why model cards store per-input hashes and runs record an immutable data snapshot that can be reloaded. Results are fragile to that: a re-download whose prices differed by at most 0.0002 moved AAPL from +4.23% (4 of 5 folds) to +3.88% (3 of 5). The tickers are a hindsight universe, picked in 2026. The default feature set is pre-registered (technical plus SPY and VIX, no peer stocks). The original 20 features, in `configs/legacy_test_selected.yaml`, were chosen with test-set importance; treat those results as optimistic. Context series close at different times; each is used only once it is final at the 4:30 PM ET decision time, and fills happen at the next open.

## Phase 2 pre-registration and trial log

`src/trader/prereg/phase2.yaml` records the Phase 2 design before any Phase 2 result exists. It lives inside the package so the wheel and the Docker image carry it. It locks when this PR merges; changing a value afterwards is a new pre-registration.

| Item | Pre-registered value |
| --- | --- |
| Portfolio | Top K = 50, equal weight (2% each), rebalanced every 20 sessions |
| Label | Cross-sectional rank of the 20-session open-to-open return (20-day horizon kept by reasoning, not searched) |
| Model | One HistGradientBoosting regressor, refit annually on an expanding window |
| Missing sessions | Skipped |
| Costs | 10 bps per side (5 commission + 5 slippage); 20 bps per side stress test, reported only |
| Eligibility | Price ≥ $5, 60-day median dollar volume ≥ $10M, ≥ 252 sessions of history |
| Cash | FRED DTB3 |
| Pass bar | DSR ≥ 0.95 after costs vs cash, beats SPY, beats matched random portfolios at p < 0.05 |
| Test window | Dev out-of-sample 2015-01-02 to 2025-11-03 |
| Holdout | 2025-12-04 to 2026-12-04, scored once, as a confirmation |
| Old trials | The 21 old single-ticker trials are retired; the DSR is also reported counting them |

**Holdout confirmation rule (confirmed by the repo owner on 2026-12-07, as written):** the holdout is scored once. Proceed to paper trading only if the holdout net return beats cash **and** the candidate ranks above the median random portfolio. A failed confirmation stops the project (`holdout_confirmation.status: confirmed`).

**Trial log.** `src/trader/prereg/trial_ledger.jsonl` is the committed record of the 14 runs logged before the lock:

| Trial | Classification | Notes |
| --- | --- | --- |
| #1-#12 | Retired exploratory | 21 distinct (config, ticker) single-ticker trials, stitched folds, Sharpe vs zero |
| #13 | Accidental exploratory | MLflow run `12d007fd`, 4:03 PM ET on 2026-12-07. Read `main`'s configs (100 random portfolios) and used the Yahoo `^IRX` cash fallback because FRED timed out. Counts as a trial. |
| #14 | Clean exploratory | MLflow run `4bf25491`, two minutes later. FRED DTB3 cash, 1,000 random portfolios. |

Together they are 33 distinct trials, all exploratory. No Phase 2 trial has been run. Early trials have no MLflow id, so MLflow cannot rebuild the count on its own; the committed ledger is the record.

## Baseline results

**Exploratory, not evidence.** Six hindsight-picked large caps, about 3.3 years of out-of-sample data each, and 33 distinct trials in the log. Read these as a check that the harness works, not as a finding.

From `trader evaluate -c configs/multi_ticker.yaml` on Yahoo data downloaded Dec 6, 2026 (trial 14, data snapshot `a5703e741f32aa68`, which includes the cash series). HistGradientBoosting, pre-registered features, 20-bar horizon, embargo 21 bars, 10 bps per side, 5 folds. One continuous ledger over the development out-of-sample period, 2022-08-03 to 2025-11-03 (817 sessions). Cash earned FRED DTB3, 4.86% a year on average (+16.6% over the period). Sharpe is net of costs and in excess of cash. SPY buy-and-hold returned +72.2% (Sharpe 0.80). Random portfolios: 1,000 draws matched on exposure and turnover. The holdout, Dec 2025 to Dec 2026, is still unscored.

| Ticker | Total return (strategy / B&H) | Excess vs SPY | Sharpe vs cash (strategy / B&H) | Max DD (strategy / B&H) | Exposure | Random p | DSR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AAPL | +106.1% / +64.5% | +33.9% | 0.87 / 0.52 | −27.6% / −33.4% | 90% | 0.003 | 0.53 |
| MSFT | +101.0% / +88.1% | +28.8% | 0.92 / 0.71 | −24.2% / −26.8% | 73% | 0.065 | 0.56 |
| NVDA | +508.1% / +997.1% | +435.9% | 1.33 / 1.59 | −43.8% / −41.6% | 85% | 0.675 | 0.82 |
| JPM | +144.3% / +197.2% | +72.1% | 1.15 / 1.34 | −23.5% / −24.4% | 83% | 0.325 | 0.72 |
| XOM | +81.3% / +40.6% | +9.1% | 0.74 / 0.36 | −18.0% / −18.9% | 80% | 0.036 | 0.43 |
| JNJ | +8.6% / +17.3% | −63.6% | −0.08 / 0.10 | −20.8% / −17.4% | 73% | 0.556 | 0.05 |

No DSR reaches 0.95 (hurdle `sr0_annual` = 0.84 with 33 trials). AAPL and XOM beat their matched random portfolios at p < 0.05, but those are two of six tickers after many configs, so this is not a pass. Before the continuous ledger, the same run reported AAPL +3.88% mean excess per fold and a Sharpe of 1.00 against zero; per-fold numbers are now diagnostics only.

The optimistic `configs/legacy_test_selected.yaml` (20 columns chosen with test-set importance) has not been re-run through the ledger; its Phase 1 numbers are retired. It is also the only config that uses CL=F (oil), and the bar quality checks now drop CL=F's -37.63 settlement on 2020-04-20, so a re-run would not reproduce those numbers in any case. Its oil (CL=F) and dollar-index (DX-Y.NYB) features are now also joined one session later, because those series are not final at the 4:30 PM ET decision time.

## Goals

- Run once per trading day without routine human input. Use a saved model and the latest completed bar to generate a `BUY`, `SELL`, or `HOLD` signal.
- Produce an independent stock-research signal from information available at decision time, such as timestamped news, earnings releases, and filings. Require both signals to say `BUY` before opening a position. Define normal exits and protective exits explicitly.
- Send approved orders through Alpaca, starting with paper trading. Judge the strategy by net returns after trading costs, drawdowns, and results against buy-and-hold across multiple periods.

## Roadmap

- [x] **Phase 1: honest harness.** Package layout, locked dependencies, causal feature library, open-to-open labels, purged and embargoed walk-forward, locked holdout, next-open backtester with costs, benchmarks and random baselines, trial log, tests, CI.
- [x] **Phase 1c: continuous ledger.** One out-of-sample ledger across folds, T-bill cash (FRED DTB3), Sharpe/DSR vs cash, SPY and cash through the same ledger, random portfolios matched on exposure and turnover.
- [x] **Phase 1b: harness extras.** Parquet cache with provenance metadata, NYSE calendar alignment (`exchange_calendars`), MLflow tracking, deflated Sharpe in reports, mypy and pre-commit, a Dockerfile.
- [ ] **Phase 2: broaden and decide.** A point-in-time multi-stock universe, ranked or volatility-scaled targets, and confidence-based sizing. Make a go/no-go call against the gates. Stopping here is a valid outcome.
- [ ] **Phase 3: paper execution.** A daily job running signal, then risk engine, then `alpaca-py` orders, with idempotent `client_order_id`, reconciliation, a kill switch, alerts and a ledger. Paper keys only.
- [ ] **Phase 4: LLM research features.** Collect logged, timestamped LLM scores going forward. Evaluate them as a feature and as a buy filter.
- [ ] **Phase 5: small live.** Only after every gate passes, with a separate account, keys and config.
