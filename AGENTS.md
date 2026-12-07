# Agent rules for ai-stock-trader

Conventions for anyone (human or agent) changing this repo.

## Workflow

- Work only on feature branches. Open a PR to `main`; the repo owner reviews and merges it.
- Never push to `main`, never merge, never force-push.
- Commits must be GPG-signed and show as Verified on GitHub.
- Use Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `ci:`, `refactor:`, `style:`, `build:`) and keep commits small and logical.
- Ask the repo owner before writing to the repo. The token is scoped to this repo only; never print it or any other secret, and never commit `.env`.
- Never touch the repo owner's work GitHub organization.
- `main` is protected: pull request required, signed commits required, required checks must be up to date, no force-push, no deletion.

## CI and tests

- CI is GitHub Actions on `pull_request` only (`.github/workflows/ci.yml`). Do not add a push trigger; that doubles runs on every PR update.
- Required checks on `main` (do **not** rename these jobs):
  - `lint + test (py3.12)`
  - `lint + test (py3.13)`
  - `build`
- Run tests locally only as much as needed to get green, then rely on Actions.

```bash
python -m pip install --require-hashes -r requirements-dev.txt
python -m pip install --no-deps -e .
pytest && ruff check . && ruff format --check . && mypy
pre-commit install            # optional: hygiene, gitleaks (staged changes), ruff and mypy on each commit
```

- Each `lint + test` job runs: install locked deps, Lint (ruff), Type check (mypy on `src/trader`, config in `pyproject.toml`), Test (pytest). The py3.13 job also runs the pre-commit hygiene hooks (`SKIP=ruff-check,ruff-format,mypy pre-commit run --all-files`) and a gitleaks scan of the full git history (`pre-commit run gitleaks-history --hook-stage manual --all-files`), so whitespace, EOF, YAML/TOML, private-key or secret findings fail CI; run both before pushing.
- Secret scanning uses gitleaks with its default rules plus Alpaca key rules in `.gitleaks.toml`. A finding in a pushed commit cannot be fixed by deleting the file: rotate the credential and tell the repo owner. Never rewrite history or force-push to hide it, and never add a real key to an allowlist.
- A separate `build` job (check name `build`, runs in parallel) builds the Docker image, runs `trader --help` in it and checks it runs as uid 10001. `build` is a required check on `main`, alongside the two `lint + test` jobs; don't rename it either.
- Prefer adding new checks as steps inside an existing job; a new job is a new check name the repo owner must decide whether to require.
- New code in `src/trader` needs type annotations (`disallow_untyped_defs`). Prefer fixing types over `# type: ignore`; unused ignores fail.
- Tests use synthetic fixtures and must not need the network. MLflow is redirected to a temp store by an autouse fixture; tests must not write to the repo's `mlruns/`.

## Package and CLI

Layout is `src/trader/`: `data/` (`store.py`, `calendar.py`, sources), `features/`, `labels.py`, `cv.py`, `models.py`, `dataset.py`, `backtest/`, `evaluate.py`, `tracking.py`, `alpaca_auth.py`, `cli.py`, `config.py`. Typed config lives in `configs/*.yaml`.

Install (Python 3.12+). Runtime lock is `requirements.txt`; dev lock (adds pytest, ruff, mypy, pre-commit, stubs) is `requirements-dev.txt`. After changing dependencies in `pyproject.toml`, regenerate both with the `uv pip compile` commands in the README. Both are hash-pinned from `pyproject.toml` via `uv pip compile`. The `alpaca` extra (`alpaca-py`) is optional.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install --require-hashes -r requirements-dev.txt
python -m pip install --no-deps -e .          # runtime only: -r requirements.txt
# optional Alpaca SDK: pip install -e '.[alpaca]'
```

`trader` subcommands: `download`, `features`, `evaluate`, `holdout`, `train`. Examples: `trader evaluate`, `trader evaluate -c configs/multi_ticker.yaml`. Generated bars, results and the MLflow store go in `data/`, `artifacts/` and `mlruns/`, which are gitignored; rebuild them with the CLI, do not commit them.

- Bar cache: `data/raw/<source>/1d/<TICKER>.parquet`, with provenance (source, download time, content hash) in the Parquet schema metadata. Read and write it only through `trader.data.store`.
- Calendar: the traded ticker is conformed to NYSE sessions (`exchange_calendars`, `XNYS`); context series are joined as of each session with `align_to_calendar`. Never back-fill.
- Tracking: evaluate, holdout and train log MLflow runs (default `sqlite:///mlruns/mlflow.db`; override with `tracking.uri` or `MLFLOW_TRACKING_URI`; `--no-tracking` to skip). Keep `tracking` out of the experiment hash.
- Docker: `Dockerfile` (python:3.13-slim by digest, hash-locked deps, non-root, entrypoint `trader`). Never bake secrets into the image; pass them with `--env-file`. Bump the base digest deliberately.

## Features and evaluation

- Default features are the pre-registered a-priori set (technical + SPY/VIX, no peer stocks) in `configs/default.yaml` and `src/trader/config.py` (`DEFAULT_FEATURES`).
- `configs/legacy_test_selected.yaml` is the original 20 columns, likely chosen with test-set importance. Treat those results as optimistic; do not use them to pick models, labels, or features.
- Features at date `t` may use only bars dated `t` or earlier. Rolling VWAP/OBV only; no cumulative indicators that depend on the download start.
- Labels match execution: `open[t+1+h] / open[t+1] - 1` (signal at close `t`, fill at next open, time-exit after `h` bars). Label span is `horizon + 1`.
- Walk-forward is purged and embargoed: `cv.embargo` must be `>= horizon + 1` (config rejects anything smaller).
- Locked holdout is the most recent `holdout_bars` (default 252, ~12 months). It is excluded from every fold. `trader holdout` scores it once; a second scoring is refused unless you pass `--force`.
- Headline results come from one continuous out-of-sample ledger (`trader.backtest.ledger`): every dated OOS prediction replayed in one account, positions and cash carried across folds, next-open fills, `commission_bps` + `slippage_bps` per side (5 + 5 default) on real trades only. Never compound separately simulated folds; per-fold numbers are diagnostics only.
- Idle cash earns FRED DTB3 (lagged one session, bond-equivalent yield, calendar-day accrual) cached at `data/raw/fred/DTB3.parquet`, with Yahoo `^IRX` as cross-check and fallback. Sharpe, PSR and DSR are net of costs and in excess of cash. `backtest.cash: zero` is for tests only; evaluate and holdout refuse `dtb3` without a cash series.
- Report vs target buy-and-hold, SPY and cash (all through the same ledger) and vs `n_random` (1,000, fixed seed) random portfolios matched on exposure and turnover, with `random_p_value`.
- Tests never hit the network: use fixtures for prices and the cash rate. `tests/test_ledger.py` has an optional real-AAPL regression that runs only where the Yahoo cache exists (`TRADER_REAL_DATA_DIR`, default `data/raw`).
- Every `trader evaluate` run appends to `artifacts/trials.jsonl` (with its MLflow run id and data snapshot hash). Summaries report `n_trials` (distinct config x ticker pairs in the log), `psr`, `dsr` and `sr0_annual`. Report `n_trials`, DSR and the random-portfolio p-value with any result, label single-ticker results exploratory, and do not delete or rewrite the trial log to make results look better. Do not score the holdout to compare configs; the guard lives in `artifacts/holdout_log.jsonl`.

## Alpaca credentials

`trading.mode` defaults to `paper`. Copy `.env.example` to `.env`; never commit `.env`.

- Paper: `ALPACA_PAPER_API_KEY_ID`, `ALPACA_PAPER_API_SECRET_KEY`
- Live: `ALPACA_LIVE_API_KEY_ID`, `ALPACA_LIVE_API_SECRET_KEY`
- Live also requires `trading.mode: live` **and** `ALPACA_ALLOW_LIVE=1` (or `true`/`yes`/`on`). Either gate missing fails loudly. Paper mode never reads the live keys. The old names `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` are not read.

There is no order placement in this phase. Paper trading and live orders come later, and only after the repo owner says so.
