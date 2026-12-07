# Agent rules for ai-stock-trader

Conventions for anyone (human or agent) changing this repo.

## Workflow

- Work only on feature branches. Open a PR to `main`; Phillip reviews and merges it himself.
- Never push to `main`, never merge, never force-push.
- Commits must be GPG-signed and show as Verified on GitHub. Author is Phillip Gladman, email `phillipegladman+grok_bot@gmail.com`.
- Use Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `ci:`, `refactor:`, `style:`, `build:`) and keep commits small and logical.
- Ask Phillip before writing to the repo. The token is scoped to this repo only; never print it or any other secret, and never commit `.env`.
- Never touch Phillip's work GitHub organization.
- `main` is protected: pull request required, signed commits required, required checks must be up to date, no force-push, no deletion.

## CI and tests

- CI is GitHub Actions on `pull_request` only (`.github/workflows/ci.yml`). Do not add a push trigger; that doubles runs on every PR update.
- Required checks on `main` (do **not** rename these jobs):
  - `lint + test (py3.12)`
  - `lint + test (py3.13)`
- Run tests locally only as much as needed to get green, then rely on Actions.

```bash
python -m pip install --require-hashes -r requirements-dev.txt
python -m pip install --no-deps -e .
pytest && ruff check . && ruff format --check .
```

Tests use synthetic fixtures and must not need the network.

## Package and CLI

Layout is `src/trader/`: `data/`, `features/`, `labels.py`, `cv.py`, `models.py`, `dataset.py`, `backtest/`, `evaluate.py`, `alpaca_auth.py`, `cli.py`, `config.py`. Typed config lives in `configs/*.yaml`.

Install (Python 3.12+). Runtime lock is `requirements.txt`; dev lock (pytest, ruff) is `requirements-dev.txt`. Both are hash-pinned from `pyproject.toml` via `uv pip compile`. The `alpaca` extra (`alpaca-py`) is optional.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install --require-hashes -r requirements-dev.txt
python -m pip install --no-deps -e .          # runtime only: -r requirements.txt
# optional Alpaca SDK: pip install -e '.[alpaca]'
```

`trader` subcommands: `download`, `features`, `evaluate`, `holdout`, `train`. Examples: `trader evaluate`, `trader evaluate -c configs/multi_ticker.yaml`. Generated bars and results go in `data/` and `artifacts/`, which are gitignored; rebuild them with the CLI, do not commit them.

## Features and evaluation

- Default features are the pre-registered a-priori set (technical + SPY/VIX, no peer stocks) in `configs/default.yaml` and `src/trader/config.py` (`DEFAULT_FEATURES`).
- `configs/legacy_test_selected.yaml` is the original 20 columns, likely chosen with test-set importance. Treat those results as optimistic; do not use them to pick models, labels, or features.
- Features at date `t` may use only bars dated `t` or earlier. Rolling VWAP/OBV only; no cumulative indicators that depend on the download start.
- Labels match execution: `open[t+1+h] / open[t+1] - 1` (signal at close `t`, fill at next open, time-exit after `h` bars). Label span is `horizon + 1`.
- Walk-forward is purged and embargoed: `cv.embargo` must be `>= horizon + 1` (config rejects anything smaller).
- Locked holdout is the most recent `holdout_bars` (default 252, ~12 months). It is excluded from every fold. `trader holdout` scores it once; a second scoring is refused unless you pass `--force`.
- Backtest fills at the next open, with `commission_bps` + `slippage_bps` per side (5 + 5 default). Report vs target buy-and-hold (same timing and costs), SPY, and exposure-matched random entry.
- Every `trader evaluate` run appends to `artifacts/trials.jsonl`. Report the trial count with results. Do not score the holdout to compare configs.

## Alpaca credentials

`trading.mode` defaults to `paper`. Copy `.env.example` to `.env`; never commit `.env`.

- Paper: `ALPACA_PAPER_API_KEY_ID`, `ALPACA_PAPER_API_SECRET_KEY`
- Live: `ALPACA_LIVE_API_KEY_ID`, `ALPACA_LIVE_API_SECRET_KEY`
- Live also requires `trading.mode: live` **and** `ALPACA_ALLOW_LIVE=1` (or `true`/`yes`/`on`). Either gate missing fails loudly. Paper mode never reads the live keys. The old names `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` are not read.

There is no order placement in this phase. Paper trading and live orders come later, and only after Phillip says so.
