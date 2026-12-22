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

- Each `lint + test` job runs: install locked deps, Lint (ruff), Type check (mypy on `src/trader`, config in `pyproject.toml`), Test (pytest). The py3.13 job also runs the pre-commit hygiene hooks (`SKIP=ruff-check,ruff-format,mypy pre-commit run --all-files`) and a gitleaks scan of the full git history (`pre-commit run gitleaks-history --hook-stage manual --all-files`), so whitespace, EOF, YAML/TOML, private-key or secret findings fail CI; run both before pushing. Its pre-commit environments are cached (`~/.cache/pre-commit`, keyed on `.pre-commit-config.yaml`). The py3.13 job also runs `pip-audit` over all three locks; a known vulnerability fails CI. Fix it by bumping the pin and regenerating the locks, not by ignoring the advisory, unless the repo owner agrees.
- Secret scanning uses gitleaks with its default rules plus Alpaca key rules in `.gitleaks.toml`. A finding in a pushed commit cannot be fixed by deleting the file: rotate the credential and tell the repo owner. Never rewrite history or force-push to hide it, and never add a real key to an allowlist.
- A separate `build` job (check name `build`, runs in parallel) builds the Docker image with buildx and a GitHub Actions layer cache, runs `trader --help` in it, checks it runs as uid 10001, and runs one offline `trader evaluate` inside the image (`--network none`) on the committed synthetic fixture `tests/fixtures/offline_eval/` (regenerate it with `python tests/fixtures/offline_eval/make_fixture.py`; never put real market data there). `build` is a required check on `main`, alongside the two `lint + test` jobs; don't rename it either.
- Prefer adding new checks as steps inside an existing job; a new job is a new check name the repo owner must decide whether to require.
- New code in `src/trader` needs type annotations (`disallow_untyped_defs`). Prefer fixing types over `# type: ignore`; unused ignores fail.
- Dependabot (`.github/dependabot.yml`) opens weekly update PRs for Actions, the Docker base digest and pip. Treat them like any PR: CI must pass, and pip updates must regenerate all three locks together.
- Tests use synthetic fixtures and must not need the network. MLflow is redirected to a temp store by an autouse fixture; tests must not write to the repo's `mlruns/`.

## Package and CLI

Layout is `src/trader/`: `data/` (`store.py`, `snapshots.py`, `parquet.py`, `quality.py`, `calendar.py`, `availability.py`, `prices.py`, `rates.py`, `universe.py`, `overrides.py`, sources), `features/`, `labels.py`, `cv.py`, `models.py`, `dataset.py`, `backtest/`, `evaluate.py`, `preflight.py`, `prepare.py`, `trials.py`, `holdout_guard.py`, `tracking.py`, `redact.py`, `prereg/`, `alpaca_auth.py`, `cli.py`, `config.py`. Typed config lives in `configs/*.yaml`.

Install (Python 3.12+). Three hash-pinned locks, all generated from `pyproject.toml` with the `uv pip compile` commands in the README; regenerate all three together after changing dependencies:

- `requirements.txt`: research runtime (what the Docker image installs). No broker SDK.
- `requirements-alpaca.txt`: the research runtime plus the `alpaca` extra (`alpaca-py`), for `data.source: alpaca`.
- `requirements-dev.txt`: everything, plus pytest, ruff, mypy, pre-commit, pip-audit and stubs.

`fastapi`, `uvicorn` and `starlette` are in every lock because `mlflow-skinny` 3 requires them; the trader never starts a server.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install --require-hashes -r requirements-dev.txt
python -m pip install --no-deps -e .          # runtime only: -r requirements.txt (or requirements-alpaca.txt)
```

`trader` subcommands: `download`, `features`, `evaluate`, `holdout`, `train`, `preflight-phase2`, `prepare-phase2`, `phase2-dev`, `backup`. Examples: `trader evaluate`, `trader evaluate -c configs/multi_ticker.yaml`. Generated bars, results and the MLflow store go in `data/`, `artifacts/` and `mlruns/`, which are gitignored; rebuild them with the CLI, do not commit them.

- Bar cache: `data/raw/<source>/1d/<TICKER>.parquet`, with provenance (source, download time, requested range, content hash, quality report) in the Parquet schema metadata. Read and write it only through `trader.data.store` (`load_bars`, or `load_bars_report` for the per-ticker status and failures). Loads are checked against the requested range; never serve a cache that does not cover it, and never let one failed ticker abort the others.
- Snapshots: every cached version is kept as a content-addressed object under `data/snapshots/objects/`, and every run that computes a data snapshot writes its manifest under `data/snapshots/manifests/` (`trader.data.snapshots`). Never overwrite or delete an object or a manifest. The snapshot id must stay `snapshot_hash` over the frames used, because trial and prediction ledgers already record it. `data.snapshot_dir`, like `data.cache_dir`, is a storage path and stays out of the experiment hash.
- Model ids: models are saved under `artifacts/models/<ticker>/<model_id>`, where `model_id` covers the experiment hash, the code hash and every input series' content hash (context included). Do not key saved models on the experiment hash alone.
- Bar quality: `trader.data.quality.clean_bars` runs on every download and read. It drops non-positive prices (not on rate series such as `^IRX`), weekend bars and bars after the last closed session, and flags OHLC inconsistencies, jumps above 50% and stale volume. Do not bypass it. If a quality change alters existing exploratory numbers, say so plainly; do not rewrite trial logs.
- Calendar: every NYSE session (`exchange_calendars`, `XNYS`) between the target's first and last bar is a row (`trader.data.calendar.session_rows`); a session without a bar has NaN prices and `tradable = False`. Never back-fill or forward-fill a traded name's prices, and never drop a missing session: horizons and holds count sessions. Context series are joined as of each session with `align_to_calendar`.
- Missing sessions follow the locked policy in `phase2.yaml` (`missing_sessions`): no decision without a bar; skip an entry due on a session without a bar (single-ticker runs have no next-ranked replacement); carry an exit to the next open with a bar; log every event. Do not invent another policy.
- Availability: a context value dated t may feed the 4:30 PM ET decision on t only if its source is final by then (`trader.data.availability`); otherwise it is used from t+1. Add new sources to that table with their real publication time; unknown sources are treated as late.
- Prices: features and labels use adjusted prices; execution (`run_ledger`) uses raw prices with dividends and splits when the bars carry them (`trader.data.prices`). Keep both in the cache; do not execute on adjusted prices when raw ones exist.
- Alpaca's free feed is IEX only; research stays on Yahoo. Alpaca bars are cached under `alpaca_iex/`, and a series from it needs its own context alias if it ever feeds a model.
- Tracking: evaluate and train log MLflow runs (default `sqlite:///mlruns/mlflow.db`; override with `tracking.uri` or `MLFLOW_TRACKING_URI`; `--no-tracking` to skip). Keep `tracking` out of the experiment hash.
- Secrets: never print, log or write a credential. `tracking.uri` may embed one, so it is hidden from `repr` and every dump goes through `trader.redact` (`Config.safe_dump()` for configs, `display_uri()` for the URI, `redact()` for records). Credential objects keep secrets out of `repr`. New code that writes or prints config or records must use these, and `tests/test_secrets.py` must keep passing.
- Docker: `Dockerfile` (python:3.15-slim by digest, hash-locked deps, non-root, entrypoint `trader`). Never bake secrets into the image; pass them with `--env-file`. The default image installs `requirements.txt`; `--build-arg REQUIREMENTS=requirements-alpaca.txt` adds the Alpaca SDK. Bump the base digest deliberately (Dependabot proposes it).

## Features and evaluation

- Default features are the pre-registered a-priori set (technical + SPY/VIX, no peer stocks) in `configs/default.yaml` and `src/trader/config.py` (`DEFAULT_FEATURES`).
- `configs/legacy_test_selected.yaml` is the original 20 columns, likely chosen with test-set importance. Treat those results as optimistic; do not use them to pick models, labels, or features.
- Features at date `t` may use only bars dated `t` or earlier. Rolling VWAP/OBV only; no cumulative indicators that depend on the download start.
- Labels match execution: `open[t+1+h] / open[t+1] - 1` (signal at close `t`, fill at next open, time-exit after `h` bars). Label span is `horizon + 1`.
- Walk-forward is purged and embargoed: `cv.embargo` must be `>= horizon + 1` (config rejects anything smaller).
- Holdout confirmation rule (confirmed by the repo owner on 2026-12-07): score the pinned holdout once; proceed to paper trading only if the holdout net return beats cash and the candidate ranks above the median random portfolio; a failed confirmation stops the project.
- Pre-registration: `src/trader/prereg/phase2.yaml` holds the locked Phase 2 values (K=50 equal weight, 20-session label and rebalance, one HistGradientBoosting regressor refit annually, costs, eligibility, DTB3 cash, pass bar, dates). It ships inside the package, so the Docker image uses the same file. It locks when PR 4 merges; changing any value after that is a new pre-registration and a new trial. Do not edit it to suit a result.
- Locked holdout is pinned by date in the pre-registration: 2025-12-04 to 2026-12-04, with development out-of-sample ending 2025-11-03 and 21 embargo sessions between them. It is no longer "the last `holdout_bars` rows", so a data refresh cannot move it (audit C2).
- Research paths (`trader features`, `trader evaluate`, `trader train`) cut every series before 2025-12-04, so they never read bars or cash rates dated on or after the holdout start. `make_dataset(..., data_end=...)` does the cut before features and labels are built. Holdout scoring is locked until the frozen Phase 2 candidate runner is implemented and locked: `trader evaluate --phase2`, `trader holdout` (including `--force`), `trader train --include-holdout`, and the library entry points `score_holdout` and `holdout_dataset` all raise `FrozenCandidateRequiredError`, which the CLI reports with exit code 2, before loading config or data. None of them claims or scores the holdout or logs a trial. `holdout_guard.py` still implements the one-shot claim for that future runner: an exclusive file lock, a claim record written before any scoring, and a refusal if the pinned holdout was already claimed or scored (unless forced, which is recorded as forced).
- Phase 2 data checks (offline): `trader preflight-phase2 --universe <universe.json> [--cache-dir data/raw] [--json]` checks a version-1 universe JSON (`trader.data.universe`: `schema_version: 1` plus `membership` and `yahoo_symbols` sections, each with `source`, a `version` or `reference`, `coverage_start`, `coverage_end` and dated `intervals`; starts inclusive, ends exclusive, a null end means the section's coverage end) against local raw Yahoo prices and corporate actions, `SPY`, `RSP`, `^VIX` and FRED `DTB3`, including mapped executable members on every 20-session rebalance date. It is read-only and never downloads, snapshots, fits or logs a trial. `trader prepare-phase2 --universe <universe.json> --source-cache <dir> --output <new dir> --yahoo-reference <text> [--json]` stages only pre-holdout rows from the source cache, re-runs preflight and requires identical fingerprints, then publishes an immutable bundle (`universe.json`, `preflight.json`, `bundle.json` with file checksums and the bundle id, and `raw/`) without modifying the source cache or `data/raw`. Both exit 0 on success, 1 when blocked and 2 on a usage error. A pass covers these local checks only; it does not freeze a candidate.
- Headline results come from one continuous out-of-sample ledger (`trader.backtest.ledger`): every dated OOS prediction replayed in one account, positions and cash carried across folds, next-open fills, `commission_bps` + `slippage_bps` per side (5 + 5 default) on real trades only. Never compound separately simulated folds; per-fold numbers are diagnostics only.
- Idle cash earns FRED DTB3 (lagged one session, bond-equivalent yield, calendar-day accrual) cached at `data/raw/fred/DTB3.parquet`, with Yahoo `^IRX` as cross-check and fallback. Sharpe, PSR and DSR are net of costs and in excess of cash. `backtest.cash: zero` is for tests only; evaluate refuses `dtb3` without a cash series; holdout scoring is locked (see above).
- Report vs target buy-and-hold, SPY and cash (all through the same ledger) and vs `n_random` (1,000, fixed seed) random portfolios matched on exposure and turnover, with `random_p_value`.
- Tests never hit the network: use fixtures for prices and the cash rate. `tests/test_ledger.py` has an optional real-AAPL regression that runs only where the Yahoo cache exists (`TRADER_REAL_DATA_DIR`, default `data/raw`).
- Trial ledger: the committed record `src/trader/prereg/trial_ledger.jsonl` (trials #1-#14, including accidental trial #13, MLflow run `12d007fd`, and the clean run #14) plus the runtime ledger `<repo>/ledgers/trials.jsonl` (gitignored; back it up). Both locations are fixed, so pointing `artifacts_dir` at a new folder cannot reset the count (audit C1). A trial is one distinct (experiment hash, code hash, ticker); the code hash covers `src/trader` and the pre-registration, so a code change is a new trial. Two DSRs are computed: `dsr_phase2_only` counts Phase 2 trials only (N at least 1, cross-trial Sharpe variance floored at annualised SD 0.36), and `dsr_all_trials` counts every logged trial, including the 21 retired exploratory ones. The headline `dsr` is `dsr_phase2_only` only for a registered Phase 2 trial (`trader phase2-dev`; `trader evaluate --phase2` stays locked; see above); every other run is exploratory and its headline `dsr` is the all-trials-deflated `dsr_all_trials`, with `dsr_phase2_only` shown as a labelled secondary. Never present an undeflated N = 1 DSR as the headline of an exploratory run. `dsr_headline` records which definition is the headline. The holdout guard log is `<repo>/ledgers/holdout_log.jsonl`. Every trial and holdout record carries a run manifest (git SHA, dirty flag, code hash, lock-file hash, Python version). The old `artifacts/trials.jsonl` and `artifacts/holdout_log.jsonl` are historical only. Report `n_trials`, DSR and the random-portfolio p-value with any result, label single-ticker results exploratory, and never delete or rewrite a trial log to make results look better. Do not score the holdout to compare configs.

- Phase 2 bundle overrides: every hand decision that changes bundle contents (per-security adjusted-price rescales, membership exclusions, rename aliases and rejections, reused-ticker routes, dataset security ids) is declared with a reason in `configs/phase2_overrides.yaml` and applied only through `trader.data.overrides`; do not patch a series in an ad-hoc script. An adjustment override scales adjusted OHLC before an event only, never raw prices, actions or volume, and is recorded in the cache metadata (`adjustments`). Cache files may also carry `origin` (`yahoo`, `yahoo_successor`, `sp500_data`; `source` stays `yahoo`) and `origin_detail`; `prepare-phase2` carries them into `bundle.json` (`series_provenance`, `omitted_symbols`), so a changed override or origin is a new bundle id. A symbol interval may start earlier than its membership but never later (`symbol_interval_starts_late` blocks). `multi_month_gap` and `unadjusted_reverse_split` are diagnostics, not blockers. Private-dataset series (`Johnbrick123/sp500-data`, no licence) and every bundle stay out of git; tests use synthetic fixtures only.
- Phase 2 panel runner: ``trader.panel`` (``spec.py`` locked values, ``bundle.py`` verified bundle loader, ``signals.py`` features, rank label, eligibility, annual refits, selection, ``portfolio.py`` multi-asset ledger, ``runner.py`` benchmarks, random portfolios, report, ``registered.py`` registered development trial behind ``trader phase2-dev``). Entry point ``run_phase2_panel(bundle_dir)``. It is exploratory only (``registered: false``): it must not read the holdout, append a trial or log to MLflow, and wiring it into ``trader evaluate --phase2`` or ``trader holdout`` needs the repo owner's go-ahead after the candidate hashes are pinned. ``Phase2Spec.from_prereg`` refuses a pre-registration whose mechanics it does not implement. Tests in ``tests/test_phase2_runner.py`` use synthetic prepared bundles. The five reviewed design choices (training stride 1 unweighted, reset to 1/K each rebalance, dollar volume as raw close times real shares, missing-bar entry and exit rules, delisting at the last close with a 30% report-only stress) and their sources are recorded in the README section "Phase 2 design decisions"; changing one is a new design review, not a quiet edit. Cached volume is split-adjusted: never multiply it by an unadjusted price without dividing by the later split ratios (``median_traded_dollar_volume``). Tests in ``tests/test_phase2_design_decisions.py``.
- Record backups: `trader backup create [--upload]`, `verify`, `restore --to <new dir>` and `list-remote` (`trader.backup`) snapshot `ledgers/trials.jsonl`, `ledgers/holdout_log.jsonl`, `mlruns/` and the committed trial ledger into `records-<UTC timestamp>.tar.gz` plus a SHA-256 `.manifest.json`, stored locally in git-ignored `backups/` and uploaded with rclone to the Google Drive folder `ai-stock-trader/backups` (configurable with `TRADER_BACKUP_RCLONE_REMOTE`, `TRADER_BACKUP_DRIVE_PATH`, `TRADER_BACKUP_DRIVE_FOLDER_ID`). Snapshots are never overwritten or deleted, uploads never replace a file in Drive, and restore only writes to a new directory. Never commit rclone config or tokens. Back up after every registered trial and around the holdout scoring.

## Alpaca credentials

`trading.mode` defaults to `paper`. Copy `.env.example` to `.env`; never commit `.env`.

- Paper: `ALPACA_PAPER_API_KEY_ID`, `ALPACA_PAPER_API_SECRET_KEY`
- Live: `ALPACA_LIVE_API_KEY_ID`, `ALPACA_LIVE_API_SECRET_KEY`
- Live also requires `trading.mode: live` **and** `ALPACA_ALLOW_LIVE=1` (or `true`/`yes`/`on`). Either gate missing fails loudly. Paper mode never reads the live keys. The old names `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` are not read.

There is no order placement in this phase. Paper trading and live orders come later, and only after the repo owner says so.
