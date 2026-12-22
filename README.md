# AI Stock Trader

Research harness for machine-learning trading signals, built so that a backtest result means something. Phase 1 replaced the original four scripts with one package, one feature library, one backtester and a purged walk-forward evaluation protocol. There is no LLM and no order placement yet. Those come later, and only if the harness shows an edge worth trading.

> **Status:** research only. The six-ticker results in [Baseline](#baseline-results) are historical exploratory runs on a hand-picked universe. The locked Phase 2 panel runner has yet to be built and evaluated. No result here authorizes paper or live trading.

## Architecture

```
src/trader/
  config.py          typed config (pydantic) loaded from configs/*.yaml
  data/              store.py (range-checked Parquet cache + provenance), snapshots.py (immutable snapshots), parquet.py (Parquet reads with an exclusive date cutoff), quality.py (bar checks), calendar.py (NYSE sessions), availability.py (when each source is final), prices.py (raw prices and corporate actions), rates.py (T-bill cash rate), universe.py (version-1 dated membership and Yahoo symbol declarations), yahoo.py, alpaca.py
  features/          technical.py, cross_asset.py, build.py: causal features only
  labels.py          open-to-open forward-return labels matching the fills
  cv.py              purged + embargoed walk-forward, locked holdout
  models.py          model registry; a fresh sklearn pipeline per fold
  dataset.py         features + labels + bars for one ticker
  backtest/          ledger.py (one continuous OOS ledger, random portfolios), engine.py (per-window fills), costs.py, metrics.py (incl. PSR / deflated Sharpe)
  evaluate.py        exploratory walk-forward, development training + model card
  panel/             Phase 2 cross-sectional runner: spec.py, bundle.py, signals.py, portfolio.py, runner.py (exploratory library), registered.py (`trader phase2-dev`)
  trials.py          fixed trial ledger and DSR trial counts
  holdout_guard.py   one-shot claim and result tracking for a future frozen runner
  preflight.py       offline Phase 2 development data coverage checks
  prepare.py         packages checked Phase 2 development inputs into an immutable bundle
  prereg/            locked Phase 2 pre-registration and committed trial log
  tracking.py        MLflow runs for exploratory evaluate and development train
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
trader evaluate --no-tracking                    # skip MLflow; the trial is still logged
pytest && ruff check . && ruff format --check . && mypy
```

`trader evaluate --phase2`, `trader holdout` (including `--force`), and `trader train --include-holdout` refuse before loading config or data because the frozen Phase 2 runner is unavailable. The ordinary commands above remain exploratory.

### Phase 2 panel runner (exploratory)

``trader.panel.run_phase2_panel(bundle_dir)`` runs the locked Phase 2 mechanics from ``prereg/phase2.yaml`` on a bundle published by ``trader prepare-phase2``. It is a library call with no CLI subcommand, and every report says ``registered: false``.

- **Inputs:** Checks the SHA-256 of every bundle file and the bundle id, reads only sessions before the holdout start, and stitches each security from its dated Yahoo symbols onto the NYSE session grid without forward-filling.
- **Signal:** Builds the 18 default features, with the 14 stock-level ones ranked across each date's eligible members and the 4 market-level ones used raw. The label is the cross-sectional uniform rank of the 20-session open-to-open return. One HistGradientBoosting regressor (repo defaults) is refit at the first rebalance of each year on all earlier rows, purged by label end and embargoed by 21 sessions.
- **Portfolio:** On each 20-session rebalance, takes the top 50 eligible names (point-in-time member, a bar on the decision date, 252 bars of history, raw close of at least $5, 60-bar median dollars actually traded of at least $10M; see Phase 2 design decisions). A pick with no bar on the entry session is replaced by the next-ranked name. One ledger trades raw prices with splits and reinvested dividends, charges 10 bps per side, and accrues DTB3 on idle cash. An exit with no bar is carried to the next open. A position whose bars end is liquidated at its last close, and a report-only run takes the 30% delisting haircut on those proceeds. A second report-only run charges 20 bps per side.
- **Comparisons:** SPY (and RSP when the bundle has it) are bought and held on the same sessions through the same ledger. The report also gives all-cash and 1,000 matched random portfolios (same dates, holding periods, names held and turnover, drawn from each date's eligible pool). The headline DSR is the exploratory all-trials DSR. The gate preview is informational only.

It never reads the holdout, never appends a trial and never logs to MLflow.

### Registered Phase 2 development run

`trader phase2-dev --bundle <dir> [--json PATH] [--no-tracking]` runs the locked candidate once on a verified `trader prepare-phase2` bundle and registers it as the Phase 2 trial (`trials.target_n: 1`). Before running anything it refuses, without writing to the ledger, if the git working tree has uncommitted changes, if the live `trader.prereg.code_hash()` or `Phase2Spec.from_prereg().config_hash()` differs from `candidate.code_hash` / `candidate.config_hash` in `phase2.yaml`, or if the trial ledgers already hold a `trial_class: "phase2"` record. It uses the locked 1,000 matched random portfolios.

The trial is scored as `phase2`, so the headline DSR is `dsr_phase2_only`; `dsr_all_trials` is reported too. The three locked gates are then checked: DSR at least 0.95 after costs and in excess of cash, net total return above SPY buy and hold, and matched random-portfolio p below 0.05. The record (`ticker: "PANEL"`, `experiment` = config hash, code hash, bundle id, run manifest and gates) is appended to `ledgers/trials.jsonl` first. Then the run is logged to MLflow (tags `kind: phase2-dev`, `bundle_id`, `code_hash`, `config_hash`, `trial_class`, `trial_number`, plus the JSON report). If MLflow fails, the command warns and keeps the ledger record. The report says `registered: true`.

Back up afterwards with `trader backup create --upload`. The command never reads, claims or scores the holdout: `trader evaluate --phase2`, `trader holdout` and `trader train --include-holdout` still refuse. A holdout confirmation needs a dev pass and the repo owner's approval.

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

`trader download` writes one Parquet file per ticker to `data/raw/<source>/1d/<TICKER>.parquet` (for example `data/raw/yahoo/1d/AAPL.parquet`). Each file carries metadata in its Parquet schema: source, interval, adjusted, download time (UTC), the requested start and end, row count, first and last date, a content hash, the quality report and the package version. Series assembled for a Phase 2 bundle also record `origin` (`yahoo`, `yahoo_successor` for a Yahoo series that serves a renamed company's history, or `sp500_data` for the private dataset), an optional `origin_detail` and any declared `adjustments` (see "Phase 2 overrides"); `source` stays `yahoo` for all of them because they share the Yahoo cache schema. Ordinary `trader download` runs record `origin: yahoo`. `trader download` prints it with a one-line quality summary per ticker. Files from the old flat layout (`data/raw/AAPL.parquet`) are ignored; run `trader download` once.

**Range-checked cache.** Every load checks the requested range. With `data.start` or `data.end`, the relevant dated boundary must have prices. An end-only finite `data.period` counts back from that end. With an open end, an offline cache can be stale with a warning. Online updates re-fetch the last few sessions and only merge when the overlap and execution basis agree. With a research cutoff, the requested start stays unchanged and the latest session and vendor request end are capped before the holdout.

**Batched downloads.** Tickers are fetched in batches of 20 and retried up to three times with exponential backoff. A failing batch is retried ticker by ticker. Ordinary downloads save the tickers that pass coverage and quality checks. A failed update can use an eligible stale cache with a warning for an open end. A bounded research fetch serves its results for that run without replacing the shared bar cache.

**Immutable snapshots.** An ordinary download keeps old and new versions of the working cache as content-addressed objects under `data/snapshots/objects/<content_hash>.parquet`. `evaluate`, `train`, and `download` write manifests under `data/snapshots/manifests/<snapshot_id>.json` for their inputs. Research manifests include only rows before the pinned cutoff, with the benchmark and cash series when used. `trader.data.snapshots.load_snapshot(snapshot_id, "data/snapshots")` restores those exact frames. The ID remains a content hash over the frames themselves, and `data.snapshot_dir` stays out of the experiment hash.

**Model ids.** `trader train` saves to `artifacts/models/<ticker>/<model_id>`, where the id hashes the experiment hash, the code hash and the content hash of every input series, context included. A refit on refreshed data, or with a different context series, gets a new directory instead of overwriting the old model. The model card records `model_id`, `code_hash`, the per-input hashes and the inputs' snapshot id.

**Bar quality** (`trader.data.quality`). Dropped before use: bars with a zero or negative open, high, low or close (CL=F settled at -37.63 on 2020-04-20), bars dated on a weekend (vendor partial prints), and bars dated after the last *closed* NYSE session as of the download time (close plus 30 minutes), so an intraday download never caches a partial bar. Flagged in the report but kept: high/low inconsistent with open/close, close-to-close moves above 50%, and the same non-zero volume five or more sessions in a row. Rate series (`^IRX`, `^FVX`, `^TNX`, `^TYX`) are yields, so zero or negative values there are flagged, not dropped. The checks run on download and again on every read, so caches written before them are cleaned too.

### Cash rate

Uninvested cash earns the 3-month Treasury bill rate from FRED series [DTB3](https://fred.stlouisfed.org/series/DTB3). Exploratory evaluation requests observations before the holdout or uses a date-filtered read of the existing `data/raw/fred/DTB3.parquet` cache. The bounded fetch leaves the shared file untouched. Discount rates are converted to a bond-equivalent yield and accrued over calendar days using the previous session's observation. Missing or stale coverage fails unless Yahoo `^IRX` fully covers the accrual range as a labeled exploratory fallback. `^IRX` also serves as a cross-check. Phase 2 requires DTB3. The cash series is included in the evaluation snapshot. `backtest.cash: zero` is for tests.

### Sessions, availability and raw prices

**Every session is a row.** The traded ticker is aligned to the real NYSE calendar. A session with no executable bar stays on the grid with `tradable = False`. No decision is made that day, entries due that session are skipped in single-ticker runs, and pending exits carry to the next executable open. Labels use the same mask and extend the purge span when an exit is carried. If the final session cannot execute, any remaining position and its shares are reported as unresolved. A stale mark can value the position but cannot fill it.

**Availability.** Decisions are made at 4:30 PM ET after the close and filled at the next open. A context value dated t feeds the decision on t only if its source is final by then (`trader.data.availability`): US stocks and ETFs at 4:00 PM, `^VIX` at 4:15 PM, Cboe Treasury yields at 3:00 PM; futures (`=F`) and ICE indices such as `DX-Y.NYB` at 5:00 PM, so they are used from the next session; unknown `^` symbols are treated as late. Context series otherwise keep their own calendars and are joined *as of* each session, going stale after `max_ffill_days` sessions.

**Raw prices for execution.** Yahoo stores adjusted OHLC plus raw traded prices, dividends, and splits. Adjusted prices feed features and labels. A raw execution frame requires raw open and close, dividend, and split columns. An unusable raw quote makes only that session untradable, even if its adjusted quote is valid. Known splits and dividends still affect the position on missing-price sessions, and raw execution continues on other sessions. Adjusted execution remains available for genuinely adjusted-only inputs. A partially specified raw schema is rejected.

**Alpaca is not a research source.** `data.source: alpaca` uses Alpaca's free IEX feed, a small share of consolidated volume, with history from 2016. Research and the pre-registration stay on Yahoo. Alpaca bars are cached under their own alias (`data/raw/alpaca_iex/`) and research commands warn when it is selected; a proxy series from Alpaca must get its own context alias if it ever feeds a model.

### Phase 2 development data checks

Two offline commands check and package the local inputs for the registered Phase 2 window. Neither downloads data, fits a model, logs a trial, or writes to the trial or holdout ledgers.

```bash
trader preflight-phase2 --universe universe.json                    # read-only coverage checks (default --cache-dir data/raw)
trader preflight-phase2 --universe universe.json --cache-dir data/raw --json
trader prepare-phase2 --universe universe.json --source-cache data/raw \
  --output data/phase2/<bundle-name> --yahoo-reference "<how the Yahoo cache was acquired>"
```

**Universe JSON (version 1).** `--universe` points at a local JSON file declaring dated S&P 500 membership and the historical Yahoo symbol for each security (`trader.data.universe`):

- `schema_version`: the integer `1`. Unknown keys and duplicate JSON keys are rejected.
- `membership` and `yahoo_symbols`: two sections. Each declares `source`, a `version` or `reference` (at least one), `coverage_start`, `coverage_end`, and `intervals`.
- `intervals`: membership rows carry `security_id`, `start` and `end`; `yahoo_symbols` rows also carry `symbol`. Dates are `YYYY-MM-DD`, starts are inclusive and ends exclusive, and a null `end` means the section's `coverage_end`. Use stable security IDs across ticker renames, and keep intervals for one security from overlapping.
- Coverage: membership must be declared from the price-window start (2011-12-05) through a date after the development OOS end (2025-11-03); Yahoo symbols through a date after the last pre-holdout session. Neither may extend past the holdout start (2025-12-04).
- **Symbol-interval widening.** A symbol interval may start *earlier* than its membership interval (to supply warm-up history, for example from the first usable bar 252 sessions before a company joins the index), but never *later*. A symbol that starts after its membership does is a blocker, `symbol_interval_starts_late`.

**`trader preflight-phase2`** (`--universe`, optional `--cache-dir`, default `data/raw`, optional `--json`) reads only rows before 2025-12-04 and checks:

- the manifest itself, including declared coverage and overlapping intervals;
- that no symbol interval starts after its membership (see widening above), that every member has a Yahoo symbol on each active development session, and that no development session is without a member;
- each mapped member's Yahoo cache under `<cache-dir>/yahoo/1d/`, which must be a valid Yahoo daily file with raw execution prices and corporate actions;
- `SPY` (priced at both development OOS boundaries), `RSP`, `^VIX` (its as-of context features on development decisions) and a genuine FRED `DTB3` cache at `<cache-dir>/fred/DTB3.parquet` covering development accrual;
- that at least 50 mapped members have usable prices on every 20-session rebalance date.

It also reports non-blocking diagnostics per inspected series: `multi_month_gap` (two usable bars at least 60 calendar days apart) and `unadjusted_reverse_split` (a recorded split below 1 that the adjusted close ignores, or a rise of at least 3x across a multi-month gap with no split on record; FTR's 2018-03-01 print is an example). Each symbol's `origin`, `origin_detail` and `adjustments` from its cache metadata appear under `coverage.symbols`; an unknown `origin` value blocks that series.

Problems are reported as blockers or diagnostics. The status is `passed` (exit 0) or `blocked` (exit 1). A pass covers these local checks only: declared provenance does not certify point-in-time membership or historical vendor vintages, the member count is an upper bound rather than an eligibility check, and a pass does not freeze a candidate.

**`trader prepare-phase2`** (`--universe`, `--source-cache`, `--output`, `--yahoo-reference`, optional `--json`) runs preflight on the source cache, copies only the checked Yahoo series and `DTB3`, bounded to the pre-holdout development rows, into a temporary directory, and runs preflight again. It publishes only if both reports pass with identical pre-registration, window, universe and input fingerprints. The published bundle contains:

- `universe.json`: the manifest bytes, unchanged;
- `raw/`: the bounded Yahoo and FRED Parquet files, in the same layout as the cache;
- `preflight.json`: the staged preflight report;
- `bundle.json`: the Yahoo reference, hashes, fingerprints, per-file SHA-256 checksums, `series_provenance` (each staged series' origin, origin detail and applied adjustments), `omitted_symbols`, and a `bundle_id` over those fields.

**Omitted symbols.** Only symbols that preflight inspected are staged. Every other symbol the universe declares is named in the report's diagnostics and in `bundle.json`: `omitted_not_development_member` (it has pre-holdout bars, but its security is not a member during the development window, as with SNDK, which joined the index on 2025-11-28) or `omitted_no_precut_bars` (the source cache has no usable bars from the price start up to the holdout cut).

`--output` must be a new directory under an existing parent, separate from the source cache and from the shared `data/raw` tree, which is never modified. `--yahoo-reference` must be credential-free text identifying the supplied Yahoo acquisition. The status is `prepared` (exit 0, printing the bundle ID) or `blocked` (exit 1, and nothing is published). A bundle records reproducible local inputs; it does not independently verify universe provenance or price identity.

### Phase 2 overrides

Hand decisions that change what a Phase 2 bundle contains live in one reviewed file, `configs/phase2_overrides.yaml`, parsed and validated by `trader.data.overrides` (unknown keys, duplicates, overlaps and entries without a reason of at least 10 characters are rejected). The module only applies declarations; it reads no market data and never touches the network. Sections:

- `adjustment_overrides`: scale one symbol's *adjusted* OHLC strictly before an `event` date by `scale_before`. Raw prices, dividends, splits and volume are untouched. An optional `expected_event_return` and `tolerance` make the override fail loudly if the event-day adjusted return does not land on the reference. Each applied override is written to the series' cache metadata (`adjustments`, with the event-day return before and after) and carried into `bundle.json`. Example: DHR 2016-07-05, where Yahoo double-adjusts the Fortive spin-off (+61% adjusted return); scaling the earlier adjusted OHLC by about 1.5755 gives the CRSP +2.33%.
- `membership_exclusions`: `[start, end)` stretches dropped from a group's membership because no usable prices exist (old AGN through 2015-03-16, old JCI through 2016-09-02).
- `symbol_aliases` and `alias_rejections`: reviewed edits to the dataset's rename table (old ticker to the Yahoo ticker that serves its history, such as EQR to VMRK and FI to FISV).
- `symbol_routes`: a reused ticker whose early stretch belongs to another security (IR before 2020-03-02 is Trane, TT).
- `dataset_series_ids`: the security id for a private-dataset series whose label collides with a live Yahoo symbol (HWM becomes HWM-DS).

The assembly step that reads the private `sp500-data` dataset is not in the repository (the dataset has no licence and stays private). It takes every decision above from this file through `apply_adjustment_overrides`, `exclude_membership`, `resolve_aliases`, `route_interval` and `dataset_security_id`, tags each series with its `origin`, and refuses to finish if a membership stretch inside the development window has no usable prices and no declared exclusion. Rebuild a bundle into a new directory with `trader prepare-phase2`; never edit or delete an earlier one.

### Phase 2 design decisions

Five design choices in the panel runner were reviewed before the `phase2.yaml` hashes were locked. The repo owner asked for each to be settled on the evidence and then built in. Four stay as they were; one (dollar volume) changes. None of this changes a pre-registered number. The measurements below come from the `ae62c13b…` development bundle and only count eligibility, labels and returns across names. No strategy was backtested and no trial was run.

| # | Choice | Decision |
| --- | --- | --- |
| 1 | Training rows | Keep `train_stride = 1`, no sample weights |
| 2 | Rebalance | Keep the reset to 1/K every 20 sessions |
| 3 | Liquidity filter | **Change:** dollars actually traded (raw close × real shares), not adjusted close × volume |
| 4 | No bar on a rebalance day | Keep: entry replaced, exit carried to the next open |
| 5 | Delisting | Keep: liquidate at the last close; report-only 30% haircut stress |

1. **Training stride 1, unweighted.** Every session is a training row and consecutive 20-session labels overlap; the purge and 21-session embargo already stop any leakage into the scoring period. López de Prado's *Advances in Financial Machine Learning* ([chapter 4](https://www.oreilly.com/library/view/advances-in-financial/9781119482086/c04.xhtml): overlapping outcomes, concurrency, average uniqueness) weights each row by its average uniqueness, and a [practitioner write-up](https://www.mql5.com/en/articles/19850) frames the overlap problem as one for bootstrap-based bagging. Here the weights do almost nothing: with a fixed 20-session label on every session, concurrency is 20 for every interior bar, so average uniqueness is the same for every interior row. On a training window of 750 to 2,500 sessions, 95.5% to 98.6% of rows weigh the same (within 1%), and only the 34 rows at the two edges differ (up to 3.6× the median). `HistGradientBoostingRegressor` does not bootstrap, and it does accept `sample_weight` ([scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html)), so weights can be added later if a reason appears. They would be a new candidate and a new trial. Stride 20 would throw away 95% of the rows to avoid a redundancy the model does not suffer from. The AFML text itself was not open for this review: its chapter list is confirmed from the link above and the mechanics from the write-up.
2. **Reset to 1/K at every rebalance.** The registered portfolio is "top 50, equal weight (2% each)", and letting winners drift would turn it into a differently weighted portfolio with unknown weights. Equal weight is hard to beat out of sample ([DeMiguel, Garlappi and Uppal, 2009](https://doi.org/10.1093/rfs/hhm075)), and the rebalancing itself carries much of the equal-weight advantage ([Plyakha, Uppal and Vilkov, 2012](https://www.spglobal.com/spdji/en/documents/spiva/20120131_2011spiva_award_first_place_winner_paper.pdf): the alpha "depends only on the monthly rebalancing"). The cost side is small: a 1970 to 2023 study of 181 stocks finds the equal-weight advantage over value weighting persists until costs reach 728 bps of turnover ([Malladi and Stanoyevitch](https://openjournals.libs.uga.edu/fsr/article/download/3991/3480)). On the bundle, the 20-session return of an eligible name sits on average 5.4% from the cross-sectional mean, so the trim-and-top-up leg trades about 5% of the portfolio per rebalance, which is about 0.5 bps of cost per rebalance (about 7 bps a year at 10 bps per side). That is an estimate across all eligible names, not the held ones. Entry and exit churn is far larger and does not depend on this choice.
3. **Dollar volume is dollars actually traded.** The filter used the dividend-adjusted close times volume. Splits cancel in that product, but every dividend paid since the day shrinks the price, so older dollar volume was understated. It now multiplies the raw close by the real share count. The cache stores volume **split-adjusted** (AAPL's cached 2020-08-28 volume is 187.6M, the 46.9M shares that traded times the 4-for-1 ratio) while `raw_close` is the traded price, so raw close times cached volume would overstate old days by the split ratio. The real shares are the cached volume divided by the product of the later split ratios (`median_traded_dollar_volume` in `trader.panel.signals`). This follows the CRSP convention, where prices are divided and volumes multiplied by the same cumulative split factor ([CRSP calculations](https://leiq.bus.umich.edu/docs/crsp_calculations_splits.pdf)). The locked $10M floor and 60-bar window are unchanged. On the bundle it makes 1,944 of 1,763,935 member-sessions newly eligible (0.11%) and none ineligible; at the 137 decision dates, 34 of 68,539 eligible name-decisions (0.05%). They come from seven names with large special dividends or spin-offs (AIV, KDP, WIN, NWS, GHC, FII, RRD). The WIN and RRD sessions follow reverse splits that coincide with spin-offs (2015-04 and 2016-10), and none of the 34 flips at decision dates is one of them. Across all 265 split events the split-adjusted and dividend-adjusted prices stay continuous except on eight of them (above a 2% step).
4. **A name with no bar on the execution session.** An entry is replaced by the next-ranked eligible name, and an exit is carried to the next open that exists, because no order can fill at a price that was never printed. Forward-filling a price would invent a fill. It almost never happens: 6 of 68,573 eligible name-decisions (0.009%) had no bar on the next session, and no decision date had more than one. In expectation a 50-name pick holds 0.004 such names per rebalance. Every event is still logged.
5. **Delisting at the last close, 30% haircut as a report-only stress.** Shumway ([1997](https://doi.org/10.2307/2329566), free copy at [BYU](https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=10185&context=facpub)) finds that merger delistings return about +1.9% (NYSE and AMEX) and +2.3% (Nasdaq) after the last trade, so the last close is a slightly conservative exit for an acquisition, which is how most large-cap exits end (not counted on this bundle). Performance delistings average about −30% once OTC prices and worthless stocks are counted (−29.9% over 71% of cases; −41.6% for the 12% that CRSP itself recorded). Shumway and Warther ([1999](https://doi.org/10.1111/0022-1082.00192), [BYU copy](https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=10184&context=facpub)) estimate −55% for Nasdaq performance delistings, a small-cap, weaker-listing-standard population; the −30% figure is the better match for S&P 500 members. The stress applies 30% to every delisting, mergers included, so it is deliberately harsher than the expected loss. One consequence: a row in the last 20 sessions of a name's life has no 20-session label (no exit open), so it is not trained on. That is 2,252 eligible rows (0.14%) from 159 of 763 securities whose bars end before the window does. It hides the final stretch of the name before it disappeared and does not affect how any result is graded. Acquired names typically lose their final run-up this way. Training on them would need a label convention for what happens after the last bar, which is a new design. The 55% case is not added to the report.

### Experiment tracking (MLflow)

`trader evaluate` and `trader train` record MLflow runs. Evaluation logs per-fold and per-ticker metrics and `results.json`. Training logs a model card that remains unapproved. Runs include a redacted config, experiment and provenance tags, and the feature inputs are tracked in the evaluation or training snapshot. The default store is a local SQLite database at `mlruns/mlflow.db`. To log elsewhere, set `tracking.uri` or `MLFLOW_TRACKING_URI`. Disable it with `tracking.enabled: false` or `--no-tracking`. Config dumps, parameters, tags, cards, and CLI output redact credentials. `tests/test_secrets.py` checks these paths.

The project depends on `mlflow-skinny`, which logs runs but has no UI. To browse runs:

```bash
pip install mlflow   # full package, adds the UI server
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --default-artifact-root mlruns/artifacts
```

The trial ledger and the holdout guard log are in fixed locations, independent of `artifacts_dir`: the committed trial record `src/trader/prereg/trial_ledger.jsonl` plus the runtime logs `ledgers/trials.jsonl` and `ledgers/holdout_log.jsonl` (git-ignored; back them up). Each record carries its MLflow run id and a run manifest. The old `artifacts/trials.jsonl` and `artifacts/holdout_log.jsonl` are historical only.

### Record backups (Google Drive)

`ledgers/trials.jsonl`, `ledgers/holdout_log.jsonl` and `mlruns/` are git-ignored, so a checkout does not protect them. They record how many trials were run and that the holdout was scored once. `trader backup` snapshots them, with the committed `src/trader/prereg/trial_ledger.jsonl`, into Google Drive folder `ai-stock-trader/backups` (the repo owner's choice; not S3).

```bash
trader backup create                       # snapshot into backups/ (local, git-ignored)
trader backup create --upload              # snapshot, upload to Drive with rclone, download again and verify
trader backup verify backups/<name>.tar.gz # check an archive against its .manifest.json
trader backup restore backups/<name>.tar.gz --to restored/<name>   # verify, then extract into a new directory
trader backup list-remote                  # list files in the Drive backup folder
```

- **Snapshot:** `records-<UTC timestamp>.tar.gz` plus `records-<UTC timestamp>.manifest.json`. The manifest lists the SHA-256 and size of every file and of the archive, the line counts of both runtime ledgers, which records were absent, and the git HEAD. A copy of the manifest is inside the archive. Add `--label <letters/digits>` to name a second snapshot taken in the same second.
- **Never overwritten:** snapshots are published with exclusive links, so a name clash fails instead of replacing a file. Uploads use `rclone copyto --ignore-existing`, and the read-back compares SHA-256, so a different file already in Drive under the same name is kept and reported. Nothing deletes old snapshots.
- **Consistent copies:** `mlflow.db` is copied with SQLite's online backup API. A ledger whose last line is still being written is cut back to its last complete line, and the manifest records that.
- **Restore** only extracts into a new directory; move the restored files into place yourself after checking them.

**One-time rclone setup** (free; do it on each machine that takes backups):

1. Install rclone: `brew install rclone` on macOS, or see [rclone.org/install](https://rclone.org/install/) on Linux.
2. Run `rclone config` and create a remote named `gdrive` of type `drive` (Google Drive). Leave `client_id` empty to use rclone's shared client, choose scope `drive` (the `drive.file` scope only sees files rclone itself created, so it cannot find the existing `ai-stock-trader` folder), and sign in with the Google account that owns the `ai-stock-trader` folder. rclone stores its token in its own config file (`rclone config file` shows where); never commit that file.
3. Check it: `rclone lsf gdrive:ai-stock-trader/backups`.

The destination is configurable without code changes: `--remote` / `TRADER_BACKUP_RCLONE_REMOTE` (default `gdrive`), `--drive-path` / `TRADER_BACKUP_DRIVE_PATH` (default `ai-stock-trader/backups`), and `--folder-id` / `TRADER_BACKUP_DRIVE_FOLDER_ID`, which targets a folder by id instead of by path. No credentials live in the repo.

Take a backup after every registered trial and before and after the holdout is scored. Older manual MLflow archives (`mlflow-<date>.tar.gz`) are in `ai-stock-trader/mlflow-backups`; they are left as they are.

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
6. **Locked holdout, pinned by date.** The holdout is 2025-12-04 to 2026-12-04. Development decisions end 2025-11-03, with 21 embargo sessions before the holdout. `features`, `evaluate`, and `train` use an exclusive cutoff on cached Parquet date indexes and provider requests, and filter overshooting provider responses before research preparation. Direct walk-forward rejects datasets carrying protected dates and caps decision bounds at the locked development end. This is a dated-row boundary. It does not reconstruct historical vendor vintages or undo later adjustments in previously downloaded Yahoo or FRED values. The future frozen runner must claim the holdout before scoring. A claim consumes the attempt, including after a crash, and a linked unforced result is required to count as completed.
7. **Realistic fills and costs.** Orders target the following session's open. Entries without an executable bar are skipped; exits carry forward. Costs are `commission_bps` plus `slippage_bps` per side, 5 + 5 by default, charged on actual fills. A signal on the last bar never fills. An open position is sold at the final close only if that session has an executable bar.
8. **One continuous ledger.** Walk-forward folds only decide which model makes each dated prediction. All out-of-sample predictions are replayed through one account (`trader.backtest.ledger`): positions and cash carry across fold boundaries, idle cash earns the T-bill rate, and there is one daily equity curve. Compounding separately simulated folds, each starting in cash and sold at its last close, dropped the returns between folds: AAPL buy-and-hold over 2022-08-03 to 2025-11-03 was +71.0% stitched against +64.5% for real. Per-fold numbers (`folds_beating_bh`, `mean_fold_excess_vs_bh` and the per-fold table) are diagnostics only.
9. **Benchmarks through the same ledger.** Target buy-and-hold, SPY buy-and-hold and cash use the same session grid, costs and cash rate. The SPY comparison is unavailable if a boundary lacks an executable price. Random draws match the candidate's realized holding lengths, entry and exit fills, and terminal position status. The skill statistic is net Sharpe vs cash. A p-value is reported only when all requested draws are feasible and finite, using (1 + draws at or above the candidate) / (n + 1). When the attempt cap is reached, the report gives the finite draw count and marks the p-value unavailable.
10. **Every trial counts.** The fixed ledgers preserve experiment, code and data provenance. The headline DSR for current exploratory runs counts all trials, including retired runs. The Phase 2-only DSR remains a labeled secondary measure until a registered runner exists. The locked Phase 2 comparison reports DSR after costs in excess of cash. Per-fold diagnostic Sharpe uses zero cash yield. Never select a candidate by scoring the holdout.
11. **Fresh models per fold.** Pipelines (median imputer, scaler, model) are built new for every fit, and imputation statistics come from training rows only.

Known limits that remain: yfinance is unofficial and its adjusted history changes after dividends, which is why model cards store per-input hashes and runs record an immutable data snapshot that can be reloaded. Results are fragile to that: a re-download whose prices differed by at most 0.0002 moved AAPL from +4.23% (4 of 5 folds) to +3.88% (3 of 5). The tickers are a hindsight universe, picked in 2026. The default feature set is pre-registered (technical plus SPY and VIX, no peer stocks). The original 20 features, in `configs/legacy_test_selected.yaml`, were chosen with test-set importance; treat those results as optimistic. Context series close at different times; each is used only once it is final at the 4:30 PM ET decision time, and fills happen at the next open.

## Phase 2 pre-registration and trial log

[`src/trader/prereg/phase2.yaml`](src/trader/prereg/phase2.yaml) was locked on December 7, 2026. It ships inside the package. Changing locked candidate rules requires a new pre-registration and trial. The candidate hashes were pinned on December 22, 2026: `candidate.config_hash: 95292238aa9ccddf` is `Phase2Spec.from_prereg().config_hash()`, the SHA-256 (first 16 hex characters) of the panel spec as sorted JSON, and `candidate.code_hash: 19369914aceb3099` is `trader.prereg.code_hash()`, which covers `src/trader` and `phase2.yaml` with the two hash fields read as `TBD_AT_LOCK`, so writing them in does not change it. The development bundle used for the Phase 2 design review is `dev-20261214b` (bundle id `ae62c13b632e63ee…`). `trader phase2-dev` checks both pinned hashes before it registers the development trial. The library call `run_phase2_panel` stays exploratory (`registered: false`), and holdout scoring stays locked.

| Item | Pre-registered value |
| --- | --- |
| Portfolio | Top K = 50, equal weight (2% each), rebalanced every 20 sessions |
| Label | Cross-sectional rank of the 20-session open-to-open return (20-day horizon kept by reasoning, not searched) |
| Model | One HistGradientBoosting regressor, refit annually on an expanding window |
| Missing sessions | No decision without a bar, replace a missing entry with the next ranked eligible name, carry exits to the next executable open, and log every event |
| Costs | 10 bps per side (5 commission + 5 slippage); 20 bps per side stress test, reported only |
| Eligibility | Price ≥ $5, 60-day median dollar volume (raw price × real shares traded) ≥ $10M, ≥ 252 sessions of history |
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

**Historical exploratory results.** These figures are from the older harness before the current audit fixes. They describe six hand-picked large caps and about 3.3 years of development out-of-sample per ticker. They are preserved as trial history. The registered panel candidate and its confirmation remain unevaluated by the frozen runner.

From `trader evaluate -c configs/multi_ticker.yaml` on Yahoo data downloaded Dec 6, 2026 (trial 14, data snapshot `a5703e741f32aa68`, which includes the cash series). HistGradientBoosting, pre-registered features, 20-bar horizon, embargo 21 bars, 10 bps per side, 5 folds. One continuous ledger over the development out-of-sample period, 2022-08-03 to 2025-11-03 (817 sessions). Cash earned FRED DTB3, 4.86% a year on average (+16.6% over the period). Sharpe is net of costs and in excess of cash. SPY buy-and-hold returned +72.2% (Sharpe 0.80). Random portfolios: 1,000 draws matched on exposure and turnover. This run did not score the pinned holdout.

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

- Run on each trading day without routine human input and use data available at decision time. The registered Phase 2 design calls for ranking stocks and rebalancing every 20 sessions.
- For the eventual ML-plus-research strategy, require the model and an independent signal from timestamped news, earnings, or filings to agree before opening a position, once that rule has been validated prospectively. Define ordinary and protective exits separately.
- Pursue automated execution through Alpaca in stages, beginning with owner-approved paper trading after research gates pass. Assess performance after costs and across multiple periods.

## Roadmap

- [x] **Phase 1: honest harness.** Package layout, locked dependencies, causal feature library, open-to-open labels, purged and embargoed walk-forward, locked holdout, next-open backtester with costs, benchmarks and random baselines, trial log, tests, CI.
- [x] **Phase 1c: continuous ledger.** One out-of-sample ledger across folds, T-bill cash (FRED DTB3), Sharpe/DSR vs cash, SPY and cash through the same ledger, random portfolios matched on exposure and turnover.
- [x] **Phase 1b: harness extras.** Parquet cache with provenance metadata, NYSE calendar alignment (`exchange_calendars`), MLflow tracking, deflated Sharpe in reports, mypy and pre-commit, a Dockerfile.
- [ ] **Establish point-in-time coverage.** Verify dated S&P 500 membership, instrument history, prices, corporate actions, and DTB3 coverage for the registered window. Preserve data and provenance in immutable snapshots.
- [ ] **Build the frozen Phase 2 runner.** Implement the pre-registered cross-sectional rank target, annual expanding HistGradientBoosting regressor refits, and one portfolio ledger for the equal-weight top 50 at 20-session rebalances. Verify the locked rules on synthetic data and record the candidate config, code, and input manifests. Verify durable trial and holdout ledger storage before enabling registered scoring.
- [ ] **Run the registered gates.** Compare development OOS against the locked DSR, SPY, and matched-random thresholds. On a pass and with owner approval, claim and score the pinned holdout once. Continue only if its net return beats cash and it ranks above the random median. A failed confirmation stops the project.
- [ ] **Shadow the approved model and risk checks.** Run the schedule, order planning, reconciliation, limits, alerts, and kill switch without submitting orders.
- [ ] **Validate independent LLM research.** Collect timestamped scores prospectively under the registered shadow coverage, then compare the ML-only baseline with a separately specified research feature or buy filter. The locked ML-only candidate and its confirmation run independently of this experiment.
- [ ] **Paper trade with approval.** Use Alpaca paper credentials and verify idempotent order IDs, reconciliation, risk limits, and stop behavior. Record results and operational evidence.
- [ ] **Consider limited live trading.** Require paper evidence and separate explicit owner approval, with a dedicated account, keys, config, and both live opt-ins.
