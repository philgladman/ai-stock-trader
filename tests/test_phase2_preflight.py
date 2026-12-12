"""Phase 2 data preflight with synthetic membership, bars and rates."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trader.data.calendar import sessions
from trader.data.rates import fred_cache_path, write_rate
from trader.data.store import cache_path, write_bars
from trader.prereg import load_prereg

START = date(2016, 1, 4)
FIRST_OOS = date(2017, 1, 3)
DEV_END = date(2017, 12, 29)
CUT = date(2018, 2, 1)
END = date(2018, 6, 29)


def interval(security_id, start=START, end=None, *, symbol=None):
    row = {
        "security_id": security_id,
        "start": start.isoformat(),
        "end": end.isoformat() if end is not None else None,
    }
    return row if symbol is None else {**row, "symbol": symbol}


@dataclass
class Inputs:
    path: Path
    cache: Path
    index: pd.DatetimeIndex
    manifest: dict

    def write_manifest(self):
        self.path.write_text(json.dumps(self.manifest))

    def write_prices(self, symbol, *, raw=True, source="yahoo", index=None, frame=None):
        idx = self.index if index is None else index
        if frame is None:
            px = np.linspace(100.0, 110.0, len(idx))
            frame = pd.DataFrame(
                {
                    "open": px,
                    "high": px + 1.0,
                    "low": px - 1.0,
                    "close": px + 0.25,
                    "volume": 250_000.0 + np.arange(len(idx)),
                },
                index=idx,
            )
            if raw:
                for column in ("open", "high", "low", "close"):
                    frame[f"raw_{column}"] = frame[column]
                frame["dividend"] = 0.0
                frame["split"] = 1.0
        path = cache_path(self.cache, "yahoo", symbol)
        write_bars(path, frame, symbol, source, requested_start=idx[0])
        return frame

    def write_cash(self, *, source="fred", series="DTB3", index=None):
        idx = self.index if index is None else index
        write_rate(fred_cache_path(self.cache), pd.Series(4.0, index=idx, name=series), source)

    def run(self):
        from trader.preflight import run_preflight

        self.write_manifest()
        return run_preflight(self.path, self.cache)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    import trader.preflight as preflight

    baseline = load_prereg()
    raw = deepcopy(baseline.raw)
    raw["data"].update(window=[START, END], first_oos_decision=FIRST_OOS, dev_oos_end=DEV_END)
    raw["holdout"].update(start=CUT, end=END)
    raw["portfolio"]["top_k"] = 2
    prereg = replace(baseline, raw=raw)
    monkeypatch.setattr(preflight, "load_prereg", lambda: prereg)

    provenance = {
        "source": "synthetic fixture",
        "version": "1",
        "coverage_start": START.isoformat(),
        "coverage_end": CUT.isoformat(),
    }
    manifest = {
        "schema_version": 1,
        "membership": {**provenance, "intervals": [interval("asset-a"), interval("asset-b")]},
        "yahoo_symbols": {
            **provenance,
            "intervals": [interval("asset-a", symbol="TSTA"), interval("asset-b", symbol="TSTB")],
        },
    }
    fixture = Inputs(
        tmp_path / "universe.json",
        tmp_path / "raw",
        sessions(pd.Timestamp(START), pd.Timestamp(CUT) + pd.Timedelta(days=2)),
        manifest,
    )
    for symbol in ("TSTA", "TSTB", "SPY"):
        fixture.write_prices(symbol)
    fixture.write_prices("^VIX", raw=False)
    fixture.write_cash()
    return fixture


def issue_codes(report):
    return {issue["code"] for group in ("blockers", "diagnostics") for issue in report[group]}


def test_complete_synthetic_development_inputs_pass_preflight(inputs):
    report = inputs.run()
    assert report["status"] == "passed" and report["blockers"] == []
    assert report["input_fingerprints"]
    assert report["input_fingerprints"] == inputs.run()["input_fingerprints"]


@pytest.mark.parametrize(
    ("invalid", "code"),
    [
        ("membership_overlap", "overlapping_intervals"),
        ("mapping_overlap", "overlapping_intervals"),
        ("concurrent_symbol_reuse", "cache_collision"),
        ("historical_symbol_reuse", "cache_collision"),
        ("mapping_hole", "missing_mapping"),
        ("cache_alias", "cache_collision"),
        ("unattested_dates", "declaration_coverage"),
    ],
)
def test_invalid_identity_and_date_declarations_block_preflight(inputs, invalid, code):
    members = inputs.manifest["membership"]
    symbols = inputs.manifest["yahoo_symbols"]
    if invalid == "membership_overlap":
        members["intervals"].append(interval("asset-a", FIRST_OOS))
    elif invalid == "mapping_overlap":
        symbols["intervals"].append(interval("asset-a", FIRST_OOS, symbol="TSTNEW"))
    elif invalid == "concurrent_symbol_reuse":
        symbols["intervals"][1]["symbol"] = "TSTA"
    elif invalid == "historical_symbol_reuse":
        members["intervals"] = [
            interval("asset-a", START, FIRST_OOS),
            interval("asset-b", FIRST_OOS),
        ]
        symbols["intervals"] = [
            interval("asset-a", START, FIRST_OOS, symbol="TSTA"),
            interval("asset-b", FIRST_OOS, symbol="TSTA"),
        ]
    elif invalid == "mapping_hole":
        symbols["intervals"][0]["start"] = FIRST_OOS.isoformat()
    elif invalid == "cache_alias":
        symbols["intervals"][0]["symbol"] = "TST-A"
        symbols["intervals"][1]["symbol"] = "TST.A"
    else:
        members["coverage_end"] = FIRST_OOS.isoformat()

    report = inputs.run()
    assert report["status"] == "blocked"
    assert code in issue_codes(report)


def test_symbol_rename_later_listing_and_ended_history_use_effective_dates(inputs):
    rename = date(2016, 7, 1)
    new_listing = date(2017, 4, 3)
    removed = date(2017, 8, 14)
    inputs.manifest["membership"]["intervals"].append(interval("asset-c", new_listing, removed))
    inputs.manifest["yahoo_symbols"]["intervals"] = [
        interval("asset-a", START, rename, symbol="TSTA"),
        interval("asset-a", rename, symbol="TSTNEW"),
        interval("asset-b", symbol="TSTB"),
        interval("asset-c", new_listing, removed, symbol="TSTC"),
    ]
    idx = inputs.index
    member_c = idx[(idx >= pd.Timestamp(new_listing)) & (idx < pd.Timestamp(removed))]
    inputs.write_prices("TSTA", index=idx[idx < pd.Timestamp(rename)])
    inputs.write_prices("TSTNEW", index=idx[idx >= pd.Timestamp(rename)])
    inputs.write_prices("TSTC", index=member_c[2:-2])

    report = inputs.run()
    assert report["status"] == "passed" and report["blockers"] == []
    assert report["universe"]["member_security_count"] == 3
    diagnostics = {
        item["code"] for item in report["diagnostics"] if item.get("security_id") == "asset-c"
    }
    assert {"late_member_prices", "ended_member_prices", "late_warmup"} <= diagnostics


def test_pre_membership_alias_history_counts_toward_the_same_security_warmup(inputs):
    inputs.manifest["membership"]["intervals"][0] = interval("asset-a", FIRST_OOS)
    inputs.manifest["yahoo_symbols"]["intervals"] = [
        interval("asset-a", START, FIRST_OOS, symbol="TSTA"),
        interval("asset-a", FIRST_OOS, symbol="TSTNEW"),
        interval("asset-b", symbol="TSTB"),
    ]
    old_dates = inputs.index[inputs.index < pd.Timestamp(FIRST_OOS)]
    new_dates = inputs.index[inputs.index >= pd.Timestamp(FIRST_OOS)]
    assert len(old_dates) >= 252
    inputs.write_prices("TSTA", index=old_dates)
    inputs.write_prices("TSTNEW", index=new_dates)

    report = inputs.run()
    assert report["status"] == "passed"
    assert "yahoo:TSTA" in report["input_fingerprints"]
    assert not any(
        issue["code"] == "late_warmup" and issue.get("security_id") == "asset-a"
        for issue in report["diagnostics"]
    )


def test_only_adjusted_member_and_wrong_yahoo_source_are_reported_per_security(inputs):
    inputs.write_prices("TSTA", raw=False)
    inputs.write_prices("TSTB", source="alpaca")

    report = inputs.run()
    assert report["status"] == "blocked"
    assert {"adjusted_only", "invalid_cache"} <= issue_codes(report)
    impacted = {
        (issue.get("security_id"), issue.get("symbol"))
        for group in ("blockers", "diagnostics")
        for issue in report[group]
        if issue["code"] in {"adjusted_only", "invalid_cache"}
    }
    assert impacted == {("asset-a", "TSTA"), ("asset-b", "TSTB")}


def test_benchmark_requires_priced_window_boundary_and_cash_requires_dtb3(inputs):
    inputs.write_prices(
        "SPY", index=inputs.index.delete(inputs.index.get_loc(pd.Timestamp(DEV_END)))
    )
    inputs.write_cash(source="yahoo", series="IRX")
    inputs.write_prices("^IRX", raw=False)

    report = inputs.run()
    assert report["status"] == "blocked"
    assert {"context_coverage", "cash_coverage"} <= issue_codes(report)


def test_irx_cannot_fill_a_missing_lagged_dtb3_observation(inputs):
    # An isolated span of missing observations is longer than the tolerated staleness.
    rate_dates = inputs.index.delete(slice(400, 410))
    inputs.write_cash(index=rate_dates)
    inputs.write_prices("^IRX", raw=False)

    report = inputs.run()
    assert report["status"] == "blocked"
    assert "cash_coverage" in issue_codes(report)


@pytest.mark.parametrize(("missing_sessions", "status"), [(1, "passed"), (8, "blocked")])
def test_vix_interior_holes_block_only_when_the_asof_context_goes_stale(
    inputs, missing_sessions, status
):
    start = inputs.index.get_loc(pd.Timestamp(FIRST_OOS)) + 30
    inputs.write_prices(
        "^VIX", raw=False, index=inputs.index.delete(slice(start, start + missing_sessions))
    )

    report = inputs.run()
    assert report["status"] == status
    vix_blocked = any(
        issue["code"] == "context_coverage" and issue.get("symbol") == "^VIX"
        for issue in report["blockers"]
    )
    assert vix_blocked is (status == "blocked")


def test_action_only_interior_rebalance_does_not_count_as_an_executable_bar(inputs):
    rebalance = sessions(pd.Timestamp(FIRST_OOS), pd.Timestamp(DEV_END))[20]
    bars = inputs.write_prices("TSTA")
    bars.loc[rebalance, ["raw_open", "raw_close"]] = np.nan
    bars.loc[rebalance, "dividend"] = 0.25
    inputs.write_prices("TSTA", frame=bars)

    report = inputs.run()
    assert report["status"] == "blocked"
    assert "insufficient_rank_candidates" in issue_codes(report)
    assert "adjusted_only" not in issue_codes(report)  # the schema stays raw


def test_invalid_action_value_is_not_silently_dropped_from_raw_history(inputs):
    bars = inputs.write_prices("TSTA")
    bars.loc[pd.Timestamp(FIRST_OOS), "split"] = -1.0
    inputs.write_prices("TSTA", frame=bars)

    report = inputs.run()
    assert report["status"] == "blocked"
    assert "invalid_actions" in issue_codes(report)


def test_partial_raw_cache_schema_does_not_hide_the_valid_sibling(inputs):
    import pyarrow.parquet as pq

    path = cache_path(inputs.cache, "yahoo", "TSTA")
    pq.write_table(pq.read_table(path).drop(["dividend"]), path)

    report = inputs.run()
    assert report["status"] == "blocked"
    assert any(
        issue["code"] == "invalid_cache" and issue.get("symbol") == "TSTA"
        for issue in report["blockers"]
    )
    assert report["coverage"]["symbols"]["TSTB"]["available"] is True


def test_preflight_uses_bounded_parquet_reads(inputs, monkeypatch):
    import pyarrow.parquet as pq

    used = set()
    read_table = pq.read_table

    def bounded_read(path, *args, **kwargs):
        filters = kwargs.get("filters")
        assert filters and filters[0][1] == "<" and pd.Timestamp(filters[0][2]) == pd.Timestamp(CUT)
        used.add(Path(path).name)
        return read_table(path, *args, **kwargs)

    monkeypatch.setattr(pq, "read_table", bounded_read)
    report = inputs.run()

    assert report["status"] == "passed" and report["blockers"] == []
    assert {"TSTA.parquet", "TSTB.parquet", "SPY.parquet", "_VIX.parquet", "DTB3.parquet"} <= used


@pytest.mark.parametrize("crossing", ["declaration", "membership", "mapping"])
def test_rejects_manifest_crossing_holdout_before_reading_market_data(
    inputs, monkeypatch, crossing
):
    import pyarrow.parquet as pq

    def unexpected(*args, **kwargs):
        pytest.fail("preflight touched a cache after accepting a protected declaration")

    if crossing == "declaration":
        inputs.manifest["membership"]["coverage_end"] = END.isoformat()
    elif crossing == "membership":
        inputs.manifest["membership"]["intervals"].append(interval("protected", CUT))
    else:
        inputs.manifest["yahoo_symbols"]["intervals"].append(
            interval("protected", CUT, symbol="PROTECTED")
        )
    monkeypatch.setattr(pq, "read_table", unexpected)

    report = inputs.run()
    assert report["status"] == "blocked"
    assert report["blockers"]


def test_protected_cache_values_do_not_change_coverage_or_input_fingerprints(inputs):
    bars = inputs.write_prices("TSTA")
    original = inputs.run()
    bars.loc[bars.index >= pd.Timestamp(CUT), "raw_close"] *= 20
    inputs.write_prices("TSTA", frame=bars)
    rates = pd.Series(4.0, index=inputs.index, name="DTB3")
    rates.loc[pd.Timestamp(CUT) :] = 900.0
    write_rate(fred_cache_path(inputs.cache), rates, "fred")

    changed = inputs.run()
    assert changed["input_fingerprints"] == original["input_fingerprints"]
    assert changed["coverage"] == original["coverage"]


def test_preflight_cli_reports_strict_json_and_meaningful_exit_status(inputs, capsys, monkeypatch):
    from trader import cli
    from trader.data import rates, yahoo

    def unexpected(*args, **kwargs):
        pytest.fail("preflight tried to fetch market data")

    def invalid_constant(constant):
        pytest.fail(f"preflight printed non-JSON constant {constant}")

    monkeypatch.setattr(yahoo, "download_bars", unexpected)
    monkeypatch.setattr(rates, "download_fred", unexpected)
    inputs.write_manifest()
    args = [
        "preflight-phase2",
        "--universe",
        str(inputs.path),
        "--cache-dir",
        str(inputs.cache),
        "--json",
    ]

    assert cli.main(args) == 0
    report = json.loads(capsys.readouterr().out, parse_constant=invalid_constant)
    assert report["status"] == "passed"

    inputs.manifest["yahoo_symbols"]["intervals"][0]["symbol"] = "NOTCACHED"
    inputs.write_manifest()
    assert cli.main(args) == 1
    report = json.loads(capsys.readouterr().out, parse_constant=invalid_constant)
    assert report["status"] == "blocked"
    assert {"missing_cache", "insufficient_rank_candidates"} <= issue_codes(report)

    with pytest.raises(SystemExit) as error:
        cli.main(["preflight-phase2"])
    assert error.value.code == 2
