"""Phase 2 data preparation and preflight with synthetic membership, bars and rates."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trader import prepare
from trader.data.calendar import sessions
from trader.data.rates import fred_cache_path, read_rate, write_rate
from trader.data.store import cache_path, read_bars, write_bars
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

    def write_prices(self, symbol, *, raw=True, source="yahoo", index=None, frame=None, **meta):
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
        write_bars(path, frame, symbol, source, requested_start=idx[0], **meta)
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
        ("mapping_hole", "symbol_interval_starts_late"),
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


YAHOO_REFERENCE = "synthetic local Yahoo cache, source version 7"


def tree_bytes(path):
    return {
        child.relative_to(path): child.read_bytes() for child in path.rglob("*") if child.is_file()
    }


def test_prepare_publishes_only_bounded_verified_inputs_without_touching_originals(
    inputs, tmp_path, monkeypatch
):
    import pyarrow.parquet as pq

    from trader.data import rates, yahoo

    def unexpected(*args, **kwargs):
        pytest.fail("preparation contacted a provider")

    monkeypatch.setattr(yahoo, "download_bars", unexpected)
    monkeypatch.setattr(rates, "download_fred", unexpected)
    inputs.write_manifest()
    # Unrelated files must never be copied just because they share the cache root.
    inputs.write_prices("TSTEXTRA")
    padded = inputs.write_prices("TSTA")
    weekend = pd.Timestamp("2017-06-03")
    before_start = pd.Timestamp("2015-12-31")
    padded.loc[weekend] = padded.iloc[0]
    padded.loc[before_start] = padded.iloc[0]
    inputs.write_prices("TSTA", frame=padded.sort_index())
    source_before = tree_bytes(inputs.cache)
    manifest_before = inputs.path.read_bytes()
    seen = set()
    read_table = pq.read_table

    def fenced_read(path, *args, **kwargs):
        if Path(path).is_relative_to(inputs.cache):
            seen.add(Path(path).name)
            filters = kwargs.get("filters")
            assert filters and filters[0][1] == "<"
            assert pd.Timestamp(filters[0][2]) == pd.Timestamp(CUT)
        return read_table(path, *args, **kwargs)

    monkeypatch.setattr(pq, "read_table", fenced_read)
    out = tmp_path / "prepared"
    report = prepare.prepare_phase2(inputs.path, inputs.cache, out, YAHOO_REFERENCE)

    assert report["status"] == "prepared" and report["blockers"] == []
    assert report["preflight"]["status"] == "passed"
    assert seen == {"TSTA.parquet", "TSTB.parquet", "SPY.parquet", "_VIX.parquet", "DTB3.parquet"}
    assert tree_bytes(inputs.cache) == source_before
    assert inputs.path.read_bytes() == manifest_before == (out / "universe.json").read_bytes()
    assert not list(tmp_path.glob(".prepared.stage-*"))
    assert not list(tmp_path.glob("ledgers/*"))

    identity = json.loads((out / "bundle.json").read_text())
    saved_preflight = json.loads((out / "preflight.json").read_text())
    assert identity["bundle_id"] == report["bundle_id"]
    assert identity["yahoo_reference"] == YAHOO_REFERENCE
    assert identity["input_fingerprints"] == saved_preflight["input_fingerprints"]
    assert prepare.run_preflight(out / "universe.json", out / "raw") == saved_preflight
    assert set(identity["files"]) | {"bundle.json"} == {p.as_posix() for p in tree_bytes(out)}
    for relative, digest in identity["files"].items():
        assert hashlib.sha256((out / relative).read_bytes()).hexdigest() == digest
    for symbol in ("TSTA", "TSTB", "SPY", "^VIX"):
        bars = read_bars(cache_path(out / "raw", "yahoo", symbol))
        original = read_bars(cache_path(inputs.cache, "yahoo", symbol), cut_before=CUT)
        assert bars.meta["downloaded_at"] == original.meta["downloaded_at"]
        assert len(bars.bars) and (bars.bars.index < pd.Timestamp(CUT)).all()
        expected = (
            original.bars.drop([weekend, before_start]) if symbol == "TSTA" else original.bars
        )
        pd.testing.assert_frame_equal(bars.bars, expected)
    cash, meta = read_rate(fred_cache_path(out / "raw"))
    original_rate, original_meta = read_rate(fred_cache_path(inputs.cache), cut_before=CUT)
    assert meta["downloaded_at"] == original_meta["downloaded_at"]
    assert len(cash) and (cash.index < pd.Timestamp(CUT)).all()
    pd.testing.assert_series_equal(cash, original_rate)


def test_prepare_with_missing_inputs_is_retryable_and_does_not_publish_a_partial_bundle(
    inputs, tmp_path
):
    inputs.manifest["yahoo_symbols"]["intervals"][0]["symbol"] = "NOTCACHED"
    inputs.write_manifest()
    out = tmp_path / "prepared"
    report = prepare.prepare_phase2(inputs.path, inputs.cache, out, YAHOO_REFERENCE)
    assert report["status"] == "blocked"
    assert {"missing_cache", "insufficient_rank_candidates"} <= issue_codes(report)
    assert not out.exists() and not list(tmp_path.glob(".prepared.stage-*"))

    inputs.write_prices("NOTCACHED")
    report = prepare.prepare_phase2(inputs.path, inputs.cache, out, YAHOO_REFERENCE)
    assert report["status"] == "prepared"
    assert cache_path(out / "raw", "yahoo", "NOTCACHED").is_file()


def test_prepare_repeats_identically_on_new_destination_without_overwriting_existing(
    inputs, tmp_path
):
    inputs.write_manifest()
    first, second = tmp_path / "prepared-1", tmp_path / "prepared-2"
    original = prepare.prepare_phase2(inputs.path, inputs.cache, first, YAHOO_REFERENCE)
    repeated = prepare.prepare_phase2(inputs.path, inputs.cache, second, YAHOO_REFERENCE)
    assert original["status"] == repeated["status"] == "prepared"
    assert original["bundle_id"] == repeated["bundle_id"]
    expected = tree_bytes(first)
    assert expected == tree_bytes(second)

    blocked = prepare.prepare_phase2(inputs.path, inputs.cache, first, "another Yahoo source")
    assert blocked["status"] == "blocked" and "output_exists" in issue_codes(blocked)
    assert tree_bytes(first) == expected


def test_prepare_declines_changed_input_after_source_preflight(inputs, tmp_path, monkeypatch):
    inputs.write_manifest()
    bars = inputs.write_prices("TSTA")
    real_preflight = prepare.run_preflight

    def preflight_then_change(source_manifest, cache):
        result = real_preflight(source_manifest, cache)
        if cache == inputs.cache:
            bars.loc[pd.Timestamp(FIRST_OOS), ["close", "raw_close"]] += 0.01
            inputs.write_prices("TSTA", frame=bars)
        return result

    monkeypatch.setattr(prepare, "run_preflight", preflight_then_change)
    out = tmp_path / "prepared"
    result = prepare.prepare_phase2(inputs.path, inputs.cache, out, YAHOO_REFERENCE)

    assert result["status"] == "blocked"
    assert "fingerprint_mismatch" in issue_codes(result)
    assert not out.exists() and not list(tmp_path.glob(".prepared.stage-*"))


@pytest.mark.parametrize(
    ("case", "code"),
    [
        ("absent", "invalid_manifest"),
        ("bad_yahoo_reference", "invalid_reference"),
        ("bad_universe_reference", "unsafe_manifest_provenance"),
    ],
)
def test_prepare_rejects_unusable_manifest_or_private_reference_before_cache_checks(
    inputs, tmp_path, monkeypatch, case, code
):
    def unexpected(*args, **kwargs):
        pytest.fail("preparation opened preflight with a missing or unsafe input")

    monkeypatch.setattr(prepare, "run_preflight", unexpected)
    private_ref = "https://demo-user:FAKE-PW-9a@vendor.invalid/private"
    if case == "bad_universe_reference":
        inputs.manifest["membership"]["reference"] = private_ref
    if case != "absent":
        inputs.write_manifest()
    yahoo_reference = private_ref if case == "bad_yahoo_reference" else YAHOO_REFERENCE
    out = tmp_path / "prepared"
    report = prepare.prepare_phase2(inputs.path, inputs.cache, out, yahoo_reference)

    assert report["status"] == "blocked" and code in issue_codes(report)
    assert "FAKE-PW-9a" not in json.dumps(report)
    assert not out.exists() and not list(tmp_path.glob(".prepared.stage-*"))


@pytest.mark.parametrize("via_alias", [False, True])
def test_prepare_cannot_publish_inside_the_shared_raw_tree(
    inputs, tmp_path, monkeypatch, via_alias
):
    inputs.write_manifest()
    checkout = tmp_path / "checkout"
    shared = checkout / "data" / "raw"
    shared.mkdir(parents=True)
    sentinel = shared / "original"
    sentinel.write_text("keep")
    monkeypatch.setattr(prepare, "repo_root", lambda: checkout)
    if via_alias:
        alias = tmp_path / "raw-alias"
        alias.symlink_to(shared, target_is_directory=True)
        out = alias / "prepared"
    else:
        out = shared / "prepared"
    report = prepare.prepare_phase2(inputs.path, inputs.cache, out, YAHOO_REFERENCE)

    assert report["status"] == "blocked"
    assert "shared_cache_output" in issue_codes(report)
    assert tree_bytes(shared) == {Path("original"): b"keep"}


def test_prepare_cli_uses_strict_json_and_exit_codes(inputs, tmp_path, capsys):
    from trader import cli

    def invalid_constant(value):
        pytest.fail(f"preparation printed a non-JSON constant: {value}")

    inputs.write_manifest()
    out = tmp_path / "prepared"
    args = [
        "prepare-phase2",
        "--universe",
        str(inputs.path),
        "--source-cache",
        str(inputs.cache),
        "--output",
        str(out),
        "--yahoo-reference",
        YAHOO_REFERENCE,
        "--json",
    ]
    assert cli.main(args) == 0
    accepted = json.loads(capsys.readouterr().out, parse_constant=invalid_constant)
    assert accepted["status"] == "prepared"
    assert cli.main(args) == 1
    blocked = json.loads(capsys.readouterr().out, parse_constant=invalid_constant)
    assert blocked["status"] == "blocked" and "output_exists" in issue_codes(blocked)
    with pytest.raises(SystemExit) as error:
        cli.main(["prepare-phase2"])
    assert error.value.code == 2


# ---------------------------------------------------------------- provenance, widening, diagnostics


def diagnostics_for(report, code):
    return [item for item in report["diagnostics"] if item["code"] == code]


def bar_frame(idx, jump_at=None, ratio=15.0, *, recorded=True, adjusted=False):
    """Flat-ish OHLCV with raw prices jumping by ``ratio`` at position ``jump_at``."""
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
    for column in ("open", "high", "low", "close"):
        frame[f"raw_{column}"] = frame[column]
    frame["dividend"] = 0.0
    frame["split"] = 1.0
    if jump_at is not None:
        later = idx[jump_at:]
        for column in ("open", "high", "low", "close"):
            frame.loc[later, f"raw_{column}"] *= ratio
            if not adjusted:
                frame.loc[later, column] *= ratio
        if recorded:
            frame.loc[idx[jump_at], "split"] = 1.0 / ratio
    return frame


def test_origin_and_adjustments_reach_preflight_and_the_bundle(inputs, tmp_path):
    record = {"kind": "scale_adjusted_before", "event": "2016-07-05", "scale_before": 1.5}
    inputs.write_prices("TSTA", origin="yahoo_successor", origin_detail="was OLDA")
    inputs.write_prices("TSTB", origin="sp500_data", adjustments=[record])
    inputs.write_manifest()
    report = inputs.run()
    checks = report["coverage"]["symbols"]
    assert checks["TSTA"]["origin"] == "yahoo_successor"
    assert checks["TSTA"]["origin_detail"] == "was OLDA"
    assert checks["TSTB"]["origin"] == "sp500_data" and checks["TSTB"]["adjustments"] == [record]
    assert "origin" not in checks["SPY"]

    out = tmp_path / "prepared"
    prepared = prepare.prepare_phase2(inputs.path, inputs.cache, out, YAHOO_REFERENCE)
    assert prepared["status"] == "prepared"
    identity = json.loads((out / "bundle.json").read_text())
    assert identity["series_provenance"] == {
        "TSTA": {"origin": "yahoo_successor", "origin_detail": "was OLDA"},
        "TSTB": {"origin": "sp500_data", "adjustments": [record]},
    }
    staged = read_bars(cache_path(out / "raw", "yahoo", "TSTB")).meta
    assert staged["origin"] == "sp500_data" and staged["adjustments"] == [record]
    saved = json.loads((out / "preflight.json").read_text())
    assert prepare.run_preflight(out / "universe.json", out / "raw") == saved


def test_an_unknown_origin_blocks_the_series(inputs):
    import pyarrow.parquet as pq

    path = cache_path(inputs.cache, "yahoo", "TSTA")
    table = pq.read_table(path)
    meta = json.loads(table.schema.metadata[b"trader"])
    meta["origin"] = "somewhere-else"
    pq.write_table(table.replace_schema_metadata({b"trader": json.dumps(meta).encode()}), path)
    report = inputs.run()
    assert report["status"] == "blocked"
    assert any(
        item["code"] == "invalid_cache" and item.get("symbol") == "TSTA"
        for item in report["blockers"]
    )


def test_symbol_interval_may_start_before_membership_but_never_after(inputs):
    members = inputs.manifest["membership"]["intervals"]
    symbols = inputs.manifest["yahoo_symbols"]["intervals"]
    late_member = date(2016, 6, 1)
    members[1]["start"] = late_member.isoformat()
    report = inputs.run()  # asset-b's symbol starts 2016-01-04, before its membership: allowed
    assert report["status"] == "passed" and not report["blockers"]

    symbols[1]["start"] = date(2016, 9, 1).isoformat()  # now after membership starts
    blocked = inputs.run()
    assert blocked["status"] == "blocked"
    late = [i for i in blocked["blockers"] if i["code"] == "symbol_interval_starts_late"]
    assert [i["security_id"] for i in late] == ["asset-b"]
    assert "never later" in late[0]["message"] and "2016-09-01" in late[0]["message"]
    assert "missing_mapping" not in issue_codes(blocked)


def test_a_symbol_starting_after_membership_ended_is_not_a_late_start(inputs):
    # Membership that ends before the symbol begins is a plain missing mapping, not a late start.
    inputs.manifest["membership"]["intervals"][1]["end"] = date(2016, 3, 1).isoformat()
    inputs.manifest["yahoo_symbols"]["intervals"][1]["start"] = date(2016, 6, 1).isoformat()
    blocked = inputs.run()
    assert "symbol_interval_starts_late" not in issue_codes(blocked)
    assert "missing_mapping" in issue_codes(blocked)


def test_prepare_names_symbols_it_leaves_out_of_the_bundle(inputs, tmp_path):
    after_dev = date(2018, 1, 2)
    inputs.manifest["membership"]["intervals"] += [
        interval("asset-c", after_dev),
        interval("asset-d", after_dev),
    ]
    inputs.manifest["yahoo_symbols"]["intervals"] += [
        interval("asset-c", after_dev, symbol="TSTC"),
        interval("asset-d", after_dev, symbol="TSTD"),
    ]
    inputs.write_prices("TSTC")  # has pre-cut bars but joins after the development window
    # TSTD has no cache file at all (no pre-cut bars)
    inputs.write_manifest()
    out = tmp_path / "prepared"
    report = prepare.prepare_phase2(inputs.path, inputs.cache, out, YAHOO_REFERENCE)
    assert report["status"] == "prepared" and report["blockers"] == []
    omitted = {
        item["symbol"]: item["code"]
        for item in report["diagnostics"]
        if item["code"].startswith("omitted_")
    }
    assert omitted == {
        "TSTC": "omitted_not_development_member",
        "TSTD": "omitted_no_precut_bars",
    }
    tstd = next(i for i in report["diagnostics"] if i.get("symbol") == "TSTD")
    assert "asset-d" in tstd["message"] and "no usable bars" in tstd["message"]
    identity = json.loads((out / "bundle.json").read_text())
    assert identity["omitted_symbols"] == [
        {"symbol": "TSTC", "code": "omitted_not_development_member"},
        {"symbol": "TSTD", "code": "omitted_no_precut_bars"},
    ]
    assert not cache_path(out / "raw", "yahoo", "TSTC").exists()


def test_a_bundle_with_every_symbol_staged_reports_no_omissions(inputs, tmp_path):
    inputs.write_manifest()
    report = prepare.prepare_phase2(inputs.path, inputs.cache, tmp_path / "ok", YAHOO_REFERENCE)
    assert report["status"] == "prepared"
    assert not [i for i in report["diagnostics"] if i["code"].startswith("omitted_")]
    assert json.loads((tmp_path / "ok" / "bundle.json").read_text())["omitted_symbols"] == []


def test_multi_month_gaps_are_reported_once_per_symbol(inputs):
    idx = inputs.index
    kept = idx[(idx < pd.Timestamp("2016-03-01")) | (idx >= pd.Timestamp("2016-06-01"))]
    inputs.write_prices("TSTA", index=kept)
    report = inputs.run()
    assert report["status"] == "passed"
    found = diagnostics_for(report, "multi_month_gap")
    assert [item["symbol"] for item in found] == ["TSTA"]
    before = kept[kept < pd.Timestamp("2016-03-01")][-1]
    after = kept[kept >= pd.Timestamp("2016-06-01")][0]
    assert f"2016-02-29 to {after.date()} ({(after - before).days} days)" in found[0]["message"]
    assert "Gaps of at least 60 calendar days between usable bars (1)" in found[0]["message"]


def test_short_holiday_gaps_are_not_reported(inputs):
    assert not diagnostics_for(inputs.run(), "multi_month_gap")


def test_reverse_splits_missing_from_adjusted_prices_are_reported(inputs):
    idx = inputs.index
    inputs.write_prices("TSTA", frame=bar_frame(idx, 200, recorded=True))  # recorded, not applied
    after_gap = idx.delete(range(150, 200))  # 50 missing sessions, about ten weeks
    inputs.write_prices("TSTB", frame=bar_frame(after_gap, 150, recorded=False))  # not recorded
    inputs.write_prices("SPY", frame=bar_frame(idx, 200, recorded=True, adjusted=True))
    report = inputs.run()
    assert report["status"] == "passed"
    found = {i["symbol"]: i["message"] for i in diagnostics_for(report, "unadjusted_reverse_split")}
    assert set(found) == {"TSTA", "TSTB"}  # SPY is a correctly adjusted reverse split
    assert "recorded but not applied" in found["TSTA"] and "x15.00" in found["TSTA"]
    assert "no split recorded, after a gap" in found["TSTB"] and "x15.00" in found["TSTB"]


def test_ordinary_large_moves_are_not_reverse_splits(inputs):
    idx = inputs.index
    inputs.write_prices("TSTA", frame=bar_frame(idx, 200, ratio=1.8, recorded=False))
    # A big one-day jump with no gap and no split on record is the quality report's job.
    inputs.write_prices("TSTB", frame=bar_frame(idx, 200, ratio=15.0, recorded=False))
    assert not diagnostics_for(inputs.run(), "unadjusted_reverse_split")
