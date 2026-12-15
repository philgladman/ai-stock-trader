"""Declared Phase 2 overrides: parsing, validation and application on synthetic data."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trader.data import overrides as ov
from trader.data.store import ORIGINS, cache_path, read_bars, write_bars

REASON = "A reason long enough to be a real explanation."


def doc(**sections):
    base = {"schema_version": 1}
    base.update(sections)
    import yaml

    return yaml.safe_dump(base).encode()


def adjustment(**kw):
    return {
        "symbol": "AAA",
        "event": "2020-03-04",
        "scale_before": 2.0,
        "reason": REASON,
        **kw,
    }


def frame(n=10, start="2020-03-02"):
    idx = pd.bdate_range(start, periods=n)
    px = np.arange(100.0, 100.0 + n)
    out = pd.DataFrame(
        {"open": px, "high": px + 1, "low": px - 1, "close": px, "volume": 1000.0}, index=idx
    )
    for column in ("open", "high", "low", "close"):
        out[f"raw_{column}"] = out[column]
    out["dividend"] = 0.0
    out["split"] = 1.0
    return out


def test_committed_overrides_file_is_valid_and_declares_the_known_decisions():
    path = Path(__file__).resolve().parents[1] / ov.DEFAULT_PATH
    declared, digest = ov.load_overrides(path)
    assert len(digest) == 64
    dhr = declared.adjustment_overrides
    assert [(o.symbol, o.event) for o in dhr] == [("DHR", date(2016, 7, 5))]
    assert dhr[0].scale_before == pytest.approx(1.5755, abs=1e-4)
    assert dhr[0].expected_event_return == pytest.approx(0.0233)
    ends = {x.group: x.end for x in declared.membership_exclusions}
    assert ends == {"AGN": date(2015, 3, 17), "JCI": date(2016, 9, 6)}
    assert {(a.symbol, a.successor) for a in declared.symbol_aliases} >= {("EQR", "VMRK")}
    assert [(r.symbol, r.group) for r in declared.symbol_routes] == [("IR", "TT")]
    assert [(d.label, d.security_id) for d in declared.dataset_series_ids] == [("HWM", "HWM-DS")]
    every = [
        *declared.adjustment_overrides,
        *declared.membership_exclusions,
        *declared.symbol_aliases,
        *declared.alias_rejections,
        *declared.symbol_routes,
        *declared.dataset_series_ids,
    ]
    assert all(len(item.reason) >= 10 for item in every)


@pytest.mark.parametrize(
    "sections",
    [
        {"adjustment_overrides": [{k: v for k, v in adjustment().items() if k != "reason"}]},
        {"adjustment_overrides": [adjustment(reason="short")]},
        {"adjustment_overrides": [adjustment(scale_before=1.0)]},
        {"adjustment_overrides": [adjustment(scale_before=-2.0)]},
        {"adjustment_overrides": [adjustment(unknown="x")]},
        {"adjustment_overrides": [adjustment(), adjustment()]},
        {
            "membership_exclusions": [
                {"group": "X", "start": "2020-01-02", "end": "2020-01-02", "reason": REASON}
            ]
        },
        {
            "membership_exclusions": [
                {"group": "X", "start": "2020-01-01", "end": "2020-03-01", "reason": REASON},
                {"group": "X", "start": "2020-02-01", "end": "2020-04-01", "reason": REASON},
            ]
        },
        {
            "symbol_aliases": [{"symbol": "A", "successor": "B", "reason": REASON}],
            "alias_rejections": [{"symbol": "A", "reason": REASON}],
        },
        {"dataset_series_ids": [{"label": "A", "security_id": "A-DS", "reason": REASON}] * 2},
    ],
)
def test_invalid_declarations_are_rejected(sections):
    with pytest.raises(ov.OverrideError):
        ov.parse_overrides(doc(**sections))


def test_unreadable_or_wrong_schema_files_are_rejected():
    for payload in (b"[1, 2]", b"schema_version: 2", b": : :", b"a: b\n\tc"):
        with pytest.raises(ov.OverrideError):
            ov.parse_overrides(payload)


def test_adjustment_override_scales_ohlc_and_records_the_change():
    original = frame()
    declared = ov.parse_overrides(doc(adjustment_overrides=[adjustment(scale_before=0.5)]))
    out, records = ov.apply_adjustment_overrides(original, "AAA", declared)
    event = pd.Timestamp("2020-03-04")
    before = out.index < event
    for column in ("open", "high", "low", "close"):
        np.testing.assert_allclose(out.loc[before, column], original.loc[before, column] * 0.5)
        pd.testing.assert_series_equal(out.loc[~before, column], original.loc[~before, column])
    for column in ("raw_open", "raw_high", "raw_low", "raw_close", "dividend", "split", "volume"):
        pd.testing.assert_series_equal(out[column], original[column])
    assert out is not original and original.loc[~before, "close"].iloc[0] == 102.0
    (record,) = records
    assert record["kind"] == "scale_adjusted_before" and record["event"] == "2020-03-04"
    assert record["scale_before"] == 0.5 and record["reason"] == REASON
    assert record["event_return_before"] == pytest.approx(102 / 101 - 1)
    assert record["event_return_after"] == pytest.approx(102 / 50.5 - 1)


def test_override_can_match_a_reference_event_return_within_tolerance():
    original = frame()
    k = (102 / 1.0233) / 101.0  # prior close that gives +2.33% into the event close of 102
    declared = ov.parse_overrides(
        doc(
            adjustment_overrides=[
                adjustment(scale_before=k, expected_event_return=0.0233, tolerance=1e-6)
            ]
        )
    )
    out, (record,) = ov.apply_adjustment_overrides(original, "AAA", declared)
    assert out["close"].pct_change().loc["2020-03-04"] == pytest.approx(0.0233)
    assert record["expected_event_return"] == 0.0233


def test_override_with_the_wrong_target_or_series_fails_loudly():
    original = frame()
    wrong = ov.parse_overrides(
        doc(adjustment_overrides=[adjustment(expected_event_return=0.5, tolerance=0.01)])
    )
    with pytest.raises(ov.OverrideError, match="not within"):
        ov.apply_adjustment_overrides(original, "AAA", wrong)
    missing_event = ov.parse_overrides(doc(adjustment_overrides=[adjustment(event="2020-03-07")]))
    with pytest.raises(ov.OverrideError, match="not a bar"):
        ov.apply_adjustment_overrides(original, "AAA", missing_event)
    first_bar = ov.parse_overrides(doc(adjustment_overrides=[adjustment(event="2020-03-02")]))
    with pytest.raises(ov.OverrideError, match="no bars before"):
        ov.apply_adjustment_overrides(original, "AAA", first_bar)


def test_symbols_without_a_declared_override_pass_through_untouched():
    original = frame()
    declared = ov.parse_overrides(doc(adjustment_overrides=[adjustment()]))
    out, records = ov.apply_adjustment_overrides(original, "BBB", declared)
    assert records == [] and out is original


def test_override_records_survive_the_cache_round_trip(tmp_path):
    declared = ov.parse_overrides(doc(adjustment_overrides=[adjustment(scale_before=0.5)]))
    out, records = ov.apply_adjustment_overrides(frame(), "AAA", declared)
    path = cache_path(tmp_path, "yahoo", "AAA")
    meta = write_bars(
        path,
        out,
        "AAA",
        "yahoo",
        origin="sp500_data",
        origin_detail="synthetic label AAA-202001",
        adjustments=records,
    )
    back = read_bars(path).meta
    assert back == meta
    assert back["origin"] == "sp500_data" and back["adjustments"] == records
    assert back["source"] == "yahoo"


def test_origin_is_validated_and_does_not_change_the_content_hash(tmp_path):
    assert ORIGINS == ("yahoo", "yahoo_successor", "sp500_data")
    bars = frame()
    plain = write_bars(cache_path(tmp_path, "yahoo", "AAA"), bars, "AAA", "yahoo")
    tagged = write_bars(cache_path(tmp_path, "yahoo", "BBB"), bars, "BBB", "yahoo", origin="yahoo")
    assert "origin" not in plain and "adjustments" not in plain
    assert tagged["origin"] == "yahoo" and tagged["content_hash"] == plain["content_hash"]
    with pytest.raises(ValueError, match="origin"):
        write_bars(cache_path(tmp_path, "yahoo", "CCC"), bars, "CCC", "yahoo", origin="vendor")
    with pytest.raises(ValueError, match="too long"):
        write_bars(
            cache_path(tmp_path, "yahoo", "CCC"), bars, "CCC", "yahoo", origin_detail="x" * 600
        )
    assert not cache_path(tmp_path, "yahoo", "CCC").exists()


def d(text):
    return date.fromisoformat(text)


def test_membership_exclusions_cut_the_declared_stretch_only():
    declared = ov.parse_overrides(
        doc(
            membership_exclusions=[
                {"group": "AGN", "start": "2011-12-05", "end": "2015-03-17", "reason": REASON},
                {"group": "ZZZ", "start": "2013-01-01", "end": "2013-02-01", "reason": REASON},
            ]
        )
    )
    spans = [(d("2011-12-05"), d("2020-05-12"))]
    assert ov.exclude_membership(spans, "AGN", declared) == [(d("2015-03-17"), d("2020-05-12"))]
    assert ov.exclude_membership(spans, "OTHER", declared) == spans
    inner = ov.exclude_membership(spans, "ZZZ", declared)
    assert inner == [(d("2011-12-05"), d("2013-01-01")), (d("2013-02-01"), d("2020-05-12"))]
    assert ov.exclude_membership([(d("2011-12-05"), d("2012-01-01"))], "AGN", declared) == []
    assert ov.declared_exclusion_covers(
        declared.membership_exclusions, "AGN", d("2012-01-03"), d("2013-01-01")
    )
    assert not ov.declared_exclusion_covers(
        declared.membership_exclusions, "AGN", d("2012-01-03"), d("2016-01-01")
    )


def test_alias_table_adds_declared_successors_and_drops_rejected_ones():
    declared = ov.parse_overrides(
        doc(
            symbol_aliases=[{"symbol": "FI", "successor": "FISV", "reason": REASON}],
            alias_rejections=[{"symbol": "KFT", "reason": REASON}],
        )
    )
    table = ov.resolve_aliases({"ABC": "COR", "KFT": "MDLZ", "FI": "WRONG"}, declared)
    assert table == {"ABC": "COR", "FI": "FISV"}


def test_reused_ticker_routes_its_early_stretch_to_the_other_security():
    declared = ov.parse_overrides(
        doc(
            symbol_routes=[
                {"symbol": "IR", "before": "2020-03-02", "group": "TT", "reason": REASON}
            ]
        )
    )
    both = ov.route_interval("IR", d("2011-12-05"), d("2025-12-04"), "IR", declared)
    assert both == [
        ("TT", d("2011-12-05"), d("2020-03-02")),
        ("IR", d("2020-03-02"), d("2025-12-04")),
    ]
    assert ov.route_interval("IR", d("2011-12-05"), d("2019-01-01"), "IR", declared) == [
        ("TT", d("2011-12-05"), d("2019-01-01"))
    ]
    assert ov.route_interval("IR", d("2021-01-01"), d("2022-01-01"), "IR", declared) == [
        ("IR", d("2021-01-01"), d("2022-01-01"))
    ]
    assert ov.route_interval("XYZ", d("2011-12-05"), d("2012-01-01"), "XYZ", declared) == [
        ("XYZ", d("2011-12-05"), d("2012-01-01"))
    ]


def test_dataset_series_ids_use_the_declared_id_else_suffix_only_on_collision():
    declared = ov.parse_overrides(
        doc(dataset_series_ids=[{"label": "HWM", "security_id": "HWM-DS", "reason": REASON}])
    )
    live = {"HWM", "AAPL"}
    assert ov.dataset_security_id("HWM", live, declared) == "HWM-DS"
    assert ov.dataset_security_id("AAPL", live, declared) == "AAPL-DS"  # undeclared collision
    assert ov.dataset_security_id("DEAD", live, declared) == "DEAD"
    with pytest.raises(ov.OverrideError, match="already used"):
        ov.dataset_security_id("HWM", live | {"HWM-DS"}, declared)
