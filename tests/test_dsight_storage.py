# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare indexed and static delivery against the independent in-memory queries."""

import copy
import gzip
import hashlib
import json
import math
import sqlite3

import pytest
from test_dsight import CLIENT, write_run

from srtctl.dsight import storage
from srtctl.dsight.build import build_dashboard, write_dashboard
from srtctl.dsight.bundle import MAX_CHUNK_BYTES, write_details
from srtctl.dsight.importer import Importer
from srtctl.dsight.query import KINDS, TraceDataset
from srtctl.dsight.storage import FILENAME, write_store


@pytest.fixture
def dataset(tmp_path):
    logs, sqlites = write_run(tmp_path)
    data = Importer(logs, sqlites, iteration_timezone="UTC").run()
    p = data["profiles"][0]
    p["names"].append("Ünicode nested")
    p["name_definitions"].append(None)
    # Long roots, exact endpoints, instantaneous ranges, source-order ties,
    # negative relative starts and short ranges near a long root's end.
    p["events"] = [
        [-1.0, 10.0, 0, "17", 1],
        [0.0, 10.0, 0, "17", 2],
        [2.0, 3.0, 1, "17", 3],
        [3.0, 3.0, 2, "17", 4],
        [3.0, 4.0, 0, "17", 5],
        [9.1, 9.100000001, 1, "17", 6],
    ]
    p["cpu"] = {
        "pid": 0,
        "names": ["a", "b"],
        "stacks": [[0, 0, 1], [1]],
        "samples": [[1, "17", 0, 1], [3, "17", 1, 2]],
        "attribution": "samples",
    }
    s = data["metrics"][0]
    s["temporal"] = "setting"
    s["points"] = [[1, 2, 0, 1], [1, 3, 0, 2], [3, None, 0, 3], [4, 5, 0, 4]]
    path = tmp_path / FILENAME
    write_store(data, path)
    return data, TraceDataset.from_path(path)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"start": 3, "end": 4},
        {"offset": 1, "limit": 1},
        {"limit": 0},
        {"start": 9.100000001, "end": 9.2},
        {"worker": "decode-0", "rank": 0},
    ],
)
def test_indexed_query_matches_existing_contract(dataset, kind, options):
    data, indexed = dataset
    options = {**options, "request_id": CLIENT, "points": True}
    assert indexed.query(kind, **options) == TraceDataset(data).query(kind, **options)


def test_unicode_filter_and_invalid_queries(dataset):
    data, indexed = dataset
    assert indexed.query("nsys", name="ÜNICODE") == TraceDataset(data).query("nsys", name="ÜNICODE")
    for options in ({"start": float("nan")}, {"limit": 1001}, {"offset": -1}, {"start": 4, "end": 3}):
        with pytest.raises(ValueError):
            indexed.query("nsys", **options)
    assert indexed.query("nsys", worker="missing")["total"] == 0


def test_rounded_duration_does_not_exclude_negative_start(dataset, tmp_path):
    data, _ = dataset
    data["meta"]["duration"] = 11
    data["profiles"][0]["events"] = [[-1e-30, 10, 0, "17", 1]]
    path = tmp_path / "rounded.sqlite"
    write_store(data, path)
    assert TraceDataset.from_path(path).query("nsys", start=10, end=11)["total"] == 1


def test_static_chunks_reconstruct_exact_data_and_crossing_windows(dataset, tmp_path):
    data, _ = dataset
    p = data["profiles"][0]
    p["events"] += [[i / 2000, i / 2000 + 0.001, 0, "17", 100 + i] for i in range(16000)]
    original = copy.deepcopy(data)
    folder = tmp_path / "detail"
    core = write_details(data, folder)
    assert data == original
    assert core["profiles"][0]["events"] == []
    assert "points" not in core["metrics"][0]
    restored = []
    window = []
    for c in core["profiles"][0]["event_chunks"]:
        raw = gzip.decompress((tmp_path / c["url"]).read_bytes())
        assert len(raw) <= MAX_CHUNK_BYTES
        rows = json.loads(raw)
        restored.extend(rows)
        if c["bounds"][0] <= 9.2 and c["bounds"][3] >= 9.1:
            window.extend(e for e in rows if e[0] <= 9.2 and e[1] >= 9.1)
    assert restored == p["events"]
    assert window == [e for e in p["events"] if e[0] <= 9.2 and e[1] >= 9.1]
    assert [e[4] for e in window] == [1, 2, 6]


def test_legacy_and_progressive_builds_and_failed_detail_generation(tmp_path, monkeypatch):
    logs, sqlites = write_run(tmp_path)
    out = tmp_path / "report"
    legacy = build_dashboard(logs, out, sqlites=sqlites, single_file=True)
    old = TraceDataset.from_path(legacy["data"]).query("nsys")
    build_dashboard(logs, out, sqlites=sqlites)
    assert TraceDataset.from_path(out).query("nsys") == old
    html = (out / "index.html").read_bytes()
    assert b'metricPayload0"' not in html
    assert (out / FILENAME).is_file()
    assert not (out / "trace-data.json.gz").exists()
    from srtctl.dsight import bundle

    monkeypatch.setattr(bundle, "write_details", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        build_dashboard(logs, out)
    assert (out / "index.html").read_bytes() == html
    assert TraceDataset.from_path(out).query("nsys") == old
    (out / "detail" / "user-note.txt").write_text("keep")
    with pytest.raises(ValueError, match="user-note"):
        build_dashboard(logs, out)


def test_sqlite_version_and_read_only_queries(dataset, tmp_path):
    _, indexed = dataset
    path = indexed.store.path
    before = path.stat()
    for kind in ("nsys", "metrics", "cpu"):
        indexed.query(kind)
    assert path.stat().st_mtime_ns == before.st_mtime_ns
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA user_version=999")
    with pytest.raises(ValueError, match="version"):
        TraceDataset.from_path(path)


def test_legacy_capabilities_survive_moving_detail_out_of_catalog(dataset, tmp_path):
    data, _ = dataset
    data.pop("capabilities", None)
    data.pop("metric_catalog", None)
    report = tmp_path / "legacy-repacked"
    write_dashboard(data, report)
    assert TraceDataset.from_path(report).query("summary") == TraceDataset(data).query("summary")


def test_replaced_generation_requires_reopening(dataset, tmp_path):
    data, indexed = dataset
    replacement = tmp_path / "replacement.sqlite"
    write_store(data, replacement)
    replacement.replace(indexed.store.path)
    with pytest.raises(ValueError, match="rebuilt; reopen"):
        indexed.query("nsys")
    assert TraceDataset.from_path(indexed.store.path).query("nsys") == TraceDataset(data).query("nsys")


def test_details_do_not_inflate_initial_html(dataset, tmp_path):
    data, _ = dataset
    small = write_dashboard(data, tmp_path / "small")
    data["profiles"][0]["events"] *= 10000
    large = write_dashboard(data, tmp_path / "large")
    from pathlib import Path

    # Six input rows become 60,000, but the initial document grows only by the
    # compressed shard catalog and density bins, not the event payload.
    assert Path(large["html"]).stat().st_size < Path(small["html"]).stat().st_size + 20000


def _decoded_statistics(series, lo, hi):
    """Independent oracle: decode every selected point, as version 1 queries did."""
    selected = [p for p in series["points"] if lo <= p[0] <= hi]
    values = [p[1] for p in selected if p[1] is not None]
    prior = [p for p in series["points"] if p[0] < lo]
    return {
        "samples": len(values),
        "min": min(values, default=None),
        "max": max(values, default=None),
        "mean": sum(values) / len(values) if values else None,
        "last": values[-1] if values else None,
        "points": selected[:1000],
        "points_total": len(selected),
        "points_truncated": len(selected) > 1000,
        "carried_setting": [p for p in prior if p[0] == prior[-1][0]],
    }


def _as_version_1(path):
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            DROP INDEX point_window;
            ALTER TABLE points DROP COLUMN value;
            CREATE INDEX point_window ON points (series,time);
            PRAGMA user_version=1;
        """)


METRIC_VALUES = {
    "floats": [0.1 * i - 60.0 for i in range(1500)],
    "integers": [(i * 7919) % 1013 - 500 for i in range(1500)],
    "nulls": [None if i % 3 else i / 7 for i in range(1500)],
    "all_null": [None] * 1500,
    "large_integers": [2**53 + 1 + i if i % 2 else i for i in range(1500)],
    "uint64": [2**64 - 1 - i for i in range(1500)],
    "large_negative_and_null": [None, -(2**53) - 1, 3, -(2**60) - 1, 0.5] * 300,
    "exact_limit": [2**53, -(2**53), 0] * 500,
    "signed_zero": [0.0, -0.0, 0] * 500,
}


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("values", METRIC_VALUES.values(), ids=METRIC_VALUES)
def test_metric_statistics_match_decoding_every_point(dataset, tmp_path, version, values):
    data, _ = dataset
    # Two points per timestamp, so settings carry conflicting values.
    points = [[(i // 2) / 75, value, 0, i] for i, value in enumerate(values)]
    data["metrics"] = [{**data["metrics"][0], "id": 0, "temporal": "setting", "points": points}]
    path = tmp_path / "metrics.sqlite"
    write_store(data, path)
    if version == 1:
        _as_version_1(path)
    indexed = TraceDataset.from_path(path)
    # Full run, inclusive bounds, one timestamp, no points, and the last points.
    for start, end in [(0, 10), (2.0, 7.0), (4.999, 5.0), (3.0001, 3.0002), (9.9, 10)]:
        actual = indexed.query("metrics", start=start, end=end, points=True)["items"][0]
        expected = _decoded_statistics(data["metrics"][0], start, end)
        mean = expected.pop("mean")
        # Compared as JSON: an integer must not come back as an equal float.
        assert json.dumps({key: actual[key] for key in expected}) == json.dumps(expected)
        if all(value is None or isinstance(value, int) for value in values):
            assert actual["mean"] == mean
        else:
            assert actual["mean"] == (None if mean is None else pytest.approx(mean, rel=1e-14, abs=1e-12))


def test_exact_integer_mean_is_not_rounded_through_doubles(dataset, tmp_path):
    data, _ = dataset
    values = [2**60, 1, -(2**60), 2]
    data["metrics"][0]["points"] = [[i, value, 0, i] for i, value in enumerate(values)]
    path = tmp_path / "exact.sqlite"
    write_store(data, path)
    assert TraceDataset.from_path(path).query("metrics")["items"][0]["mean"] == 3 / 4


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    ("values", "mean"),
    [
        ([2**53, 1, 0], (2**53 + 1) / 3),
        ([2**52, 2**52, 1], (2**53 + 1) / 3),
        # The bound itself must not round: 3 * 3002399751580331 is 2**53 + 1.
        ([3002399751580331] * 3, 3002399751580331),
        # Added in value order, as the index stores them, these overflow.
        ([1e308, -1e308, -9e307, 9e307], 0.0),
        ([None, 2**53, None, 1, 0], (2**53 + 1) / 3),
        ([5, 6, 8], 19 / 3),
    ],
)
def test_sums_beyond_double_precision_follow_source_order(dataset, tmp_path, version, values, mean):
    data, _ = dataset
    data["metrics"] = [
        {**data["metrics"][0], "id": 0, "points": [[1.0, value, 0, i] for i, value in enumerate(values)]}
    ]
    path = tmp_path / "sums.sqlite"
    write_store(data, path)
    if version == 1:
        _as_version_1(path)
    indexed = TraceDataset.from_path(path).query("metrics", points=True)
    assert indexed["items"][0]["mean"] == mean
    # The strict encoder rejects NaN and infinity, and tells 2 from 2.0.
    assert storage.dumps(indexed["items"]) == storage.dumps(TraceDataset(data).query("metrics", points=True)["items"])


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    ("points", "kind", "sign"),
    [
        ([(5.0, 3), (1.0, 3.0)], int, 1.0),
        ([(5.0, 3.0), (1.0, 3)], float, 1.0),
        ([(5.0, 0.0), (1.0, -0.0)], float, 1.0),
        ([(5.0, -0.0), (1.0, 0.0)], float, -1.0),
    ],
)
def test_equal_extremes_report_the_first_recorded_point(dataset, tmp_path, version, points, kind, sign):
    """Source order decides a tie, even when the later point has the earlier timestamp."""
    data, _ = dataset
    points = [[time, value, 0, i] for i, (time, value) in enumerate(points)]
    data["metrics"] = [{**data["metrics"][0], "id": 0, "temporal": None, "points": points}]
    path = tmp_path / "ties.sqlite"
    write_store(data, path)
    if version == 1:
        _as_version_1(path)
    stats = TraceDataset.from_path(path).query("metrics")["items"][0]
    for key in ("min", "max"):
        assert type(stats[key]) is kind
        assert math.copysign(1.0, stats[key]) == sign
    assert json.dumps(stats) == json.dumps(TraceDataset(data).query("metrics")["items"][0])


@pytest.mark.parametrize("values", [[None, 2**64 - 1, 3, None, 2**53 + 1], [None, 5, 2, None], [None, None]])
def test_metric_statistics_without_sqlite_json_functions(dataset, tmp_path, monkeypatch, values):
    data, _ = dataset
    points = [[float(i), value, 0, i] for i, value in enumerate(values)]
    data["metrics"] = [{**data["metrics"][0], "id": 0, "temporal": None, "points": points}]
    path = tmp_path / "no-json.sqlite"
    write_store(data, path)
    indexed = TraceDataset.from_path(path)
    connect = indexed.store.connect
    denied = []

    def deny_json(action, _, function, *__):
        if action == sqlite3.SQLITE_FUNCTION and function == "json_extract":
            denied.append(function)
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def without_json():
        conn = connect()
        conn.set_authorizer(deny_json)
        return conn

    monkeypatch.setattr(indexed.store, "connect", without_json)
    actual = indexed.query("metrics", points=True)["items"]
    assert denied
    assert json.dumps(actual) == json.dumps(TraceDataset(data).query("metrics", points=True)["items"])


def test_narrow_point_window_does_not_scan_the_rest_of_the_series(dataset, tmp_path, monkeypatch):
    data, _ = dataset
    points = [[i / 10_000, i, 0, i] for i in range(50_000)]
    data["metrics"] = [{**data["metrics"][0], "id": 0, "temporal": None, "points": points}]
    path = tmp_path / "narrow.sqlite"
    write_store(data, path)
    indexed = TraceDataset.from_path(path)
    connect = indexed.store.connect
    ticks = []

    def counted():
        conn = connect()
        conn.set_progress_handler(lambda: ticks.append(1), 1000)  # called every 1,000 VM instructions
        return conn

    monkeypatch.setattr(indexed.store, "connect", counted)
    item = indexed.query("metrics", start=0, end=0.0001, points=True)["items"][0]
    assert item["points"] == points[:2]
    assert len(ticks) < 10


def test_null_heavy_series_is_aggregated_without_decoding_the_nulls(dataset, tmp_path, monkeypatch):
    data, _ = dataset
    points = [[i / 1000, i if i % 1000 == 0 else None, 0, i] for i in range(10_000)]
    data["metrics"] = [
        {**data["metrics"][0], "id": 0, "temporal": None, "points": points},
        {**data["metrics"][0], "id": 1, "temporal": None, "points": [[p[0], None, 0, p[3]] for p in points]},
    ]
    path = tmp_path / "nulls.sqlite"
    write_store(data, path)
    indexed = TraceDataset.from_path(path)
    expected = TraceDataset(data).query("metrics")["items"]
    decoded = []
    loads = json.loads
    monkeypatch.setattr(storage.json, "loads", lambda text: decoded.append(text) or loads(text))
    actual = indexed.query("metrics")["items"]
    assert len(decoded) == 3
    assert [item["samples"] for item in actual] == [10, 0]
    assert actual == expected


def test_metric_query_decodes_only_the_returned_rows(dataset, tmp_path, monkeypatch):
    data, _ = dataset
    data["metrics"] = [
        {**data["metrics"][0], "id": 0, "temporal": None, "points": [[i / 1000, i, 0, i] for i in range(10_000)]}
    ]
    path = tmp_path / "large.sqlite"
    write_store(data, path)
    indexed = TraceDataset.from_path(path)
    decoded = []
    loads = json.loads
    monkeypatch.setattr(storage.json, "loads", lambda text: decoded.append(text) or loads(text))
    assert indexed.query("metrics")["items"][0]["samples"] == 10_000
    assert len(decoded) == 3  # min, max and last
    decoded.clear()
    item = indexed.query("metrics", points=True)["items"][0]
    assert (len(item["points"]), item["points_total"], item["points_truncated"]) == (1000, 10_000, True)
    assert len(decoded) == 1003


def test_details_from_the_store_are_identical_to_encoding_the_points_again(dataset, tmp_path):
    data, _ = dataset
    data["metrics"][0]["points"] = [[i / 2000, 2**64 - i if i % 5 else None, 0, i] for i in range(20_000)]
    path = tmp_path / "details.sqlite"
    write_store(data, path)
    encoded, reused = tmp_path / "encoded", tmp_path / "reused"
    assert write_details(data, encoded) == write_details(data, reused, path)
    shards = {p.name: p.read_bytes() for p in encoded.iterdir()}
    assert shards == {p.name: p.read_bytes() for p in reused.iterdir()}
    for name, raw in shards.items():
        assert hashlib.sha256(raw).hexdigest() + ".json.gz" == name
