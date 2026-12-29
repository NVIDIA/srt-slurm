# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned, read-only query cache of normalized evidence (never raw sources).

Large arrays live in indexed tables. The catalog retains the existing identity,
clock, coverage and lifecycle contract. Relative seconds are stored unchanged;
this cache does not claim to recover raw timestamps absent from an old import.
"""

from __future__ import annotations

import gzip
import json
import math
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

from .capabilities import capabilities

VERSION = 2
# Version 1 has no ``points.value``. Its evidence is identical, so preserved
# reports stay queryable by decoding payloads instead of requiring a rebuild.
READABLE_VERSIONS = (1, VERSION)
FILENAME = "trace-data.sqlite"
MAX_POINTS = 1000
# Every integer up to this magnitude has an exact IEEE-754 double.
EXACT_INTEGER = 2**53

# Reused because json.dumps() builds a new encoder per call for these options,
# which is costly when encoding millions of four-element rows.
_ENCODER = json.JSONEncoder(separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def dumps(value: Any) -> str:
    return _ENCODER.encode(value)


def pack(raw: bytes) -> bytes:
    """Reproducible gzip for browser payloads. Level 1 trades some size for build time."""
    return gzip.compress(raw, compresslevel=1, mtime=0)


def connect_read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def aggregate_value(value: float | None) -> float | None:
    """The value SQL may aggregate, or None when a double could round it.

    Arrow uint64 counters can exceed 53 bits. Leaving those NULL beside a
    non-null payload makes the query decode the exact integers instead.
    """
    return None if isinstance(value, int) and abs(value) > EXACT_INTEGER else value


def catalog(data: dict[str, Any]) -> dict[str, Any]:
    profiles = []
    for profile in data["profiles"]:
        item = {**profile, "events": [], "event_count": len(profile["events"])}
        if profile.get("cpu"):
            cpu = profile["cpu"]
            item["cpu"] = {**cpu, "samples": [], "sample_count": len(cpu["samples"])}
        profiles.append(item)
    return {
        **data,
        "capabilities": data["capabilities"] if "capabilities" in data else capabilities(data),
        "profiles": profiles,
        "metrics": [{**s, "points": []} for s in data["metrics"]],
    }


def duration_bucket(start: float, end: float) -> int:
    # Isolate long intervals so they don't extend every short-range index scan.
    return math.ceil(math.log2(max(end - start, 1e-9)))


def write_store(data: dict[str, Any], path: Path) -> None:
    """Write a new store inside the caller's unpublished staging directory."""
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE catalog (json TEXT NOT NULL, generation TEXT NOT NULL);
            CREATE TABLE events (
                profile INTEGER, ordinal INTEGER, bucket INTEGER, start REAL, end REAL,
                name INTEGER, tid TEXT, source_row INTEGER,
                PRIMARY KEY (profile, ordinal)
            ) WITHOUT ROWID;
            CREATE TABLE durations (profile INTEGER, bucket INTEGER, maximum REAL,
                PRIMARY KEY (profile, bucket)) WITHOUT ROWID;
            CREATE TABLE samples (profile INTEGER, ordinal INTEGER, time REAL, payload TEXT,
                PRIMARY KEY (profile, ordinal)) WITHOUT ROWID;
            CREATE TABLE points (series INTEGER, ordinal INTEGER, time REAL, value REAL, payload TEXT,
                PRIMARY KEY (series, ordinal)) WITHOUT ROWID;
        """)
        conn.execute("INSERT INTO catalog VALUES (?,?)", (dumps(catalog(data)), uuid.uuid4().hex))
        for profile in data["profiles"]:
            pid = profile["id"]
            conn.executemany(
                "INSERT INTO events VALUES (?,?,?,?,?,?,?,?)",
                ((pid, i, duration_bucket(e[0], e[1]), *e) for i, e in enumerate(profile["events"])),
            )
            conn.executemany(
                "INSERT INTO samples VALUES (?,?,?,?)",
                ((pid, i, s[0], dumps(s)) for i, s in enumerate((profile.get("cpu") or {}).get("samples", []))),
            )
        for series in data["metrics"]:
            conn.executemany(
                "INSERT INTO points VALUES (?,?,?,?,?)",
                ((series["id"], i, p[0], aggregate_value(p[1]), dumps(p)) for i, p in enumerate(series["points"])),
            )
        conn.executescript("""
            INSERT INTO durations SELECT profile,bucket,max(end-start) FROM events GROUP BY profile,bucket;
            CREATE INDEX event_window ON events (profile,bucket,start);
            CREATE INDEX sample_window ON samples (profile,time);
            CREATE INDEX point_window ON points (series,time,value);
        """)
        conn.execute(f"PRAGMA user_version={VERSION}")


def stored_points(conn: sqlite3.Connection, series: int) -> Iterator[tuple[float, str]]:
    """Yield ``(time, payload)`` in source order; payload is the point's exact ``dumps`` text."""
    return conn.execute("SELECT time,payload FROM points WHERE series=? ORDER BY ordinal", (series,))


class TraceStore:
    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        with closing(self.connect()) as conn:
            self.version = conn.execute("PRAGMA user_version").fetchone()[0]
            if self.version not in READABLE_VERSIONS:
                raise ValueError(f"Unsupported DSight SQLite version: {self.version}; expected {VERSION}")
            raw, self.generation = conn.execute("SELECT json,generation FROM catalog").fetchone()
            self.data = json.loads(raw)

    def connect(self) -> sqlite3.Connection:
        return connect_read_only(self.path)

    def _metric_statistics(self, conn: sqlite3.Connection, series: int, lo: float, hi: float) -> dict[str, Any]:
        """Summarize the window's non-null samples without decoding every payload.

        SQL aggregates the covering index. The reported min, max and last still
        come from payloads, so recorded integers are not returned as floats.
        """
        window = "FROM points INDEXED BY point_window WHERE series=? AND time>=? AND time<=?"
        args = (series, lo, hi)
        if self.version > 1:
            total, samples, low, high, summed, last = conn.execute(
                "SELECT count(*),count(value),min(value),max(value),sum(value),"
                f"max(CASE WHEN value IS NOT NULL THEN ordinal END) {window}",
                args,
            ).fetchone()
            # A NULL beside a non-null payload is an integer a double could round.
            inexact = False
            if total > samples:
                try:
                    hidden = f"SELECT 1 {window} AND value IS NULL AND json_extract(payload,'$[1]') IS NOT NULL LIMIT 1"
                    inexact = conn.execute(hidden, args).fetchone() is not None
                except sqlite3.OperationalError:
                    # SQLite before 3.38 may be built without JSON functions.
                    inexact = True
            if not samples and not inexact:
                return {"samples": 0, "min": None, "max": None, "mean": None, "last": None}
            # Within this bound a sum of integers is exact and no partial sum can
            # overflow. Beyond it SQL could round or return infinity or NULL, also
            # because the index adds equal timestamps in value order, not ordinal.
            # Dividing keeps the bound exact; the product of two floats could round.
            if not inexact and max(abs(low), abs(high)) <= EXACT_INTEGER // samples:
                # Equal values can be recorded differently (3 and 3.0, 0.0 and -0.0).
                # Report the first in source order, which timestamps need not follow.
                # The covering index holds ordinals, so this reads no payloads.
                first_low, first_high = conn.execute(
                    f"SELECT min(CASE WHEN value=? THEN ordinal END),min(CASE WHEN value=? THEN ordinal END) {window}",
                    (low, high, *args),
                ).fetchone()

                def recorded(ordinal: int) -> float:
                    query = "SELECT payload FROM points WHERE series=? AND ordinal=?"
                    return json.loads(conn.execute(query, (series, ordinal)).fetchone()[0])[1]

                return {
                    "samples": samples,
                    "min": recorded(first_low),
                    "max": recorded(first_high),
                    "mean": summed / samples,
                    "last": recorded(last),
                }
        # A version 1 store, or values SQL cannot check or sum exactly. Starting from an
        # integer keeps an all-integer sum exact.
        samples = summed = 0
        low = high = last = None
        for (payload,) in conn.execute(f"SELECT payload {window} ORDER BY ordinal", args):
            value = json.loads(payload)[1]
            if value is not None:
                samples += 1
                low = value if low is None else min(low, value)
                high = value if high is None else max(high, value)
                summed += value
                last = value
        return {
            "samples": samples,
            "min": low,
            "max": high,
            "mean": summed / samples if samples else None,
            "last": last,
        }

    def _metric_points(self, conn: sqlite3.Connection, series: int, lo: float, hi: float) -> dict[str, Any]:
        """Decode only the returned slice, starting at the window's first ordinal."""
        total, first = conn.execute(
            "SELECT count(*),min(ordinal) FROM points INDEXED BY point_window WHERE series=? AND time>=? AND time<=?",
            (series, lo, hi),
        ).fetchone()
        if not total:
            return {"points": [], "points_total": 0, "points_truncated": False}
        # Unary plus keeps the time filter off point_window, so rows arrive in
        # primary-key order and the scan stops at the limit without a sort. The
        # limit is never above total, or it would read on to the end of the series.
        rows = conn.execute(
            "SELECT payload FROM points WHERE series=? AND ordinal>=? AND +time>=? AND +time<=? "
            "ORDER BY ordinal LIMIT ?",
            (series, first, lo, hi, min(total, MAX_POINTS)),
        )
        return {
            "points": [json.loads(payload) for (payload,) in rows],
            "points_total": total,
            "points_truncated": total > MAX_POINTS,
        }

    def query(
        self,
        kind: str,
        *,
        lo: float,
        hi: float,
        worker: str | None,
        rank: int | None,
        profile: int | None,
        name: str | None,
        offset: int,
        limit: int,
        points: bool,
    ) -> dict[str, Any]:
        def page(total: int, items: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
            return dict(total=total, items=items, offset=offset, limit=limit, range=[lo, hi], **extra)

        profiles = [
            p
            for p in self.data["profiles"]
            if (not worker or p["worker"] == worker)
            and (rank is None or p["rank"] == rank)
            and (profile is None or p["id"] == profile)
        ]
        if kind == "profiles":
            rows = [
                {k: v for k, v in p.items() if k not in ("events", "names", "cpu")}
                | {"cpu_samples": (p.get("cpu") or {}).get("sample_count", 0)}
                for p in profiles
            ]
            return page(len(rows), rows[offset : offset + limit])
        with closing(self.connect()) as conn:
            if conn.execute("SELECT generation FROM catalog").fetchone()[0] != self.generation:
                raise ValueError("DSight dataset was rebuilt; reopen it before querying")
            if kind == "metrics":
                series = [
                    s
                    for s in self.data["metrics"]
                    if (not worker or s["worker"] == worker)
                    and (not name or s["name"] == name)
                    and (rank is None or str(s["rank"]) == str(rank))
                ]
                rows = []
                for s in series[offset : offset + limit]:
                    item = {k: v for k, v in s.items() if k != "points"}
                    item.update(self._metric_statistics(conn, s["id"], lo, hi))
                    if s.get("temporal") == "setting":
                        item["carried_setting"] = [
                            json.loads(r[0])
                            for r in conn.execute(
                                "SELECT payload FROM points WHERE series=? AND time=(SELECT max(time) FROM points "
                                "WHERE series=? AND time<?) ORDER BY ordinal",
                                (s["id"], s["id"], lo),
                            )
                        ]
                    if points:
                        item.update(self._metric_points(conn, s["id"], lo, hi))
                    rows.append(item)
                return page(len(series), rows)
            if kind == "cpu":
                hotspots: dict[str, int] = {}
                count = 0
                for p in profiles:
                    cpu = p.get("cpu")
                    if not cpu:
                        continue
                    for (payload,) in conn.execute(
                        "SELECT payload FROM samples WHERE profile=? AND time>=? AND time<=?",
                        (p["id"], lo, hi),
                    ):
                        sample = json.loads(payload)
                        count += 1
                        for symbol in {cpu["names"][i] for i in cpu["stacks"][sample[2]]}:
                            hotspots[symbol] = hotspots.get(symbol, 0) + 1
                ordered = sorted(hotspots.items(), key=lambda x: (-x[1], x[0]))
                return page(
                    len(ordered),
                    [{"symbol": k, "samples": n, "fraction": n / count} for k, n in ordered[offset : offset + limit]],
                    total_samples=count,
                    attribution="Inclusive process samples; not per-request CPU time.",
                )
            # Each duration class has a measured maximum. Both start bounds use
            # the index, followed by an exact inclusive-overlap check. nextafter
            # protects a boundary from cancellation in the subtraction.
            conn.execute("CREATE TEMP TABLE bounds (profile INTEGER, bucket INTEGER, lower REAL)")
            conn.execute("CREATE TEMP TABLE names (profile INTEGER, name INTEGER, PRIMARY KEY(profile,name))")
            by_id = {p["id"]: p for p in profiles}
            for p in profiles:
                if name:
                    conn.executemany(
                        "INSERT INTO names VALUES (?,?)",
                        ((p["id"], i) for i, n in enumerate(p["names"]) if name.lower() in n.lower()),
                    )
                for bucket, maximum in conn.execute("SELECT bucket,maximum FROM durations WHERE profile=?", (p["id"],)):
                    conn.execute(
                        "INSERT INTO bounds VALUES (?,?,?)",
                        (p["id"], bucket, math.nextafter(lo - math.nextafter(maximum, math.inf), -math.inf)),
                    )
            rows, total = [], 0
            if profiles:
                selection = (
                    "SELECT e.* FROM bounds b CROSS JOIN events e INDEXED BY event_window "
                    "WHERE e.profile=b.profile AND e.bucket=b.bucket AND e.start>=b.lower "
                    "AND e.start<=? AND e.end>=?"
                )
                if name:
                    selection += " AND EXISTS (SELECT 1 FROM names n WHERE n.profile=e.profile AND n.name=e.name)"
                args = [hi, lo]
                total = conn.execute("SELECT count(*) FROM (" + selection + ")", args).fetchone()[0]
                for pid, _, _, a, b, ni, tid, rowid in conn.execute(
                    selection + " ORDER BY e.start,e.profile,e.source_row LIMIT ? OFFSET ?", [*args, limit, offset]
                ):
                    p = by_id[pid]
                    rows.append(
                        {
                            "profile": pid,
                            "worker": p["worker"],
                            "rank": p["rank"],
                            "start": a,
                            "end": b,
                            "name": p["names"][ni],
                            "global_tid": tid,
                            "pid": ((int(tid) >> 24) & 0xFFFFFF) if tid.isdigit() else None,
                            "tid": (int(tid) & 0xFFFFFF) if tid.isdigit() else None,
                            "definition": p["name_definitions"][ni] if p.get("name_definitions") else None,
                            "rowid": rowid,
                            "evidence_source": p["evidence_source"],
                        }
                    )
            return page(
                total,
                rows,
                attribution="Shared worker/rank activity; overlap does not establish request ownership.",
                partial=any(p["truncated"] for p in profiles),
            )
