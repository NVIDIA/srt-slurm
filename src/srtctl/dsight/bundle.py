# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable exact detail shards for ordinary static HTTP hosts.

SQLite serves local queries; these shards project the same normalized rows for
the browser without requiring a database runtime, Range requests or a service.
"""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any

from .storage import catalog, connect_read_only, dumps, pack, stored_points

MAX_CHUNK_BYTES = 512 * 1024
MAX_CHUNK_ROWS = 8192
DENSITY_BINS = 512


def _chunks(rows: Iterable[list[Any]], folder: Path, *, intervals: bool = False) -> list[dict[str, Any]]:
    return _shards(((row[0], row[1] if intervals else row[0], dumps(row)) for row in rows), folder)


def _shards(rows: Iterable[tuple[float, float, str]], folder: Path) -> list[dict[str, Any]]:
    """Write ``(start, end, encoded row)`` tuples as content-addressed shards."""
    result = []
    encoded: list[str] = []
    starts: list[float] = []
    ends: list[float] = []
    size = 2

    def flush() -> None:
        if not encoded:
            return
        raw = ("[" + ",".join(encoded) + "]").encode()
        compressed = pack(raw)
        digest = hashlib.sha256(compressed).hexdigest()
        (folder / (digest + ".json.gz")).write_bytes(compressed)
        result.append(
            {
                "url": f"detail/{digest}.json.gz",
                "sha256": digest,
                "decoded_sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(compressed),
                "decoded_bytes": len(raw),
                "count": len(encoded),
                "bounds": [min(starts), min(ends), max(starts), max(ends)],
            }
        )

    for start, end, value in rows:
        cost = len(value.encode()) + 1
        if encoded and (size + cost > MAX_CHUNK_BYTES or len(encoded) == MAX_CHUNK_ROWS):
            flush()
            encoded, starts, ends, size = [], [], [], 2
        encoded.append(value)
        starts.append(start)
        ends.append(end)
        size += cost
    flush()
    return result


def write_details(data: dict[str, Any], folder: Path, store: Path | None = None) -> dict[str, Any]:
    """Write every detail shard and return the browser catalog.

    ``store`` is the SQLite cache already written from the same ``data``. Its
    point payloads are the exact shard text, so points are not encoded twice.
    """
    folder.mkdir()
    core = catalog(data)
    core["delivery"] = {"version": 1, "kind": "static", "cache_bytes": 32 * 1024 * 1024}
    for source, target in zip(data["profiles"], core["profiles"], strict=True):
        delta = [0] * (DENSITY_BINS + 1)
        scale = DENSITY_BINS / data["meta"]["duration"]
        for event in source["events"]:
            if event[0] <= data["meta"]["duration"] and event[1] >= 0:
                a = max(0, min(DENSITY_BINS - 1, int(event[0] * scale)))
                b = max(0, min(DENSITY_BINS - 1, int(event[1] * scale)))
                delta[a] += 1
                delta[b + 1] -= 1
        # Preserve source order for pagination. min(start)/max(end) select every
        # crossing interval, including roots that began many chunks earlier.
        target["event_chunks"] = _chunks(source["events"], folder, intervals=True)
        target["event_density"] = list(itertools.accumulate(delta[:-1]))
        if source.get("cpu"):
            target["cpu"]["chunks"] = _chunks(source["cpu"]["samples"], folder)
    for target in core["metrics"]:
        target.pop("points")
    if store is None:
        for source, target in zip(data["metrics"], core["metrics"], strict=True):
            target["chunks"] = _chunks(source["points"], folder)
    else:
        with closing(connect_read_only(store)) as conn:
            for target in core["metrics"]:
                rows = ((time, time, payload) for time, payload in stored_points(conn, target["id"]))
                target["chunks"] = _shards(rows, folder)
    return core
