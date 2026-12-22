# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-node CSVs and readiness markers written by bare-host collectors.

A host collector (``cpu_power``, ``nic_traffic``) runs once per node until
SIGTERM and writes ``<nodes_dir>/<host>.csv`` plus ``<ready_dir>/<host>.ready.json``
or ``<host>.error.json``. The head node reads the markers to learn which nodes
started, then stops the collectors and merges the CSVs into one file.
"""

from __future__ import annotations

import contextlib
import csv
import json
import os
import signal
import socket
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from srtctl.core.processes import ManagedProcess


def create_capture_dirs(*dirs: Path) -> None:
    """Create ``dirs`` under a group-writable umask."""
    os.umask(0o002)
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)


def node_hostname() -> str:
    """The Slurm node name, which the head node expects in every row and marker."""
    return os.environ.get("SLURMD_NODENAME") or socket.gethostname().split(".", 1)[0]


def stop_on_signals() -> threading.Event:
    """An event that SIGTERM or SIGINT sets; the head node stops a collector with SIGTERM."""
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda _signum, _frame: stop.set())
    return stop


@dataclass(frozen=True)
class NodeMarkers:
    """Nodes that published a ready marker, and each node's error-marker message."""

    ready: frozenset[str]
    errors: dict[str, str]


def read_node_markers(ready_dir: Path) -> NodeMarkers:
    ready = frozenset(path.name.removesuffix(".ready.json") for path in ready_dir.glob("*.ready.json"))
    errors: dict[str, str] = {}
    for path in sorted(ready_dir.glob("*.error.json")):
        message = ""
        with contextlib.suppress(OSError, json.JSONDecodeError, AttributeError):
            message = str(json.loads(path.read_text()).get("error", ""))
        errors[path.name.removesuffix(".error.json")] = message
    return NodeMarkers(ready=ready, errors=errors)


def read_node_metadata(nodes_dir: Path) -> dict[str, Any]:
    """Each node's ``<host>.metadata.json``, by host; unreadable files are left out."""
    metadata: dict[str, Any] = {}
    for path in sorted(nodes_dir.glob("*.metadata.json")):
        with contextlib.suppress(OSError, json.JSONDecodeError):
            metadata[path.name.removesuffix(".metadata.json")] = json.loads(path.read_text())
    return metadata


@dataclass(frozen=True)
class MergedNodeCsvs:
    row_count: int
    observed_nodes: tuple[str, ...]
    malformed: bool
    # Each distinct value of the caller's ``series_columns`` among the merged rows.
    observed_series: frozenset[tuple[str, ...]] = frozenset()


def merge_node_csvs(
    nodes_dir: Path,
    header: tuple[str, ...],
    output: Path,
    *,
    sort_key: Callable[[list[str]], Any],
    series_columns: tuple[str, ...] = (),
) -> MergedNodeCsvs:
    """Concatenate every ``<nodes_dir>/*.csv`` whose header is ``header`` into ``output``.

    A file with another header, a row of the wrong width, or an unreadable file
    is skipped and reported as ``malformed``; the rows that do parse still merge.
    """
    hostname_column = header.index("hostname")
    series_indexes = [header.index(column) for column in series_columns]
    rows: list[list[str]] = []
    observed: set[str] = set()
    series: set[tuple[str, ...]] = set()
    malformed = False
    for path in sorted(nodes_dir.glob("*.csv")):
        try:
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.reader(handle)
                if tuple(next(reader, ())) != header:
                    malformed = True
                    continue
                for row in reader:
                    if len(row) != len(header):
                        malformed = True
                        continue
                    rows.append(row)
                    observed.add(row[hostname_column])
                    if series_indexes:
                        series.add(tuple(row[index] for index in series_indexes))
        except (OSError, csv.Error, UnicodeDecodeError):
            malformed = True
    rows.sort(key=sort_key)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return MergedNodeCsvs(
        row_count=len(rows),
        observed_nodes=tuple(sorted(observed)),
        malformed=malformed,
        observed_series=frozenset(series),
    )


@dataclass(frozen=True)
class NodeCapture:
    """The merged samples, plus the expected nodes with no rows and the processes that exited before the stop."""

    merged: MergedNodeCsvs
    missing_nodes: tuple[str, ...]
    exited_processes: tuple[str, ...]


def stop_and_merge(
    processes: Sequence[ManagedProcess],
    expected_nodes: Iterable[str],
    nodes_dir: Path,
    header: tuple[str, ...],
    output: Path,
    *,
    sort_key: Callable[[list[str]], Any],
    series_columns: tuple[str, ...] = (),
) -> NodeCapture:
    """Terminate ``processes``, then merge ``nodes_dir``'s CSVs into ``output``."""
    exited = tuple(process.name for process in processes if not process.is_running)
    for process in processes:
        process.terminate()
    merged = merge_node_csvs(nodes_dir, header, output, sort_key=sort_key, series_columns=series_columns)
    missing = tuple(sorted(set(expected_nodes) - set(merged.observed_nodes)))
    return NodeCapture(merged=merged, missing_nodes=missing, exited_processes=exited)
