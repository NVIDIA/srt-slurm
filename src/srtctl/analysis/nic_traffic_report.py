# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-concurrency-window RDMA NIC traffic from the merged ``nic_traffic.csv``.

For each benchmark window, each NIC's window is snapped to its nearest sample
on each side, as the power report does. Between consecutive samples the
counter delta over the elapsed time is that interval's rate. An interval where
either counter decreased spans a counter reset (driver reload, port reset) and
is dropped. Over the remaining intervals:

* mean Gbit/s = summed byte deltas / summed interval time;
* peak Gbit/s = the highest single-interval rate.

A node's mean is the sum of its NICs' means; ``_node_window`` defines its peak.
"""

from __future__ import annotations

import csv
import functools
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from srtctl.analysis.power_energy_report import ConcurrencyWindow, discover_concurrency_windows, nearest_sample_index
from srtctl.core.nic_traffic import SAMPLES_HEADER
from srtctl.core.nic_traffic_session import NODES_DIRNAME, TRAFFIC_FILENAME, discovered_ports
from srtctl.core.node_samples import read_node_metadata
from srtctl.core.power.contract import MAX_SAMPLE_GAP_SECONDS

SUMMARY_FILENAME = "nic_traffic_summary.csv"
SUMMARY_HEADER = (
    "concurrency",
    "window_start_unix",
    "window_end_unix",
    "scope",
    "hostname",
    "device",
    "port",
    "netdev",
    "driver",
    "intervals",
    "dropped_intervals",
    "missing_ports",
    "mean_tx_gbps",
    "mean_rx_gbps",
    "peak_tx_gbps",
    "peak_rx_gbps",
)

_BITS_PER_GBIT = 1e9


@dataclass(frozen=True)
class NicSeries:
    """One RDMA port's cumulative byte counters, sorted by sample time."""

    hostname: str
    device: str
    port: str
    netdev: str
    driver: str
    times: np.ndarray
    sample_seqs: np.ndarray
    tx_bytes: np.ndarray
    rx_bytes: np.ndarray


@dataclass(frozen=True)
class WindowTraffic:
    """One NIC's or one node's traffic over one window."""

    intervals: int
    dropped_intervals: int
    mean_tx_gbps: float
    mean_rx_gbps: float
    peak_tx_gbps: float
    peak_rx_gbps: float


@dataclass(frozen=True)
class _NicWindow:
    traffic: WindowTraffic
    # The window's samples and which intervals between them are kept, for aligning a node's NICs by pass.
    seqs: np.ndarray
    times: np.ndarray
    tx_bytes: np.ndarray
    rx_bytes: np.ndarray
    valid: np.ndarray


def load_nic_series(path: Path) -> list[NicSeries]:
    """Group the merged CSV's rows into one series per (host, device, port)."""
    rows: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != SAMPLES_HEADER:
            raise ValueError(f"{path}: header is not {','.join(SAMPLES_HEADER)}")
        for row in reader:
            rows[(row["hostname"], row["device"], row["port"])].append(row)
    series = []
    for (hostname, device, port), group in sorted(rows.items()):
        group.sort(key=lambda row: float(row["timestamp_unix"]))
        series.append(
            NicSeries(
                hostname=hostname,
                device=device,
                port=port,
                netdev=group[-1]["netdev"],
                driver=group[-1]["driver"],
                times=np.array([float(row["timestamp_unix"]) for row in group]),
                sample_seqs=np.array([int(row["sample_seq"]) for row in group], dtype=np.int64),
                tx_bytes=np.array([int(row["tx_bytes"]) for row in group], dtype=np.int64),
                rx_bytes=np.array([int(row["rx_bytes"]) for row in group], dtype=np.int64),
            )
        )
    return series


def _nic_window(series: NicSeries, start: float, end: float) -> _NicWindow | None:
    """The NIC's traffic over ``[start, end]``, or None when samples do not cover the window."""
    first = nearest_sample_index(series.times, start)
    last = nearest_sample_index(series.times, end)
    if (
        last <= first
        or abs(series.times[first] - start) > MAX_SAMPLE_GAP_SECONDS
        or abs(series.times[last] - end) > MAX_SAMPLE_GAP_SECONDS
    ):
        return None
    times = series.times[first : last + 1]
    tx_bytes = series.tx_bytes[first : last + 1]
    rx_bytes = series.rx_bytes[first : last + 1]
    seconds = np.diff(times)
    tx = np.diff(tx_bytes)
    rx = np.diff(rx_bytes)
    valid = (seconds > 0) & (tx >= 0) & (rx >= 0)
    if not valid.any():
        return None
    seconds, tx, rx = seconds[valid], tx[valid], rx[valid]
    tx_gbps = tx * 8 / seconds / _BITS_PER_GBIT
    rx_gbps = rx * 8 / seconds / _BITS_PER_GBIT
    elapsed = float(seconds.sum())
    return _NicWindow(
        traffic=WindowTraffic(
            intervals=int(valid.sum()),
            dropped_intervals=int((~valid).sum()),
            mean_tx_gbps=float(tx.sum()) * 8 / elapsed / _BITS_PER_GBIT,
            mean_rx_gbps=float(rx.sum()) * 8 / elapsed / _BITS_PER_GBIT,
            peak_tx_gbps=float(tx_gbps.max()),
            peak_rx_gbps=float(rx_gbps.max()),
        ),
        seqs=series.sample_seqs[first : last + 1],
        times=times,
        tx_bytes=tx_bytes,
        rx_bytes=rx_bytes,
        valid=valid,
    )


def _node_window(nics: list[_NicWindow]) -> WindowTraffic:
    """Summed NIC means, and as peak the highest node rate the samples prove, so the peak never overstates the node.

    A row's timestamp is its own reads, up to hundreds of milliseconds into a pass, so passes, not times, align NICs.
    """
    # Rates add only over spans between passes (``sample_seq``) every NIC sampled: a NIC that missed a read has a
    # two-pass interval, and adding it to a one-pass rate would overstate the node.
    passes = functools.reduce(np.intersect1d, (nic.seqs for nic in nics))
    spans = []
    kept = np.ones(max(len(passes) - 1, 0), dtype=bool)
    for nic in nics:
        # Rows are in time order, which a clock step can make differ from pass order.
        order = np.argsort(nic.seqs, kind="stable")
        at = order[np.searchsorted(nic.seqs, passes, sorter=order)]
        dropped = np.concatenate(([0], np.cumsum(~nic.valid)))[at]
        kept &= (np.diff(at) > 0) & (np.diff(dropped) == 0)
        spans.append(at)
    tx_gbps: np.ndarray = np.zeros(int(kept.sum()))
    rx_gbps: np.ndarray = np.zeros(int(kept.sum()))
    for nic, at in zip(nics, spans, strict=True):
        start, end = at[:-1][kept], at[1:][kept]
        seconds = nic.times[end] - nic.times[start]
        tx_gbps += (nic.tx_bytes[end] - nic.tx_bytes[start]) * 8 / seconds / _BITS_PER_GBIT
        rx_gbps += (nic.rx_bytes[end] - nic.rx_bytes[start]) * 8 / seconds / _BITS_PER_GBIT
    # The other NICs' traffic is not negative, so each NIC's own peak is also a proven node rate.
    return WindowTraffic(
        intervals=int(kept.sum()),
        dropped_intervals=sum(nic.traffic.dropped_intervals for nic in nics),
        mean_tx_gbps=sum(nic.traffic.mean_tx_gbps for nic in nics),
        mean_rx_gbps=sum(nic.traffic.mean_rx_gbps for nic in nics),
        peak_tx_gbps=float(max([*tx_gbps, *(nic.traffic.peak_tx_gbps for nic in nics)])),
        peak_rx_gbps=float(max([*rx_gbps, *(nic.traffic.peak_rx_gbps for nic in nics)])),
    )


@dataclass(frozen=True)
class NicTrafficSummary:
    rows: list[tuple[object, ...]]
    # "<host>/<device>/<port> @ concurrency <n>" for NICs whose samples do not cover a window.
    uncovered: list[str]


def summarize(
    series: list[NicSeries], windows: list[ConcurrencyWindow], discovered: frozenset[tuple[str, str, str]] = frozenset()
) -> NicTrafficSummary:
    """One ``nic`` row per covered NIC and one ``node`` row per host, per window.

    ``discovered`` holds each ``(host, device, port)`` a sampler found at startup. A node row's
    ``missing_ports`` counts its discovered or sampled ports without a usable window, which its totals leave out.
    """
    rows: list[tuple[object, ...]] = []
    uncovered: list[str] = []
    unsampled = sorted(discovered - {(nic.hostname, nic.device, nic.port) for nic in series})
    for window in windows:
        head = (window.concurrency, window.start_unix, window.end_unix)
        by_node: dict[str, list[_NicWindow]] = defaultdict(list)
        missing = Counter(host for host, _, _ in unsampled)
        uncovered.extend(
            f"{host}/{device}/{port} @ concurrency {window.concurrency}" for host, device, port in unsampled
        )
        for nic in series:
            result = _nic_window(nic, window.start_unix, window.end_unix)
            if result is None:
                missing[nic.hostname] += 1
                uncovered.append(f"{nic.hostname}/{nic.device}/{nic.port} @ concurrency {window.concurrency}")
                continue
            by_node[nic.hostname].append(result)
            rows.append(
                (*head, "nic", nic.hostname, nic.device, nic.port, nic.netdev, nic.driver, *_values(result.traffic, 0))
            )
        for hostname, nics in sorted(by_node.items()):
            rows.append((*head, "node", hostname, "", "", "", "", *_values(_node_window(nics), missing[hostname])))
    return NicTrafficSummary(rows=rows, uncovered=uncovered)


def _values(traffic: WindowTraffic, missing_ports: int) -> tuple[object, ...]:
    return (
        traffic.intervals,
        traffic.dropped_intervals,
        missing_ports,
        round(traffic.mean_tx_gbps, 6),
        round(traffic.mean_rx_gbps, 6),
        round(traffic.peak_tx_gbps, 6),
        round(traffic.peak_rx_gbps, 6),
    )


def write_run_summary(log_dir: Path, nic_dir: Path) -> NicTrafficSummary:
    """Summarize ``<nic_dir>/nic_traffic.csv`` over the run's windows into ``nic_traffic_summary.csv``.

    Raises:
        PowerReportError: The run has no benchmark windows to summarize over.
    """
    windows = discover_concurrency_windows(log_dir)
    discovered = discovered_ports(read_node_metadata(nic_dir / NODES_DIRNAME))
    summary = summarize(load_nic_series(nic_dir / TRAFFIC_FILENAME), windows, discovered)
    with (nic_dir / SUMMARY_FILENAME).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(SUMMARY_HEADER)
        writer.writerows(summary.rows)
    return summary
