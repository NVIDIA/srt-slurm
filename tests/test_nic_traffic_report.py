# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-window NIC traffic summary math and its post-processing step."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from srtctl.analysis.nic_traffic_report import SUMMARY_FILENAME, SUMMARY_HEADER, load_nic_series, summarize
from srtctl.analysis.power_energy_report import BENCHMARK_TYPE_SA_BENCH, ConcurrencyWindow
from srtctl.cli.mixins.postprocess_stage import PostProcessStageMixin
from srtctl.core.nic_traffic import SAMPLES_HEADER

GB = 125_000_000  # bytes in one gigabit

# One sampler pass per second; each pass reads node-a's rdma1 0.3 s after its rdma0.
# node-a rdma0 moves 1, 2, (counter reset), 3 Gbit in consecutive passes and receives 2 Gbit in the last one;
# node-a rdma1 moves 2, 1, 1, 1 Gbit; node-b starts sampling too late to cover the window.
SAMPLES = [
    *(
        ("node-a", "rdma0", seq, 100.0 + seq, tx, rx)
        for seq, (tx, rx) in enumerate([(0, 0), (1 * GB, 0), (3 * GB, 0), (10, 0), (3 * GB + 10, 2 * GB)])
    ),
    *(("node-a", "rdma1", seq, 100.3 + seq, tx * GB, 0) for seq, tx in enumerate([0, 2, 3, 4, 5])),
    ("node-b", "rdma0", 0, 103.5, 0, 0),
    ("node-b", "rdma0", 1, 104.5, GB, 0),
]


def _write_traffic(path: Path, samples: list[tuple[str, str, int, float, int, int]] = SAMPLES) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(SAMPLES_HEADER)
        for host, device, seq, timestamp, tx, rx in sorted(samples, key=lambda sample: sample[3]):
            writer.writerow((repr(timestamp), seq, host, device, "1", f"net-{device}", "ionic", tx, rx))


def _window(start: float, end: float) -> ConcurrencyWindow:
    return ConcurrencyWindow(
        benchmark_type=BENCHMARK_TYPE_SA_BENCH,
        concurrency=4,
        start_unix=start,
        end_unix=end,
        output_tokens=1,
        input_tokens=1,
        source=Path("results.json"),
    )


def _rows(rows: list[tuple[object, ...]]) -> dict[tuple[object, ...], dict[str, object]]:
    keyed = {}
    for row in rows:
        record = dict(zip(SUMMARY_HEADER, row, strict=True))
        keyed[(record["scope"], record["hostname"], record["device"])] = record
    return keyed


def test_window_mean_and_peak_drop_the_counter_reset_interval(tmp_path: Path) -> None:
    _write_traffic(tmp_path / "nic_traffic.csv")

    summary = summarize(load_nic_series(tmp_path / "nic_traffic.csv"), [_window(100.2, 103.9)])

    rows = _rows(summary.rows)
    assert set(rows) == {("nic", "node-a", "rdma0"), ("nic", "node-a", "rdma1"), ("node", "node-a", "")}
    rdma0 = rows[("nic", "node-a", "rdma0")]
    assert (rdma0["intervals"], rdma0["dropped_intervals"]) == (3, 1)
    assert rdma0["mean_tx_gbps"] == pytest.approx(2.0)  # (1 + 2 + 3) Gbit over the 3 kept seconds
    assert rdma0["peak_tx_gbps"] == pytest.approx(3.0)
    assert rdma0["mean_rx_gbps"] == pytest.approx(2 / 3, abs=1e-6)
    assert rdma0["peak_rx_gbps"] == pytest.approx(2.0)
    assert (rdma0["netdev"], rdma0["driver"]) == ("net-rdma0", "ionic")
    rdma1 = rows[("nic", "node-a", "rdma1")]
    assert rdma1["intervals"] == 4
    assert (rdma1["mean_tx_gbps"], rdma1["peak_tx_gbps"]) == pytest.approx((1.25, 2.0))
    node = rows[("node", "node-a", "")]
    assert node["intervals"] == 3  # rdma0's counter reset takes its pass out of the node peak
    assert node["mean_tx_gbps"] == pytest.approx(3.25)
    # 3 + 1 Gbit/s in the last pass, though rdma1's row is stamped 0.3 s after rdma0's; the NIC peaks
    # (3 and 2 Gbit/s) fall in different passes, so their sum is not the node peak.
    assert node["peak_tx_gbps"] == pytest.approx(4.0)
    assert node["peak_rx_gbps"] == pytest.approx(2.0)
    assert node["dropped_intervals"] == 1
    assert summary.uncovered == ["node-b/rdma0/1 @ concurrency 4"]


def test_node_peak_adds_rates_only_over_passes_every_nic_spans(tmp_path: Path) -> None:
    # rdma0 sends 100 Gbit in the first second and rdma1 in the next, so no second carries more than
    # 100 Gbit/s. rdma0 fails its middle read, so its one interval spans both passes at 50 Gbit/s.
    samples = [
        ("node-a", "rdma0", 0, 100.0, 0, 0),
        ("node-a", "rdma0", 2, 102.0, 100 * GB, 0),
        *(("node-a", "rdma1", seq, 100.0 + seq, tx * GB, 0) for seq, tx in enumerate([0, 0, 100])),
    ]
    _write_traffic(tmp_path / "nic_traffic.csv", samples)

    summary = summarize(load_nic_series(tmp_path / "nic_traffic.csv"), [_window(100.0, 102.0)])

    node = _rows(summary.rows)[("node", "node-a", "")]
    assert node["peak_tx_gbps"] == pytest.approx(100.0)
    assert node["mean_tx_gbps"] == pytest.approx(100.0)
    assert node["intervals"] == 1


def test_node_peak_is_at_least_each_nic_peak(tmp_path: Path) -> None:
    # rdma1 is read 0.4 s after rdma0, so the window's start snaps rdma1 to pass 0 and rdma0 to pass 1;
    # rdma1's 90 Gbit/s first second has no rdma0 rate in the window to add to.
    samples = [
        *(("node-a", "rdma0", seq, 100.0 + seq, tx * GB, 0) for seq, tx in enumerate([0, 0, 0, 0, 90])),
        *(("node-a", "rdma1", seq, 100.4 + seq, tx * GB, 0) for seq, tx in enumerate([0, 90, 90, 90, 90])),
    ]
    _write_traffic(tmp_path / "nic_traffic.csv", samples)

    summary = summarize(load_nic_series(tmp_path / "nic_traffic.csv"), [_window(100.75, 103.75)])

    assert _rows(summary.rows)[("node", "node-a", "")]["peak_tx_gbps"] == pytest.approx(90.0)


def test_node_peak_skips_passes_a_clock_step_reorders(tmp_path: Path) -> None:
    # The clock steps back 1.5 s after pass 2, so time order reads passes 0, 1, 3, 2, 4, 5.
    samples = [
        (host, device, seq, 100.0 + seq - (1.5 if seq >= 3 else 0.0) + offset, seq * 10 * GB, 0)
        for host, device, offset in (("node-a", "rdma0", 0.0), ("node-a", "rdma1", 0.2))
        for seq in range(6)
    ]
    _write_traffic(tmp_path / "nic_traffic.csv", samples)

    summary = summarize(load_nic_series(tmp_path / "nic_traffic.csv"), [_window(100.0, 103.5)])

    node = _rows(summary.rows)[("node", "node-a", "")]
    assert node["intervals"] == 2  # passes 0 -> 1 and 4 -> 5
    assert node["peak_tx_gbps"] == pytest.approx(40.0)  # each NIC's 10 Gbit in the 0.5 s from pass 1 to pass 3


def _sa_bench_run(log_dir: Path, start: float, end: float) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "benchmark.out").write_text("============ Serving Benchmark Result ============\n")
    result_dir = log_dir / "sa-bench_isl_8_osl_8"
    result_dir.mkdir()
    (result_dir / "results_concurrency_4_gpus_16.json").write_text(
        json.dumps(
            {
                "benchmark_start_time_unix": start,
                "benchmark_end_time_unix": end,
                "duration": end - start,
                "total_input_tokens": 1,
                "total_output_tokens": 1,
            }
        )
    )


class _PostProcess(PostProcessStageMixin):
    def __init__(self, log_dir: Path) -> None:
        self.runtime = SimpleNamespace(log_dir=log_dir)  # type: ignore[assignment]
        self.config = SimpleNamespace(  # type: ignore[assignment]
            observability=SimpleNamespace(nic_traffic=SimpleNamespace(storage_subdir="nic_traffic"))
        )


def test_postprocess_writes_the_summary_without_power_telemetry(tmp_path: Path) -> None:
    _sa_bench_run(tmp_path, 100.2, 103.9)
    _write_traffic(tmp_path / "nic_traffic" / "nic_traffic.csv")

    _PostProcess(tmp_path)._build_nic_traffic_summary()

    with (tmp_path / "nic_traffic" / SUMMARY_FILENAME).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["scope"], row["hostname"], row["device"]) for row in rows] == [
        ("nic", "node-a", "rdma0"),
        ("nic", "node-a", "rdma1"),
        ("node", "node-a", ""),
    ]
    assert rows[0]["concurrency"] == "4"
    assert float(rows[2]["peak_tx_gbps"]) == pytest.approx(4.0)


def test_node_row_counts_discovered_ports_without_usable_samples(tmp_path: Path) -> None:
    # Of node-a's four discovered ports, rdma1 is idle, rdma2 failed every read and rdma3's counter only fell.
    _sa_bench_run(tmp_path, 100.0, 102.0)
    samples = [
        *(("node-a", "rdma0", seq, 100.0 + seq, seq * GB, 0) for seq in range(3)),
        *(("node-a", "rdma1", seq, 100.0 + seq, 0, 0) for seq in range(3)),
        *(("node-a", "rdma3", seq, 100.0 + seq, (2 - seq) * GB, 0) for seq in range(3)),
    ]
    _write_traffic(tmp_path / "nic_traffic" / "nic_traffic.csv", samples)
    nodes_dir = tmp_path / "nic_traffic" / "nodes"
    nodes_dir.mkdir()
    devices = [{"device": f"rdma{index}", "port": "1"} for index in range(4)]
    (nodes_dir / "node-a.metadata.json").write_text(json.dumps({"devices": devices}))

    _PostProcess(tmp_path)._build_nic_traffic_summary()

    with (tmp_path / "nic_traffic" / SUMMARY_FILENAME).open(newline="", encoding="utf-8") as handle:
        rows = {(row["scope"], row["device"]): row for row in csv.DictReader(handle)}
    assert rows[("nic", "rdma1")]["missing_ports"] == "0"
    node = rows[("node", "")]
    assert node["missing_ports"] == "2"
    assert float(node["mean_tx_gbps"]) == pytest.approx(1.0)
