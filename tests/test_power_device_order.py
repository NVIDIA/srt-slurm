# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Placing planned ROCm device ordinals at a PCI-bus-ordered exporter's indices.

The KFD probe script is run for real against a sysfs tree built in ``tmp_path``.
"""

import json
import subprocess
import sys

import pytest

from srtctl.core.power.device_order import KFD_PCI_ORDER_SCRIPT, GpuIndexOrder, parse_pci_order
from srtctl.core.power.topology import build_expected_devices
from srtctl.core.topology import Process

# PCI buses of the eight GPUs of one MI355X node, in KFD node order (HIP device 0..7).
# HIP device k ran on the GPU with PCI bus MI355X_KFD_BUSES[k]. The exporter's gpu_id
# on the same node numbered the GPUs 05, 15, 65, 75, 85, 95, e5, f5 (ascending bus),
# matched to the probe by board serial.
MI355X_KFD_BUSES = (0x75, 0x05, 0x65, 0x15, 0xF5, 0x85, 0xE5, 0x95)
MI355X_EXPORTER_INDEX = (3, 0, 2, 1, 7, 4, 6, 5)


def _write_node(root, node, *, simd_count, location_id=0, domain=0):
    node_dir = root / str(node)
    node_dir.mkdir(parents=True)
    (node_dir / "properties").write_text(
        f"cpu_cores_count {0 if simd_count else 64}\n"
        f"simd_count {simd_count}\n"
        f"location_id {location_id}\n"
        f"domain {domain}\n"
        "drm_render_minor 128\n"
    )


def _run_probe(root):
    completed = subprocess.run(
        [sys.executable, "-c", KFD_PCI_ORDER_SCRIPT, str(root)], capture_output=True, text=True, check=True
    )
    return completed.stdout


class TestKfdProbeScript:
    def test_lists_gpu_nodes_in_numeric_node_order_and_skips_cpu_nodes(self, tmp_path):
        _write_node(tmp_path, 0, simd_count=0)
        _write_node(tmp_path, 1, simd_count=0)
        # Node 10 sorts before node 2 as a string; ROCr walks node ids numerically.
        for node, bus in zip(range(2, 11), (0x75, 0x05, 0x65, 0x15, 0xF5, 0x85, 0xE5, 0x95, 0x01), strict=True):
            _write_node(tmp_path, node, simd_count=1216, location_id=bus << 8)
        (tmp_path / "README").write_text("not a node\n")

        assert json.loads(_run_probe(tmp_path)) == [
            [0, 0x7500],
            [0, 0x0500],
            [0, 0x6500],
            [0, 0x1500],
            [0, 0xF500],
            [0, 0x8500],
            [0, 0xE500],
            [0, 0x9500],
            [0, 0x0100],
        ]

    def test_reports_the_pci_domain_and_the_device_function(self, tmp_path):
        _write_node(tmp_path, 1, simd_count=304, location_id=(0x05 << 8) | (1 << 3), domain=1)

        assert json.loads(_run_probe(tmp_path)) == [[1, 0x0508]]

    def test_a_node_without_gpus_prints_an_empty_list(self, tmp_path):
        _write_node(tmp_path, 0, simd_count=0)

        assert json.loads(_run_probe(tmp_path)) == []


class TestParsePciOrder:
    def test_mi355x_node_kfd_order_maps_to_ascending_bus(self, tmp_path):
        _write_node(tmp_path, 0, simd_count=0)
        _write_node(tmp_path, 1, simd_count=0)
        for node, bus in enumerate(MI355X_KFD_BUSES, start=2):
            _write_node(tmp_path, node, simd_count=1024, location_id=bus << 8)

        assert parse_pci_order(_run_probe(tmp_path)) == MI355X_EXPORTER_INDEX

    def test_domain_sorts_before_bus(self):
        assert parse_pci_order(json.dumps([[1, 0x0500], [0, 0xF500], [0, 0x0500]])) == (2, 1, 0)

    def test_reads_the_last_list_line_between_launcher_lines(self):
        raw = (
            "srun: error: pyxis: ignoring --container-writable\n"
            + json.dumps([[0, 0x0500], [0, 0x1500]])
            + "\n"
            + json.dumps([[0, 0x1500], [0, 0x0500]])
            + "\n\nsrun: step 4242.7 done\n"
        )

        assert parse_pci_order(raw) == (1, 0)

    @pytest.mark.parametrize(
        ("raw", "message"),
        [
            ("[]", "no KFD GPU nodes reported"),
            ('{"gpus": []}', "the probe printed no KFD GPU address list"),
            ("[[0, 1280], [0, 1280]]", "two KFD GPU nodes share one PCI address"),
            ('[[0, "1280"]]', "invalid KFD GPU address"),
            ("[[0, -1]]", "invalid KFD GPU address"),
            ("[[0, true]]", "invalid KFD GPU address"),
            ("[[1280]]", "invalid KFD GPU address"),
        ],
        ids=["empty", "object", "duplicate-address", "string-field", "negative", "bool", "short"],
    )
    def test_rejects_unusable_output(self, raw, message):
        with pytest.raises(ValueError, match=message):
            parse_pci_order(raw)

    @pytest.mark.parametrize("raw", ["", "[mock-srun pid=42001] exit=0\n", "Traceback (most recent call last):\n"])
    def test_rejects_output_without_an_address_list(self, raw):
        with pytest.raises(ValueError, match="the probe printed no KFD GPU address list"):
            parse_pci_order(raw)


def _worker(node, gpus, index):
    return Process(
        node=node,
        gpu_indices=frozenset(gpus),
        sys_port=8081,
        http_port=30000,
        endpoint_mode="prefill",
        endpoint_index=index,
        node_rank=0,
    )


class TestExpectedDevicesInExporterOrder:
    def test_three_two_gpu_workers_land_on_the_gpus_their_ordinals_name(self):
        processes = [_worker("node-a", (0, 1), 0), _worker("node-a", (2, 3), 1), _worker("node-a", (4, 5), 2)]

        devices = build_expected_devices(processes, {"node-a": MI355X_EXPORTER_INDEX})

        assert [(device.gpu_index, device.assignments[0].worker_index) for device in devices] == [
            (0, 0),
            (1, 1),
            (2, 1),
            (3, 0),
            (4, 2),
            (7, 2),
        ]

    def test_without_an_order_devices_keep_their_ordinals(self):
        processes = [_worker("node-a", (0, 1), 0)]

        assert [device.gpu_index for device in build_expected_devices(processes)] == [0, 1]

    def test_a_planned_ordinal_the_node_does_not_have_is_rejected(self):
        with pytest.raises(ValueError, match="node-a reports 2 GPUs; GPU 2 is planned"):
            build_expected_devices([_worker("node-a", (2,), 0)], {"node-a": (1, 0)})


def test_order_record_lists_each_node_once_in_name_order():
    order = GpuIndexOrder(order="pci_bus", exporter_index_by_ordinal={"node-b": (1, 0), "node-a": (0, 1)})

    assert order.to_dict() == {
        "order": "pci_bus",
        "exporter_index_by_ordinal": {"node-a": [0, 1], "node-b": [1, 0]},
        "error": None,
    }
