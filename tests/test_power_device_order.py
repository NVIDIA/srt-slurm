# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Placing planned ROCm device ordinals at a PCI-bus-ordered exporter's indices.

The KFD probe script is run for real against sysfs trees built in ``tmp_path``.
"""

import json
import subprocess
import sys
from typing import get_args

import pytest

from srtctl.core.power.contract import Reason
from srtctl.core.power.device_order import (
    GPU_INDEX_ORDER_SCRIPTS,
    KFD_PCI_ORDER_SCRIPT,
    GpuIndexOrder,
    OrderedGpu,
    parse_order_probe,
)
from srtctl.core.power.mapping import GPU_INDEX_ORDER_RUNTIME, GpuIndexOrderName
from srtctl.core.power.samples import ObservedDevice
from srtctl.core.power.topology import build_expected_devices, order_dependent_nodes, validate_devices
from srtctl.core.topology import Process

# PCI buses of the eight GPUs of one MI355X node, in KFD node order (HIP device 0..7).
# HIP device k ran on the GPU with PCI bus MI355X_KFD_BUSES[k]. The exporter's gpu_id
# on the same node numbered the GPUs 05, 15, 65, 75, 85, 95, e5, f5 (ascending bus),
# matched to sysfs by board serial.
MI355X_KFD_BUSES = (0x75, 0x05, 0x65, 0x15, 0xF5, 0x85, 0xE5, 0x95)
MI355X_EXPORTER_INDEX = (3, 0, 2, 1, 7, 4, 6, 5)
# The probe's output on that node, with a made-up serial per bus.
MI355X_PROBE_OUTPUT = json.dumps([[0, bus << 8, f"SN{bus:02x}"] for bus in MI355X_KFD_BUSES])


def _write_gpu(kfd, pci, node, *, location_id, domain=0, serial=None, simd_count=1024):
    node_dir = kfd / str(node)
    node_dir.mkdir(parents=True)
    (node_dir / "properties").write_text(
        f"cpu_cores_count 0\nsimd_count {simd_count}\nlocation_id {location_id}\ndomain {domain}\n"
        "drm_render_minor 128\n"
    )
    if serial is not None:
        # The PCI device is function 0: a partition's KFD node id lands in the function bits.
        bdf = f"{domain:04x}:{location_id >> 8:02x}:{(location_id >> 3) & 0x1F:02x}.0"
        (pci / bdf).mkdir(parents=True, exist_ok=True)
        (pci / bdf / "serial_number").write_text(f"{serial}\n")


def _write_cpu(kfd, node):
    (kfd / str(node)).mkdir(parents=True)
    (kfd / str(node) / "properties").write_text("cpu_cores_count 64\nsimd_count 0\nlocation_id 0\ndomain 0\n")


def _run_probe(tmp_path, *, check=True):
    return subprocess.run(
        [sys.executable, "-c", KFD_PCI_ORDER_SCRIPT, str(tmp_path / "kfd"), str(tmp_path / "pci")],
        capture_output=True,
        text=True,
        check=check,
    )


class TestKfdProbeScript:
    def test_lists_gpu_nodes_in_numeric_node_order_with_their_pci_serials(self, tmp_path):
        kfd, pci = tmp_path / "kfd", tmp_path / "pci"
        _write_cpu(kfd, 0)
        _write_cpu(kfd, 1)
        # Node 10 sorts before node 2 as a string; ROCr walks node ids numerically.
        buses = (*MI355X_KFD_BUSES, 0x01)
        for node, bus in zip(range(2, 11), buses, strict=True):
            _write_gpu(kfd, pci, node, location_id=bus << 8, serial=f"69252601{bus:04d}")
        (kfd / "README").write_text("not a node\n")

        assert json.loads(_run_probe(tmp_path).stdout) == [[0, bus << 8, f"69252601{bus:04d}"] for bus in buses]

    def test_reads_the_serial_of_the_pci_device_in_the_nodes_domain(self, tmp_path):
        location_id = (0x05 << 8) | (1 << 3)
        _write_gpu(tmp_path / "kfd", tmp_path / "pci", 1, location_id=location_id, domain=1, serial="SN-A")

        assert (tmp_path / "pci" / "0001:05:01.0" / "serial_number").exists()
        assert json.loads(_run_probe(tmp_path).stdout) == [[1, location_id, "SN-A"]]

    def test_a_compute_partitioned_gpu_is_rejected(self, tmp_path):
        """In CPX the kernel ORs each partition's node id into location_id; all of them are one PCI device."""
        kfd, pci = tmp_path / "kfd", tmp_path / "pci"
        _write_gpu(kfd, pci, 2, location_id=0x1500, serial="SN-15")
        for partition in range(4):
            _write_gpu(kfd, pci, 3 + partition, location_id=0x0500 | partition, serial="SN-05")

        completed = _run_probe(tmp_path)

        assert [row[1] for row in json.loads(completed.stdout)] == [0x1500, 0x0500, 0x0501, 0x0502, 0x0503]
        with pytest.raises(ValueError, match=r"^PCI device 0000:05:00\.0 backs several KFD nodes: compute-partitioned"):
            parse_order_probe(completed.stdout)

    def test_a_gpu_without_a_pci_serial_fails_the_probe(self, tmp_path):
        _write_gpu(tmp_path / "kfd", tmp_path / "pci", 1, location_id=0x0500)

        completed = _run_probe(tmp_path, check=False)

        assert completed.returncode != 0
        assert "serial_number" in completed.stderr

    def test_a_node_without_gpus_prints_an_empty_list(self, tmp_path):
        _write_cpu(tmp_path / "kfd", 0)
        (tmp_path / "pci").mkdir()

        assert json.loads(_run_probe(tmp_path).stdout) == []


class TestParseOrderProbe:
    def test_mi355x_kfd_order_maps_to_ascending_bus_with_each_serial(self):
        assert parse_order_probe(MI355X_PROBE_OUTPUT) == tuple(
            OrderedGpu(index, f"SN{bus:02x}")
            for index, bus in zip(MI355X_EXPORTER_INDEX, MI355X_KFD_BUSES, strict=True)
        )

    def test_domain_sorts_before_bus(self):
        rows = [[1, 0x0500, "A"], [0, 0xF500, "B"], [0, 0x0500, "C"]]

        assert [gpu.exporter_index for gpu in parse_order_probe(json.dumps(rows))] == [2, 1, 0]

    def test_reads_the_last_json_line_between_launcher_lines(self):
        raw = (
            "srun: error: pyxis: ignoring --container-writable\n"
            + json.dumps([[0, 0x0500, "A"], [0, 0x1500, "B"]])
            + "\n"
            + json.dumps([[0, 0x1500, "B"], [0, 0x0500, "A"]])
            + "\n\n[mock-srun pid=42001] exit=0\n"
        )

        assert parse_order_probe(raw) == (OrderedGpu(1, "B"), OrderedGpu(0, "A"))

    @pytest.mark.parametrize(
        ("raw", "message"),
        [
            ("[]", "no KFD GPU nodes reported"),
            ('{"gpus": []}', "no KFD GPU nodes reported"),
            ('[[0, 1280, "A"], [0, 1280, "B"]]', "PCI device 0000:05:00.0 backs several KFD nodes"),
            ('[[0, "1280", "A"]]', "invalid KFD GPU row"),
            ('[[0, -1, "A"]]', "invalid KFD GPU row"),
            ('[[0, true, "A"]]', "invalid KFD GPU row"),
            ("[[0, 1280]]", "invalid KFD GPU row"),
            ('[[0, 1280, ""]]', "invalid KFD GPU row"),
            ('[[0, 1280, "SN 1"]]', "invalid KFD GPU row"),
            ("", "the probe printed no JSON line"),
            ("Traceback (most recent call last):\n", "the probe printed no JSON line"),
        ],
        ids=[
            "empty",
            "object",
            "same-pci-device",
            "string-address",
            "negative",
            "bool",
            "no-serial",
            "empty-serial",
            "spaced-serial",
            "no-output",
            "traceback",
        ],
    )
    def test_rejects_unusable_output(self, raw, message):
        with pytest.raises(ValueError, match=message):
            parse_order_probe(raw)


def _worker(node, gpus, index, mode="prefill"):
    return Process(
        node=node,
        gpu_indices=frozenset(gpus),
        sys_port=8081,
        http_port=30000,
        endpoint_mode=mode,
        endpoint_index=index,
        node_rank=0,
    )


THREE_DEP2_PREFILL = [_worker("node-a", (0, 1), 0), _worker("node-a", (2, 3), 1), _worker("node-a", (4, 5), 2)]


class TestExpectedDevicesInExporterOrder:
    def test_three_two_gpu_workers_land_on_the_gpus_their_ordinals_name(self):
        devices = build_expected_devices(THREE_DEP2_PREFILL, {"node-a": MI355X_EXPORTER_INDEX})

        assert [(device.gpu_index, device.assignments[0].worker_index) for device in devices] == [
            (0, 0),
            (1, 1),
            (2, 1),
            (3, 0),
            (4, 2),
            (7, 2),
        ]

    def test_a_node_the_order_does_not_list_keeps_its_ordinals(self):
        processes = [*THREE_DEP2_PREFILL, _worker("node-b", range(8), 0, mode="decode")]

        devices = build_expected_devices(processes, {"node-a": MI355X_EXPORTER_INDEX})

        assert [device.gpu_index for device in devices if device.hostname == "node-b"] == list(range(8))

    def test_a_planned_ordinal_the_node_does_not_have_is_rejected(self):
        with pytest.raises(ValueError, match="node-a reports 2 GPUs; GPU 2 is planned"):
            build_expected_devices([_worker("node-a", (2,), 0)], {"node-a": (1, 0)})


class TestOrderDependentNodes:
    @pytest.mark.parametrize(
        ("processes", "dependent"),
        [
            ([_worker("node-a", range(8), 0)], []),
            (THREE_DEP2_PREFILL, ["node-a"]),
            ([_worker("node-a", (k,), k) for k in range(8)], ["node-a"]),
            ([_worker("node-a", range(8), 0), *[_worker("node-b", (k,), k) for k in range(8)]], ["node-b"]),
        ],
        ids=["one-worker-fills-the-node", "idle-gpus", "gpus-split-between-workers", "only-the-split-node"],
    )
    def test_only_a_partly_used_or_shared_node_depends_on_the_order(self, processes, dependent):
        assert order_dependent_nodes(processes, gpus_per_node=8) == dependent


def _observed(host, serial_by_index):
    return [
        ObservedDevice(
            hostname=host, gpu_index=index, gpu_uuids=(serial,), first_sample_time_unix=0.0, last_sample_time_unix=1.0
        )
        for index, serial in serial_by_index.items()
    ]


class TestOrderAgainstSamples:
    ORDER = GpuIndexOrder(order="pci_bus", nodes={"node-a": (OrderedGpu(1, "SN-B"), OrderedGpu(0, "SN-A"))})
    PLAN = build_expected_devices([_worker("node-a", (0, 1), 0)], {"node-a": (1, 0)})

    def test_serials_matching_the_probe_publish(self):
        devices = validate_devices(self.PLAN, _observed("node-a", {0: "SN-A", 1: "SN-B"}), None, self.ORDER)

        assert devices.valid, devices.reason_codes

    def test_a_sampled_serial_the_probe_did_not_read_there_is_a_mismatch(self):
        devices = validate_devices(self.PLAN, _observed("node-a", {0: "SN-B", 1: "SN-A"}), None, self.ORDER)

        assert devices.reason_codes == (Reason.GPU_INDEX_ORDER_MISMATCH,)

    def test_any_unread_node_makes_the_order_unknown(self):
        unread = GpuIndexOrder(order="pci_bus", errors={"node-b": "GPU index order probe exited 127"})

        devices = validate_devices(self.PLAN, _observed("node-a", {0: "SN-A", 1: "SN-B"}), None, unread)

        assert devices.reason_codes == (Reason.GPU_INDEX_ORDER_UNKNOWN,)

    def test_an_unsampled_gpu_is_missing_not_mismatched(self):
        devices = validate_devices(self.PLAN, _observed("node-a", {0: "SN-A"}), None, self.ORDER)

        assert devices.reason_codes == (Reason.EXPECTED_DEVICE_MISSING,)


class TestOrderRecord:
    def test_round_trips_through_the_manifest_with_nodes_in_name_order(self):
        order = GpuIndexOrder(
            order="pci_bus",
            nodes={"node-b": (OrderedGpu(1, "B1"), OrderedGpu(0, "B0")), "node-a": (OrderedGpu(0, "A0"),)},
            errors={"node-d": "GPU index order probe timed out after 60s", "node-c": "no KFD GPU nodes reported"},
        )

        payload = order.to_dict()

        assert payload == {
            "order": "pci_bus",
            "nodes": {
                "node-a": [{"exporter_index": 0, "identity": "A0"}],
                "node-b": [{"exporter_index": 1, "identity": "B1"}, {"exporter_index": 0, "identity": "B0"}],
            },
            "errors": {"node-c": "no KFD GPU nodes reported", "node-d": "GPU index order probe timed out after 60s"},
        }
        assert list(payload["nodes"]) == ["node-a", "node-b"]
        assert list(payload["errors"]) == ["node-c", "node-d"]
        assert GpuIndexOrder.from_dict(json.loads(json.dumps(payload))) == order

    @pytest.mark.parametrize(
        "raw",
        [
            {"order": "pci_bus", "nodes": {}},
            {"order": "runtime", "nodes": {}, "errors": {}},
            {"order": "hip", "nodes": {}, "errors": {}},
            {"order": "pci_bus", "nodes": {"node-a": [{"exporter_index": -1, "identity": "A"}]}, "errors": {}},
            {"order": "pci_bus", "nodes": {"node-a": [{"exporter_index": 0, "identity": ""}]}, "errors": {}},
            {"order": "pci_bus", "nodes": {"node-a": [{"exporter_index": 0}]}, "errors": {}},
            {"order": "pci_bus", "nodes": {"node-a": []}, "errors": {}},
            {
                "order": "pci_bus",
                "nodes": {"node-a": [{"exporter_index": 1, "identity": "A"}, {"exporter_index": 1, "identity": "B"}]},
                "errors": {},
            },
            {"order": "pci_bus", "nodes": {}, "errors": {"node-a": ""}},
            {
                "order": "pci_bus",
                "nodes": {"node-a": [{"exporter_index": 0, "identity": "A"}]},
                "errors": {"node-a": "GPU index order probe exited 1"},
            },
        ],
        ids=[
            "missing-errors",
            "runtime-order",
            "unknown-order",
            "negative-index",
            "empty-identity",
            "missing-identity",
            "empty-node",
            "not-a-permutation",
            "empty-error",
            "read-and-failed",
        ],
    )
    def test_rejects_a_malformed_record(self, raw):
        with pytest.raises((TypeError, ValueError)):
            GpuIndexOrder.from_dict(raw)


class TestDeviceOrdinal:
    def test_only_translated_devices_carry_their_ordinal(self):
        processes = [*THREE_DEP2_PREFILL, _worker("node-b", range(8), 0, mode="decode")]

        devices = build_expected_devices(processes, {"node-a": MI355X_EXPORTER_INDEX})

        assert {(d.hostname, d.gpu_index): d.device_ordinal for d in devices if d.hostname == "node-a"} == {
            ("node-a", index): ordinal for ordinal, index in enumerate(MI355X_EXPORTER_INDEX[:6])
        }
        decode = [device for device in devices if device.hostname == "node-b"]
        assert {device.device_ordinal for device in decode} == {None}
        assert "device_ordinal" not in decode[0].to_dict()
        assert devices[0].to_dict()["device_ordinal"] == 1


def test_every_index_order_has_a_probe():
    """A new ``index_order`` value without a probe row would silently join samples by ordinal again."""
    assert GPU_INDEX_ORDER_RUNTIME not in GPU_INDEX_ORDER_SCRIPTS
    assert set(get_args(GpuIndexOrderName)) == {GPU_INDEX_ORDER_RUNTIME, *GPU_INDEX_ORDER_SCRIPTS}
