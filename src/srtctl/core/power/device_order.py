# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where each planned GPU sits in an exporter that numbers GPUs in PCI bus order.

srt-slurm plans a worker's GPUs by device ordinal: the index in ``--device-ids``
and in the visible-devices mask. ROCm numbers devices in KFD topology order,
which need not be PCI bus order. ``rocm/device-metrics-exporter`` labels
``gpu_id`` in amd-smi order, which is PCI bus order. On a node where the two
orders differ, ordinal ``k`` and ``gpu_id`` ``k`` are different GPUs.

For a ``pci_bus`` exporter (``gpu_labels.index_order``) the preflight runs one
bare-host probe on every engine worker node whose plan depends on the order.
The probe reads each KFD GPU node's PCI address and serial number in node
order. Planned ordinals are keyed by the PCI rank of their GPU, and the
finalizer checks every sampled GPU's identity label against the probed serial
(``topology.validate_devices``). Sources, at the versions the pinned exporter
v1.5.2 (ROCm 10.0) ships:

- ROCr surfaces a GPU agent for every KFD node with ``NumFComputeCores != 0``,
  in node order, and an integer ``ROCR_VISIBLE_DEVICES`` entry is that ordinal
  (``kfdIdx``): https://github.com/ROCm/rocm-systems/blob/6b0e43f341195e203754e08f850e437ff2fc09f9/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_topology.cpp#L402-L441
- libhsakmt reads ``NumFComputeCores`` from ``simd_count``, and skips a node
  whose render device it may not open (EPERM):
  https://github.com/ROCm/rocm-systems/blob/6b0e43f341195e203754e08f850e437ff2fc09f9/projects/rocr-runtime/libhsakmt/src/topology.c#L1182-L1183
  https://github.com/ROCm/rocm-systems/blob/6b0e43f341195e203754e08f850e437ff2fc09f9/projects/rocr-runtime/libhsakmt/src/topology.c#L830-L836
- The kernel writes ``location_id`` as ``pci_dev_id()`` (bus << 8 | devfn) and
  ``domain`` as the PCI domain. A compute-partitioned GPU (DPX, CPX, ...) has
  one KFD node per partition, and the kernel ORs the partition's node id into
  the low (function) bits of each one's ``location_id``:
  https://github.com/torvalds/linux/blob/05441d697f7f9a927264f4058cbbc6a03dfcac9d/drivers/gpu/drm/amd/amdkfd/kfd_topology.c#L2111-L2115
  The probe therefore reads the PCI device with the function bits cleared, and
  ``parse_order_probe`` rejects a node where one PCI device backs several KFD
  nodes: how the exporter numbers partitions is not checked here, and the power
  artifact cannot represent them anyway (``gpu_uuid_changed``).
- amd-smi's copy of rocm_smi sorts its devices by BDF:
  https://github.com/ROCm/rocm-systems/blob/6b0e43f341195e203754e08f850e437ff2fc09f9/projects/amdsmi/rocm_smi/src/rocm_smi_main.cc#L304-L329
- gpu-agent numbers GPUs in amd-smi processor order, and the exporter's
  ``gpu_id`` is that index:
  https://github.com/ROCm/gpu-agent/blob/9cee401919f8f25f7465d778fb0e4274408dc438/sw/nic/gpuagent/api/smi/amdsmi/smi_api.cc#L2127-L2165
  https://github.com/ROCm/gpu-agent/blob/9cee401919f8f25f7465d778fb0e4274408dc438/sw/nic/gpuagent/api/gpu.cc#L185-L187
  https://github.com/ROCm/device-metrics-exporter/blob/f41fc780b879f968368e20bb32618caf77a030ec/pkg/amdgpu/gpuagent/gpuagent_gpu_metrics.go#L1834-L1839
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from srtctl.core.power.identity import last_json_line
from srtctl.core.power.mapping import GPU_INDEX_ORDER_PCI_BUS

# The probe's srun step is named this prefix plus the node it reads.
GPU_INDEX_ORDER_STEP_PREFIX = "power_gpu_index_order_"
# One budget for every node's probe together; a probe reads a few sysfs files.
GPU_INDEX_ORDER_TIMEOUT_SECONDS = 60.0

# One JSON line: ``[[domain, location_id, serial_number], ...]`` for every KFD GPU
# node in node order, the serial read from the PCI device ``location_id`` names
# with its function bits cleared (a partition's node id lands there). Optional
# arguments replace the KFD and PCI sysfs roots so tests can run it on a tree.
# Runs on the bare host, so it stays Python 3.7 compatible. KFD refuses to show
# a GPU node the step's device cgroup denies (EPERM), and libhsakmt then hides
# that GPU from ROCm, so an unreadable node fails the probe instead of being
# skipped.
KFD_PCI_ORDER_SCRIPT = """import json, os, sys

nodes = sys.argv[1] if len(sys.argv) > 1 else "/sys/class/kfd/kfd/topology/nodes"
pci = sys.argv[2] if len(sys.argv) > 2 else "/sys/bus/pci/devices"
gpus = []
for node in sorted((name for name in os.listdir(nodes) if name.isdigit()), key=int):
    props = {}
    with open(os.path.join(nodes, node, "properties")) as handle:
        for line in handle:
            parts = line.split()
            if len(parts) == 2:
                props[parts[0]] = int(parts[1])
    if props.get("simd_count", 0) == 0:
        continue
    domain, location = props["domain"], props["location_id"]
    bdf = "%04x:%02x:%02x.0" % (domain, location >> 8, (location >> 3) & 0x1F)
    with open(os.path.join(pci, bdf, "serial_number")) as handle:
        gpus.append([domain, location, handle.read().strip()])
print(json.dumps(gpus))
"""

# Keyed by ``gpu_labels.index_order``; every script prints the rows ``parse_order_probe``
# reads. The ``runtime`` order needs no probe; ``test_every_index_order_has_a_probe`` pins this.
GPU_INDEX_ORDER_SCRIPTS: dict[str, str] = {GPU_INDEX_ORDER_PCI_BUS: KFD_PCI_ORDER_SCRIPT}


@dataclass(frozen=True)
class OrderedGpu:
    """One device ordinal's GPU: its exporter index and the PCI serial number the probe read."""

    exporter_index: int
    identity: str


def parse_order_probe(raw_output: str) -> tuple[OrderedGpu, ...]:
    """Each device ordinal's GPU, from one node's probe output.

    Entry ``k`` is ordinal ``k``; its exporter index is the rank of its PCI
    address among the node's GPUs.
    """
    rows = last_json_line(raw_output)
    if not isinstance(rows, list) or not rows:
        raise ValueError("no KFD GPU nodes reported")
    addresses = []
    serials = []
    for row in rows:
        if (
            not isinstance(row, list)
            or len(row) != 3
            or not all(isinstance(part, int) and not isinstance(part, bool) and part >= 0 for part in row[:2])
            or not _is_identity(row[2])
        ):
            raise ValueError(f"invalid KFD GPU row: {row!r}")
        addresses.append((row[0], row[1]))
        serials.append(row[2])
    devices: dict[tuple[int, int], int] = {}
    for domain, location in addresses:
        device = (domain, location >> 3)
        devices[device] = devices.get(device, 0) + 1
        if devices[device] > 1:
            raise ValueError(
                f"PCI device {_bdf(domain, location)} backs several KFD nodes: "
                "compute-partitioned GPUs are not supported; run the GPUs unpartitioned (SPX)"
            )
    # Distinct PCI devices, so the addresses are distinct too.
    rank = {address: position for position, address in enumerate(sorted(addresses))}
    return tuple(OrderedGpu(rank[address], serial) for address, serial in zip(addresses, serials, strict=True))


@dataclass(frozen=True)
class GpuIndexOrder:
    """Where each probed node's device ordinals sit in the exporter, and why any node could not be read.

    Every node whose plan depends on the order lands in exactly one of
    ``nodes`` and ``errors``, so one bad node neither hides another's error nor
    discards the orders the others reported.
    """

    order: str
    # Per probed node: entry ``k`` is device ordinal ``k``'s GPU.
    nodes: dict[str, tuple[OrderedGpu, ...]] = field(default_factory=dict)
    # Per node whose order could not be read: why.
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def exporter_index_by_ordinal(self) -> dict[str, tuple[int, ...]]:
        return {host: tuple(gpu.exporter_index for gpu in gpus) for host, gpus in self.nodes.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "order": self.order,
            "nodes": {
                host: [{"exporter_index": gpu.exporter_index, "identity": gpu.identity} for gpu in gpus]
                for host, gpus in sorted(self.nodes.items())
            },
            "errors": dict(sorted(self.errors.items())),
        }

    @classmethod
    def from_dict(cls, raw: Any) -> GpuIndexOrder:
        """The manifest record back, or ``ValueError``/``TypeError`` when it is malformed.

        The record exists only for an order that needs a probe, so ``runtime``
        or an unknown order here is malformed too.
        """
        if not isinstance(raw, dict) or set(raw) != {"order", "nodes", "errors"}:
            raise ValueError(f"gpu_index_order has invalid fields: {raw!r}")
        order, nodes, errors = raw["order"], raw["nodes"], raw["errors"]
        if order not in GPU_INDEX_ORDER_SCRIPTS:
            raise ValueError(f"gpu_index_order names no probed order: {order!r}")
        if not isinstance(nodes, dict) or not isinstance(errors, dict):
            raise TypeError(f"gpu_index_order is malformed: {raw!r}")
        for host, error in errors.items():
            if not (isinstance(host, str) and host and isinstance(error, str) and error):
                raise TypeError(f"gpu_index_order error is malformed: {host!r}: {error!r}")
        if set(nodes) & set(errors):
            raise ValueError(
                f"gpu_index_order lists a node as both read and failed: {sorted(set(nodes) & set(errors))}"
            )
        parsed = {}
        for host, gpus in nodes.items():
            if not isinstance(host, str) or not host or not isinstance(gpus, list) or not gpus:
                raise TypeError(f"gpu_index_order node is malformed: {host!r}")
            entries = []
            for gpu in gpus:
                if not isinstance(gpu, dict) or set(gpu) != {"exporter_index", "identity"}:
                    raise ValueError(f"gpu_index_order GPU has invalid fields: {gpu!r}")
                index = gpu["exporter_index"]
                if (
                    not isinstance(index, int)
                    or isinstance(index, bool)
                    or index < 0
                    or not _is_identity(gpu["identity"])
                ):
                    raise ValueError(f"gpu_index_order GPU is malformed: {gpu!r}")
                entries.append(OrderedGpu(index, gpu["identity"]))
            if sorted(entry.exporter_index for entry in entries) != list(range(len(entries))):
                raise ValueError(f"gpu_index_order exporter indices on {host} are not a permutation")
            parsed[host] = tuple(entries)
        return cls(order=order, nodes=parsed, errors=dict(errors))


def _bdf(domain: int, location: int) -> str:
    """The PCI device (function 0) a KFD ``location_id`` belongs to."""
    return f"{domain:04x}:{location >> 8:02x}:{(location >> 3) & 0x1F:02x}.0"


def _is_identity(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and not any(c.isspace() for c in value)
