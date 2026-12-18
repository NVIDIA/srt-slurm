# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where each planned GPU sits in an exporter that numbers GPUs in PCI bus order.

srt-slurm plans a worker's GPUs by device ordinal: the index in ``--device-ids``
and in the visible-devices mask. ROCm numbers devices in KFD topology order,
which need not be PCI bus order. ``rocm/device-metrics-exporter`` labels
``gpu_id`` in amd-smi order, which is PCI bus order. On a node where the two
orders differ, ordinal ``k`` and ``gpu_id`` ``k`` are different GPUs.

A ``pci_bus`` exporter (``gpu_labels.index_order``) therefore gets one bare-host
probe per engine worker node before sampling starts. The probe reads the PCI
address of every KFD GPU node in node order, and the planned ordinals become
the exporter indices of those addresses. Sources (pinned):

- ROCr surfaces a GPU agent for every KFD node with ``NumFComputeCores != 0``,
  in node order, and an integer ``ROCR_VISIBLE_DEVICES`` entry is that ordinal
  (``kfdIdx``): https://github.com/ROCm/rocm-systems/blob/1b5dd734b42147cf3cf748b762f95f3f37086791/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_topology.cpp#L415-L446
- libhsakmt reads ``NumFComputeCores`` from the ``simd_count`` property:
  https://github.com/ROCm/rocm-systems/blob/1b5dd734b42147cf3cf748b762f95f3f37086791/projects/rocr-runtime/libhsakmt/src/topology.c#L886-L887
- The kernel writes ``location_id`` as ``pci_dev_id()`` (bus << 8 | devfn) and
  ``domain`` as the PCI domain:
  https://github.com/torvalds/linux/blob/05441d697f7f9a927264f4058cbbc6a03dfcac9d/drivers/gpu/drm/amd/amdkfd/kfd_topology.c#L2111-L2115
- amd-smi's device list is sorted by that BDF:
  https://github.com/ROCm/rocm-systems/blob/1b5dd734b42147cf3cf748b762f95f3f37086791/projects/rocm-smi-lib/src/rocm_smi_main.cc#L322-L344
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from srtctl.core.power.mapping import GPU_INDEX_ORDER_PCI_BUS

# The probe's srun step is named this prefix plus the node it reads.
GPU_INDEX_ORDER_STEP_PREFIX = "power_gpu_index_order_"

# One JSON line: ``[[domain, location_id], ...]`` for every KFD GPU node in node
# order. The optional argument replaces the sysfs root so tests can run it on a tree.
# Runs on the bare host, so it stays Python 3.7 compatible. KFD refuses to show a
# GPU node the step's device cgroup denies (EPERM), and libhsakmt then hides that
# GPU from ROCm, so an unreadable node fails the probe instead of being skipped.
KFD_PCI_ORDER_SCRIPT = """import json, os, sys

root = sys.argv[1] if len(sys.argv) > 1 else "/sys/class/kfd/kfd/topology/nodes"
addresses = []
for node in sorted((name for name in os.listdir(root) if name.isdigit()), key=int):
    props = {}
    with open(os.path.join(root, node, "properties")) as handle:
        for line in handle:
            parts = line.split()
            if len(parts) == 2:
                props[parts[0]] = int(parts[1])
    if props.get("simd_count", 0) == 0:
        continue
    addresses.append([props["domain"], props["location_id"]])
print(json.dumps(addresses))
"""


def parse_pci_order(raw_output: str) -> tuple[int, ...]:
    """The exporter index of each device ordinal, from one node's probe output.

    Entry ``k`` is the rank of ordinal ``k``'s PCI address among the node's GPUs.
    The answer is the last line holding a JSON list, so launcher lines around it are ignored.
    """
    for line in reversed(raw_output.splitlines()):
        try:
            addresses = json.loads(line)
        except ValueError:
            continue
        if isinstance(addresses, list):
            break
    else:
        raise ValueError("the probe printed no KFD GPU address list")
    if not addresses:
        raise ValueError("no KFD GPU nodes reported")
    keys = []
    for address in addresses:
        if (
            not isinstance(address, list)
            or len(address) != 2
            or not all(isinstance(part, int) and not isinstance(part, bool) and part >= 0 for part in address)
        ):
            raise ValueError(f"invalid KFD GPU address: {address!r}")
        keys.append((address[0], address[1]))
    if len(set(keys)) != len(keys):
        raise ValueError("two KFD GPU nodes share one PCI address")
    by_address = sorted(range(len(keys)), key=lambda ordinal: keys[ordinal])
    rank = {ordinal: position for position, ordinal in enumerate(by_address)}
    return tuple(rank[ordinal] for ordinal in range(len(keys)))


@dataclass(frozen=True)
class GpuIndexOrderProbe:
    """A bare-host script, and the parser turning its output into each ordinal's exporter index."""

    script: str
    parse: Callable[[str], tuple[int, ...]]


# Keyed by ``gpu_labels.index_order``; the default ``runtime`` order needs no probe.
GPU_INDEX_ORDER_PROBES: dict[str, GpuIndexOrderProbe] = {
    GPU_INDEX_ORDER_PCI_BUS: GpuIndexOrderProbe(script=KFD_PCI_ORDER_SCRIPT, parse=parse_pci_order),
}


@dataclass(frozen=True)
class GpuIndexOrder:
    """How planned device ordinals were placed at exporter indices, or why they could not be."""

    order: str
    # Per probed node: entry ``k`` is the exporter index of device ordinal ``k``.
    exporter_index_by_ordinal: dict[str, tuple[int, ...]] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "order": self.order,
            "exporter_index_by_ordinal": {
                host: list(indices) for host, indices in sorted(self.exporter_index_by_ordinal.items())
            },
            "error": self.error,
        }
