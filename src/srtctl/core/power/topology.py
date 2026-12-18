# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Expected GPU topology derived from srt-slurm backend-process placement and service pools."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from srtctl.core.power.contract import Reason, dedupe
from srtctl.core.power.samples import ObservedDevice
from srtctl.core.topology import Process

if TYPE_CHECKING:
    from srtctl.core.power.device_order import GpuIndexOrder
    from srtctl.core.power.identity import WorkerIdentityProof

DeviceKey = tuple[str, int]

WORKER_ROLES = ("prefill", "decode", "agg")
ASSIGNMENT_KINDS = ("engine", "pool")


@dataclass(frozen=True)
class DeviceAssignment:
    """One backend process's or service pool's claim on a physical GPU."""

    worker_role: str
    worker_index: int
    worker_process: int
    het_group: int | None
    kind: str = "engine"

    def __post_init__(self) -> None:
        if self.kind not in ASSIGNMENT_KINDS:
            raise ValueError(f"assignment kind must be one of {ASSIGNMENT_KINDS}, got {self.kind!r}")

    @classmethod
    def from_process(cls, process: Process) -> DeviceAssignment:
        return cls(
            worker_role=process.endpoint_mode,
            worker_index=process.endpoint_index,
            worker_process=process.node_rank,
            het_group=process.het_group,
            kind="engine",
        )

    @property
    def is_engine_worker(self) -> bool:
        """An engine role's process, the only kind the worker GPU identity probe can attribute."""
        return self.kind == "engine"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "worker_role": self.worker_role,
            "worker_index": self.worker_index,
            "worker_process": self.worker_process,
            "het_group": self.het_group,
        }
        # Omit the default "engine" kind so existing v1 engine manifests stay byte-identical.
        if self.kind != "engine":
            payload["kind"] = self.kind
        return payload


@dataclass(frozen=True)
class ExpectedDevice:
    """A physical GPU the run is expected to sample."""

    hostname: str
    gpu_index: int
    assignments: tuple[DeviceAssignment, ...]
    # The device ordinal the workers address this GPU by, recorded only when
    # ``gpu_index`` is a translated exporter index (``power.device_order``).
    device_ordinal: int | None = None

    def __post_init__(self) -> None:
        if not self.assignments:
            raise ValueError("expected device requires at least one assignment")

    @property
    def key(self) -> DeviceKey:
        return (self.hostname, self.gpu_index)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "hostname": self.hostname,
            "gpu_index": self.gpu_index,
            "assignments": [assignment.to_dict() for assignment in self.assignments],
        }
        # Only on translated devices, so runtime-order manifests stay byte-identical.
        if self.device_ordinal is not None:
            payload["device_ordinal"] = self.device_ordinal
        return payload


def build_expected_devices(
    processes: Sequence[Process],
    exporter_index_by_ordinal: Mapping[str, Sequence[int]] | None = None,
) -> list[ExpectedDevice]:
    """Map every allocated backend process onto the GPUs it occupies.

    Devices are keyed by the exporter's GPU index. That is the planned device
    ordinal, except on a node ``exporter_index_by_ordinal`` lists: there it is
    the exporter index of each ordinal (``power.device_order``).
    """
    grouped: dict[DeviceKey, list[DeviceAssignment]] = {}
    ordinals: dict[DeviceKey, int] = {}
    for process in processes:
        assignment = DeviceAssignment.from_process(process)
        order = None if exporter_index_by_ordinal is None else exporter_index_by_ordinal.get(process.node)
        for ordinal in sorted(process.gpu_indices):
            key = (process.node, ordinal)
            if order is not None:
                if not 0 <= ordinal < len(order):
                    raise ValueError(f"{process.node} reports {len(order)} GPUs; GPU {ordinal} is planned")
                key = (process.node, order[ordinal])
                ordinals[key] = ordinal
            grouped.setdefault(key, []).append(assignment)

    return [
        ExpectedDevice(
            hostname=key[0], gpu_index=key[1], assignments=tuple(assignments), device_ordinal=ordinals.get(key)
        )
        for key, assignments in sorted(grouped.items())
    ]


def order_dependent_nodes(processes: Sequence[Process], gpus_per_node: int) -> list[str]:
    """Engine nodes whose expected devices change with how the exporter numbers GPUs.

    A node one assignment fills is the same device set, with the same role, under
    every numbering. A node with idle GPUs, or with GPUs split between
    assignments, is not.
    """
    ordinals: dict[str, set[int]] = {}
    assignments: dict[str, set[DeviceAssignment]] = {}
    for process in processes:
        ordinals.setdefault(process.node, set()).update(process.gpu_indices)
        assignments.setdefault(process.node, set()).add(DeviceAssignment.from_process(process))
    whole = set(range(gpus_per_node))
    return sorted(node for node in ordinals if len(assignments[node]) > 1 or ordinals[node] != whole)


def build_pool_expected_devices(pools: Mapping[str, Sequence[str]], gpus_per_node: int) -> list[ExpectedDevice]:
    """Map every service pool node onto the GPUs the job allocates there.

    A pool (``services[].nodes``) owns whole nodes, so each carries every one of
    the job's ``gpus_per_node`` GPUs, the count the sbatch ``--gpus-per-node``
    directive requests. ``pools`` is the allocation's carve (``runtime.nodes.pools``):
    ``config.pool_services`` in declaration order. The service name is the role
    and the node's ordinal within its pool the worker index; a pool never rides a
    heterogeneous job, so the het group is None.
    """
    return [
        ExpectedDevice(
            hostname=node,
            gpu_index=gpu_index,
            assignments=(
                DeviceAssignment(
                    worker_role=name,
                    worker_index=ordinal,
                    worker_process=0,
                    het_group=None,
                    kind="pool",
                ),
            ),
        )
        for name, nodes in pools.items()
        for ordinal, node in enumerate(nodes)
        for gpu_index in range(gpus_per_node)
    ]


def resolve_roles(devices: Sequence[ExpectedDevice]) -> tuple[dict[DeviceKey, str], tuple[str, ...]]:
    """Resolve one semantic role per device, or report the conflict."""
    roles: dict[DeviceKey, str] = {}
    for device in devices:
        distinct = {(assignment.kind, assignment.worker_role) for assignment in device.assignments}
        if len(distinct) != 1:
            return {}, (Reason.CONFLICTING_WORKER_ROLES,)
        _, roles[device.key] = distinct.pop()
    return roles, ()


def resolve_het_groups(devices: Sequence[ExpectedDevice]) -> tuple[dict[str, int | None], tuple[str, ...]]:
    """Resolve one heterogeneous Slurm group per node, or report the conflict."""
    groups: dict[str, int | None] = {}
    for device in devices:
        distinct = {assignment.het_group for assignment in device.assignments}
        if len(distinct) != 1:
            return {}, (Reason.CONFLICTING_HET_GROUPS,)
        group = distinct.pop()
        if device.hostname in groups and groups[device.hostname] != group:
            return {}, (Reason.CONFLICTING_HET_GROUPS,)
        groups[device.hostname] = group
    return groups, ()


@dataclass(frozen=True)
class DeviceValidation:
    """Whether device identity and topology permit publication."""

    valid: bool
    reason_codes: tuple[str, ...]


def validate_devices(
    expected: Sequence[ExpectedDevice],
    observed: Sequence[ObservedDevice],
    worker_identity: WorkerIdentityProof | None = None,
    gpu_index_order: GpuIndexOrder | None = None,
) -> DeviceValidation:
    """Require every expected device with a stable identity.

    A pool node's GPUs are planned whole-node (``build_pool_expected_devices``);
    nothing records which of them a pool service holds, so a pool node that
    reports more GPUs than planned is ``unexpected_device`` with no excuse.
    An exclusive engine worker node's exporter also reports the GPUs no worker
    uses; those are excused only when ``worker_identity`` shows every worker
    holding exactly the UUIDs the exporter reported at its planned indices,
    because the plan's CUDA numbering and the exporter's numbering are joined
    on index alone. ``gpu_index_order`` places planned ordinals for an exporter
    that numbers GPUs in another order; an unread order, or a sampled GPU whose
    identity is not the serial the probe read at that index, blocks publication.
    """
    reasons: list[str] = []

    expected_keys = {device.key for device in expected}
    observed_keys = {device.key for device in observed}
    worker_hosts = {device.hostname for device in expected if any(a.is_engine_worker for a in device.assignments)}
    extra_keys = observed_keys - expected_keys
    idle_worker_gpus = {key for key in extra_keys if key[0] in worker_hosts}
    identity_reasons = () if worker_identity is None else _worker_identity_reasons(worker_identity, expected, observed)
    workers_proven = worker_identity is not None and not identity_reasons

    if not expected_keys or expected_keys - observed_keys:
        reasons.append(Reason.EXPECTED_DEVICE_MISSING)
    if extra_keys - idle_worker_gpus or (idle_worker_gpus and not workers_proven):
        reasons.append(Reason.UNEXPECTED_DEVICE)
    # Unusable evidence only matters when idle GPUs needed excusing; a mismatch
    # shows the published rows would be mis-attributed, so it always blocks.
    if idle_worker_gpus or Reason.WORKER_GPU_UUID_MISMATCH in identity_reasons:
        reasons.extend(identity_reasons)
    # NOTE: a UUID must map 1:1 to a device key, or one physical GPU is counted twice.
    if any(len(device.gpu_uuids) != 1 for device in observed):
        reasons.append(Reason.GPU_UUID_CHANGED)
    else:
        uuids = [device.gpu_uuids[0] for device in observed]
        if len(set(uuids)) != len(uuids):
            reasons.append(Reason.GPU_UUID_CHANGED)

    if gpu_index_order is not None:
        reasons.extend(_gpu_index_order_reasons(gpu_index_order, observed))

    _, role_conflicts = resolve_roles(expected)
    _, group_conflicts = resolve_het_groups(expected)
    reasons.extend(role_conflicts)
    reasons.extend(group_conflicts)

    return DeviceValidation(valid=not reasons, reason_codes=dedupe(reasons))


def _gpu_index_order_reasons(order: GpuIndexOrder, observed: Sequence[ObservedDevice]) -> tuple[str, ...]:
    """Empty when every node's order was read and every sampled GPU it places carries the probed serial."""
    if order.errors:
        return (Reason.GPU_INDEX_ORDER_UNKNOWN,)
    sampled = {device.key: device.gpu_uuids[0] for device in observed if len(device.gpu_uuids) == 1}
    for host, gpus in order.nodes.items():
        for gpu in gpus:
            identity = sampled.get((host, gpu.exporter_index))
            # An unsampled planned device is already reported by the device checks.
            if identity is not None and identity != gpu.identity:
                return (Reason.GPU_INDEX_ORDER_MISMATCH,)
    return ()


def _worker_identity_reasons(
    proof: WorkerIdentityProof,
    expected: Sequence[ExpectedDevice],
    observed: Sequence[ObservedDevice],
) -> tuple[str, ...]:
    """Empty when every planned engine worker was probed and holds the UUIDs sampled at its planned devices."""
    if proof.error is not None or not proof.workers:
        return (Reason.WORKER_IDENTITY_INVALID,)
    planned: dict[tuple[str, DeviceAssignment], set[DeviceKey]] = {}
    for device in expected:
        for assignment in device.assignments:
            if assignment.is_engine_worker:
                planned.setdefault((device.hostname, assignment), set()).add(device.key)
    if {(worker.hostname, worker.assignment) for worker in proof.workers} != set(planned):
        return (Reason.WORKER_IDENTITY_INVALID,)
    sampled_uuid = {device.key: device.gpu_uuids[0] for device in observed if len(device.gpu_uuids) == 1}
    for worker in proof.workers:
        keys = planned[(worker.hostname, worker.assignment)]
        # A missing or unstable planned device is already reported by the device checks.
        if keys <= sampled_uuid.keys() and {sampled_uuid[key] for key in keys} != set(worker.gpu_uuids):
            return (Reason.WORKER_GPU_UUID_MISMATCH,)
    return ()
