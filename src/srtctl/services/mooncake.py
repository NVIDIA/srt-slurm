# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where each mooncake-master runs, and which instance a consumer on a given node talks to.

A recipe may declare several ``mooncake-master`` services, each with its own name,
ports (``options.rpc_port`` / ``metadata_port`` / ``metrics_port``) and placement.
Every consumer (worker env, store config files, ``mooncake-store`` services)
resolves its master here, by service name and by the node the master actually runs
on, in this order:

1. ``external``: that ``host[:rpc_port]``, with the master's ``metadata_port``;
2. an instance on the consumer's own node (one master per prefill node);
3. the master's only instance (infra, head, a single-node role);
4. otherwise the consumer has no master it can tell apart, which is an error.

The primary master is the only one, or the one named ``mooncake-master``: the one
SGLang, vLLM, TRT-LLM and TokenSpeed workers read through ``MOONCAKE_MASTER``.
With two or more masters that have RDMA devices (``options.rdma_device``, else the
``device_names`` of the ``mooncake_client`` stores registered with them), a
consumer of an engine that reads several masters (ATOM's ``mooncake_store.pools``)
can also ask for them as pools, RDMA device -> master: per device, the master
pooling it by the same rules 1-3 (one on the consumer's node before a
single-instance one).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from marshmallow import ValidationError

from srtctl.ports import MOONCAKE_HTTP_METADATA_PORT, MOONCAKE_MASTER_PORT, MOONCAKE_METRICS_PORT

if TYPE_CHECKING:
    from srtctl.core.schema import SrtConfig
    from srtctl.services.config import ServiceConfig

MOONCAKE_MASTER_SERVICE_NAME = "mooncake-master"
# The master's port options and their defaults.
MASTER_OPTION_PORTS: dict[str, int] = {
    "rpc_port": MOONCAKE_MASTER_PORT,
    "metadata_port": MOONCAKE_HTTP_METADATA_PORT,
    "metrics_port": MOONCAKE_METRICS_PORT,
}
# mooncake_master flags that bind those ports (mooncake-store/src/master.cpp), by the option that sets them.
MASTER_PORT_FLAGS: dict[str, str] = {
    "--port": "rpc_port",
    "--rpc_port": "rpc_port",
    "--http_metadata_server_port": "metadata_port",
    "--metrics_port": "metrics_port",
}
# Engine-wide options: one engine reads them, from its primary master.
PRIMARY_ONLY_OPTION_KEYS = ("store_config", "device_names_by_gpu")
# rdma_device: the RDMA device this master pools for; numa: services/numa.py.
MASTER_OPTION_KEYS = (*MASTER_OPTION_PORTS, "rdma_device", "numa", *PRIMARY_ONLY_OPTION_KEYS)


@dataclass(frozen=True)
class MasterPorts:
    """The three ports one mooncake-master binds."""

    rpc: int
    metadata: int
    metrics: int


DEFAULT_MASTER_PORTS = MasterPorts(*MASTER_OPTION_PORTS.values())


def _port_option(service: ServiceConfig, key: str, default: int) -> int:
    value = service.options.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not 1024 <= value <= 65535:
        raise ValidationError(
            f"services[{service.name}].options.{key} must be an integer port in 1024-65535; got {value!r}"
        )
    return value


def master_ports(service: ServiceConfig) -> MasterPorts:
    """A master's ports: its options, else the ``srtctl.ports`` defaults."""
    return MasterPorts(*(_port_option(service, key, default) for key, default in MASTER_OPTION_PORTS.items()))


def master_rdma_device(service: ServiceConfig) -> str | None:
    """A master's ``options.rdma_device``, validated."""
    device = service.options.get("rdma_device")
    if device is not None and (not isinstance(device, str) or not device.strip() or "," in device):
        raise ValidationError(
            f"services[{service.name}].options.rdma_device must be one RDMA device name; got {device!r}"
        )
    return device


def external_address(service: ServiceConfig) -> tuple[str, int]:
    """``(host, rpc_port)`` of a master's ``external: host[:rpc_port]``."""
    value = str(service.external)
    host, sep, port = value.rpartition(":")
    if "://" in value or "/" in value or (sep and not port.isdigit()):
        raise ValidationError(
            f"services[{service.name}].external must be host[:rpc_port] for a mooncake-master; got {value!r}"
        )
    if not sep:
        return value, master_ports(service).rpc
    return host, int(port)


@dataclass(frozen=True)
class MooncakeMasterAddress:
    """One master instance as a consumer reaches it."""

    name: str
    host: str
    rpc_port: int = MOONCAKE_MASTER_PORT
    metadata_port: int = MOONCAKE_HTTP_METADATA_PORT

    @property
    def master_server_address(self) -> str:
        return f"{self.host}:{self.rpc_port}"

    @property
    def metadata_url(self) -> str:
        return f"http://{self.host}:{self.metadata_port}/metadata"


@dataclass(frozen=True)
class MooncakeView:
    """What one consumer node sees: the primary master, if the recipe has one, and the pools by RDMA device."""

    primary: MooncakeMasterAddress | None
    pools: Mapping[str, MooncakeMasterAddress] = field(default_factory=dict)

    def require_primary(self, consumer: str) -> MooncakeMasterAddress:
        if self.primary is None:
            raise ValueError(
                f"{consumer} reads one Mooncake master, but no mooncake-master is the primary "
                f"(the only one, or the one named {MOONCAKE_MASTER_SERVICE_NAME!r})"
            )
        return self.primary


def as_view(master: str | MooncakeView) -> MooncakeView:
    """A backend hook's master argument: a bare host is the primary master on that host at the default ports."""
    if isinstance(master, MooncakeView):
        return master
    return MooncakeView(MooncakeMasterAddress(MOONCAKE_MASTER_SERVICE_NAME, master))


@dataclass(frozen=True)
class MooncakeMasters:
    """The job's mooncake-master services, resolved once node allocation is known."""

    # Master name -> the nodes it runs on, in placement order (empty when external).
    instances: Mapping[str, tuple[str, ...]]
    # Node -> IP, for every node a master runs on.
    ips: Mapping[str, str]
    # The enabled masters, in declaration order.
    services: Mapping[str, ServiceConfig]
    primary_name: str | None
    # Master -> the RDMA devices it pools for; empty unless the engine reads several masters
    # and two or more masters have some.
    pool_devices: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def address(self, name: str, consumer_node: str, consumer: str) -> MooncakeMasterAddress:
        """Master ``name`` as ``consumer`` on ``consumer_node`` reaches it (rules in the module docstring)."""
        service = self.services[name]
        ports = master_ports(service)
        if service.external:
            host, rpc = external_address(service)
            return MooncakeMasterAddress(name, host, rpc, ports.metadata)
        nodes = self.instances[name]
        if consumer_node in nodes:
            node = consumer_node
        elif len(nodes) == 1:
            node = nodes[0]
        else:
            raise ValueError(
                f"{consumer} on node {consumer_node} has no local instance of services[{name}], which runs on "
                f"{len(nodes)} nodes; place them on the same nodes or give the master a single-node placement"
            )
        return MooncakeMasterAddress(name, self.ips[node], ports.rpc, ports.metadata)

    def view(self, consumer_node: str, consumer: str, pools: bool = False) -> MooncakeView:
        """The primary master as ``consumer`` reaches it, and the pools when it reads them (``pools``)."""
        primary = None if self.primary_name is None else self.address(self.primary_name, consumer_node, consumer)
        return MooncakeView(primary, self.pools(consumer_node, consumer) if pools else {})

    def pools(self, consumer_node: str, consumer: str) -> dict[str, MooncakeMasterAddress]:
        """RDMA device -> the one master pooling it that ``consumer`` reaches: external or on its node first,
        else a single-instance one."""
        by_device: dict[str, list[str]] = {}
        for name, devices in self.pool_devices.items():
            for device in devices:
                by_device.setdefault(device, []).append(name)
        pools = {}
        for device, names in by_device.items():
            local = [n for n in names if self.services[n].external or consumer_node in self.instances[n]]
            candidates = local or [n for n in names if len(self.instances[n]) == 1]
            if len(candidates) > 1:
                raise ValueError(
                    f"{consumer} on node {consumer_node} reaches {len(candidates)} masters pooling RDMA device "
                    f"{device} ({', '.join(candidates)}); place them on nodes no consumer shares"
                )
            if not candidates:
                raise ValueError(
                    f"{consumer} on node {consumer_node} has no local instance of the masters pooling RDMA device "
                    f"{device} ({', '.join(f'services[{n}]' for n in names)}); place them on the same nodes or give "
                    "one a single-node placement"
                )
            pools[device] = self.address(candidates[0], consumer_node, consumer)
        return pools


def primary_of(names: Sequence[str]) -> str | None:
    """The primary among the enabled masters' names: the only one, else the one named ``mooncake-master``."""
    if len(names) == 1:
        return names[0]
    return MOONCAKE_MASTER_SERVICE_NAME if MOONCAKE_MASTER_SERVICE_NAME in names else None


def primary_master_name(masters: Sequence[ServiceConfig]) -> str | None:
    return primary_of([m.name for m in masters if m.type == "mooncake-master" and m.enabled])


def mooncake_masters_of(config: SrtConfig) -> list[ServiceConfig]:
    """Every ``mooncake-master`` the recipe declares, disabled ones included, else the one it implies."""
    from srtctl.services.implicit import declared_masters, implied_services

    declared = declared_masters(config, enabled_only=False)
    if declared:
        return declared
    return [e.service for e in implied_services(config) if e.service.type == "mooncake-master"]


def store_master_name(store: ServiceConfig, masters: Sequence[ServiceConfig]) -> str:
    """The master a ``mooncake-store`` registers with: ``options.master``, else the only enabled one."""
    names = [m.name for m in masters]
    enabled = [m.name for m in masters if m.enabled]
    label = f"services[{store.name}]"
    wanted = store.options.get("master")
    if wanted is not None:
        if wanted not in names:
            raise ValidationError(
                f"{label}.options.master: no mooncake-master named {wanted!r} (declared: {', '.join(names) or 'none'})"
            )
        if wanted not in enabled:
            raise ValidationError(f"{label}.options.master: services[{wanted}] is disabled")
        return wanted
    if not enabled:
        raise ValidationError(f"{label} (type mooncake-store) needs a mooncake-master service to register with")
    if len(enabled) > 1:
        raise ValidationError(
            f"{label} (type mooncake-store) must set options.master: there are {len(enabled)} mooncake-master "
            f"services ({', '.join(enabled)})"
        )
    return enabled[0]


def resolve_masters(
    config: SrtConfig, nodes_of: Callable[[ServiceConfig], list[str]], ip_of: Callable[[str], str]
) -> MooncakeMasters | None:
    """The job's enabled masters with their nodes and IPs; None when no master runs."""
    masters = [m for m in mooncake_masters_of(config) if m.enabled]
    if not masters:
        return None
    instances = {m.name: () if m.external else tuple(nodes_of(m)) for m in masters}
    ips = {node: ip_of(node) for nodes in instances.values() for node in nodes}
    # Only an engine that reads several masters at once (ATOM) sees pools.
    pools = pool_devices(config) if config.backend.mooncake_multi_master else {}
    return MooncakeMasters(instances, ips, {m.name: m for m in masters}, primary_master_name(masters), pools)


def pool_devices(config: SrtConfig) -> dict[str, tuple[str, ...]]:
    """Master -> the RDMA devices it pools for: ``options.rdma_device``, else the ``device_names`` of the
    rdma ``mooncake_client`` stores registered with it. Empty unless two or more masters have devices:
    one master is one shared pool, not one per NIC."""
    from srtctl.services.mooncake_store import MooncakeClientOptions

    declared = mooncake_masters_of(config)
    masters = {m.name: m for m in declared if m.enabled}
    devices: dict[str, dict[str, None]] = {name: {} for name in masters}
    for name, master in masters.items():
        device = master_rdma_device(master)
        if device is not None:
            devices[name][device] = None
    for store in config.services:
        if not store.enabled or store.type != "mooncake-store":
            continue
        name = store_master_name(store, declared)
        client = MooncakeClientOptions.from_service(store, masters[name])
        if client is not None and client.protocol == "rdma" and master_rdma_device(masters[name]) is None:
            devices[name].update(dict.fromkeys(client.device_names))
    pooled = {name: tuple(found) for name, found in devices.items() if found}
    return pooled if len(pooled) > 1 else {}


def preview_node(service: ServiceConfig) -> str:
    """The placeholder node a dry-run shows a service on: ``<infra>``, ``<head>``, ``<prefill>``, a pool's name."""
    if service.effective_pool is not None:
        return f"<{service.effective_pool}>"
    placement = service.effective_placement
    return "<infra>" if placement == "dedicated" else f"<{placement}>"


def preview_masters(config: SrtConfig) -> MooncakeMasters | None:
    """``resolve_masters`` with placeholder nodes and IPs (``<infra_ip>``), for dry-run."""
    return resolve_masters(config, lambda service: [preview_node(service)], lambda node: f"{node[:-1]}_ip>")
