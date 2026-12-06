# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Service kinds: what ``services[].type`` selects.

A kind supplies defaults (command, start phase, criticality) and the environment
a service of that kind needs at launch. It never launches anything itself; the
``ServiceStageMixin`` does that uniformly for every kind. Register a new kind
with :func:`register_service`, the same pattern as ``@register_benchmark``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, cast

if TYPE_CHECKING:
    from collections.abc import Mapping

    from srtctl.core.processes import ManagedProcess
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.schema import SrtConfig
    from srtctl.core.topology import Process
    from srtctl.services.config import ServiceConfig, ServiceMetricsConfig, ServiceReadinessConfig


@dataclass(frozen=True)
class ServiceLaunchContext:
    """Everything a kind may need to compute one service instance's environment and templates."""

    runtime: RuntimeContext
    node: str
    node_ip: str
    node_id: int  # position of ``node`` in runtime.nodes.worker, or the instance index for head/infra
    index: int  # instance index within this service (0..n-1)
    role: str  # the service's placement.node value
    # Every node this service runs on, in placement order (its pool when it owns or rides one), and
    # their IPs. Instance 0 is the rendezvous for a service that forms its own cluster. Empty means
    # "just this node" (previews, single-instance construction in tests).
    nodes: tuple[str, ...] = ()
    node_ips: tuple[str, ...] = ()
    # The worker this instance is attached to under ``placement.per: worker`` (engine 0 of one
    # endpoint on this node); None for per-node instances and for previews.
    process: Process | None = None
    # Every worker process of the job, for a kind that needs another worker's port (the llm-d
    # sidecar reads the prefill bootstrap port); empty in previews.
    processes: tuple[Process, ...] = ()
    # The whole recipe, for kinds whose launch depends on facts outside their own block
    # (the GMS kind reads ``engine.failover``); None in previews.
    config: SrtConfig | None = None
    # Public frontend endpoint, when the recipe has a frontend (not ``frontend.type: none``).
    frontend_node: str | None = None
    frontend_ip: str | None = None
    frontend_port: int | None = None

    @classmethod
    def preview(cls, node: str = "<node>", config: SrtConfig | None = None) -> ServiceLaunchContext:
        """A context for rendering commands without a job (dry-run): placeholders stand in for runtime values.

        With ``config``, the recipe's mooncake-masters resolve to placeholder nodes (``<infra>``).
        """
        from types import SimpleNamespace

        from srtctl.ports import FRONTEND_PUBLIC_PORT
        from srtctl.services.mooncake import preview_masters

        runtime = SimpleNamespace(
            nodes=SimpleNamespace(head="<head>", infra="<infra>", worker=()),
            head_node_ip="<head_ip>",
            infra_node_ip="<infra_ip>",
            job_id="<job_id>",
            log_dir=Path("<log_dir>"),
            mooncake_masters=preview_masters(config) if config is not None else None,
        )
        return cls(
            runtime=cast("RuntimeContext", runtime),
            node=node,
            node_ip="<node_ip>",
            node_id=0,
            index=0,
            role="<role>",
            config=config,
            frontend_node="<frontend_node>",
            frontend_ip="<frontend_ip>",
            frontend_port=FRONTEND_PUBLIC_PORT,
        )

    def template_vars(self) -> dict[str, str]:
        """Placeholders substituted into command, args, env values, and preamble."""
        from srtctl.services.mooncake import DEFAULT_MASTER_PORTS, MooncakeMasters, master_ports

        # {master_port} / {metadata_port}: the primary mooncake-master's (srtctl.ports defaults without one;
        # a preview or hand-built runtime has no masters).
        masters = getattr(self.runtime, "mooncake_masters", None)
        resolved = isinstance(masters, MooncakeMasters) and masters.primary_name is not None
        primary = masters.services[masters.primary_name] if resolved else None
        mooncake_ports = master_ports(primary) if primary is not None else DEFAULT_MASTER_PORTS
        pool_nodes = self.nodes or (self.node,)
        pool_ips = self.node_ips or (self.node_ip,)
        values = {
            "node": self.node,
            "node_ip": self.node_ip,
            "node_id": str(self.node_id),
            "index": str(self.index),
            "role": self.role,
            "head_node": self.runtime.nodes.head,
            "head_ip": self.runtime.head_node_ip,
            "infra_node": self.runtime.nodes.infra,
            "infra_ip": self.runtime.infra_node_ip,
            # The service's own node set: instance 0 is the rendezvous of a self-forming cluster
            # (torchrun --master-addr, a Ray head), which the job head is not when the service
            # runs on a pool next to engine roles.
            "pool_node": pool_nodes[0],
            "pool_ip": pool_ips[0],
            "pool_nodes": ",".join(pool_nodes),
            "pool_ips": ",".join(pool_ips),
            "pool_node_count": str(len(pool_nodes)),
            # A preview runtime has no GPU count; the placeholder stands in.
            "gpus_per_node": str(getattr(self.runtime, "gpus_per_node", "<gpus_per_node>")),
            "master_port": str(mooncake_ports.rpc),
            "metadata_port": str(mooncake_ports.metadata),
        }
        if self.frontend_node is not None:
            values["frontend_node"] = self.frontend_node
        if self.frontend_ip is not None:
            values["frontend_ip"] = self.frontend_ip
        if self.frontend_port is not None:
            values["frontend_port"] = str(self.frontend_port)
        if self.process is not None:
            # placement.per: worker. The instance runs in this worker's device view, so
            # {worker_gpus} is what its CUDA_VISIBLE_DEVICES is set to.
            values.update(
                {
                    "worker_role": self.process.endpoint_mode,
                    "worker_index": str(self.process.endpoint_index),
                    "worker_node_rank": str(self.process.node_rank),
                    "worker_gpus": self.process.cuda_visible_devices,
                    "worker_gpu_count": str(len(self.process.gpu_indices)),
                }
            )
            if self.process.http_port > 0:
                values["worker_http_port"] = str(self.process.http_port)
            if self.process.proxy_port is not None:
                values["worker_proxy_port"] = str(self.process.proxy_port)
        return values


class ServiceKind:
    """Base for a registered service type. Subclass, set the class attributes, override hooks as needed."""

    type_name: ClassVar[str] = ""
    # Argv used when the recipe omits ``command``. None means ``command`` is required.
    default_command: ClassVar[tuple[str, ...] | None] = None
    default_start: ClassVar[str] = "after_frontend"
    default_critical: ClassVar[bool] = False
    # Where the service runs when the recipe gives no ``placement``.
    default_placement: ClassVar[str] = "head"
    # ``node`` (one instance per placed node) or ``worker`` (one per engine worker on each
    # placed node, in that worker's device view) when the recipe gives no ``placement``.
    default_per: ClassVar[str] = "node"
    # TCP ports that must answer before the service counts as ready, when the recipe
    # gives no ``readiness`` (all of them, in order). Empty: launch is enough.
    default_readiness_ports: ClassVar[tuple[int, ...]] = ()
    default_readiness_timeout: ClassVar[int] = 120
    # Instances launch together and are probed concurrently. True when the others need
    # instance 0 ready first (a cluster head they join): it launches and passes its probe
    # before the rest launch together.
    leader_first: ClassVar[bool] = False
    # How tachometer treats this kind's metrics: the scraper filter (``passthrough``
    # keeps names and labels as served; ``dcgm`` / ``node_exporter`` / ``backend`` are
    # the shaped ones), the endpoint name prefix (default: the service name), and
    # whether the scraper should attach per-GPU worker metadata (DCGM only).
    metrics_filter: ClassVar[str] = "passthrough"
    metrics_endpoint_prefix: ClassVar[str | None] = None
    metrics_gpu_metadata: ClassVar[bool] = False
    # Whether the srun wraps the command in bash (exports, preamble). Distroless
    # images (the exporters) have no shell.
    use_bash_wrapper: ClassVar[bool] = True
    # Infra-class kinds may reserve the infra node (``placement.node: dedicated``)
    # and may point at an already-running instance (``external``).
    supports_dedicated: ClassVar[bool] = False
    supports_external: ClassVar[bool] = False
    # Kinds that accept ``host_native: true`` in recipes to run without a container.
    supports_host_native: ClassVar[bool] = False
    # ``options`` keys this kind understands.
    option_keys: ClassVar[tuple[str, ...]] = ()
    # True when the kind assembles its own command in ``build_command`` (etcd, the
    # exporters, ...), so the recipe need not give one.
    builds_command: ClassVar[bool] = False

    def validate(self, service: ServiceConfig, config: SrtConfig) -> None:
        """Whole-recipe checks for one service (raise ``marshmallow.ValidationError``)."""

    def container_fallback(self, config: SrtConfig) -> str | None:
        """Image to use when the service sets no ``container``; None falls through to the job container."""
        return None

    def build_command(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> list[str]:
        """The argv to launch on ``ctx.node`` (placeholders already substituted by the stage)."""
        return list(service.effective_command)

    def preamble(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> str | None:
        """Shell the kind runs before the command (data-dir setup and the like); the recipe's ``preamble`` follows."""
        return None

    def default_environment(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> dict[str, str]:
        """Environment the kind provides; the recipe's ``env`` overrides it."""
        return {}

    def forced_environment(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> dict[str, str]:
        """Environment srtctl owns for this kind; it overrides the recipe's ``env``."""
        return {}

    def host_native(self, service: ServiceConfig) -> bool:
        """True to run the command straight on the node, with no container (a static host binary)."""
        return False

    def prepare(self, service: ServiceConfig, runtime: RuntimeContext, config: SrtConfig) -> None:
        """Write anything the command needs into the run's log dir; called once per service, before launch."""

    def skip_reason(self, service: ServiceConfig, runtime: RuntimeContext) -> str | None:
        """A reason not to launch this service in this job (a missing host binary); None to launch."""
        return None

    def readiness(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> ServiceReadinessConfig | None:
        """A per-instance readiness probe when the recipe writes none.

        Kinds whose instances differ (a Ray head answers on its dashboard port, a
        Ray worker only logs that it joined) return the probe for ``ctx``; None
        falls back to ``listen_ports``.
        """
        return None

    def listen_ports(self, service: ServiceConfig) -> tuple[int, ...]:
        """Ports this service binds on each node it runs on, when the recipe gives no ``readiness``.

        The port-collision checks, the TCP readiness fallback (all of them, in order)
        and ``ServiceConfig.effective_port`` read it. Defaults to
        ``default_readiness_ports``, also under a recipe ``command``; kinds whose
        options move a port override it.
        """
        return self.default_readiness_ports

    def option_ports(self, service: ServiceConfig) -> dict[str, int]:
        """The ports among ``listen_ports`` that the recipe chooses through ``options``, by option key.

        ``option_port_problem`` checks them at load against each other and against
        the blocks the worker port allocator hands out. Empty for most kinds.
        """
        return {}

    def wait_fleet_ready(self, service: ServiceConfig, runtime: RuntimeContext, procs: list[ManagedProcess]) -> None:
        """Block until every instance is visible to the service as a whole; raise to fail the job.

        Called once per service after each instance passed its own readiness
        probe. Per-instance probes see one node; a cluster-shaped kind (Ray)
        also needs the head to report every member before the client starts.
        """

    def attaches_to(self, process: Process) -> bool:
        """Filter eligible processes for ``placement.per: worker`` services.

        By default, attach to all engine-0 processes, including followers.
        API proxies override this to exclude processes without a listener.
        """
        return True

    def metrics(self, service: ServiceConfig) -> list[ServiceMetricsConfig]:
        """The Prometheus endpoints this service serves; empty when it publishes none.

        The recipe's ``metrics`` endpoints win; kinds that always publish (the
        exporters) return their own default when the recipe writes none.
        """
        return list(service.metrics)

    def metrics_scrape(self, service: ServiceConfig) -> tuple[str, str | None, bool]:
        """How tachometer treats this service's metrics: ``(filter, endpoint prefix, gpu metadata)``."""
        return self.metrics_filter, self.metrics_endpoint_prefix, self.metrics_gpu_metadata


def option_port_problem(config: SrtConfig, port_bases: Mapping[str, int] | None = None) -> str | None:
    """Why the services' option ports (``ServiceKind.option_ports``) cannot work, or None.

    A guard against obvious mistakes, like ``validate_port_bases``: an option port
    may not be another fixed port of ``srtctl.ports`` or fall in a worker port
    block (``port_kind_ranges``, moved by srtslurm.yaml ``port_bases`` when known),
    and two services whose placements select the same nodes may not share a port.
    Placements that may or may not share a node (``head`` and ``infra``) are left
    to the launch-time collision check.
    """
    from srtctl.ports import fixed_ports, port_kind_ranges
    from srtctl.services.implicit import effective_services

    services = [entry.service for entry in effective_services(config) if not entry.service.external]
    fixed = fixed_ports()
    ranges = port_kind_ranges(port_bases)
    for service in services:
        for key, port in get_service_kind(service.type).option_ports(service).items():
            if port in fixed:
                # The Mooncake ports are these services' own defaults, ports they ran on before any option
                # (whatever port_bases moves); the clash check below covers them.
                if fixed[port].startswith("MOONCAKE_"):
                    continue
                return f"services[{service.name}].options.{key}={port} is {fixed[port]} in srtctl.ports; choose another port"
            for kind, block in ranges:
                if port in block:
                    return (
                        f"services[{service.name}].options.{key}={port} overlaps srtctl's {kind.name} worker ports "
                        f"({block.start}-{block.stop - 1}); choose a port outside them"
                    )

    def placement(service: ServiceConfig) -> str:
        if service.effective_pool is not None:
            where = f"pool {service.effective_pool}"
        else:
            where = "infra" if service.effective_placement == "dedicated" else service.effective_placement
        return where if service.effective_per == "node" else f"{where} per worker"

    owners: dict[tuple[str, int], tuple[ServiceConfig, str | None]] = {}
    for service in services:
        kind = get_service_kind(service.type)
        keys = {port: key for key, port in kind.option_ports(service).items()}
        probe = service.readiness.probe_port if service.readiness is not None else None
        ports = dict.fromkeys([*kind.listen_ports(service), *([probe] if probe is not None else [])])
        for port in ports:
            other = owners.setdefault((placement(service), port), (service, keys.get(port)))
            if other[0] is service:
                continue
            key = keys.get(port) or other[1]
            if key is None:
                continue  # neither port comes from options: the launch-time check owns it
            return (
                f"services[{other[0].name}] and services[{service.name}] both use port {port} on every node of "
                f"placement {placement(service)}; set options.{key} on one of them"
            )
    return None


_SERVICE_KINDS: dict[str, ServiceKind] = {}


def register_service(name: str):
    """Class decorator registering a :class:`ServiceKind` under ``services[].type: <name>``."""

    def decorator(cls: type[ServiceKind]) -> type[ServiceKind]:
        cls.type_name = name
        _SERVICE_KINDS[name] = cls()
        return cls

    return decorator


def get_service_kind(name: str) -> ServiceKind:
    try:
        return _SERVICE_KINDS[name]
    except KeyError:
        raise ValueError(f"Unknown service type {name!r}. Known: {', '.join(list_service_types())}") from None


def list_service_types() -> list[str]:
    return sorted(_SERVICE_KINDS)
