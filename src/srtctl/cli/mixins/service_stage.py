# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Service stage mixin for ``SweepOrchestrator``: launches the job's services.

Every service kind launches the same way: resolve the nodes its ``placement``
selects, optionally clone and build a ``source`` once, then one ``srun`` per
instance (one per node, or under ``placement.per: worker`` one per engine worker
on each node, pinned to that worker's GPUs) with the kind's command and
environment merged around the recipe's, an optional readiness probe (tcp, http,
log, or file; or the kind's default ports), and a ``ManagedProcess`` for the shared
``ProcessRegistry`` (which provides crash detection and teardown). The kind
(``srtctl.services.registry.ServiceKind``) never launches anything itself.

The list launched is ``effective_services(config)``: what the recipe declares
plus what it implies (etcd and NATS under the Dynamo frontend, the Mooncake
master for ``engine.mooncake_kv_store``, tachometer's default exporters), with
a declared entry of the same name taking over the implicit one.

Nothing a service launches may outlive the job. Every srun this stage starts,
including the one-shot clone and build steps, is registered with the
``ProcessRegistry`` the moment it exists, so ``registry.cleanup()`` (normal
exit, a failed stage, the SIGTERM handler, the crash monitor) reaches it
without depending on this stage returning. The clone and build steps also
run under a wall-clock timeout so a hung build cannot hold the allocation.
Long-running services are named Slurm steps, so cleanup delivers SIGTERM
through ``scancel --signal`` and they get to flush state before exit.

Phases, in run order: ``start_services("infra")`` (the discovery plane),
``start_services("before_workers")`` (after infra, before any worker),
``start_services("after_frontend")`` (after the frontend process starts,
before the worker-count health gate and telemetry). See ``docs/services.md``.
"""

from __future__ import annotations

import functools
import logging
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from srtctl.contract.failures import Cause, FailureCode, SrtFailure
from srtctl.core.processes import ManagedProcess, ProcessRegistry, terminate_and_reap
from srtctl.core.readiness import ProcessDied, wait_until_ready
from srtctl.core.slurm import get_hostname_ip, start_srun_process
from srtctl.services.config import ServiceReadinessConfig, TcpProbe
from srtctl.services.implicit import discovery_env, effective_services
from srtctl.services.mooncake import (
    MooncakeMasters,
    MooncakeView,
    mooncake_masters_of,
    resolve_masters,
    store_master_name,
)
from srtctl.services.registry import ServiceLaunchContext, get_service_kind, option_port_problem

if TYPE_CHECKING:
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.schema import SrtConfig
    from srtctl.core.topology import Endpoint, Process
    from srtctl.services.config import ServiceConfig

logger = logging.getLogger(__name__)

# The clone script runs three git commands, each under its own `timeout 600s`.
CLONE_TIMEOUT_SECONDS = 3 * 600 + 60
# Long-running services flush state on SIGTERM (etcd its WAL, a scraper its parquet).
SERVICE_TERMINATE_TIMEOUT_SECONDS = 30.0
# The discovery plane itself must not be told where the discovery plane is.
_DISCOVERY_KINDS = frozenset({"etcd", "nats"})
# Cleanup stops lower tiers first: sidecars with the workers, then what workers
# register with (the Mooncake master, stores), then the discovery plane.
_SHUTDOWN_TIER = {"after_frontend": 0, "before_workers": 1, "infra": 2}


def render_placeholders(value: str, replacements: dict[str, str]) -> str:
    """Substitute known ``{placeholder}`` names only, leaving unrelated braces (JSON) untouched."""
    for key, replacement in replacements.items():
        value = value.replace(f"{{{key}}}", replacement)
    return value


def _await_and_cd(work_dir: str) -> str:
    """``cd work_dir`` tolerating a brief lag before the shared mount shows the checkout."""
    quoted = shlex.quote(work_dir)
    return f"for _i in $(seq 1 20); do [ -d {quoted} ] && break; sleep 0.5; done; cd {quoted}"


def service_step_name(service: ServiceConfig, node: str, instances: int, process: Process | None = None) -> str:
    """Slurm step name (and log stem) for one instance of a service.

    ``service_<name>`` alone for a single instance, ``service_<name>_<node>`` per
    node, ``service_<name>_<role>_<index>_<node>`` for an instance attached to a worker
    (plus ``_dp<r>`` when it attaches to one DP rank of a per-rank worker).
    """
    if process is not None:
        return f"service_{service.name}_{process.endpoint_mode}_{process.endpoint_index}_{node}{process.engine_suffix}"
    suffix = f"_{node}" if instances > 1 else ""
    return f"service_{service.name}{suffix}"


class ServiceStageMixin:
    """Launch the job's effective services on the sbatch/SLURM path."""

    config: SrtConfig
    runtime: RuntimeContext
    endpoints: list[Endpoint]
    backend_processes: list[Process]

    if TYPE_CHECKING:
        # Provided by BenchmarkStageMixin on SweepOrchestrator.
        @property
        def _public_api_endpoint(self) -> tuple[str | None, str | None, int | None]: ...

    # -- node resolution ---------------------------------------------------------

    @property
    def terminal_processes(self) -> dict[str, list[ManagedProcess]]:
        """Instances of ``services[].terminal`` services by service name.

        The manual loop in BenchmarkStageMixin ends the job when every one of them
        has exited, with the worst exit code. Lazily created: mixins have no __init__.
        """
        procs = getattr(self, "_terminal_processes", None)
        if procs is None:
            procs = {}
            self._terminal_processes = procs
        return procs

    def service_nodes(self, service: ServiceConfig) -> list[str]:
        """Physical nodes a service's ``placement`` selects, in allocation order, deduplicated."""
        pool = service.effective_pool
        if pool is not None:
            # A node owner runs on its own pool; a rider runs on the owner's pool.
            return list(self.runtime.nodes.pools.get(pool, ()))
        where = service.effective_placement
        if where == "head":
            return [self.runtime.nodes.head]
        if where in ("infra", "dedicated"):
            # `dedicated` reserves the infra node (Nodes.from_slurm); both resolve there.
            return [self.runtime.nodes.infra]
        if where == "workers":
            return list(self.runtime.nodes.worker)
        if where == "compute":
            return list(self.runtime.nodes.compute)
        if where == "all":
            nodes = self.runtime.nodes
            return list(dict.fromkeys((nodes.head, nodes.infra, nodes.bench, *nodes.compute)))
        seen: dict[str, None] = {}
        for endpoint in self.endpoints:
            if endpoint.mode == where:
                for node in endpoint.nodes:
                    seen.setdefault(node, None)
        order = {node: i for i, node in enumerate(self.runtime.nodes.worker)}
        return sorted(seen, key=lambda n: order.get(n, len(order)))

    def service_instances(self, service: ServiceConfig) -> list[tuple[str, Process | None]]:
        """The instances a service launches: ``(node, None)`` per placed node, or under
        ``placement.per: worker`` ``(node, process)`` per engine worker on those nodes
        that the kind attaches to (``ServiceKind.attaches_to``).

        A worker's instance is attached to its engine 0 process (a worker with shadow
        engines has several processes on a node; the sidecar serves them all).
        Ordered by node, then worker index, then rank, so instance 0 is the first
        worker of the first node.
        """
        nodes = self.service_nodes(service)
        if service.effective_per != "worker":
            return [(node, None) for node in nodes]
        where = service.effective_placement
        order = {node: i for i, node in enumerate(nodes)}
        kind = get_service_kind(service.type)
        attached = [
            process
            for process in self.backend_processes
            if process.node in order
            and getattr(process, "engine_id", 0) == 0
            and (where == "workers" or process.endpoint_mode == where)
            and kind.attaches_to(process)
        ]
        attached.sort(key=lambda p: (order[p.node], p.endpoint_index, p.node_rank))
        return [(process.node, process) for process in attached]

    @staticmethod
    def _readiness_ports(service: ServiceConfig) -> tuple[int, ...]:
        """Ports the service is known to listen on: its probe's, or the kind's ``listen_ports``."""
        if service.readiness is not None:
            port = service.readiness.probe_port
            return (port,) if port is not None else ()
        return get_service_kind(service.type).listen_ports(service)

    def _check_port_collisions(self, services: list[ServiceConfig]) -> None:
        """Two services that both listen on the same readiness port cannot share a node."""
        owners: dict[tuple[str, int], str] = {}
        for service in services:
            for port in self._readiness_ports(service):
                for node in self.service_nodes(service):
                    key = (node, port)
                    other = owners.setdefault(key, service.name)
                    if other != service.name:
                        raise ValueError(
                            f"services[{service.name}] and services[{other}] both listen on port "
                            f"{port} on node {node}; give them disjoint placements or ports"
                        )

    # -- Mooncake masters ----------------------------------------------------------

    @functools.cached_property
    def mooncake_masters(self) -> MooncakeMasters | None:
        """Where each mooncake-master runs in this allocation; None when the job runs none."""
        known = {
            self.runtime.nodes.infra: self.runtime.infra_node_ip,
            self.runtime.nodes.head: self.runtime.head_node_ip,
        }
        return resolve_masters(
            self.config,
            self.service_nodes,
            lambda node: known.get(node) or get_hostname_ip(node, self.runtime.network_interface),
        )

    @functools.cached_property
    def service_runtime(self) -> RuntimeContext:
        """The runtime service kinds see: ``self.runtime`` with the resolved Mooncake masters."""
        masters = self.mooncake_masters
        return self.runtime if masters is None else replace(self.runtime, mooncake_masters=masters)

    def mooncake_view(self, node: str, consumer: str = "worker", pools: bool = False) -> str | MooncakeView:
        """The masters a consumer on ``node`` reads, for the backend hooks (a bare infra IP without masters)."""
        masters = self.mooncake_masters
        return self.runtime.infra_node_ip if masters is None else masters.view(node, consumer, pools)

    def mooncake_preflight(self) -> None:
        """Resolve every Mooncake consumer's master once, before anything starts, so a bad placement fails fast."""
        if getattr(self, "_mooncake_preflight_done", False):
            return
        self._mooncake_preflight_done = True
        masters = self.mooncake_masters
        if masters is None:
            return
        problem = option_port_problem(self.config, self.runtime.port_bases)
        if problem is not None:
            raise ValueError(problem)
        declared = mooncake_masters_of(self.config)
        for entry in effective_services(self.config):
            store = entry.service
            if store.type != "mooncake-store" or store.external:
                continue
            name = store_master_name(store, declared)
            for node in self.service_nodes(store):
                masters.address(name, node, f"services[{store.name}]")
        for process in self.backend_processes:
            backend = self.config.backend_for_role(process.endpoint_mode)
            if backend.reads_mooncake_masters(process.endpoint_mode):
                pools = backend.reads_mooncake_pools(process.endpoint_mode)
                masters.view(process.node, f"{process.endpoint_mode} worker", pools)

    # -- one-shot steps (clone, build) ----------------------------------------------

    @staticmethod
    def _run_step(
        step: ManagedProcess, *, timeout: float, registry: ProcessRegistry | None, what: str, log: Path
    ) -> None:
        """Wait for a one-shot srun, tracked and bounded.

        Registered before waiting so a signal or a crash elsewhere tears it down
        with everything else; killed on timeout so a hung step cannot hold the
        allocation until walltime.
        """
        if registry is not None:
            registry.add_process(step)
        try:
            returncode = step.popen.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            terminate_and_reap(step.popen)
            message = f"{what} timed out after {int(timeout)}s and was killed; see {log}"
            raise SrtFailure(FailureCode.INFRA_SERVICE_FAILED, message, cause=Cause(producer=step.name)) from None
        if returncode != 0:
            message = f"{what} failed (exit {returncode}); see {log}"
            cause = Cause(producer=step.name, return_code=returncode)
            raise SrtFailure(FailureCode.INFRA_SERVICE_FAILED, message, cause=cause)

    def _service_container(self, service: ServiceConfig) -> str:
        kind = get_service_kind(service.type)
        return service.container or kind.container_fallback(self.config) or str(self.runtime.container_image)

    def _container_path(self, host_path: Path) -> str:
        """Host path under ``log_dir`` as seen inside a container (``log_dir`` is mounted at ``/logs``)."""
        return str(Path("/logs") / host_path.relative_to(self.runtime.log_dir))

    def _clone_service_source(self, service: ServiceConfig, node: str, registry: ProcessRegistry | None) -> Path | None:
        """Clone ``service.source`` once on the bare host of ``node``; returns the work dir (host path)."""
        source = service.source
        if source is None:
            return None
        checkout_root = self.runtime.log_dir / "services" / service.name / "src"
        clone_log = self.runtime.log_dir / f"service_{service.name}.clone.out"
        # HTTP/1.1 and no terminal prompt guard against the intermittent smart-HTTP stalls
        # seen cloning github.com from compute nodes; 600s covers slow checkouts onto /logs.
        git = "GIT_TERMINAL_PROMPT=0 timeout 600s git -c http.version=HTTP/1.1"
        root = shlex.quote(str(checkout_root))
        clone_script = (
            f"set -e; mkdir -p {shlex.quote(str(checkout_root.parent))}; "
            f"if [ ! -d {root} ]; then "
            f"{git} clone --filter=blob:none {shlex.quote(source.git)} {root} && "
            f"{git} -C {root} fetch origin {shlex.quote(source.checkout)} && "
            f"{git} -C {root} checkout FETCH_HEAD; "
            "fi"
        )
        logger.info("Cloning service %s source %s@%s on %s", service.name, source.git, source.checkout, node)
        popen = start_srun_process(
            command=["bash", "-c", clone_script],
            nodelist=[node],
            output=str(clone_log),
            container_image=None,  # bare host: git and network access are host concerns
            het_group=self.runtime.nodes.het_group_for(node),
        )
        step = ManagedProcess(
            name=f"service_{service.name}.clone", popen=popen, log_file=clone_log, node=node, critical=False
        )
        self._run_step(
            step,
            timeout=CLONE_TIMEOUT_SECONDS,
            registry=registry,
            what=f"services[{service.name}] source clone",
            log=clone_log,
        )
        return checkout_root / source.path if source.path else checkout_root

    def _build_service_source(
        self,
        service: ServiceConfig,
        ctx: ServiceLaunchContext,
        work_dir: Path,
        registry: ProcessRegistry | None,
    ) -> None:
        if not service.build_command:
            return
        kind = get_service_kind(service.type)
        host_native = kind.host_native(service)
        template = ctx.template_vars()
        build_command = [render_placeholders(part, template) for part in service.build_command]
        env = self._service_environment(service, ctx)
        build_dir = str(work_dir) if host_native else self._container_path(work_dir)
        build_log = self.runtime.log_dir / f"service_{service.name}.build.out"
        logger.info("Building service %s: %s", service.name, shlex.join(build_command))
        popen = start_srun_process(
            command=build_command,
            nodelist=[ctx.node],
            output=str(build_log),
            container_image=None if host_native else self._service_container(service),
            reuse_container=self.runtime.reuse_container,
            container_prepare_timeout_seconds=self.runtime.container_prepare_timeout_seconds,
            container_mounts=None if host_native else self.runtime.container_mounts,
            env_to_set=env if kind.use_bash_wrapper else None,
            srun_export_env=None if kind.use_bash_wrapper else env,
            cpus_per_task=service.cpus_per_task,
            cpu_bind=service.cpu_bind,
            srun_options={**self.runtime.srun_options, **service.srun_options},
            het_group=self.runtime.nodes.het_group_for(ctx.node),
            bash_preamble=_await_and_cd(build_dir),
            use_bash_wrapper=kind.use_bash_wrapper,
        )
        step = ManagedProcess(
            name=f"service_{service.name}.build", popen=popen, log_file=build_log, node=ctx.node, critical=False
        )
        self._run_step(
            step,
            timeout=service.build_timeout_seconds,
            registry=registry,
            what=f"services[{service.name}] build_command",
            log=build_log,
        )

    # -- launch ------------------------------------------------------------------

    @staticmethod
    def _instance_readiness(service: ServiceConfig, ctx: ServiceLaunchContext) -> ServiceReadinessConfig | None:
        """Resolve the service's probe and expand this instance's marker path."""
        readiness = service.readiness or get_service_kind(service.type).readiness(service, ctx)
        if readiness is not None and readiness.file is not None:
            readiness = replace(
                readiness,
                file=replace(readiness.file, path=render_placeholders(readiness.file.path, ctx.template_vars())),
            )
        return readiness

    def _service_environment(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> dict[str, str]:
        kind = get_service_kind(service.type)
        template = ctx.template_vars()
        env: dict[str, str] = {}
        if service.inherit_discovery_env and service.type not in _DISCOVERY_KINDS:
            env.update(discovery_env(self.config, self.runtime))
        env.update(kind.default_environment(service, ctx))
        env.update({k: render_placeholders(v, template) for k, v in service.env.items()})
        env.update(kind.forced_environment(service, ctx))
        return env

    def _launch_service_instance(
        self, service: ServiceConfig, ctx: ServiceLaunchContext, work_dir: Path | None, instances: int
    ) -> ManagedProcess:
        kind = get_service_kind(service.type)
        # Host-native kinds (static binaries, bare-host daemons) run on the bare node: no image, no mounts.
        host_native = kind.host_native(service)
        template = ctx.template_vars()
        command = [render_placeholders(part, template) for part in kind.build_command(service, ctx)]
        preamble_parts: list[str] = []
        if work_dir is not None:
            preamble_parts.append(_await_and_cd(str(work_dir) if host_native else self._container_path(work_dir)))
        kind_preamble = kind.preamble(service, ctx)
        if kind_preamble:
            preamble_parts.append(render_placeholders(kind_preamble, template))
        if service.preamble:
            preamble_parts.append(render_placeholders(service.preamble, template).rstrip())
        step_name = service_step_name(service, ctx.node, instances, ctx.process)
        log_file = self.runtime.log_dir / f"{step_name}.out"

        readiness = self._instance_readiness(service, ctx)
        if readiness is not None and readiness.file is not None:
            # Clear on the orchestrator before starting srun: clearing inside the
            # service would race the first readiness poll against an old marker.
            marker = log_file.parent / readiness.file.path
            try:
                marker.unlink(missing_ok=True)
            except OSError as exc:
                reason = "path is a directory" if marker.is_dir() else str(exc)
                raise RuntimeError(
                    f"services[{service.name}].readiness.file.path: cannot remove marker {marker}: {reason}; "
                    "use a dedicated marker file"
                ) from None

        env = self._service_environment(service, ctx)
        if ctx.process is not None and len(ctx.process.gpu_indices) < self.runtime.gpus_per_node:
            # placement.per: worker means the worker's device view: the same pinning the
            # worker stage applies to the engines, so "device k" is the same GPU in both.
            env["CUDA_VISIBLE_DEVICES"] = ctx.process.cuda_visible_devices
        attached = f" for {ctx.process.endpoint_mode} worker {ctx.process.endpoint_index}" if ctx.process else ""
        logger.info(
            "Starting service %s (%s) on %s%s: %s", service.name, service.type, ctx.node, attached, shlex.join(command)
        )
        popen = start_srun_process(
            command=command,
            nodelist=[ctx.node],
            output=str(log_file),
            container_image=None if host_native else self._service_container(service),
            reuse_container=self.runtime.reuse_container,
            container_prepare_timeout_seconds=self.runtime.container_prepare_timeout_seconds,
            container_mounts=None if host_native else self.runtime.container_mounts,
            # Without the bash wrapper there is no `export`; srun --export carries the env instead.
            env_to_set=env if kind.use_bash_wrapper else None,
            srun_export_env=None if kind.use_bash_wrapper else env,
            bash_preamble=("; ".join(preamble_parts) or None) if kind.use_bash_wrapper else None,
            cpus_per_task=service.cpus_per_task,
            cpu_bind=service.cpu_bind,
            srun_options={**self.runtime.srun_options, **service.srun_options},
            het_group=self.runtime.nodes.het_group_for(ctx.node),
            use_bash_wrapper=kind.use_bash_wrapper,
            step_name=step_name,
        )
        return ManagedProcess(
            name=step_name,
            popen=popen,
            log_file=log_file,
            node=ctx.node,
            critical=service.effective_critical,
            terminate_timeout=SERVICE_TERMINATE_TIMEOUT_SECONDS,
            step_name=step_name,
            shutdown_tier=_SHUTDOWN_TIER[service.effective_start],
            failure_code=FailureCode.BENCHMARK_FAILED if service.terminal else FailureCode.INFRA_SERVICE_FAILED,
        )

    @staticmethod
    def _wait_ready(proc: ManagedProcess, service: ServiceConfig, readiness: ServiceReadinessConfig) -> None:
        """Block until the service's readiness probe passes, failing fast if the process dies first."""
        assert proc.node is not None
        logger.info("Waiting for service %s on %s (%s)", service.name, proc.node, readiness.describe())
        try:
            ready = wait_until_ready(
                readiness.probe,
                host=proc.node,
                log_file=proc.log_file,
                timeout=readiness.timeout_seconds,
                interval=readiness.interval_seconds,
                is_alive=lambda: proc.is_running,
            )
        except ProcessDied:
            raise SrtFailure(
                proc.failure_code,
                f"services[{service.name}] exited with code {proc.exit_code} on {proc.node} before its readiness "
                f"probe passed ({readiness.describe()}); see {proc.log_file}",
                cause=Cause(producer=proc.name, return_code=proc.exit_code),
            ) from None
        if not ready:
            raise SrtFailure(
                FailureCode.HEALTH_CHECK_TIMEOUT,
                f"services[{service.name}] on {proc.node} was not ready within {readiness.timeout_seconds}s "
                f"({readiness.describe()}); see {proc.log_file}",
                cause=Cause(producer=proc.name),
            )

    def _wait_service_ready(self, proc: ManagedProcess, service: ServiceConfig, ctx: ServiceLaunchContext) -> None:
        """The recipe's ``readiness`` probe, else the kind's per-instance probe, else each listen port in turn."""
        instance_probe = self._instance_readiness(service, ctx)
        if instance_probe is not None:
            self._wait_ready(proc, service, instance_probe)
            return
        kind = get_service_kind(service.type)
        for port in kind.listen_ports(service):
            probe = ServiceReadinessConfig(tcp=TcpProbe(port=port), timeout_seconds=kind.default_readiness_timeout)
            self._wait_ready(proc, service, probe)

    def _wait_instances_ready(
        self, service: ServiceConfig, launched: list[tuple[ManagedProcess, ServiceLaunchContext]]
    ) -> None:
        """Wait for every launched instance's readiness at once; the first failure raises.

        The pool is not joined on failure: the caller terminates every process, and
        each remaining probe then stops at its next liveness check.
        """
        if not launched:
            return
        pool = ThreadPoolExecutor(max_workers=len(launched), thread_name_prefix=f"service-{service.name}")
        try:
            futures = [pool.submit(self._wait_service_ready, proc, service, ctx) for proc, ctx in launched]
            for future in as_completed(futures):
                future.result()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def start_services(self, start: str, registry: ProcessRegistry | None = None) -> list[ManagedProcess]:
        """Launch every effective service whose ``start`` phase matches: implicit ones first, then declared.

        Each process is added to ``registry`` as soon as its srun exists, so a
        readiness wait interrupted by a signal still leaves nothing untracked.
        Services start one after another; the instances of one service launch
        together and their readiness probes run concurrently (a kind with
        ``leader_first`` gets instance 0 ready before the rest launch).
        A readiness gate that fails terminates every process this call started
        and raises. The started processes are also returned. A service with
        ``external`` set launches nothing; its address is injected instead.
        """
        self.mooncake_preflight()
        effective = [entry for entry in effective_services(self.config) if not entry.service.external]
        phase = [entry for entry in effective if entry.service.effective_start == start]
        if not phase:
            return []
        self._check_port_collisions([entry.service for entry in effective])

        worker_order = {node: i for i, node in enumerate(self.runtime.nodes.compute)}
        frontend_node, frontend_ip, frontend_port = self._public_api_endpoint
        started: list[ManagedProcess] = []
        try:
            for entry in phase:
                service = entry.service
                nodes = self.service_nodes(service)
                if not nodes:
                    logger.warning(
                        "services[%s]: placement.node=%s selects no nodes in this allocation; skipping",
                        service.name,
                        service.effective_placement,
                    )
                    continue
                if entry.implicit:
                    logger.info("Service %s (%s) implied by %s", service.name, service.type, entry.reason)
                kind = get_service_kind(service.type)
                skip = kind.skip_reason(service, self.runtime)
                if skip:
                    logger.warning("services[%s]: %s; skipping", service.name, skip)
                    continue
                kind.prepare(service, self.runtime, self.config)

                placed = self.service_instances(service)
                if not placed:
                    logger.warning(
                        "services[%s]: placement selects no %s in this allocation; skipping",
                        service.name,
                        "workers" if service.effective_per == "worker" else "nodes",
                    )
                    continue
                node_ips = tuple(get_hostname_ip(node, self.runtime.network_interface) for node in nodes)
                ip_of = dict(zip(nodes, node_ips, strict=True))
                contexts = [
                    ServiceLaunchContext(
                        runtime=self.service_runtime,
                        node=node,
                        node_ip=ip_of[node],
                        node_id=worker_order.get(node, index),
                        index=index,
                        role=service.effective_placement,
                        nodes=tuple(nodes),
                        node_ips=node_ips,
                        process=process,
                        processes=tuple(self.backend_processes),
                        config=self.config,
                        frontend_node=frontend_node,
                        frontend_ip=frontend_ip,
                        frontend_port=frontend_port,
                    )
                    for index, (node, process) in enumerate(placed)
                ]
                work_dir = self._clone_service_source(service, nodes[0], registry)
                if work_dir is not None:
                    self._build_service_source(service, contexts[0], work_dir, registry)
                # Launch a batch, then wait for its readiness probes together.
                batches = [contexts[:1], contexts[1:]] if kind.leader_first else [contexts]
                instances: list[ManagedProcess] = []
                for batch in batches:
                    launched: list[tuple[ManagedProcess, ServiceLaunchContext]] = []
                    for ctx in batch:
                        proc = self._launch_service_instance(service, ctx, work_dir, len(placed))
                        started.append(proc)
                        launched.append((proc, ctx))
                        if registry is not None:
                            registry.add_process(proc)
                    self._wait_instances_ready(service, launched)
                    instances.extend(proc for proc, _ in launched)
                if service.terminal:
                    # The manual loop in BenchmarkStageMixin ends the job when these exit.
                    self.terminal_processes.setdefault(service.name, []).extend(instances)
                kind.wait_fleet_ready(service, self.runtime, instances)
                logger.info("Service %s ready: %d instance(s) on %d node(s)", service.name, len(placed), len(nodes))
        except BaseException:
            # Belt and braces: the registry already tracks these, but terminate
            # here too so a failure inside this stage never depends on the caller.
            for proc in started:
                # Its exit is this failure's consequence, not a cause.
                if registry is None or not registry.set_critical(proc.name, False):
                    proc.critical = False
                proc.terminate()
            raise
        return started
