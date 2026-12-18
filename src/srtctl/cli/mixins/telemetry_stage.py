# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Telemetry stage mixin for SweepOrchestrator."""

from __future__ import annotations

import logging
import os
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from srtctl.contract.failures import Cause, FailureCode, SrtFailure
from srtctl.core.cpu_power_session import CpuPowerSessionSettings as CpuPowerHostSessionSettings
from srtctl.core.cpu_power_session import CpuPowerTelemetrySession
from srtctl.core.git_state import head_commit
from srtctl.core.log_spool import live_path
from srtctl.core.power.contract import Reason
from srtctl.core.power.cpu_session import CpuPowerCollector, CpuPowerSessionSettings
from srtctl.core.power.device_order import (
    GPU_INDEX_ORDER_SCRIPTS,
    GPU_INDEX_ORDER_STEP_PREFIX,
    GPU_INDEX_ORDER_TIMEOUT_SECONDS,
    GpuIndexOrder,
    parse_order_probe,
)
from srtctl.core.power.identity import WORKER_PROBE_SCRIPTS, WorkerGpuIdentity, WorkerIdentityProof, parse_node_probe
from srtctl.core.power.manifest import ExpectedWindow
from srtctl.core.power.mapping import (
    DCGM_EXPORTER_COMMAND_TEMPLATE,
    GPU_INDEX_ORDER_RUNTIME,
    TACHOMETER_SCRAPE,
    GpuIndexOrderName,
)
from srtctl.core.power.session import PowerSessionSettings, PowerTelemetrySession
from srtctl.core.power.topology import (
    DeviceAssignment,
    build_expected_devices,
    build_pool_expected_devices,
    order_dependent_nodes,
)
from srtctl.core.processes import ManagedProcess, ProcessRegistry, list_step_ids
from srtctl.core.schema import TelemetryExporterConfig
from srtctl.core.slurm import start_srun_process
from srtctl.core.status import log_stream_interval, tachometer_outbox
from srtctl.core.telemetry import (
    TACHOMETER_STORAGE_PARENT,
    ServiceMetricsTarget,
    WorkerMetricsTarget,
    generate_tachometer_config,
    sidecar_worker_metrics_targets,
)

if TYPE_CHECKING:
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.schema import SrtConfig
    from srtctl.core.topology import Process

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NodeProbe:
    """One bare-host probe step on one node, and the step log its answer lands in."""

    hostname: str
    step_name: str
    command: list[str]
    log_path: Path


class NodeProbesStopped(Exception):
    """The job began shutting down while bare-host probes were running."""


# How often a probe wait looks at the job's stop_event.
PROBE_STOP_POLL_SECONDS = 0.5


def _wait_for_probe(popen: Any, deadline: float, stop_event: threading.Event | None) -> int | None:
    """The probe's exit code, or None once ``deadline`` passes; ``NodeProbesStopped`` if the job stops first."""
    while True:
        if stop_event is not None and stop_event.is_set():
            raise NodeProbesStopped
        remaining = deadline - time.monotonic()
        try:
            return popen.wait(timeout=max(0.0, min(remaining, PROBE_STOP_POLL_SECONDS)))
        except subprocess.TimeoutExpired:
            if remaining <= PROBE_STOP_POLL_SECONDS:
                return None


# Time tachometer gets after SIGTERM to compact its in-memory arrow rows to parquet.
TACHOMETER_STEP_NAME = "tachometer"

# Lowest DCGM sampling interval measured at parity with no telemetry on GB300
# decode (A/F chain); 100ms measured ~2% ITL p50 overhead. Sampling faster than
# this is allowed but warned about at launch.
DCGM_PROVEN_SAFE_INTERVAL_MS = 1000


def resolve_exporter_command(exporter_config: TelemetryExporterConfig, default_template: str) -> str:
    """The exact command string an exporter is launched with.

    Single source of truth so the manifest records what actually ran rather
    than the default, which would be false provenance under a custom command.
    """
    if exporter_config.command is None:
        return default_template.format(port=exporter_config.port)
    if "{port}" in exporter_config.command:
        return exporter_config.command.format(port=exporter_config.port)
    return exporter_config.command


def read_producer_commit() -> str | None:
    """The srt-slurm commit that produced the artifact, when available."""
    located = head_commit(Path(__file__).resolve())
    if located is None:
        return None
    root, commit = located
    # An installed copy nested inside an unrelated git tree must not stamp that repo's HEAD.
    if not (root / "src" / "srtctl").is_dir():
        return None
    return commit


class TelemetryStageMixin:
    """Mixin for telemetry startup stage."""

    config: SrtConfig
    runtime: RuntimeContext

    @property
    def backend_processes(self) -> list[Process]:
        """Backend worker processes."""
        raise NotImplementedError

    def _telemetry_nodes(self) -> list[str]:
        """Every node whose power is worth sampling: engine workers and service pools.

        The engine nodes come from the backend processes; the pool nodes from the
        allocation's carve (``runtime.nodes.compute``, which lists engine nodes first and
        then each pool). A services-only job has no backend processes at all, and
        sampling nothing there used to make every telemetry leg report itself failed.
        """
        nodes = {process.node for process in self.backend_processes}
        runtime_nodes = getattr(self.runtime, "nodes", None)
        if runtime_nodes is not None:
            nodes.update(getattr(runtime_nodes, "compute", ()))
        return sorted(nodes)

    def _compute_frontend_topology(self) -> Any:
        """Frontend topology helper provided by FrontendStageMixin."""
        raise NotImplementedError

    def _start_exporter_container(
        self,
        *,
        exporter_config: TelemetryExporterConfig,
        name: str,
        nodelist: list[str],
        log_file: Path,
        default_command_template: str,
        use_bash_wrapper: bool = True,
        critical: bool = True,
        on_started: Callable[[ManagedProcess], None] | None = None,
    ) -> list[ManagedProcess]:
        """Start one exporter container across the requested nodes.

        Under SLURM heterogeneous jobs the nodelist may span both het
        components (prefill on group 0, decode on group 1). A single srun
        cannot target multiple het components, so we split the launch into
        one srun per group when needed.

        ``on_started`` runs immediately after each group's process is created,
        so a caller can take ownership before the next group is launched and a
        partial launch stays reachable by the outer cleanup path.
        """
        cmd_str = resolve_exporter_command(exporter_config, default_command_template)

        if self.runtime.nodes.het:
            groups: dict[int, list[str]] = {}
            for node in nodelist:
                g = self.runtime.nodes.het_group_for(node)
                if g is None:
                    raise RuntimeError(f"node {node!r} not in any het component")
                groups.setdefault(g, []).append(node)
            chunks = sorted(groups.items())
        else:
            chunks = [(-1, nodelist)]  # sentinel: no --het-group

        # Host-native exporters (``binary`` set) run straight on the node: no
        # container image, no mounts -- the command already carries host paths.
        host_native = bool(exporter_config.binary)
        managed: list[ManagedProcess] = []
        for group_id, nodes in chunks:
            het_group = group_id if group_id >= 0 else None
            chunk_log = log_file if len(chunks) == 1 else log_file.with_suffix(f".g{group_id}.out")
            proc = start_srun_process(
                command=shlex.split(cmd_str),
                nodes=len(nodes),
                ntasks=len(nodes),
                nodelist=nodes,
                output=str(chunk_log),
                container_image=None if host_native else exporter_config.container_image,
                reuse_container=self.runtime.reuse_container,
                container_prepare_timeout_seconds=self.runtime.container_prepare_timeout_seconds,
                container_mounts=None if host_native else self.runtime.container_mounts,
                srun_options=self.runtime.srun_options,
                het_group=het_group,
                use_bash_wrapper=use_bash_wrapper,
            )
            chunk_name = name if len(chunks) == 1 else f"{name}_g{group_id}"
            process = ManagedProcess(
                name=chunk_name,
                popen=proc,
                log_file=chunk_log,
                node=",".join(nodes),
                critical=critical,
            )
            if on_started is not None:
                on_started(process)
            managed.append(process)
        return managed

    def start_power_telemetry(self, registry: ProcessRegistry) -> PowerTelemetrySession | None:
        """Start GPU power telemetry when it is enabled.

        The exporter block's ``gpu_labels`` and ``gpu_metrics`` (DCGM when unset) tell the
        collector which metric and labels to read; nothing here depends on the
        GPU vendor.

        Every provider-originated startup failure becomes session state once the
        session exists, so the orchestrator can still finalize artifacts and
        decide the exit code after the benchmark stage.
        """
        telemetry = self.config.telemetry
        if not telemetry.enabled:
            return None

        exporter_config = telemetry.dcgm_exporter
        if exporter_config is None:
            return None

        mapping = exporter_config.power_mapping
        worker_nodes = self._telemetry_nodes()
        power_dir = self.runtime.log_dir / telemetry.storage_subdir
        command = resolve_exporter_command(exporter_config, DCGM_EXPORTER_COMMAND_TEMPLATE)
        gpu_index_order = self._session_gpu_index_order(mapping.gpu_index_order)
        # Nodes the order read are keyed by exporter index; failed ones keep their ordinals.
        engine_devices = build_expected_devices(
            self.backend_processes, None if gpu_index_order is None else gpu_index_order.exporter_index_by_ordinal
        )

        session = PowerTelemetrySession(
            settings=PowerSessionSettings(
                power_dir=power_dir,
                log_dir=self.runtime.log_dir,
                job_id=self.runtime.job_id,
                run_name=self.runtime.run_name,
                sample_interval_seconds=telemetry.collect_interval_ms / 1000.0,
                startup_timeout_seconds=telemetry.startup_timeout_seconds,
                request_timeout_seconds=telemetry.request_timeout_seconds,
                collector_join_timeout_seconds=telemetry.resolved_collector_join_timeout_seconds,
                required=telemetry.required,
                exporter_port=exporter_config.port,
                exporter_image=exporter_config.container_image,
                exporter_command=command,
                network_interface=self.runtime.network_interface,
                producer_git_commit=read_producer_commit(),
                mapping=mapping,
            ),
            expected_devices=[
                *engine_devices,
                *build_pool_expected_devices(self.runtime.nodes.pools, self.runtime.gpus_per_node),
            ],
            expected_windows=[
                ExpectedWindow(benchmark_type=self.config.benchmark.type, concurrency=concurrency)
                for concurrency in self.config.benchmark.get_concurrency_list()
            ],
            nodes=worker_nodes,
            gpu_index_order=gpu_index_order,
        )
        # NOTE: stored before initialize() so a raise mid-startup still leaves a finalizable session.
        self._power_session = session
        self._power_telemetry_ready = False
        session.record_clock_sync_failures(getattr(self, "_clock_sync_failures", ()))
        session.initialize()
        logger.info("Starting GPU power telemetry (%s, artifacts under %s)", mapping.power_metric, power_dir)

        def own(process: ManagedProcess) -> None:
            registry.add_process(process)
            session.add_exporter(process)

        try:
            self._start_exporter_container(
                exporter_config=exporter_config,
                name="telemetry_dcgm_exporter",
                nodelist=worker_nodes,
                log_file=self.runtime.log_dir / "telemetry_dcgm_exporter.out",
                default_command_template=DCGM_EXPORTER_COMMAND_TEMPLATE,
                use_bash_wrapper=False,  # distroless exporter images have no shell
                critical=False,  # an exit is telemetry invalidity, not a sweep-critical failure
                on_started=own,
            )
        except Exception:
            logger.exception("GPU power exporter launch failed")
            session.record_reason(Reason.EXPORTER_LAUNCH_FAILED)
            return session

        if session.start_and_wait_for_readiness():
            self._power_telemetry_ready = True
        else:
            logger.warning("Power collector did not reach readiness within %.1fs", telemetry.startup_timeout_seconds)
        return session

    def gpu_index_order_to_read(self) -> GpuIndexOrderName | None:
        """The exporter's GPU index order when the preflight must read it: power telemetry on, order not runtime."""
        telemetry = self.config.telemetry
        exporter = telemetry.dcgm_exporter
        if not telemetry.enabled or exporter is None or os.environ.get("EVAL_ONLY", "false").lower() == "true":
            return None
        order = exporter.power_mapping.gpu_index_order
        return None if order == GPU_INDEX_ORDER_RUNTIME else order

    def check_gpu_index_order(self, registry: ProcessRegistry, stop_event: threading.Event | None = None) -> None:
        """Preflight: read where each planned GPU sits in the exporter, on every node whose plan depends on it.

        Only the static plan is needed, so this runs before any server starts.
        Every probed node's order and every node's error are kept. Under
        ``telemetry.required`` any error aborts the job here, naming every
        failed node. Otherwise the record goes to ``_gpu_index_order``: the
        exporter still runs, so GPU samples and Tachometer are unaffected, and
        the power manifest records ``gpu_index_order_unknown``, which blocks
        publication.
        """
        self._gpu_index_order: GpuIndexOrder | None = None
        order = self.gpu_index_order_to_read()
        if order is None:
            return
        nodes = order_dependent_nodes(self.backend_processes, self.runtime.gpus_per_node)
        if not nodes:
            logger.info("gpu_index_order: every engine node is filled by one worker; %s order changes nothing", order)
            self._gpu_index_order = GpuIndexOrder(order=order)
            return
        logger.info("gpu_index_order: reading the %s order on %s", order, ", ".join(nodes))
        script = GPU_INDEX_ORDER_SCRIPTS[order]
        try:
            outputs, errors = self.run_node_probes(
                registry,
                [
                    NodeProbe(
                        hostname=node,
                        step_name=f"{GPU_INDEX_ORDER_STEP_PREFIX}{node}",
                        command=["python3", "-c", script],
                        # Beside clock_sync_<node>.out: an interrupted preflight leaves no manifest-less power dir.
                        log_path=self.runtime.log_dir / f"{GPU_INDEX_ORDER_STEP_PREFIX}{node}.out",
                    )
                    for node in nodes
                ],
                what="GPU index order probe",
                timeout_seconds=GPU_INDEX_ORDER_TIMEOUT_SECONDS,
                stop_event=stop_event,
            )
        except NodeProbesStopped:
            logger.warning("gpu_index_order: the job is stopping; the %s order was not read", order)
            self._gpu_index_order = GpuIndexOrder(
                order=order, errors=dict.fromkeys(nodes, "stopped before it was read")
            )
            return

        read = {}
        for node, output in outputs.items():
            try:
                gpus = parse_order_probe(output)
                # Every ordinal planned on the node must exist there.
                build_expected_devices(
                    [process for process in self.backend_processes if process.node == node],
                    {node: tuple(gpu.exporter_index for gpu in gpus)},
                )
            except ValueError as error:
                errors[node] = str(error)
                continue
            read[node] = gpus
        result = GpuIndexOrder(order=order, nodes=read, errors=errors)
        if errors:
            message = "gpu_index_order: " + "; ".join(f"{node}: {error}" for node, error in sorted(errors.items()))
            if self.config.telemetry.required:
                raise SrtFailure(
                    FailureCode.TELEMETRY_REQUIRED_FAILED, message, cause=Cause(producer="gpu_index_order")
                )
            logger.warning("%s (telemetry.required is false; continuing, GPU power will be unpublishable)", message)
        if read:
            logger.info("gpu_index_order: exporter index of each device ordinal %s", result.exporter_index_by_ordinal)
        self._gpu_index_order = result

    def _session_gpu_index_order(self, order: GpuIndexOrderName) -> GpuIndexOrder | None:
        """The preflight's record for a non-runtime order; every order-dependent node failed if it never ran."""
        if order == GPU_INDEX_ORDER_RUNTIME:
            return None
        recorded = getattr(self, "_gpu_index_order", None)
        if recorded is not None and recorded.order == order:
            return recorded
        nodes = order_dependent_nodes(self.backend_processes, self.runtime.gpus_per_node)
        return GpuIndexOrder(order=order, errors=dict.fromkeys(nodes, "the preflight did not read the GPU index order"))

    def run_node_probes(
        self,
        registry: ProcessRegistry,
        probes: list[NodeProbe],
        *,
        what: str,
        timeout_seconds: float,
        stop_event: threading.Event | None = None,
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Run bare-host probe steps together: each node's step log, and why any node has none.

        Every node lands in exactly one of the two maps. The steps share one
        ``timeout_seconds`` deadline; a step still running then is terminated
        and reported as timed out, and one failed step does not stop the
        others. ``stop_event`` (the job is shutting down) and any unwind
        terminate every step still running; the former raises
        ``NodeProbesStopped``.
        """
        started: list[tuple[NodeProbe, ManagedProcess]] = []
        try:
            for probe in probes:
                probe.log_path.parent.mkdir(parents=True, exist_ok=True)
                child = start_srun_process(
                    command=probe.command,
                    nodelist=[probe.hostname],
                    output=str(probe.log_path),
                    container_image=None,
                    het_group=self.runtime.nodes.het_group_for(probe.hostname),
                    srun_options=self.runtime.srun_options,
                    use_bash_wrapper=False,
                    step_name=probe.step_name,
                )
                managed = ManagedProcess(
                    name=probe.step_name,
                    popen=child,
                    node=probe.hostname,
                    log_file=probe.log_path,
                    step_name=probe.step_name,
                    critical=False,
                )
                registry.add_process(managed)
                started.append((probe, managed))

            deadline = time.monotonic() + timeout_seconds
            outputs: dict[str, str] = {}
            errors: dict[str, str] = {}
            for probe, managed in started:
                exit_code = _wait_for_probe(managed.popen, deadline, stop_event)
                if exit_code is None:
                    managed.terminate(timeout=5)
                    errors[probe.hostname] = f"{what} timed out after {timeout_seconds:g}s"
                elif exit_code != 0:
                    errors[probe.hostname] = f"{what} exited {exit_code}"
                else:
                    outputs[probe.hostname] = live_path(probe.log_path).read_text()
            return outputs, errors
        except BaseException:
            for _, managed in started:
                if managed.is_running:
                    managed.terminate(timeout=5)
            raise

    def capture_power_worker_identity(
        self, registry: ProcessRegistry, stop_event: threading.Event | None = None
    ) -> None:
        """Record which GPU UUIDs each worker step holds, once the server is healthy.

        Any failure is recorded instead of raised: the run still publishes on a
        fully used node, and idle GPUs on a worker node stay ``unexpected_device``
        (see ``validate_devices``).
        """
        session = getattr(self, "_power_session", None)
        if session is None:
            return
        captured_at = time.time()
        if not self.backend_processes:
            session.record_worker_identity(
                WorkerIdentityProof(captured_at_unix=captured_at, error="no engine workers to probe")
            )
            return
        exporter = self.config.telemetry.dcgm_exporter
        kind = None if exporter is None else exporter.kind
        script = None if kind is None else WORKER_PROBE_SCRIPTS.get(kind)
        if script is None:
            session.record_worker_identity(
                WorkerIdentityProof(captured_at_unix=captured_at, error=f"no worker GPU probe for exporter kind {kind}")
            )
            return
        try:
            workers = self.probe_worker_gpus(registry, session.power_dir, script, stop_event=stop_event)
        except Exception as error:
            logger.exception("Worker GPU identity could not be established")
            reason = str(error) or type(error).__name__
            session.record_worker_identity(WorkerIdentityProof(captured_at_unix=captured_at, error=reason))
            return
        session.record_worker_identity(WorkerIdentityProof(captured_at_unix=captured_at, workers=workers))

    def probe_worker_gpus(
        self,
        registry: ProcessRegistry,
        power_dir: Path,
        script: str,
        *,
        stop_event: threading.Event | None = None,
    ) -> tuple[WorkerGpuIdentity, ...]:
        """One bare-host probe per worker node, started together and joined back to the workers planned there."""
        workers = [process for process in registry.get_all_processes().values() if process.worker_assignments]
        if not workers:
            raise ValueError("no worker steps are registered")
        steps = list_step_ids(
            self.runtime.job_id, unique_names={worker.step_name for worker in workers if worker.step_name}
        )
        if steps is None:
            raise ValueError("worker step listing unavailable")
        by_host: dict[str, list[tuple[ManagedProcess, Process]]] = {}
        for managed in workers:
            if not managed.is_running or managed.step_name not in steps:
                raise ValueError(f"worker step {managed.name} is missing or stopped")
            for process in managed.worker_assignments:
                by_host.setdefault(process.node, []).append((managed, process))

        step_ids = {
            hostname: sorted({steps[managed.step_name or ""] for managed, _ in placements})
            for hostname, placements in sorted(by_host.items())
        }
        outputs, errors = self.run_node_probes(
            registry,
            [
                NodeProbe(
                    hostname=hostname,
                    step_name=f"power_worker_identity_{hostname}",
                    command=["python3", "-c", script, *ids],
                    log_path=power_dir / f"power_worker_identity_{hostname}.out",
                )
                for hostname, ids in step_ids.items()
            ],
            what="worker GPU probe",
            timeout_seconds=30 + 10 * max(len(ids) for ids in step_ids.values()),
            stop_event=stop_event,
        )
        if errors:
            raise ValueError("; ".join(f"{hostname}: {error}" for hostname, error in sorted(errors.items())))

        identities = []
        for hostname in step_ids:
            held = parse_node_probe(outputs[hostname])
            for managed, process in by_host[hostname]:
                step_id = steps[managed.step_name or ""]
                identities.append(
                    WorkerGpuIdentity(
                        hostname=hostname,
                        assignment=DeviceAssignment.from_process(process),
                        step_name=managed.step_name or "",
                        step_id=step_id,
                        gpu_uuids=held[step_id],
                    )
                )
        return tuple(identities)

    def start_cpu_power_telemetry(self, registry: ProcessRegistry) -> CpuPowerCollector | None:
        """Launch cpu-power-exporter on each worker node and start the head-node collector.

        Independent, best-effort leg: absent config is a no-op, and any launch
        failure is absorbed here rather than raised, since CPU power must
        never affect the benchmark or the job's exit code.
        """
        telemetry = self.config.telemetry
        if not telemetry.enabled or telemetry.cpu_power_exporter is None:
            return None

        worker_nodes = self._telemetry_nodes()
        collector = CpuPowerCollector(
            settings=CpuPowerSessionSettings(
                power_dir=self.runtime.log_dir / telemetry.storage_subdir / "cpu",
                sample_interval_seconds=telemetry.collect_interval_ms / 1000.0,
                request_timeout_seconds=telemetry.request_timeout_seconds,
                collector_join_timeout_seconds=telemetry.resolved_collector_join_timeout_seconds,
                exporter_port=telemetry.cpu_power_exporter.port,
                network_interface=self.runtime.network_interface,
                producer_git_commit=read_producer_commit(),
            ),
            nodes=worker_nodes,
        )
        self._cpu_power_collector = collector

        port = telemetry.cpu_power_exporter.port
        source = telemetry.cpu_power_exporter.source
        resolved = self._resolve_bundled_binary("cpu-power-exporter")
        if Path(resolved).is_file() and os.access(resolved, os.X_OK):
            exporter_command = [resolved, "--port", str(port), "--source", source]
            logger.info("CPU power exporter: using Rust binary %s", resolved)
        else:
            exporter_command = ["python3", "-m", "srtctl.core.cpu_power_exporter", "--port", str(port)]
            logger.info("CPU power exporter: Rust binary not found, falling back to Python exporter")
            if source != "auto":
                logger.warning(
                    "telemetry.cpu_power_exporter.source=%r requested, but the Python fallback exporter is "
                    "ACPI-only and has no --source flag; this request cannot be honored",
                    source,
                )

        try:
            if self.runtime.nodes.het:
                groups: dict[int, list[str]] = {}
                for node in worker_nodes:
                    group_id = self.runtime.nodes.het_group_for(node)
                    if group_id is None:
                        raise RuntimeError(f"node {node!r} not in any het component")
                    groups.setdefault(group_id, []).append(node)
                chunks = sorted(groups.items())
            else:
                chunks = [(-1, worker_nodes)]

            for group_id, nodes in chunks:
                suffix = "" if len(chunks) == 1 else f".g{group_id}"
                log_file = self.runtime.log_dir / f"telemetry_cpu_power_exporter{suffix}.%N.out"
                proc = start_srun_process(
                    command=exporter_command,
                    nodes=len(nodes),
                    ntasks=len(nodes),
                    nodelist=nodes,
                    output=str(log_file),
                    srun_options=self.runtime.srun_options,
                    het_group=group_id if group_id >= 0 else None,
                    use_bash_wrapper=False,  # bare host, no container
                )
                name = (
                    "telemetry_cpu_power_exporter" if len(chunks) == 1 else f"telemetry_cpu_power_exporter_g{group_id}"
                )
                process = ManagedProcess(
                    name=name,
                    popen=proc,
                    log_file=log_file,
                    node=",".join(nodes),
                    critical=False,
                )
                registry.add_process(process)
                collector.add_exporter(process)
        except Exception:
            logger.exception("CPU power exporter launch failed")
            return collector

        collector.start()
        logger.info("CPU power telemetry started (artifacts under %s)", collector.samples_path.parent)
        return collector

    def start_cpu_power_host_telemetry(self, registry: ProcessRegistry) -> CpuPowerTelemetrySession | None:
        """Start one host-side CPU power collector per allocated worker node.

        This is the ``telemetry.cpu_power`` leg: ``srtctl.core.cpu_power`` runs
        on the bare host of every backend node, reads ACPI/DCGM directly, and
        writes its own per-node CSV. Independent of the ``cpu_power_exporter``
        scraper leg started by :meth:`start_cpu_power_telemetry`.
        """
        telemetry = self.config.telemetry
        cpu_power = telemetry.cpu_power
        if not telemetry.enabled or cpu_power.enabled is not True:
            return None

        worker_nodes = self._telemetry_nodes()
        cpu_dir = self.runtime.log_dir / cpu_power.storage_subdir
        session = CpuPowerTelemetrySession(
            CpuPowerHostSessionSettings(
                cpu_dir=cpu_dir,
                job_id=self.runtime.job_id,
                run_name=self.runtime.run_name,
                nodes=tuple(worker_nodes),
                source=cpu_power.source,
                sample_interval_seconds=cpu_power.sample_interval_seconds,
                startup_timeout_seconds=cpu_power.startup_timeout_seconds,
                required=cpu_power.required,
                producer_git_commit=read_producer_commit(),
            )
        )
        self._cpu_power_host_session = session
        self._cpu_power_host_ready = False
        session.initialize()

        if self.runtime.nodes.het:
            groups: dict[int, list[str]] = {}
            for node in worker_nodes:
                group_id = self.runtime.nodes.het_group_for(node)
                if group_id is None:
                    raise RuntimeError(f"node {node!r} not in any het component")
                groups.setdefault(group_id, []).append(node)
            chunks = sorted(groups.items())
        else:
            chunks = [(-1, worker_nodes)]

        command = [
            sys.executable,
            "-m",
            "srtctl.core.cpu_power",
            "--output-dir",
            str(session.samples_dir),
            "--ready-dir",
            str(session.ready_dir),
            "--source",
            cpu_power.source,
            "--interval-seconds",
            str(cpu_power.sample_interval_seconds),
        ]
        try:
            for group_id, nodes in chunks:
                suffix = "" if len(chunks) == 1 else f".g{group_id}"
                log_file = self.runtime.log_dir / f"telemetry_cpu_power{suffix}.%N.out"
                proc = start_srun_process(
                    command=command,
                    nodes=len(nodes),
                    ntasks=len(nodes),
                    nodelist=nodes,
                    output=str(log_file),
                    srun_options=self.runtime.srun_options,
                    het_group=group_id if group_id >= 0 else None,
                    use_bash_wrapper=False,  # bare host, no container
                )
                process = ManagedProcess(
                    name="telemetry_cpu_power" if len(chunks) == 1 else f"telemetry_cpu_power_g{group_id}",
                    popen=proc,
                    log_file=log_file,
                    node=",".join(nodes),
                    critical=False,
                )
                registry.add_process(process)
                session.add_process(process)
        except Exception:
            logger.exception("CPU power collector launch failed")
            return session

        self._cpu_power_host_ready = session.wait_for_readiness()
        if not self._cpu_power_host_ready:
            logger.warning("CPU power collectors did not become ready on every worker node")
        else:
            logger.info("CPU power telemetry ready (artifacts under %s)", cpu_dir)
        return session

    def power_telemetry_blocks_benchmark(self) -> bool:
        """Whether required-mode telemetry failed startup and must skip the workload.

        Running the formal benchmark without collection would burn the
        allocation producing a result no consumer may use. Best-effort mode
        keeps serving and leaves the gap auditable in the manifest.
        """
        session = getattr(self, "_power_session", None)
        if (
            session is not None
            and not getattr(self, "_power_telemetry_ready", False)
            and self.config.telemetry.required
        ):
            return True
        cpu_session = getattr(self, "_cpu_power_host_session", None)
        return (
            cpu_session is not None
            and not getattr(self, "_cpu_power_host_ready", False)
            and self.config.telemetry.cpu_power.required
        )

    def finalize_power_telemetry(self, exit_code: int, *, interrupted: bool = False) -> int:
        """Finalize the power session and fold required-mode invalidity into the exit code.

        Runs before ``ProcessRegistry.cleanup()`` so the writer is closed and
        the manifest is durable while the exporters are still owned. Expected
        measurement invalidity follows required/best-effort policy. An
        unexpected finalizer exception is an operational failure: it is logged,
        forces a nonzero exit, and still allows process cleanup to continue.
        """
        session = getattr(self, "_power_session", None)
        if session is None:
            return exit_code

        reaped = getattr(self, "benchmark_child_reaped", None)
        allows_window_mutation = getattr(self, "benchmark_child_allows_window_mutation", None)
        if reaped is False:
            session.record_reason(Reason.BENCHMARK_CHILD_REAP_TIMEOUT)

        try:
            outcome = session.stop_and_finalize(
                interrupted=interrupted,
                allow_window_mutation=allows_window_mutation is True,
            )
        except Exception:
            logger.exception("Power telemetry finalization failed")
            return 1

        logger.info(
            "Power telemetry: status=%s publication_valid=%s reasons=%s",
            outcome.status,
            outcome.publication_valid,
            ",".join(outcome.reason_codes) or "none",
        )
        if outcome.exit_nonzero and exit_code == 0:
            logger.error("telemetry.required is set and power artifacts are not publishable")
            return 1
        return exit_code

    def finalize_cpu_power_telemetry(self, exit_code: int, *, interrupted: bool = False) -> int:
        """Stop the head-node collector and write its manifest.

        CPU power is fully best-effort: unlike DCGM power, it never mutates
        ``exit_code``. ``interrupted`` is accepted for symmetry with
        ``finalize_power_telemetry`` (the caller invokes both the same way)
        but the collector's teardown does not currently branch on it.
        """
        collector = getattr(self, "_cpu_power_collector", None)
        if collector is None:
            return exit_code
        try:
            collector.stop_and_finalize()
        except Exception:
            logger.exception("CPU power telemetry finalization failed")
        return exit_code

    def finalize_cpu_power_host_telemetry(self, exit_code: int, *, interrupted: bool = False) -> int:
        """Stop host collectors, aggregate node CSVs, and apply required-mode policy."""
        session = getattr(self, "_cpu_power_host_session", None)
        if session is None:
            return exit_code
        try:
            outcome = session.stop_and_finalize(interrupted=interrupted)
        except Exception:
            logger.exception("CPU power telemetry finalization failed")
            return 1
        logger.info(
            "CPU power telemetry: status=%s publication_valid=%s reasons=%s",
            outcome.status,
            outcome.publication_valid,
            ",".join(outcome.reason_codes) or "none",
        )
        if outcome.exit_nonzero and exit_code == 0:
            logger.error("telemetry.cpu_power.required is set and CPU power artifacts are not publishable")
            return 1
        return exit_code

    def _resolve_bundled_binary(self, name: str) -> str:
        """Resolve a bare binary name against the checkout's ``bin/``.

        ``make setup`` installs the released binaries to ``<srtctl_root>/bin/``
        — the same place ``validate_setup`` checks. Falling back to the bare name keeps ``$PATH`` working for ad-hoc
        installs inside the srun step.
        """
        candidates = []
        source_dir = os.environ.get("SRTCTL_SOURCE_DIR")
        if source_dir:
            candidates.append(Path(source_dir) / "bin" / name)
        candidates.append(Path(__file__).resolve().parents[4] / "bin" / name)
        for candidate in candidates:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
        return name

    def _resolve_tachometer_binary(self, binary_path: str) -> str:
        """Resolve the default bare binary name against the checkout's bin/.

        An explicit ``binary_path`` is always respected verbatim.
        """
        if binary_path != "tachometer-scraper":
            return binary_path
        return self._resolve_bundled_binary(binary_path)

    def _frontend_metrics_port(self) -> int | None:
        """Port of a frontend Prometheus listener separate from the routing port, if the frontend runs one."""
        from srtctl.frontends import FRONTEND_NONE, get_frontend

        if self.config.frontend.type == FRONTEND_NONE:
            return None
        return get_frontend(self.config.frontend.type).frontend_metrics_port(self.config.frontend.args)

    def _worker_metrics_paths(self) -> dict[str, str | None]:
        """Per worker mode, the path its workers serve Prometheus metrics at; empty for a services-only job."""
        from srtctl.frontends import FRONTEND_NONE, get_frontend

        if self.config.frontend.type == FRONTEND_NONE:
            return {}
        frontend = get_frontend(self.config.frontend.type)
        return {mode: frontend.worker_metrics_path(self.config.backend, mode) for mode in ("prefill", "decode", "agg")}

    def _worker_metrics_targets(self) -> list[WorkerMetricsTarget] | None:
        """A Dynamo sidecar job's worker targets (runtime and native engine); None lets the frontend answer per rank."""
        from srtctl.frontends import FRONTEND_NONE, get_frontend

        if not self.config.dynamo.sidecar or self.config.frontend.type == FRONTEND_NONE:
            return None
        frontend = get_frontend(self.config.frontend.type)
        return sidecar_worker_metrics_targets(self.backend_processes, self.config.backend, frontend)

    def tachometer_config_text(self) -> str:
        """The Tachometer scraper config this job writes to ``tachometer_config.toml``."""
        return generate_tachometer_config(
            processes=self.backend_processes,
            frontend_topology=self._compute_frontend_topology(),
            runtime=self.runtime,
            tachometer=self.config.observability.tachometer,
            frontend_type=self.config.frontend.type,
            frontend_metrics_port=self._frontend_metrics_port(),
            worker_metrics_paths=self._worker_metrics_paths(),
            worker_targets=self._worker_metrics_targets(),
            service_targets=[*self._service_metrics_targets(), *self._power_exporter_targets()],
        )

    def _service_metrics_targets(self) -> list[ServiceMetricsTarget]:
        """One tachometer target per node for every service that serves metrics.

        The service's ``metrics`` block, or its kind's default (the exporters),
        names the port and path; ``service_nodes`` (ServiceStageMixin) resolves
        the nodes, pools included. External services launch nothing here.
        """
        from srtctl.services.implicit import effective_services
        from srtctl.services.registry import get_service_kind

        service_nodes = getattr(self, "service_nodes", None)
        if service_nodes is None:
            return []
        targets: list[ServiceMetricsTarget] = []
        for entry in effective_services(self.config):
            service = entry.service
            if not service.enabled or service.external:
                continue
            kind = get_service_kind(service.type)
            endpoints = kind.metrics(service)
            if not endpoints:
                continue
            all_nodes = service_nodes(service)
            metrics_filter, endpoint_prefix, gpu_metadata = kind.metrics_scrape(service)
            for endpoint in endpoints:
                nodes = all_nodes[:1] if endpoint.nodes == "first" else all_nodes
                for node in nodes:
                    targets.append(
                        ServiceMetricsTarget(
                            service=service.name,
                            node=node,
                            url=f"http://{node}:{endpoint.port}{endpoint.path}",
                            filter=metrics_filter,
                            endpoint=endpoint.name or endpoint_prefix,
                            gpu_metadata=gpu_metadata,
                        )
                    )
        return targets

    def _power_exporter_targets(self) -> list[ServiceMetricsTarget]:
        """Tachometer targets for the exporter power telemetry runs itself (no implied dcgm-exporter service).

        The exporter's power mapping says how tachometer should filter the body;
        DCGM keeps the ``dcgm`` filter and per-GPU worker labels, other exporters pass through.
        """
        power = self.config.telemetry
        if not (power.enabled and power.dcgm_exporter is not None):
            return []
        scrape = TACHOMETER_SCRAPE[power.dcgm_exporter.kind]
        nodes = sorted({process.node for process in self.backend_processes})
        return [
            ServiceMetricsTarget(
                service="dcgm-exporter",
                node=node,
                url=f"http://{node}:{power.dcgm_exporter.port}/metrics",
                filter=scrape.filter,
                endpoint=scrape.endpoint,
                gpu_metadata=scrape.gpu_metadata,
            )
            for node in nodes
        ]

    def start_tachometer(self) -> list[ManagedProcess]:
        """Start Tachometer collection unless explicitly disabled."""
        observability = self.config.observability
        tachometer = observability.tachometer
        if not observability.tachometer_enabled:
            logger.info("Tachometer disabled")
            return []

        logger.info("Starting Tachometer")

        power_telemetry = self.config.telemetry
        config_path = self.runtime.log_dir / "tachometer_config.toml"
        config_path.write_text(self.tachometer_config_text())

        tachometer_dir = self.runtime.log_dir / tachometer.storage_subdir
        # Create only the PARENT of the storage path: tachometer-scraper aborts if the
        # storage leaf already exists.
        (tachometer_dir / TACHOMETER_STORAGE_PARENT).mkdir(parents=True, exist_ok=True)
        local_dir = tachometer_dir / "local"
        local_dir.mkdir(parents=True, exist_ok=True)

        processes: list[ManagedProcess] = []
        # The DCGM and node exporters tachometer scrapes are services now (implied
        # by observability.tachometer, launched by ServiceStageMixin in the
        # after_frontend phase, shell-less and non-critical). Only the warning
        # about aggressive sampling stays here, next to the knob it is about.
        if (
            not power_telemetry.enabled
            and tachometer.resolved_dcgm_exporter is not None
            and tachometer.collect_interval_ms < DCGM_PROVEN_SAFE_INTERVAL_MS
        ):
            logger.warning(
                "observability.tachometer.collect_interval_ms=%d drives DCGM NVML "
                "sampling below the measured-safe %dms; 100ms sampling cost ~2%% "
                "decode ITL p50 on GB300. Proceeding as configured.",
                tachometer.collect_interval_ms,
                DCGM_PROVEN_SAFE_INTERVAL_MS,
            )

        cmd = [
            self._resolve_tachometer_binary(tachometer.binary_path),
            "--config",
            str(config_path),
            "--local-dir",
            str(local_dir),
        ]
        if tachometer.sync_interval_secs > 0:
            cmd.extend(["--sync-interval", str(tachometer.sync_interval_secs)])
        if log_stream_interval(self.config.reporting) is not None:
            # Seal a new immutable segment every save interval for the live streamer.
            cmd.extend(["--outbox-dir", str(tachometer_outbox(self.runtime.log_dir))])

        srun_export_env: dict[str, str] = {}
        if tachometer.compaction_threads > 0:
            srun_export_env["POLARS_MAX_THREADS"] = str(tachometer.compaction_threads)

        processes.append(
            ManagedProcess(
                name="tachometer",
                popen=start_srun_process(
                    command=cmd,
                    nodelist=[self.runtime.nodes.head],
                    output=str(self.runtime.log_dir / "tachometer.out"),
                    # Shell-less on purpose: the scraper compacts final.parquet
                    # on SIGTERM, and srun forwards signals to the task it
                    # launched. Under the bash wrapper the task is bash, which
                    # exits without signaling its child — the scraper then dies
                    # by step SIGKILL with the capture stranded in the arrow
                    # WAL (hecate job 487539). Env goes via --export instead.
                    use_bash_wrapper=False,
                    srun_export_env=srun_export_env,
                    srun_options=self.runtime.srun_options,
                    het_group=self.runtime.nodes.het_group_for(self.runtime.nodes.head),
                    step_name=TACHOMETER_STEP_NAME,
                ),
                log_file=self.runtime.log_dir / "tachometer.out",
                node=self.runtime.nodes.head,
                # Best-effort by contract: telemetry must never kill a
                # benchmark. A dead scraper costs the capture, not the run;
                # the loss is visible in tachometer.out and the sweep log.
                critical=False,
                # SIGTERM is what makes tachometer compact its arrow buffer into
                # parquet. It has to reach the task through Slurm (step_name ->
                # scancel --signal) and gets tachometer.shutdown_grace_secs to finish.
                terminate_timeout=tachometer.shutdown_grace_secs,
                step_name=TACHOMETER_STEP_NAME,
            )
        )
        logger.info("Tachometer started with artifacts under %s", tachometer_dir)
        return processes

    def stop_tachometer(self, processes: list[ManagedProcess]) -> None:
        """Stop Tachometer gracefully so the scraper compacts final.parquet.

        SIGTERM starts the scraper's flush + compact + upload path; anything
        harder loses everything since the last periodic sync. The signal goes
        through the Slurm step (``ManagedProcess.terminate`` with a
        ``step_name``): SIGTERM to the srun client itself would abort the step
        and SIGKILL the task. The scraper gets ``tachometer.shutdown_grace_secs``
        to finish compacting before the SIGKILL escalation. Already-exited
        processes are skipped, so the registry's later cleanup pass stays a
        no-op for these.
        """
        grace = self.config.observability.tachometer.shutdown_grace_secs
        for process in processes:
            if not process.is_running:
                continue
            timeout = grace if process.name == TACHOMETER_STEP_NAME else 10.0
            process.terminate(timeout=timeout)
            if process.exit_code in (None, -9):
                logger.warning(
                    "%s did not exit within %.0fs of SIGTERM and was killed; the capture may be partial",
                    process.name,
                    timeout,
                )
            else:
                logger.info("%s stopped gracefully", process.name)
