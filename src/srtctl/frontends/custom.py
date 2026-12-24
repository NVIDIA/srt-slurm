# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct frontend of ``engine.type: custom``: the recipe's own server owns the public endpoint."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from srtctl.core.health import ReadinessProbe, WorkerHealthResult, probe_http_ok, probe_openai_server
from srtctl.core.readiness import ReadinessWait, probe_command, probe_file, probe_log, probe_tcp
from srtctl.core.topology import worker_log_name
from srtctl.frontends.base import Frontend, agg_leader_nodes, register_frontend
from srtctl.ports import FRONTEND_PUBLIC_PORT

if TYPE_CHECKING:
    from srtctl.core.processes import ManagedProcess
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.schema import CustomReadinessConfig
    from srtctl.core.topology import Process

logger = logging.getLogger(__name__)


def _readiness(config: Any) -> CustomReadinessConfig:
    from srtctl.core.schema import CustomReadinessConfig

    return config.frontend.readiness or CustomReadinessConfig()


@register_frontend("custom")
class CustomFrontend(Frontend):
    """One aggregate worker, started by ``engine.command``, binds the public port.

    ``frontend.readiness`` picks the check that decides when it is ready.
    """

    required_backend: ClassVar[str | None] = "custom"
    accepts_readiness: ClassVar[bool] = True
    # The server is scraped as a worker, at engine.metrics_path; there is no router to scrape.
    metrics_path: ClassVar[str | None] = None

    @property
    def type(self) -> str:
        return "custom"

    def worker_api_port(self, mode: str) -> Literal["public", "allocated"]:
        return "public"

    def worker_metrics_port(self, process: Process, runtime: RuntimeContext) -> int | None:
        return runtime.frontend_port if process.is_leader else None

    def worker_endpoint_port(self, process: Process, config: Any, runtime: RuntimeContext) -> int | None:
        return runtime.frontend_port if process.is_leader else None

    def profiling_control_port(self, process: Process, config: Any, runtime: RuntimeContext) -> int | None:
        """srtctl knows no profiler routes on an arbitrary server."""
        return None

    def direct_endpoint_nodes(self, processes: list[Process]) -> list[str]:
        return agg_leader_nodes(processes)

    def worker_ready_port(self, process: Process) -> int:
        return FRONTEND_PUBLIC_PORT

    def before_workers(self, config: Any, runtime: RuntimeContext) -> None:
        """Remove the readiness file of an earlier attempt: a requeued job reuses its log directory."""
        marker = _readiness(config).file
        if marker is not None:
            (runtime.log_dir / marker).unlink(missing_ok=True)

    def readiness_probe(self, config: Any, runtime: RuntimeContext, processes: list[Process]) -> ReadinessProbe:
        leader = next(process for process in processes if process.is_leader)
        log_file = runtime.log_dir / worker_log_name(leader.node, leader.endpoint_mode, leader.endpoint_index)

        def probe(host: str, port: int, wait: ReadinessWait) -> WorkerHealthResult:
            return self._probe(host, port, config, log_file, wait)

        return probe

    def probe_ready(
        self, host: str, port: int, expected_prefill: int, expected_decode: int, config: Any
    ) -> WorkerHealthResult:
        """The recipe's probe without a run: ``log`` and ``file`` have nowhere to look and report not ready."""
        return self._probe(host, port, config, None, ReadinessWait(60.0))

    def _probe(
        self, host: str, port: int, config: Any, log_file: Path | None, wait: ReadinessWait
    ) -> WorkerHealthResult:
        readiness = _readiness(config)
        if readiness.http is not None:
            path = readiness.http
            result = wait.run(
                lambda: probe_http_ok(host, port, path, f"GET {path} returned 200", timeout=wait.budget(5.0))
            )
            return result or WorkerHealthResult(ready=False, message=f"GET {path} was abandoned: the wait is over")
        if readiness.command is not None:
            command = readiness.command
            ready, outcome = probe_command(
                ["bash", "-c", command] if isinstance(command, str) else command,
                {"SRT_FRONTEND_HOST": host, "SRT_FRONTEND_PORT": str(port)},
                wait,
                cwd=log_file.parent if log_file is not None else None,
            )
            return WorkerHealthResult(ready=ready, message=f"readiness command: {outcome}")
        if readiness.uses_openai:
            return probe_openai_server(
                host,
                port,
                wait,
                model=config.served_model_name,
                # A name derived from model.path is a guess; one the recipe sets must be right.
                require_listed=bool(config.backend.get_served_model_name("")),
                smoke_prompt=readiness.smoke_prompt,
            )
        if readiness.log is not None:
            ready = probe_log(log_file, readiness.log)
        elif readiness.file is not None:
            ready = probe_file(log_file, readiness.file)
        else:
            ready = probe_tcp(host, port, connect_timeout=wait.budget(1.0))
        return WorkerHealthResult(ready=ready, message=f"{'ready' if ready else 'waiting'}: {readiness.describe()}")

    def validate(self, config: Any) -> None:
        if config.frontend.enable_multiple_frontends:
            raise ValueError("frontend.type: custom starts no router; set frontend.enable_multiple_frontends: false")
        if config.topology.is_disaggregated:
            raise ValueError("frontend.type: custom supports one aggregate worker only, not a prefill/decode layout")
        if config.topology.num_agg != 1:
            raise ValueError(
                f"frontend.type: custom supports exactly one aggregate worker, got {config.topology.num_agg}; "
                "it owns the public port and nothing balances between replicas"
            )
        if config.topology.agg_nodes != 1 or config.topology.gpus_per_agg > config.resources.gpus_per_node:
            raise ValueError(
                "frontend.type: custom runs engine.command on one node; set roles.agg.nodes: 1 and a gpus count that fits"
            )
        if config.profiling.enabled and not config.profiling.is_nsys_time:
            raise ValueError(
                "frontend.type: custom supports only profiling.type: nsys-time; "
                "the other types need the engine's own profiler API"
            )

    def start_frontends(
        self,
        topology: Any,
        runtime: RuntimeContext,
        config: Any,
        backend: Any,
        backend_processes: list[Process],
        stop_event: threading.Event | None = None,
    ) -> list[ManagedProcess]:
        logger.info(
            "frontend.type=custom: no separate frontend process; engine.command owns port %d", topology.public_port
        )
        return []
