# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Any single-node inference server, started by a command the recipe supplies."""

from __future__ import annotations

import builtins
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from marshmallow import Schema, ValidationError
from marshmallow_dataclass import dataclass

from srtctl.backends.base import Backend, BoundRolesField, RoleSettings, WorkerMode
from srtctl.ports import DYN_SYSTEM_PORT_BASE, FRONTEND_PUBLIC_PORT

if TYPE_CHECKING:
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.schema import ProfilingConfig
    from srtctl.core.topology import Endpoint, NodePortAllocator, Process


@dataclass(frozen=True)
class CustomBackend(Backend):
    """Run ``command`` as the one aggregate worker of the job.

    srtctl does not interpret the command. It passes the run's values in ``SRT_*``
    environment variables, and the server must listen on ``$SRT_HOST:$SRT_PORT``.
    See ``docs/custom-engine.md``.
    """

    # Command that starts the server. A string runs under `bash -c`, so `$SRT_PORT` and the other variables expand;
    # a list is executed as is, without a shell, and expands nothing.
    command: str | list[str]
    # Engine type discriminator.
    type: Literal["custom"] = "custom"
    # Model name benchmark clients send, and `SRT_MODEL_NAME` in the worker. Unset uses the last component of `model.path`.
    served_model_name: str | None = None
    # Path on the server that serves Prometheus metrics, such as `/metrics`. Unset, the server is not scraped.
    metrics_path: str | None = None
    # Per-role arguments and environment, bound from the recipe's roles block at load time.
    roles: Mapping[str, RoleSettings] = field(default_factory=dict, metadata={"marshmallow_field": BoundRolesField()})

    required_frontend: ClassVar[str | None] = "custom"
    Schema: ClassVar[builtins.type[Schema]] = Schema

    def __post_init__(self) -> None:
        executable = self.command if isinstance(self.command, str) else next(iter(self.command), "")
        if not executable.strip():
            raise ValidationError("engine.command must not be empty")
        if self.served_model_name is not None and not self.served_model_name.strip():
            raise ValidationError("engine.served_model_name must not be empty")
        if self.metrics_path is not None and not self.metrics_path.startswith("/"):
            raise ValidationError(f"engine.metrics_path must start with '/'; got {self.metrics_path!r}")
        for role, settings in self.roles.items():
            if settings.args:
                raise ValidationError(
                    f"engine.type: custom runs engine.command verbatim; put flags in engine.command instead of "
                    f"roles.{role}.args"
                )

    def get_served_model_name(self, default: str) -> str:
        return self.served_model_name or default

    def get_metrics_path(self, mode: WorkerMode) -> str | None:
        return self.metrics_path

    def launch_settings(self) -> dict[str, str]:
        command = self.command if isinstance(self.command, str) else shlex.join(self.command)
        return {
            "command": command.strip(),
            "served_model_name": self.served_model_name or "unset (last component of model.path)",
            "metrics_path": self.metrics_path or "none (server not scraped)",
        }

    def get_launch_environment(self, process: Process, runtime: RuntimeContext, config: Any) -> dict[str, str]:
        return self._launch_environment(
            config,
            process.endpoint_mode,
            public_port=str(runtime.frontend_port),
            allocated_port=str(process.http_port),
            model_arg=runtime.worker_model_arg,
            log_dir=str(runtime.container_log_dir),
            gpus=process.cuda_visible_devices,
        )

    def preview_launch_environment(self, config: Any, model_arg: str) -> dict[str, str]:
        from srtctl.core.power.contract import CONTAINER_LOG_DIR

        return self._launch_environment(
            config,
            "agg",
            public_port=str(FRONTEND_PUBLIC_PORT),
            allocated_port="<allocated port>",
            model_arg=model_arg,
            log_dir=CONTAINER_LOG_DIR,
            gpus="<assigned GPUs>",
        )

    @staticmethod
    def _launch_environment(
        config: Any,
        mode: WorkerMode,
        *,
        public_port: str,
        allocated_port: str,
        model_arg: str,
        log_dir: str,
        gpus: str,
    ) -> dict[str, str]:
        """The variables every launch command can rely on; the one definition for the worker and for dry-run."""
        from srtctl.frontends import get_frontend

        public = get_frontend(config.frontend.type).worker_api_port(mode) == "public"
        return {
            "SRT_HOST": "0.0.0.0",
            "SRT_PORT": public_port if public else allocated_port,
            "SRT_MODEL_PATH": model_arg,
            "SRT_MODEL_NAME": config.served_model_name,
            "SRT_LOG_DIR": log_dir,
            "SRT_GPUS": gpus,
        }

    def allocate_endpoints(
        self,
        num_prefill: int,
        num_decode: int,
        num_agg: int,
        gpus_per_prefill: int,
        gpus_per_decode: int,
        gpus_per_agg: int,
        gpus_per_node: int,
        available_nodes: Sequence[str],
        spread_workers: bool = False,
        gpu_indices_by_mode: Mapping[WorkerMode, Sequence[frozenset[int]]] | None = None,
        colocated_decode: bool = False,
    ) -> list[Endpoint]:
        from srtctl.core.topology import allocate_endpoints

        if num_prefill or num_decode or num_agg != 1 or gpus_per_agg > gpus_per_node:
            raise ValueError("engine.type: custom requires exactly one aggregate worker on one node")
        return allocate_endpoints(
            num_prefill=num_prefill,
            num_decode=num_decode,
            num_agg=num_agg,
            gpus_per_prefill=gpus_per_prefill,
            gpus_per_decode=gpus_per_decode,
            gpus_per_agg=gpus_per_agg,
            gpus_per_node=gpus_per_node,
            available_nodes=available_nodes,
            spread_workers=spread_workers,
            gpu_indices_by_mode=gpu_indices_by_mode,
            colocated_decode=colocated_decode,
        )

    def endpoints_to_processes(
        self,
        endpoints: list[Endpoint],
        base_sys_port: int = DYN_SYSTEM_PORT_BASE,
        port_allocator: NodePortAllocator | None = None,
        frontend_type: str = "dynamo",
        dynamo_sidecar: bool = False,
    ) -> list[Process]:
        from srtctl.core.topology import endpoints_to_processes

        return endpoints_to_processes(
            endpoints, base_sys_port=base_sys_port, port_allocator=port_allocator, bootstrap_ports=False
        )

    def build_worker_command(
        self,
        process: Process,
        endpoint_processes: list[Process],
        runtime: RuntimeContext,
        frontend_type: str = "dynamo",
        nsys_prefix: list[str] | None = None,
        dump_config_path: Path | None = None,
        profiling: ProfilingConfig | None = None,
    ) -> list[str]:
        # Not a login shell: /etc/profile would replace the PATH the image sets.
        command = ["bash", "-c", self.command] if isinstance(self.command, str) else self.command
        return [*(nsys_prefix or []), *command]
