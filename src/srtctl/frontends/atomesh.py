# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Official AToMesh router frontend for native ATOM workers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from srtctl.frontends.base import register_frontend
from srtctl.frontends.static_router import StaticRouterFrontend

if TYPE_CHECKING:
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.topology import Process


@register_frontend("atomesh")
class AtomeshFrontend(StaticRouterFrontend):
    """Route aggregate or disaggregated traffic to native ATOM servers."""

    type: ClassVar[str] = "atomesh"
    required_backend: ClassVar[str | None] = "atom"
    executable: ClassVar[tuple[str, ...]] = ("atomesh", "launch")
    pd_flag: ClassVar[str] = "--pd-disaggregation"
    process_name: ClassVar[str] = "atomesh"
    wait_for_workers_before_start: ClassVar[bool] = True

    def validate(self, config: Any) -> None:
        """Reject gRPC-mode layouts ATOM and AToMesh cannot serve.

        AToMesh switches its whole data plane to gRPC once any worker URL is ``grpc://``, so
        prefill and decode must agree on ``grpc-mode``. ATOM serves ``--grpc-port`` from the
        engine process only, so a gRPC-mode role needs ``api-server-count`` 1.
        """
        modes = ("prefill", "decode") if config.topology.is_disaggregated else ("agg",)
        for mode in modes:
            config.backend_for_role(mode).validate_grpc_mode(mode)
        if config.topology.is_disaggregated:
            prefill = config.backend_for_role("prefill").is_grpc_mode("prefill")
            decode = config.backend_for_role("decode").is_grpc_mode("decode")
            if prefill != decode:
                raise ValueError(
                    "frontend.type: atomesh routes every worker over gRPC once one is grpc://; "
                    "set grpc-mode in both roles.prefill.args and roles.decode.args, or in neither"
                )

    def worker_metrics_port(self, process: Process, runtime: RuntimeContext) -> None:
        """Native ATOM workers do not expose the Prometheus metrics endpoint."""

    def worker_endpoint_port(self, process: Process, config: Any, runtime: RuntimeContext) -> int | None:
        """A gRPC-mode ATOM worker serves gRPC on ``http_port`` and its HTTP API on ``grpc_http_port``.

        Benchmarks, profilers and the relaunch readiness probe speak HTTP, so they get the HTTP server.
        """
        if process.grpc_http_port is not None:
            return process.grpc_http_port
        return super().worker_endpoint_port(process, config, runtime)

    def worker_bootstrap_port(self, backend: Any, process: Process) -> int | None:
        """ATOM exposes transfer topology through ``/kv_transfer_info``."""
        return None

    def get_managed_frontend_args(
        self,
        config: Any,
        backend: Any,
        backend_processes: list[Process],
        runtime: RuntimeContext | None = None,
    ) -> list[str]:
        normalized = {str(key).replace("_", "-") for key in (config.frontend.args or {})}
        if "backend" in normalized:
            raise ValueError("frontend.args.backend is managed by srtctl for atomesh")
        return ["--backend", "atom"]
