# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Official ATOMesh router frontend for ATOM and vLLM workers."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from srtctl.backends.atom import AtomBackend
from srtctl.backends.vllm import VLLMBackend
from srtctl.core.launcher import setup_script_preamble
from srtctl.frontends.base import frontend_arg_names, register_frontend
from srtctl.frontends.static_router import StaticRouterFrontend
from srtctl.frontends.vllm_common import validate_mooncake_workers

if TYPE_CHECKING:
    from srtctl.backends.base import WorkerMode
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.topology import Process


#: Router arguments srtctl derives from the worker topology. ``--backend vllm`` is on ROCm/ATOM
#: main (3fb1f87); ``--vllm-kv-connector moriio-read|moriio-write`` and ``--vllm-moriio-peers``
#: come with ROCm/ATOM#3593, not yet merged.
MANAGED_ARGS = frozenset({"backend", "vllm-kv-connector", "vllm-moriio-peers"})
#: Router features that query ATOM-only worker endpoints and fail worker registration on vLLM:
#: DP discovery reads ``/server_info`` (then ``/kv_transfer_info``) for ``dp_size``, and KV-event
#: following reads ``/kv_event_sources`` (ROCm/ATOM main 3fb1f87,
#: ``atom/mesh/src/core/steps/worker/local/discover_dp.rs`` and ``follow_kv_events.rs``).
VLLM_UNSUPPORTED_ARGS = frozenset({"dp-aware", "dp-aware-prefill-only", "kv-events"})
#: ``atomesh launch --prometheus-port`` default.
ATOMESH_METRICS_PORT = 29000


@register_frontend("atomesh")
class AtomeshFrontend(StaticRouterFrontend):
    """Route ATOM traffic or vLLM Mooncake / MoRI-IO READ or WRITE prefill/decode traffic."""

    type: ClassVar[str] = "atomesh"
    moriio_routing: ClassVar[Literal["discovery", "static"] | None] = "static"
    supports_mooncake_bootstrap: ClassVar[bool] = True
    executable: ClassVar[tuple[str, ...]] = ("atomesh", "launch")
    pd_flag: ClassVar[str] = "--pd-disaggregation"
    process_name: ClassVar[str] = "atomesh"
    wait_for_workers_before_start: ClassVar[bool] = True

    def build_bash_preamble(self, config: Any) -> str | None:
        """Run the recipe setup script in the router container.

        A recipe can then install ATOMesh into the model image (``pip install``)
        instead of running the router in a separate ATOM image.
        """
        return setup_script_preamble(config)

    def validate(self, config: Any) -> None:
        backend = config.backend
        if isinstance(backend, AtomBackend):
            if any(not isinstance(role_backend, AtomBackend) for _, role_backend in config.active_role_backends()):
                raise ValueError("ATOMesh requires the same backend type on every worker role")
            self._validate_atom_grpc_mode(config)
            return
        if not isinstance(backend, VLLMBackend):
            raise ValueError("frontend.type: atomesh requires backend.type: atom or vllm")  # noqa: TRY004 - recipe validation
        if config.role_backends:
            raise ValueError("ATOMesh vLLM requires one shared engine configuration")
        if backend.discovers_workers():
            self._validate_moriio_workers(config)
        else:
            if any(backend.bootstrap_connector(mode) is None for mode in ("prefill", "decode")):
                raise ValueError("ATOMesh vLLM requires Mooncake on both prefill and decode")
            validate_mooncake_workers(config, rank_server_prefill_dp=True)
            if backend.is_external_lb("decode"):
                raise ValueError("ATOMesh Mooncake requires decode internal load balancing")
        if config.frontend.enable_multiple_frontends:
            raise ValueError("ATOMesh vLLM requires frontend.enable_multiple_frontends: false")
        if MANAGED_ARGS & {str(key).replace("_", "-") for key in (config.frontend.args or {})}:
            raise ValueError(
                "frontend.args.backend, vllm-kv-connector and vllm-moriio-peers are managed by srtctl for atomesh"
            )
        enabled_args = {
            str(key).replace("_", "-")
            for key, value in (config.frontend.args or {}).items()
            if value is not False and value is not None
        }
        if unsupported := sorted(VLLM_UNSUPPORTED_ARGS & enabled_args):
            raise ValueError(
                f"frontend.args {', '.join(unsupported)} need ATOM worker endpoints (/server_info dp_size, "
                "/kv_event_sources) that native vLLM does not serve; ATOMesh fails to register the vLLM workers. "
                "Serve a prefill DP pool as one server per rank (data-parallel-external-lb) instead"
            )
        for mode in ("prefill", "decode"):
            if backend.get_kv_events_config_for_mode(mode) is not None:
                raise ValueError(
                    "ATOMesh reads KV-event sources from ATOM's /kv_event_sources, which native vLLM does not "
                    f"serve; drop roles.{mode}.kv_events"
                )

    def _validate_atom_grpc_mode(self, config: Any) -> None:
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

    def _validate_moriio_workers(self, config: Any) -> None:
        backend = config.backend
        if backend.parallel_size("prefill", "tensor-parallel-size") != backend.parallel_size(
            "decode", "tensor-parallel-size"
        ):
            raise ValueError("ATOMesh MoRI-IO requires the same tensor-parallel-size on prefill and decode")
        modes = {}
        for mode in ("prefill", "decode"):
            row = backend.kv_connector_for_mode(mode)
            if row is None or not row.discovery:
                raise ValueError("ATOMesh MoRI-IO requires MoRI-IO on both prefill and decode")
            try:
                modes[mode] = backend.discovery_read_mode(mode)
            except TypeError as exc:
                raise ValueError(str(exc)) from exc
            if config.topology.worker_restart(mode).enabled:
                raise ValueError("ATOMesh MoRI-IO requires worker restart: never")
        if modes["prefill"] != modes["decode"]:
            raise ValueError("ATOMesh MoRI-IO requires matching read_mode on both roles")
        read_mode = modes["prefill"]
        for mode in ("prefill", "decode"):
            if (read_mode or mode == "prefill") and backend.parallel_size(mode, "data-parallel-size") != 1:
                raise ValueError(f"ATOMesh MoRI-IO requires {mode} data-parallel-size: 1")
            if not read_mode:
                gpus = config.topology.gpus_per_prefill if mode == "prefill" else config.topology.gpus_per_decode
                dp_size = backend.parallel_size(mode, "data-parallel-size")
                if gpus > config.resources.gpus_per_node or backend.local_dp_size(mode, gpus) != dp_size:
                    raise ValueError("ATOMesh MoRIIO WRITE requires each worker's DP pool to fit on one node")
        if not read_mode and (
            backend.parallel_size("decode", "pipeline-parallel-size") != 1 or backend.is_external_lb("decode")
        ):
            raise ValueError("ATOMesh MoRIIO WRITE requires decode PP=1 and internal DP load balancing")
        if config.topology.num_agg:
            raise ValueError("ATOMesh MoRI-IO requires a prefill/decode topology")
        if config.health_check is None:
            raise ValueError("ATOMesh MoRI-IO requires health_check for every static worker")

    def frontend_metrics_port(self, frontend_args: dict[str, Any] | None) -> int | None:
        """ATOMesh serves Prometheus on ``--prometheus-port``, not on the routing port."""
        args = frontend_args or {}
        for key in ("prometheus-port", "prometheus_port"):
            if args.get(key) is not None:
                return int(args[key])
        return ATOMESH_METRICS_PORT

    def worker_metrics_path(self, backend: Any, mode: WorkerMode) -> str | None:
        """ATOM has no worker metrics endpoint; vLLM serves its native metrics."""
        if isinstance(backend, AtomBackend):
            return None
        return super().worker_metrics_path(backend, mode)

    def worker_endpoint_port(self, process: Process, config: Any, runtime: RuntimeContext) -> int | None:
        """A gRPC-mode ATOM worker serves gRPC on ``http_port`` and its HTTP API on ``grpc_http_port``.

        Benchmarks, profilers and the relaunch readiness probe speak HTTP, so they get the HTTP server.
        """
        if process.grpc_http_port is not None:
            return process.grpc_http_port
        return super().worker_endpoint_port(process, config, runtime)

    def worker_bootstrap_port(self, backend: Any, process: Process) -> int | None:
        """The port ATOMesh is given beside a worker's URL (``--prefill <url> <port>``).

        A vLLM Mooncake prefill rank gets its allocated Mooncake bootstrap port, whose
        ``/query`` ATOMesh reads for engine IDs. vLLM decode and MoRI-IO workers get none.
        ATOM workers get none either: ATOMesh reads their transfer topology from the
        worker's own ``/kv_transfer_info``.
        """
        if (
            isinstance(backend, VLLMBackend)
            and process.endpoint_mode == "prefill"
            and backend.bootstrap_connector("prefill") is not None
        ):
            if process.bootstrap_port is None:
                raise ValueError("ATOMesh vLLM prefill is missing its allocated Mooncake bootstrap port")
            return process.bootstrap_port
        return None

    def get_backend_health_urls(
        self, backend: Any, backend_processes: list[Process], network_interface: str | None = None
    ) -> list[str]:
        if not isinstance(backend, VLLMBackend):
            return []
        return [
            f"{worker.url.rstrip('/')}/health"
            for worker in self.collect_workers(backend, backend_processes, network_interface)
        ]

    def get_managed_frontend_args(
        self,
        config: Any,
        backend: Any,
        backend_processes: list[Process],
        runtime: RuntimeContext | None = None,
    ) -> list[str]:
        normalized = frontend_arg_names(config.frontend.args)
        if MANAGED_ARGS & normalized:
            raise ValueError(
                "frontend.args.backend, vllm-kv-connector and vllm-moriio-peers are managed by srtctl for atomesh"
            )
        args = ["--backend", backend.type]
        if isinstance(backend, VLLMBackend) and backend.discovers_workers():
            read_mode = backend.discovery_read_mode("prefill")
            args.extend(["--vllm-kv-connector", "moriio-read" if read_mode else "moriio-write"])
            if not read_mode:
                if runtime is None:
                    raise ValueError("MoRIIO WRITE peer metadata requires allocated runtime ports")
                peers = []
                for process in backend_processes:
                    if process.http_port <= 0:
                        continue
                    workers = self.collect_workers(backend, [process], runtime.network_interface)
                    if len(workers) != 1:
                        raise ValueError("Expected one static MoRIIO peer per API process")
                    peers.append({"url": workers[0].url, **backend.moriio_peer(process, runtime)})
                args.extend(["--vllm-moriio-peers", json.dumps(peers, separators=(",", ":"))])
        if isinstance(backend, VLLMBackend) and not {"model-path", "tokenizer-path"} & normalized:
            # The router loads its tokenizer from --model-path, else from the model name a worker's /v1/models
            # reports (the served name, often a hub ID). Point it at the weights the workers load, wherever
            # the launcher mounts them; a recipe's frontend.args value wins.
            if runtime is None:
                raise ValueError("ATOMesh vLLM tokenizer path requires the resolved runtime model path")
            args.extend(["--model-path", runtime.shared_model_arg])
        return args
