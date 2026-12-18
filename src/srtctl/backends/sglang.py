# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
SGLang backend configuration.

Backend implementation for SGLang inference serving with prefill/decode disaggregation.
"""

import builtins
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import field, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
)

from marshmallow import Schema
from marshmallow_dataclass import dataclass

from srtctl.backends.base import (
    MOONCAKE_STORE_CONFIG_FILENAME,
    Backend,
    BoundRolesField,
    ProcessGroup,
    RoleSettings,
    WorkerMode,
    role_args,
    role_kv_events,
)
from srtctl.backends.sidecar import build_sidecar_launch_command, get_dynamo_sidecar_config, sidecar_grpc_port
from srtctl.ports import (
    DIST_INIT_PORTS,
    DYN_SYSTEM_PORT_BASE,
    GRPC_HTTP_PORTS,
    HTTP_PORTS,
    LMCACHE_SERVER_PORT,
    MOONCAKE_HTTP_METADATA_PORT,
    MOONCAKE_MASTER_PORT,
    NCCL_PORTS,
    SIDECAR_GRPC_PORTS,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.schema import DynamoConfig, ProfilingConfig
    from srtctl.core.topology import Endpoint, NodePortAllocator, Process


def _dist_init_port(process: "Process") -> int:
    """The endpoint's dist-init port, allocated on the leader node by ``endpoints_to_processes``."""
    if process.dist_init_port is None:
        raise ValueError(
            f"process {process.node} rank {process.node_rank} has no dist-init port; "
            "build the topology with SGLangBackend.endpoints_to_processes"
        )
    return process.dist_init_port


def _nccl_port(process: "Process") -> int:
    """The server's NCCL rendezvous port, allocated by ``endpoints_to_processes``."""
    if process.nccl_port is None:
        raise ValueError(
            f"process {process.node} rank {process.node_rank} has no NCCL port; "
            "build the topology with SGLangBackend.endpoints_to_processes"
        )
    return process.nccl_port


@dataclass(frozen=True)
class MooncakeKVStoreConfig:
    """Mooncake KV store configuration.

    When present, srtslurm launches mooncake_master on the infra node with
    its embedded HTTP metadata server (so a separate metadata service is not
    required), and injects on every worker:

        MOONCAKE_MASTER              = <infra_ip>:8700
        MOONCAKE_TE_META_DATA_SERVER = http://<infra_ip>:8701/metadata
        MOONCAKE_LOCAL_HOSTNAME      = <worker_ip>

    The HTTP metadata server is also what Dynamo's KV router calls into for
    its `/batch_query_keys` shared-cache lookup path
    (`lib/llm/src/kv_router/shared_cache.rs`), so enabling it here is what
    lets `--shared-cache-type hicache` actually return non-zero hits.

    With ``store_config``, workers of a role that sets ``hicache-storage-backend:
    mooncake`` also get ``SGLANG_HICACHE_MOONCAKE_CONFIG_PATH``: a client config
    srtslurm renders from it into ``/logs``, which SGLang's HiCache Mooncake
    client reads instead of the ``MOONCAKE_*`` environment.

    Example YAML:
        backend:
          type: sglang
          mooncake_kv_store:
            container: nvcr.io/nvidia/mooncake:latest  # optional
            env:
              MOONCAKE_PROTOCOL: rdma
              MOONCAKE_GLOBAL_SEGMENT_SIZE: "4gb"
              MOONCAKE_DEVICE: mlx5_0

    Attributes:
        container: Container image for the master; defaults to the job container.
        env: Environment injected on every worker, e.g. ``MOONCAKE_PROTOCOL``.
        master_extra_args: Extra arguments appended to the ``mooncake_master`` command.
        store_config: Keys of SGLang's HiCache Mooncake client config (``metadata_server``,
            ``protocol``, ``global_segment_size``, ``device_name``, ...), rendered with
            ``master_server_address`` for roles with ``hicache-storage-backend: mooncake``.
    """

    container: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    master_extra_args: list[str] = field(default_factory=list)
    store_config: dict[str, Any] | None = None

    Schema: ClassVar[type[Schema]] = Schema


@dataclass(frozen=True)
class SGLangBackend(Backend):
    """SGLang backend configuration and launch implementation.

    This frozen dataclass both holds configuration AND implements the
    Backend methods for process allocation and launching.

    Example YAML:
        engine: sglang
        roles:
          prefill:
            env:
              CUDA_LAUNCH_BLOCKING: "1"
            args:
              mem-fraction-static: 0.8
              chunked-prefill-size: 8192
          decode:
            args:
              mem-fraction-static: 0.9
    """

    # Engine type discriminator.
    type: Literal["sglang"] = "sglang"
    # Accepted for compatibility; srtctl does not read it. Set `resources.gpu_type` instead.
    gpu_type: str | None = None
    # The engine processes retitle themselves (setproctitle) and so never match dynamo\.sglang.
    process_exporter_groups: ClassVar[tuple[ProcessGroup, ...]] = (
        ProcessGroup("sglang_scheduler", cmdline=("sglang::scheduler",)),
        ProcessGroup("sglang_dp_controller", cmdline=("sglang::data_parallel_controller",)),
        ProcessGroup("sglang_detokenizer", cmdline=("sglang::detokenizer",)),
        ProcessGroup("dynamo_sglang", cmdline=(r"dynamo\.sglang",)),
    )
    fault_process_targets: ClassVar[Mapping[str, str]] = {
        "main": "dynamo.sglang",
        "engine": "sglang::scheduler",
        "rank": "sglang::scheduler",
    }

    # Mooncake KV store - launches mooncake_master on infra node and injects
    # MOONCAKE_MASTER env var on all workers automatically
    mooncake_kv_store: MooncakeKVStoreConfig | None = None

    # The roles this engine runs (`roles.<role>` of the recipe), bound by SrtConfig and
    # never written on `engine:`. Per-role env, args and kv_events are read from here.
    roles: Mapping[str, RoleSettings] = field(default_factory=dict, metadata={"marshmallow_field": BoundRolesField()})

    Schema: ClassVar[builtins.type[Schema]] = Schema
    # gRPC mode serves /metrics on its HTTP sidecar (Process.grpc_http_port) when --enable-metrics is set.
    grpc_metrics_path: ClassVar[str | None] = "/metrics"
    # Scheduler-loop ranges, emitted from the spawned scheduler process; the
    # batch-overlap operation ranges (SGLANG_ENABLE_NVTX_OPERATIONS) stay opt-in.
    nvtx_environment: ClassVar[Mapping[str, str]] = {"SGLANG_ENABLE_NVTX_SCHEDULER": "1"}

    # =========================================================================
    # Backend Implementation
    # =========================================================================

    def get_process_environment(self, process: "Process") -> dict[str, str]:
        """Get process-specific environment variables.

        A worker started with ``enable-lmcache`` dials the LMCache MP server on its own
        node (``services[].type: lmcache-server``) unless the recipe points it elsewhere
        with ``lmcache-config-file`` or ``LMCACHE_MP_HOST`` in the role env.
        """
        mode = process.endpoint_mode
        config = {key.replace("_", "-"): value for key, value in self.get_config_for_mode(mode).items()}
        if not config.get("enable-lmcache") or config.get("lmcache-config-file"):
            return {}
        if "LMCACHE_MP_HOST" in self.get_environment_for_mode(mode):
            return {}
        return {"LMCACHE_MP_HOST": "127.0.0.1", "LMCACHE_MP_PORT": str(LMCACHE_SERVER_PORT)}

    def is_grpc_mode(self, mode: WorkerMode) -> bool:
        """Whether any spelling of ``grpc-mode``/``smg-grpc-mode`` is set.

        ``_config_to_cli_args`` emits a flag for every truthy key independently, so a
        ``grpc_mode: false`` overlay does not cancel a ``grpc-mode: true`` base.
        """
        return any(
            value
            for key, value in self.get_config_for_mode(mode).items()
            if key.replace("_", "-") in ("grpc-mode", "smg-grpc-mode")
        )

    def num_dp_ranks(self, mode: WorkerMode) -> int:
        """DP ranks (one scheduler and KV cache each) a worker of ``mode`` runs: replicas x attention-DP width.

        Mirrors upstream's ``num_dp_ranks`` (``dp_size * attn_dp_size``), so it is the same for
        ``attn-dp-size N`` and the deprecated ``dp-size N`` plus ``enable-dp-attention``.
        """
        replicas, attn_dp = _dp_layout(self.get_config_for_mode(mode))
        return replicas * attn_dp

    def owns_dp_ranks(self, process: "Process") -> bool:
        """With attention DP, every physical process schedules distinct DP ranks and exports their metrics."""
        return self.num_dp_ranks(process.endpoint_mode) > 1

    def get_served_model_name(self, default: str) -> str:
        """Get served model name from the roles' engine args, or return default."""
        for mode in ("prefill", "agg", "decode"):
            args = role_args(self.roles, mode)
            name = args.get("served-model-name") or args.get("served_model_name")
            if name:
                return name
        return default

    def get_kv_events_config_for_mode(self, mode: WorkerMode) -> dict[str, str] | None:
        """``roles.<role>.kv_events`` for a worker mode over the ZMQ defaults; None when it publishes none."""
        return role_kv_events(self.roles, mode, {"publisher": "zmq", "topic": "kv-events"})

    def hicache_mooncake_modes(self) -> tuple[WorkerMode, ...]:
        """The worker modes whose role runs HiCache with the Mooncake storage backend (L3)."""
        modes: tuple[WorkerMode, ...] = ("prefill", "decode", "agg")
        return tuple(
            mode
            for mode in modes
            if any(
                key.replace("_", "-") == "hicache-storage-backend" and value == "mooncake"
                for key, value in role_args(self.roles, mode).items()
            )
        )

    def renders_hicache_mooncake_config(self, mode: WorkerMode | None) -> bool:
        """Whether a ``mode`` worker reads the HiCache client config srtslurm renders from ``store_config``."""
        store = self.mooncake_kv_store
        return (
            store is not None
            and bool(store.store_config)
            and mode is not None
            and mode in self.hicache_mooncake_modes()
        )

    def build_mooncake_store_config(self, infra_node_ip: str) -> dict[str, Any]:
        """The HiCache Mooncake client config: ``store_config`` with the master srtslurm launches.

        SGLang loads it with ``MooncakeStoreConfig.from_file`` when
        ``SGLANG_HICACHE_MOONCAKE_CONFIG_PATH`` is set and the role's
        ``hicache-storage-backend-extra-config`` names no ``master_server_address``
        (``python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_store.py``,
        ``MooncakeBaseStore._load_config``). The worker's ``MOONCAKE_LOCAL_HOSTNAME``,
        which srtslurm stamps, wins over a ``local_hostname`` in the file. Other keys
        the file omits take SGLang's defaults, not the role env (only ``protocol``
        falls back to ``MOONCAKE_PROTOCOL``). SGLang's ``metadata_server`` default is
        the P2P handshake, which cannot find segments a plain ``mooncake-store``
        registers with the master's HTTP metadata server, so an omitted one is that
        server, the same one the environment path points at.
        """
        store = self.mooncake_kv_store
        payload = dict(store.store_config or {}) if store is not None else {}
        payload.setdefault("metadata_server", f"http://{infra_node_ip}:{MOONCAKE_HTTP_METADATA_PORT}/metadata")
        payload["master_server_address"] = f"{infra_node_ip}:{MOONCAKE_MASTER_PORT}"
        return payload

    def mooncake_store_configs(self, infra_node_ip: str, served_model_name: str) -> dict[str, dict[str, Any]]:
        """One shared HiCache client config when ``store_config`` is set and a role reads it."""
        if not any(self.renders_hicache_mooncake_config(mode) for mode in self.hicache_mooncake_modes()):
            return {}
        return {MOONCAKE_STORE_CONFIG_FILENAME: self.build_mooncake_store_config(infra_node_ip)}

    def get_mooncake_worker_env(
        self, infra_node_ip: str, local_hostname: str, mode: WorkerMode | None = None
    ) -> dict[str, str]:
        """The shared MOONCAKE_* environment plus, for HiCache Mooncake roles, the rendered client config.

        Only the HiCache client reads the file. The environment's ``MOONCAKE_TE_META_DATA_SERVER``
        is always the master's HTTP metadata server, so a HiCache client that must use the P2P
        handshake (an EGM store) gets it from the file. SGLang's PD transfer engine reads neither:
        it always uses the P2P handshake and takes its transport from ``MOONCAKE_PROTOCOL``.
        """
        env = super().get_mooncake_worker_env(infra_node_ip, local_hostname, mode)
        if env and self.renders_hicache_mooncake_config(mode):
            env["SGLANG_HICACHE_MOONCAKE_CONFIG_PATH"] = f"/logs/{MOONCAKE_STORE_CONFIG_FILENAME}"
        return env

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
        allow_prefill_decode_colocation: bool = False,
    ) -> list["Endpoint"]:
        """Allocate endpoints to nodes."""
        from srtctl.core.topology import allocate_endpoints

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
            allow_prefill_decode_colocation=allow_prefill_decode_colocation,
        )

    def endpoints_to_processes(
        self,
        endpoints: list["Endpoint"],
        base_sys_port: int = DYN_SYSTEM_PORT_BASE,
        port_allocator: "NodePortAllocator | None" = None,
        frontend_type: str = "dynamo",
        dynamo_sidecar: bool = False,
    ) -> list["Process"]:
        """Convert endpoints to processes, each with its NCCL rendezvous port and its endpoint's dist-init port.

        A gRPC-mode leader also gets its HTTP sidecar port, which carries /metrics and the profiler routes.
        Under Dynamo sidecars every node gets an HTTP port: SGLang's Rust server binds ``--port + k``
        and ``--grpc-port + k`` for the node's listener k, and a node without a listener runs a
        health server with ``/metrics`` on ``--port`` (sgl-project/sglang d89a1b1ae3,
        ``rust_server/server.py:_port_offset`` and ``entrypoints/engine.py``). A node with listeners
        reserves one sidecar gRPC port per listener; the HTTP_PORTS stride already spaces its HTTP ports.
        A frontend that dials the engines itself gets the same layout (``SrtConfig.engines_serve_native_grpc``).
        """
        from srtctl.core.topology import endpoints_to_processes, port_allocator_for

        allocator = port_allocator_for(port_allocator, base_sys_port)
        # SGLang binds each publisher at the configured port plus its global DP
        # rank (select_kv_publisher_dp_rank), so every process reserves one slot
        # per DP rank of its worker, as vLLM reserves one per local DP rank.
        # Otherwise a co-located worker's base lands on this one's rank 1.
        kv_events_port_sizes = {endpoint.mode: self.num_dp_ranks(endpoint.mode) for endpoint in endpoints}
        processes = endpoints_to_processes(
            endpoints,
            port_allocator=allocator,
            kv_events_port_sizes=kv_events_port_sizes,
            # The Rust server serves a prefill's KV bootstrap registry on its HTTP port.
            bootstrap_ports=not dynamo_sidecar,
        )
        endpoint_node_counts = {(endpoint.mode, endpoint.index): len(endpoint.nodes) for endpoint in endpoints}

        def grpc_port(process: "Process") -> int | None:
            if not dynamo_sidecar:
                return None
            nnodes = endpoint_node_counts[(process.endpoint_mode, process.endpoint_index)]
            listeners = self._rust_listeners_on_node(process.endpoint_mode, nnodes, process.node_rank)
            return allocator.next(SIDECAR_GRPC_PORTS, size=listeners) if listeners else None

        # dist-init is bound by the endpoint's leader; every process of the
        # endpoint names the same port, allocated per leader node so two
        # endpoints led from one node do not collide.
        dist_init_ports = {
            (endpoint.mode, endpoint.index): allocator.next(DIST_INIT_PORTS, endpoint.nodes[0])
            for endpoint in endpoints
        }
        return [
            replace(
                process,
                http_port=(
                    allocator.next(HTTP_PORTS, process.node)
                    if dynamo_sidecar and not process.is_leader
                    else process.http_port
                ),
                nccl_port=allocator.next(NCCL_PORTS),
                dist_init_port=dist_init_ports[(process.endpoint_mode, process.endpoint_index)],
                grpc_http_port=(
                    allocator.next(GRPC_HTTP_PORTS, process.node)
                    if process.is_leader and self.is_grpc_mode(process.endpoint_mode)
                    else None
                ),
                sidecar_grpc_port=grpc_port(process),
            )
            for process in processes
        ]

    def build_worker_command(
        self,
        process: "Process",
        endpoint_processes: list["Process"],
        runtime: "RuntimeContext",
        frontend_type: str = "dynamo",
        nsys_prefix: list[str] | None = None,
        dump_config_path: Path | None = None,
        profiling: "ProfilingConfig | None" = None,
    ) -> list[str]:
        """Build the command to start an SGLang worker process.

        Args:
            process: The process to start
            endpoint_processes: All processes for this endpoint (for multi-node)
            runtime: Runtime context with paths and settings
            frontend_type: Frontend type - "sglang" (direct) and "sglang-router" use
                sglang.launch_server, "dynamo" uses dynamo.sglang
            nsys_prefix: Optional nsys profiling command prefix
            dump_config_path: Path to dump config JSON
        """
        from srtctl.core.slurm import get_hostname_ip
        from srtctl.frontends import get_frontend

        mode = process.endpoint_mode
        # The frontend owns the worker shape; nothing below compares frontend names.
        frontend = get_frontend(frontend_type)

        sidecar_config = get_dynamo_sidecar_config(runtime)
        if sidecar_config is not None and frontend.worker_launch != "dynamo":
            raise ValueError("SGLang sidecar mode requires frontend.type: dynamo")
        if sidecar_config is not None or frontend.dials_native_grpc:
            return self._build_sidecar_command(
                process=process,
                endpoint_processes=endpoint_processes,
                runtime=runtime,
                sidecar_config=sidecar_config,
                nsys_prefix=nsys_prefix,
            )

        config = self.get_config_for_mode(mode)

        # Pop keys that are handled explicitly to avoid duplicate flags from _config_to_cli_args
        config.pop("model-path", None)
        config.pop("model_path", None)
        config.pop("served-model-name", None)
        config.pop("served_model_name", None)
        # SGLang's dynamic default probes a free TCP port. On a node that
        # launches several workers concurrently, those probes can race, so the
        # allocator assigns each server its own port.
        config.pop("nccl-port", None)
        config.pop("nccl_port", None)
        # The allocator owns the gRPC-mode HTTP sidecar port (/metrics, profiler routes).
        for key in (
            "grpc-http-sidecar-port",
            "grpc_http_sidecar_port",
            "smg-http-sidecar-port",
            "smg_http_sidecar_port",
        ):
            config.pop(key, None)

        # Determine if multi-node
        endpoint_nodes = list(dict.fromkeys(p.node for p in endpoint_processes))
        is_multi_node = len(endpoint_nodes) > 1

        # Get leader IP for distributed init
        leader_ip = get_hostname_ip(endpoint_nodes[0], runtime.network_interface)

        # Direct frontends run the native server; Dynamo frontends run the registering worker.
        # A frontend may name a module that wraps the native server (Infera registers it in etcd).
        use_sglang = frontend.worker_launch == "direct"
        python_module = frontend.worker_module(self.type) or ("sglang.launch_server" if use_sglang else "dynamo.sglang")

        # Get served model name from config
        served_model_name = self.get_served_model_name(runtime.model_path.name)

        model_arg = runtime.worker_model_arg

        # Start with nsys prefix if provided
        cmd: list[str] = list(nsys_prefix) if nsys_prefix else []

        cmd.extend(["python3", "-m", python_module, *frontend.worker_launcher_args(self, process, runtime)])
        cmd.extend(
            [
                "--model-path",
                model_arg,
                "--served-model-name",
                served_model_name,
                "--host",
                "0.0.0.0",
            ]
        )

        # Always pass --port when using sglang.launch_server or dynamo.sglang.
        # A worker that is itself the public endpoint (frontend.type: sglang)
        # binds the frontend port instead of its own.
        api_port = runtime.frontend_port if frontend.worker_api_port(mode) == "public" else process.http_port
        cmd.extend(["--port", str(api_port)])
        if process.nccl_port is not None:
            cmd.extend(["--nccl-port", str(process.nccl_port)])
        if use_sglang and process.grpc_http_port is not None:
            cmd.extend(["--grpc-http-sidecar-port", str(process.grpc_http_port)])

        # sglang.launch_server serves Prometheus /metrics on its HTTP port only with
        # --enable-metrics; tachometer (on by default) scrapes it there. dynamo.sglang
        # serves its own metrics on the system port regardless, but only merges the
        # engine's sglang:* series (KV usage, running requests, scheduler stages) into
        # that endpoint when SGLang was started with this flag.
        cmd.extend(_enable_metrics_args(self.get_config_for_mode(mode)))

        # Add disaggregation mode for prefill/decode workers (both dynamo and sglang frontend)
        if mode != "agg":
            cmd.extend(["--disaggregation-mode", mode])
            if use_sglang:
                # The native router and benchmark warmup exercise the real P/D
                # path. SGLang's local synthetic warmup uses a placeholder peer
                # and can block readiness until its long timeout.
                cmd.append("--skip-server-warmup")
            # Always pass bootstrap port for prefill workers regardless of frontend type.
            # Dynamo does NOT handle this internally — SGLang's CommonKVBootstrapServer
            # still runs on every prefill node for KV transfer coordination, and workers
            # must register to it. Without an explicit port, the default (8998) collides
            # with Dynamo services (etcd/NATS) on the head node, breaking multi-node prefill.
            if mode == "prefill" and process.bootstrap_port is not None:
                cmd.extend(["--disaggregation-bootstrap-port", str(process.bootstrap_port)])

        # Add multi-node coordination flags
        if is_multi_node:
            node_rank = endpoint_nodes.index(process.node)
            cmd.extend(
                [
                    "--dist-init-addr",
                    f"{leader_ip}:{_dist_init_port(process)}",
                    "--nnodes",
                    str(len(endpoint_nodes)),
                    "--node-rank",
                    str(node_rank),
                ]
            )

        # Add config dump path (not when using sglang frontend)
        if dump_config_path and not use_sglang:
            cmd.extend(["--dump-config-to", str(dump_config_path)])

        # Add kv-events-config if enabled for this mode and we have an allocated port
        kv_cfg = self.get_kv_events_config_for_mode(mode)
        if kv_cfg and process.kv_events_port is not None:
            # Add the endpoint with the allocated port
            kv_cfg["endpoint"] = f"tcp://*:{process.kv_events_port}"
            cmd.extend(["--kv-events-config", json.dumps(kv_cfg)])

        # Add request plane (dynamo frontend only)
        if not use_sglang:
            cmd.extend(["--request-plane", runtime.request_plane])

        # Add all config flags
        cmd.extend(_config_to_cli_args(config))

        return cmd

    def _build_sidecar_command(
        self,
        process: "Process",
        endpoint_processes: list["Process"],
        runtime: "RuntimeContext",
        sidecar_config: "DynamoConfig | None",
        nsys_prefix: list[str] | None = None,
    ) -> list[str]:
        """Build a lifecycle-coupled SGLang native-gRPC and sidecar launch.

        Without ``sidecar_config`` the frontend dials the engine's gRPC listener
        itself, so the engine is launched alone with the same flags.
        """
        from srtctl.core.slurm import get_hostname_ip

        mode = process.endpoint_mode
        config = self.get_config_for_mode(mode)
        for key in (
            "model-path",
            "model_path",
            "served-model-name",
            "served_model_name",
            "grpc-port",
            "grpc_port",
            "nccl-port",
            "nccl_port",
            "disaggregation-mode",
            "disaggregation_mode",
            "disaggregation-bootstrap-port",
            "disaggregation_bootstrap_port",
            # srtctl owns the listener Tachometer, AIPerf and the sidecar reach.
            "host",
            "port",
        ):
            config.pop(key, None)

        endpoint_nodes = list(dict.fromkeys(candidate.node for candidate in endpoint_processes))
        node_rank = endpoint_nodes.index(process.node)
        leader_ip = get_hostname_ip(endpoint_nodes[0], runtime.network_interface)
        if process.http_port <= 0:
            raise ValueError(
                f"SGLang sidecar {mode} worker {process.endpoint_index} on {process.node} has no allocated "
                "HTTP port; the topology was built without dynamo_sidecar=True"
            )

        served_model_name = self.get_served_model_name(runtime.model_path.name)
        model_arg = runtime.worker_model_arg
        engine: list[str] = list(nsys_prefix or [])
        engine.extend(
            [
                "python3",
                "-m",
                "sglang.launch_server",
                "--model-path",
                model_arg,
                "--served-model-name",
                served_model_name,
                "--host",
                "0.0.0.0",
                # Rust listener k serves HTTP on --port + k beside native gRPC; a node without one
                # serves a health server. Both carry /metrics with --enable-metrics (see
                # sidecar_engine_metrics_port).
                "--port",
                str(process.http_port),
            ]
        )
        engine.extend(_enable_metrics_args(config))

        # DP replicas are independent TP groups on this node. Let SGLang
        # allocate their NCCL ports: an explicit port is reused by every group
        # and causes the second DP rank to fail with EADDRINUSE.
        replicas, _ = _dp_layout(config)
        if replicas == 1:
            engine.extend(["--nccl-port", str(_nccl_port(process))])

        if mode != "agg":
            # No --disaggregation-bootstrap-port: each prefill listener serves the KV bootstrap
            # registry on its own HTTP port, and SGLang rejects any other prefill bootstrap port.
            engine.extend(["--disaggregation-mode", mode, "--skip-server-warmup"])
        if len(endpoint_nodes) > 1:
            engine.extend(
                [
                    "--dist-init-addr",
                    f"{leader_ip}:{_dist_init_port(process)}",
                    "--nnodes",
                    str(len(endpoint_nodes)),
                    "--node-rank",
                    str(node_rank),
                ]
            )
        kv_cfg = self.get_kv_events_config_for_mode(mode)
        runs_sidecar = self.runs_dynamo_sidecar(process, endpoint_processes)
        if runs_sidecar:
            grpc_port = sidecar_grpc_port(process)
            engine.extend(["--grpc-port", str(grpc_port)])

        # The SGLang sidecar discovers the publisher; SGLang still needs this
        # flag to enable it and advertise the topology-assigned endpoint.
        if kv_cfg and process.kv_events_port is not None:
            kv_cfg["endpoint"] = f"tcp://*:{process.kv_events_port}"
            engine.extend(["--kv-events-config", json.dumps(kv_cfg)])

        if not any(key in config for key in ("incremental-streaming-output", "incremental_streaming_output")):
            # The Dynamo sidecar treats every gRPC chunk as a delta. Without this flag this SGLang
            # build streams the cumulative text per chunk, so clients receive repeated prefixes and
            # token counts balloon. Force delta streaming unless the recipe set the flag itself.
            engine.append("--incremental-streaming-output")
            logger.info(
                "sglang %s worker %d: adding --incremental-streaming-output (required by Dynamo's native gRPC client; "
                "set the role's args.incremental-streaming-output explicitly to override)",
                mode,
                process.endpoint_index,
            )
        engine.extend(_config_to_cli_args(config))
        if not runs_sidecar or sidecar_config is None:
            return engine

        sidecar = (
            [sidecar_config.sidecar_binary]
            if sidecar_config.sidecar_binary is not None
            else ["python3", "-m", "dynamo.sglang.sidecar"]
        )
        # The node's first listener; the sidecar discovers the rest and serves them all.
        sidecar.extend(["--grpc-endpoint", f"127.0.0.1:{grpc_port}"])
        if mode == "prefill":
            # Decode fetches KV from the node that holds it, so each prefill node advertises its own address.
            sidecar.extend(["--bootstrap-host", get_hostname_ip(process.node, runtime.network_interface)])
        sidecar.extend(sidecar_config.sidecar_args)

        return build_sidecar_launch_command(
            engine=engine,
            sidecar=sidecar,
            grpc_port=grpc_port,
            engine_name="SGLang",
            startup_timeout=sidecar_config.sidecar_startup_timeout,
        )

    def runs_dynamo_sidecar(self, process: "Process", endpoint_processes: list["Process"]) -> bool:
        """One sidecar per node that hosts Rust listeners; it serves all of the node's DP ranks as one worker."""
        nodes = list(dict.fromkeys(candidate.node for candidate in endpoint_processes))
        return self._rust_listeners_on_node(process.endpoint_mode, len(nodes), nodes.index(process.node)) > 0

    def _rust_listeners_on_node(self, mode: WorkerMode, nnodes: int, node_rank: int) -> int:
        """How many SGLang Rust listeners (one per DP rank) node ``node_rank`` of a ``mode`` worker hosts."""
        return _node_listener_count(self.get_config_for_mode(mode), nnodes, node_rank)

    def sidecar_engine_metrics_port(self, process: "Process", endpoint_processes: list["Process"]) -> int | None:
        """Every node's ``--port`` serves ``/metrics`` unless the role turned ``enable-metrics`` off.

        A node's first Rust listener serves the HTTP API beside native gRPC there
        (sgl-project/sglang d89a1b1ae3, ``rust/sglang-server/src/api_server/http/metrics.rs``);
        a node without listeners runs a health server whose ``/metrics`` carries the
        scheduler series of the DP ranks on that node
        (``utils/common.py:launch_dummy_health_check_server``). Both mount the route
        only with ``--enable-metrics``, which srtctl passes unless the role sets it.
        """
        if not _metrics_enabled(self.get_config_for_mode(process.endpoint_mode)) or process.http_port <= 0:
            return None
        return process.http_port


_ENABLE_METRICS_KEYS = ("enable-metrics", "enable_metrics")


def _enable_metrics_args(config: Mapping[str, Any]) -> list[str]:
    """``--enable-metrics`` unless the role's args set it (either way, ``_config_to_cli_args`` renders theirs)."""
    return [] if any(key in config for key in _ENABLE_METRICS_KEYS) else ["--enable-metrics"]


def _metrics_enabled(config: Mapping[str, Any]) -> bool:
    """Whether the engine command carries ``--enable-metrics``: srtctl's default, or what the role's args render."""
    role_args = {key: config[key] for key in _ENABLE_METRICS_KEYS if key in config}
    return bool(_enable_metrics_args(config)) or "--enable-metrics" in _config_to_cli_args(role_args)


def _parallel_size(config: dict[str, Any], long_name: str, short_name: str) -> int:
    """Read SGLang's long/short parallel-size aliases, including YAML underscores."""
    aliases = (f"{long_name}-parallel-size", f"{short_name}-size")
    # Match _config_to_cli_args' order when more than one alias is supplied.
    value = 1
    for key, configured in sorted(config.items()):
        if key.replace("_", "-") in aliases and configured is not None:
            value = int(configured)
    if value < 1:
        raise ValueError(f"SGLang {long_name}-parallel-size must be positive")
    return value


def _dp_layout(config: dict[str, Any]) -> tuple[int, int]:
    """SGLang's ``(replicas, attention-DP width)`` for a role's engine args.

    ``attn-dp-size`` (alias ``attention-data-parallel-size``) sets the attention-DP
    width and leaves ``dp-size`` counting replicas. The deprecated ``dp-size N`` plus
    ``enable-dp-attention``, the only spelling SGLang builds before that split accept,
    resolves to the same layout as ``attn-dp-size N``:
    https://github.com/sgl-project/sglang/pull/41818 (a9c97c9f6973c03e778d1fe1e63a6b9f58a55012)
    """
    dp = _parallel_size(config, "data", "dp")
    attn_dp = _parallel_size(config, "attention-data", "attn-dp")
    deprecated = any(key.replace("_", "-") == "enable-dp-attention" and value for key, value in config.items())
    if deprecated and attn_dp == 1:
        return 1, dp
    return dp, attn_dp


def _node_listener_count(config: dict[str, Any], nnodes: int, node_rank: int) -> int:
    """Count a node's PP=0, attention CP=0/TP=0 scheduler ranks: each hosts one Rust listener.

    Attention DP partitions global TP into contiguous groups; the first rank of
    each group listens (sgl-project/sglang d89a1b1ae3, ``entrypoints/engine.py:node_hosts_rust_server``).
    Without attention DP, every replica's leader listens on node 0. TP-only and
    later PP-stage followers host none and stay engine-only.
    """
    replicas, attn_dp = _dp_layout(config)
    if attn_dp == 1:
        return replicas if node_rank == 0 else 0
    tp = _parallel_size(config, "tensor", "tp")
    pp = _parallel_size(config, "pipeline", "pp")
    nodes_per_pp = max(nnodes // pp, 1)
    if node_rank >= nodes_per_pp:
        return 0
    if tp % nodes_per_pp or tp % attn_dp:
        raise ValueError("SGLang attention DP requires TP divisible by attention-DP size and nodes per PP stage")
    local_tp = tp // nodes_per_pp
    return sum(node_rank * local_tp <= rank < (node_rank + 1) * local_tp for rank in range(0, tp, tp // attn_dp))


def _config_to_cli_args(config: dict[str, Any]) -> list[str]:
    """Convert config dict to CLI arguments."""
    args: list[str] = []
    for key, value in sorted(config.items()):
        flag_name = key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                args.append(f"--{flag_name}")
        elif isinstance(value, list):
            args.append(f"--{flag_name}")
            args.extend(str(v) for v in value)
        elif value is not None:
            args.extend([f"--{flag_name}", str(value)])
    return args
