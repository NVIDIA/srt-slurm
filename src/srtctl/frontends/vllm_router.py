# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Official vLLM Router frontend adapter."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from srtctl.core.health import WorkerHealthResult, probe_http_ok
from srtctl.core.launcher import setup_script_preamble
from srtctl.frontends.base import frontend_arg_names, logical_health_expectations, register_frontend
from srtctl.frontends.static_router import RouterWorker, StaticRouterFrontend
from srtctl.frontends.vllm_common import validate_mooncake_workers
from srtctl.ports import VLLM_DISCOVERY_PORT

if TYPE_CHECKING:
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.topology import Process


def routed_process_dp_size(backend: Any, process: Process) -> int:
    """Return the number of Router-visible DP ranks behind one base URL.

    Upstream's per-node topology exposes one URL for each node-local hybrid-LB
    pool. A model-parallel replica that spans nodes instead exposes one global
    API leader, so Router must treat that URL as one worker.
    """
    global_dp_size = int(backend._get_dp_size(process.endpoint_mode) or 1)
    if global_dp_size <= 1:
        return 1

    replica_size = backend._get_model_parallel_size(process.endpoint_mode)
    local_gpu_count = len(process.gpu_indices)
    if replica_size > local_gpu_count:
        return 1
    if local_gpu_count % replica_size != 0:
        raise ValueError(
            f"vLLM Router {process.endpoint_mode} local GPU allocation {local_gpu_count} "
            f"is not divisible by TP*PP={replica_size}"
        )
    return local_gpu_count // replica_size


def _connector_pairs_dp_ranks(config: Any) -> bool:
    """Whether prefill and decode both run only a connector that returns its DP rank's transfer target.

    For NIXL pull mode, each prefill rank returns its own engine ID, host, and
    side-channel port in ``kv_transfer_params`` (vllm-project/vllm 1bafc737
    ``pull_scheduler.py``), and Router forwards them unchanged
    (vllm-project/router 305549cf2f ``vllm_pd_router.rs``), so pools with
    different DP sizes need no Router expansion.
    """
    return all(config.backend_for_role(mode).pairs_dp_ranks_in_transfer_params(mode) for mode in ("prefill", "decode"))


def node_local_data_parallel_size(config: Any, backend_processes: list[Process]) -> int:
    """Return the common DP expansion for URLs not pinned to a single rank."""
    routable = [process for process in backend_processes if process.http_port > 0 and process.dp_rank is None]
    process_count_by_endpoint: dict[tuple[str, int], int] = {}
    for process in routable:
        endpoint = (process.endpoint_mode, process.endpoint_index)
        process_count_by_endpoint[endpoint] = process_count_by_endpoint.get(endpoint, 0) + 1

    # Hybrid-LB pools on later nodes have nonzero DP-rank offsets.
    # Let vLLM route locally; Router expansion would restart ranks at zero.
    if any(count > 1 for count in process_count_by_endpoint.values()):
        return 1

    routed_sizes = {
        routed_process_dp_size(config.backend_for_role(process.endpoint_mode), process) for process in routable
    }
    if len(routed_sizes) > 1 and _connector_pairs_dp_ranks(config):
        return 1
    if len(routed_sizes) > 1:
        sizes = ", ".join(str(size) for size in sorted(routed_sizes))
        raise ValueError(f"vLLM Router requires one uniform node-local DP expansion factor; derived {sizes}")
    return next(iter(routed_sizes), 1)


@register_frontend("vllm-router")
class VLLMRouterFrontend(StaticRouterFrontend):
    """Route aggregate or P/D traffic to direct vLLM API servers."""

    type: ClassVar[str] = "vllm-router"
    required_backend: ClassVar[str | None] = "vllm"
    moriio_routing: ClassVar[Literal["discovery", "static"] | None] = "discovery"
    supports_mooncake_bootstrap: ClassVar[bool] = True
    # Router expands each node-local hybrid-LB pool into its DP ranks itself.
    expands_node_local_dp: ClassVar[bool] = True
    executable: ClassVar[tuple[str, ...]] = ("vllm-router",)
    pd_flag: ClassVar[str] = "--vllm-pd-disaggregation"
    process_name: ClassVar[str] = "vllm_router"

    def validate(self, config: Any) -> None:
        """Router expands unpinned URLs by one shared node-local DP factor.

        Every routable worker must be an independently addressable ``vllm serve``
        (``per_node`` DP), its GPU count must equal DP*TP*PP*PCP, and every pool
        must derive the same ``--intra-node-data-parallel-size``, unless
        the prefill API is pinned to a single Mooncake rank or both
        roles run a connector whose prefill returns its DP rank's transfer
        target, in which case differing pools route with no expansion.
        """
        resources = config.topology
        endpoint_gpu_counts: dict[str, int] = {
            "prefill": resources.gpus_per_prefill if resources.num_prefill else 0,
            "decode": resources.gpus_per_decode if resources.num_decode else 0,
            "agg": resources.gpus_per_agg if resources.num_agg else 0,
        }
        expansion_by_mode: dict[str, int] = {}
        has_multinode_pools = False
        for mode, gpu_count in endpoint_gpu_counts.items():
            if gpu_count <= 0:
                continue
            backend = config.backend_for_role(mode)
            if not backend.is_dp_mode(mode):
                expansion_by_mode[mode] = 1
                continue
            if backend.dp_launch_mode != "per_node":
                raise ValueError(
                    "frontend.type: vllm-router with data-parallel-size requires "
                    "backend.dp_launch_mode: per_node; deprecated per_gpu processes are "
                    "Dynamo registrations, not independently routable vLLM API servers"
                )
            try:
                configured_dp_size = backend._get_dp_size(mode)
                dp_size = int(configured_dp_size) if configured_dp_size is not None else 1
                if dp_size < 1:
                    raise ValueError(
                        f"vLLM {mode} data-parallel-size must be a positive integer; got {configured_dp_size!r}"
                    )
                replica_size = backend._get_model_parallel_size(mode)
            except (TypeError, ValueError) as exc:
                raise ValueError(str(exc)) from exc

            required_gpus = dp_size * replica_size
            if required_gpus != gpu_count:
                raise ValueError(
                    f"vLLM Router {mode} parallelism requires DP*TP*PP*PCP="
                    f"{dp_size}*{replica_size}={required_gpus} GPUs, "
                    f"but resources allocate {gpu_count} GPUs per worker"
                )

            local_gpu_count = min(gpu_count, resources.gpus_per_node)
            if backend.mooncake_rank_servers(mode):
                # Each pinned API must own a complete replica on one node.
                backend._get_local_dp_size(mode, local_gpu_count)
                continue
            if replica_size <= local_gpu_count and gpu_count > resources.gpus_per_node:
                has_multinode_pools = True
            if replica_size > local_gpu_count:
                expansion_by_mode[mode] = 1
            else:
                expansion_by_mode[mode] = backend._get_local_dp_size(mode, local_gpu_count)

        # A single global Router expansion cannot express later pools' DP-rank offsets.
        # Match node_local_data_parallel_size: any multi-node pool disables expansion.
        expansions = {1} if has_multinode_pools else set(expansion_by_mode.values())
        if len(expansions) > 1 and _connector_pairs_dp_ranks(config):
            expansions = {1}
        if len(expansions) > 1:
            detail = ", ".join(f"{mode}={size}" for mode, size in expansion_by_mode.items())
            raise ValueError(
                "vLLM Router has one --intra-node-data-parallel-size for all worker pools, "
                f"but the allocated topology derives different expansion factors: {detail}"
            )

        frontend_args = config.frontend.args or {}
        configured_expansion = frontend_args.get(
            "intra-node-data-parallel-size", frontend_args.get("intra_node_data_parallel_size")
        )
        derived_expansion = next(iter(expansions), 1)
        try:
            configured_expansion_value = int(configured_expansion) if configured_expansion is not None else None
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"frontend.args.intra-node-data-parallel-size must be an integer; got {configured_expansion!r}"
            ) from exc
        if configured_expansion_value is not None and configured_expansion_value != derived_expansion:
            raise ValueError(
                "frontend.args.intra-node-data-parallel-size conflicts with the allocated vLLM topology: "
                f"configured {configured_expansion}, derived {derived_expansion}"
            )

        if config.backend.discovers_workers():
            self._validate_discovery(config)
        elif any(
            config.backend.bootstrap_port_env(mode) is not None for mode, count in endpoint_gpu_counts.items() if count
        ):
            self._validate_bootstrap(config)

    def _validate_bootstrap(self, config: Any) -> None:
        """Rules for a connector whose prefill bootstrap server the Router queries (Mooncake).

        The Router hands each decode request the prefill's engine ID, so both roles
        run the connector, and it runs one ``--kv-connector`` for every pair.
        """
        validate_mooncake_workers(config)
        backend = config.backend
        frontend_args = {str(key).replace("_", "-"): value for key, value in (config.frontend.args or {}).items()}
        configured = frontend_args.get("kv-connector")
        derived = backend.bootstrap_connector("prefill")
        if configured is not None and str(configured) != derived:
            raise ValueError(
                f"frontend.args.kv-connector conflicts with the workers' connector: configured {configured}, "
                f"derived {derived}"
            )

    def _validate_discovery(self, config: Any) -> None:
        """Rules for a discovery connector (MoRI-IO): both roles on it, one router on the head node, a P/D topology.

        Workers register with the one ZMQ endpoint the router binds and are told
        the head node's address, so nginx fan-out and any other router placement
        would advertise a listener that does not exist.
        """
        backend = config.backend
        rows = {mode: backend.kv_connector_for_mode(mode) for mode in ("prefill", "decode")}
        if any(row is None or not row.discovery for row in rows.values()):
            names = ", ".join(f"{mode}={backend.connector_for_mode(mode)!r}" for mode in rows)
            raise ValueError(
                "a discovery connector must be set on both prefill and decode so the roles find each other "
                f"through the Router; got {names}"
            )
        try:
            read_modes = {mode: backend.discovery_read_mode(mode) for mode in rows}
        except TypeError as exc:
            raise ValueError(str(exc)) from exc
        # The Router keeps the first registered transfer_mode and drops workers that disagree,
        # so the other role never registers.
        if read_modes["prefill"] != read_modes["decode"]:
            raise ValueError(
                "MoRI-IO prefill and decode must set the same read_mode; "
                f"got prefill={read_modes['prefill']}, decode={read_modes['decode']}"
            )
        if config.topology.num_agg:
            raise ValueError(
                "a discovery connector requires a prefill/decode topology; aggregate workers transfer no KV"
            )
        if config.frontend.enable_multiple_frontends:
            raise ValueError(
                "vLLM Router discovery uses one registration endpoint; set frontend.enable_multiple_frontends: false"
            )
        if config.frontend.placement.location != "head":
            raise ValueError(
                "vLLM Router discovery advertises the head node to every worker; set frontend.placement.node: head"
            )

    def build_router_command(self, workers: list[RouterWorker], host: str, port: int, backend: Any) -> list[str]:
        """Add the Router's discovery contract when the workers register instead of being listed.

        vllm-project/router ``RouterArgs``: ``--kv-connector`` names the transfer
        connector the P/D pair runs and ``--vllm-discovery-address`` binds the ZMQ
        endpoint workers register with; it listens on every interface of the router node.
        """
        if backend.mooncake_rank_servers("prefill"):
            # Router expands unpinned URLs globally. Each rank server exposes only
            # local rank 0 at /query, irrespective of its global --data-parallel-rank.
            # Keep the original HTTP URLs intact for direct readiness probes.
            workers = [replace(w, url=f"{w.url}@0") if w.mode == "prefill" else w for w in workers]
        command = super().build_router_command(workers, host, port, backend)
        if not self.discovers_workers(backend):
            return command
        insertion = command.index("--host")
        command[insertion:insertion] = [
            "--kv-connector",
            str(backend.connector_for_mode("prefill")).lower(),
            "--vllm-discovery-address",
            f"0.0.0.0:{VLLM_DISCOVERY_PORT}",
        ]
        return command

    def probe_ready(
        self, host: str, port: int, expected_prefill: int, expected_decode: int, config: Any
    ) -> WorkerHealthResult:
        """Discovery mode polls the Router's ``/health``; static mode counts its ``/workers`` registry.

        Why the two differ: in discovery mode the Router keeps registered workers
        in a separate ``ServiceRegistry`` but still serves ``/workers`` and
        ``/get_server_info`` from the static list built from ``--prefill`` and
        ``--decode`` URLs, which is empty because none were given. The only place
        the discovery registry shows is ``/health``, which answers 503 "Waiting
        for discovered workers" until one prefill and one decode have registered
        (vllm-project/router 43140bc8e2, ``VllmPDRouter::health`` through
        ``discovery_is_ready``). That is weaker than the count-based gate the
        static path gets: with several workers per role, ``/health`` turns 200
        after the first of each, and the per-worker ``/health`` gate that follows
        proves the workers are up, not that the Router knows them all. The proper
        fix is upstream, in ``src/routers/router_manager.rs``: have ``/workers``
        merge the discovery registry with the same ``worker_type`` and ``stats``
        it reports for static workers. Once that ships, delete this override and
        the count-based ``/workers`` probe covers both modes.
        """
        if self.discovers_workers(config.backend):
            return probe_http_ok(host, port, "/health", "vLLM Router reports a registered prefill and decode worker")
        return super().probe_ready(host, port, expected_prefill, expected_decode, config)

    def build_bash_preamble(self, config: Any) -> str | None:
        """Run the recipe setup script in the vLLM Router container."""
        return setup_script_preamble(config)

    def get_backend_health_urls(
        self,
        backend: Any,
        backend_processes: list[Process],
        network_interface: str | None = None,
    ) -> list[str]:
        """Require every exact advertised base API to be accepting requests.

        Router can expand a partially ready hybrid-DP pool into the expected
        worker count before every base API has bound its port. This second gate
        closes that race before benchmark or eval traffic begins.
        """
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
        """Derive topology- and health-related Router arguments."""
        frontend_args = config.frontend.args or {}
        normalized_frontend_args = frontend_arg_names(frontend_args)
        managed_args: list[str] = []

        local_dp_size = node_local_data_parallel_size(config, backend_processes)
        configured_dp_size = frontend_args.get(
            "intra-node-data-parallel-size",
            frontend_args.get("intra_node_data_parallel_size"),
        )
        if configured_dp_size is not None and int(configured_dp_size) != local_dp_size:
            raise ValueError(
                "frontend.args.intra-node-data-parallel-size conflicts with the allocated vLLM topology: "
                f"configured {configured_dp_size}, derived {local_dp_size}"
            )
        if local_dp_size > 1 and configured_dp_size is None:
            managed_args.extend(["--intra-node-data-parallel-size", str(local_dp_size)])

        if "worker-startup-timeout-secs" not in normalized_frontend_args:
            health_check = config.health_check
            timeout_seconds = health_check.max_attempts * health_check.interval_seconds
            managed_args.extend(["--worker-startup-timeout-secs", str(timeout_seconds)])
        if self.queries_prefill_bootstrap(backend) and "kv-connector" not in normalized_frontend_args:
            managed_args.extend(["--kv-connector", backend.bootstrap_connector("prefill")])
        return managed_args

    def waits_for_workers_before_start(self, backend: Any) -> bool:
        """Wait for KV registration before the Router caches the prefill bootstrap answer.

        The Router reads each prefill's bootstrap ``/query`` once, while it starts, and
        keeps the answer (vllm-project/router db02f358, ``VllmPDRouter::new``). It exits
        when the server does not answer within 30 retries (about 4.5 minutes), and an
        answer from before the prefill's workers registered (in ``register_kv_caches``,
        vllm-project/vllm 96710245) holds no engine IDs, so decode requests then carry no
        ``kv_transfer_params`` and decode recomputes every prompt.
        """
        return self.queries_prefill_bootstrap(backend)

    def discovers_workers(self, backend: Any) -> bool:
        """Discovery mode when the P/D connector registers workers with the Router instead of being listed."""
        return backend.discovers_workers()

    def queries_prefill_bootstrap(self, backend: Any) -> bool:
        """Whether the Router reads each prefill's engine IDs from its bootstrap server (Mooncake)."""
        return backend.bootstrap_port_env("prefill") is not None

    def worker_bootstrap_port(self, backend: Any, process: Process) -> int | None:
        """Advertise vLLM's NIXL side-channel port for static P/D routing; discovered workers bring their own.

        A Mooncake prefill uses its engine's separately allocated bootstrap port.
        """
        if self.discovers_workers(backend):
            return None
        if self.queries_prefill_bootstrap(backend):
            return process.bootstrap_port
        return process.nixl_port

    def health_expectations(self, config: Any, processes: list[Process] | None) -> tuple[int, int, str]:
        """Router's /workers lists one entry per DP rank it expands each advertised URL into.

        In discovery mode readiness is the Router's ``/health``, which needs one
        registered prefill and one registered decode; the logical counts only
        describe the topology in the log.
        """
        logical_prefill, logical_decode, worker_desc = logical_health_expectations(config)
        if self.discovers_workers(config.backend):
            return logical_prefill, logical_decode, f"{worker_desc}, registering with the Router over ZMQ discovery"
        if processes is None:
            return logical_prefill, logical_decode, worker_desc
        expansion = node_local_data_parallel_size(config, processes)
        n_prefill = sum(
            (1 if process.dp_rank is not None else expansion)
            for process in processes
            if process.endpoint_mode == "prefill" and process.http_port > 0
        )
        n_decode = sum(
            expansion for process in processes if process.endpoint_mode in {"decode", "agg"} and process.http_port > 0
        )
        return n_prefill, n_decode, f"{n_prefill}P + {n_decode}D Router workers; logical workers: {worker_desc}"

    def worker_metrics_port(self, process: Process, runtime: Any) -> int | None:
        """Every node-local hybrid-LB pool has its own API and /metrics; a positive http_port marks one."""
        return process.http_port if process.http_port > 0 else None

    def worker_endpoint_port(self, process: Process, config: Any, runtime: Any) -> int | None:
        """Router-facing pools are addressable whether or not they are the endpoint's leader rank."""
        return process.http_port if process.http_port > 0 else None
