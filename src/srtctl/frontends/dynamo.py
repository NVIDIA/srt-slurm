# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Dynamo frontend implementation.

Uses NATS/etcd for communication between frontend and backend workers.
"""

import logging
import shlex
import threading
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import requests
import yaml

from srtctl.backends.tilert import TileRTBackend
from srtctl.backends.vllm import VLLMBackend
from srtctl.core.health import WorkerHealthResult, check_dynamo_health
from srtctl.core.observability_nsys import wrap_observability_nsys
from srtctl.core.schema import build_otel_env, container_creation_env
from srtctl.core.slurm import start_srun_process
from srtctl.frontends.base import logical_health_expectations, numactl_prefix, register_frontend
from srtctl.frontends.dynamic_frontend import DynamicFrontend
from srtctl.services.config import ServiceConfig
from srtctl.services.implicit import (
    ETCD_SERVICE_NAME,
    NATS_SERVICE_NAME,
    EffectiveService,
    discovery_env,
    infra_placement,
    nats_implied_reasons,
)
from srtctl.services.otel import OTEL_SERVICE_NAME, lifecycle_otel_env

if TYPE_CHECKING:
    from srtctl.backends.base import WorkerMode
    from srtctl.core.processes import ManagedProcess
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.topology import Process

logger = logging.getLogger(__name__)

ROUTER_POLICY_CONFIG_FILENAME = "router_policy_config.yaml"
ROUTER_POLICY_CONFIG_CONTAINER_PATH = f"/logs/{ROUTER_POLICY_CONFIG_FILENAME}"
# Since ai-dynamo/dynamo#16454 (a789babbe3) /health is status-only unless asked for its instance list.
HEALTH_INSTANCES_ENDPOINT = "/health?instances=true"


def router_policy_config_path(router_policy_config: dict[str, Any] | str | None) -> str | None:
    """Container path passed as ``--router-policy-config`` for ``frontend.router_policy_config``.

    An inline mapping is the file srtctl writes into the log directory. A string is the
    user's own file: relative to ``/configs`` (srtctl's ``configs/`` directory), or absolute.
    """
    if router_policy_config is None:
        return None
    if isinstance(router_policy_config, dict):
        return ROUTER_POLICY_CONFIG_CONTAINER_PATH
    path = router_policy_config.strip()
    return path if path.startswith("/") else f"/configs/{path}"


def _vllm_mode_config(backend: VLLMBackend, mode: str) -> dict[str, Any]:
    """The recipe's vLLM args (``roles.<role>.args``) for a health mode name (prefill, decode, aggregated)."""
    return backend.get_config_for_mode(cast("WorkerMode", "agg" if mode == "aggregated" else mode))


def vllm_data_parallel_size(config: Any, mode: str, backend: VLLMBackend | None = None) -> int:
    """Return vLLM data parallel size for a mode, defaulting to one.

    ``backend`` overrides ``config.backend``, so a role-specific prefill engine counts
    with its own role's arguments.
    """
    backend = backend if backend is not None else config.backend
    if not isinstance(backend, VLLMBackend):
        return 1
    mode_config = _vllm_mode_config(backend, mode)
    return int(mode_config.get("data-parallel-size") or mode_config.get("data_parallel_size") or 1)


def vllm_health_entries(
    config: Any,
    mode: str,
    logical_workers: int,
    backend_processes: list["Process"] | None,
    backend: VLLMBackend | None = None,
) -> int:
    """Return expected Dynamo generate registrations for a vLLM worker mode.

    Per-GPU DP launch registers one entry per DP rank; per-node launch registers
    one entry per node-local process, or one per logical worker when a replica
    spans nodes. ``backend`` overrides ``config.backend`` for role-specific engines.
    """
    backend = backend if backend is not None else config.backend
    if not isinstance(backend, VLLMBackend):
        return logical_workers
    dp_size = vllm_data_parallel_size(config, mode, backend)
    if dp_size > 1 and backend.dp_launch_mode == "per_node":
        if backend_processes is None:
            raise ValueError("backend_processes are required for per-node DP health expectations")
        endpoint_mode = "agg" if mode == "aggregated" else mode
        mode_processes = [process for process in backend_processes if process.endpoint_mode == endpoint_mode]
        if not mode_processes:
            return 0

        mode_config = _vllm_mode_config(backend, mode)
        tp_size = int(mode_config.get("tensor-parallel-size") or mode_config.get("tensor_parallel_size") or 1)
        pp_size = int(mode_config.get("pipeline-parallel-size") or mode_config.get("pipeline_parallel_size") or 1)
        local_gpu_count = len(mode_processes[0].gpu_indices)
        spans_nodes = tp_size * pp_size > local_gpu_count
        if spans_nodes:
            return logical_workers
        return len(mode_processes)

    return logical_workers * dp_size


def dynamo_sidecar_health_entries(config: Any, processes: list["Process"]) -> tuple[int, int]:
    """Return expected Dynamo generate registrations, as (prefill, decode), in sidecar mode.

    Each sidecar registers its own generate instance, so a worker counts once for
    every process its backend runs a sidecar on: every node that hosts SGLang Rust
    listeners, or a TensorRT-LLM worker's leader. Aggregate workers count as decode.
    """
    endpoints: dict[tuple[str, int], list[Process]] = {}
    for process in processes:
        endpoints.setdefault((process.endpoint_mode, process.endpoint_index), []).append(process)
    n_prefill = n_decode = 0
    for (mode, _index), endpoint_processes in endpoints.items():
        backend = config.backend_for_role(mode)
        sidecars = sum(backend.runs_dynamo_sidecar(process, endpoint_processes) for process in endpoint_processes)
        if mode == "prefill":
            n_prefill += sidecars
        else:
            n_decode += sidecars
    return n_prefill, n_decode


@register_frontend("dynamo")
class DynamoFrontend(DynamicFrontend):
    """Dynamo frontend implementation.

    Uses dynamo.frontend module with NATS/etcd for worker discovery.
    Health checks via /health endpoint. The dynamo.* recipe rules (sidecar,
    failover, router_policy_config) are dynamo-config validations and stay in the
    schema.
    """

    type: ClassVar[str] = "dynamo"
    # dynamo.<engine> workers register over the request plane; they bind no OpenAI port.
    worker_launch: ClassVar[Literal["dynamo", "direct"]] = "dynamo"
    runs_dynamo: ClassVar[bool] = True
    accepts_log_dir: ClassVar[bool] = True
    profiling_control_prefix: ClassVar[str] = "/engine/control"
    # Workers register over etcd (and NATS when a plane rides on it). ``--direct`` keeps discovery in-process.
    uses_discovery_plane: ClassVar[bool] = True

    def get_managed_frontend_args(
        self, config: Any, backend: Any, backend_processes: list["Process"], runtime: "RuntimeContext"
    ) -> list[str]:
        """Frontend flags derived from the allocated topology, ahead of ``frontend.args``; none with discovery."""
        return []

    def worker_metrics_port(self, process: "Process", runtime: "RuntimeContext") -> int | None:
        """Every rank runs the Dynamo system status server (health, metrics) on its system port.

        A Dynamo sidecar job does not ask this: only some ranks run a sidecar and the native
        engine serves its own metrics, so the backend answers (``sidecar_worker_metrics_targets``).
        """
        return process.sys_port if process.sys_port > 0 else None

    def worker_endpoint_port(self, process: "Process", config: Any, runtime: "RuntimeContext") -> int | None:
        """One endpoint per logical worker: the leader's system port, or the native engine's port when it serves gRPC."""
        if not process.is_leader:
            return None
        port = process.http_port if config.dynamo.sidecar or self.dials_native_grpc else process.sys_port
        return port if port > 0 else None

    def profiling_control_port(self, process: "Process", config: Any, runtime: "RuntimeContext") -> int | None:
        """Iteration-triggered captures are controlled per rank on the system port."""
        return process.sys_port if process.sys_port > 0 else None

    def profiling_control_is_leader_only(self, config: Any) -> bool:
        """A Dynamo sidecar exposes one control server per logical endpoint, on its leader."""
        return bool(config.dynamo.sidecar)

    def worker_ready_port(self, process: "Process") -> int:
        """DYN_SYSTEM_PORT: the per-worker axum server reports /health once registered."""
        return process.sys_port

    def implied_services(self, config: Any) -> list[EffectiveService]:
        """Discovery and lifecycle tracing, independent of the observability preset.

        The default request plane is tcp and KV events go over direct ZMQ, so a
        plain Dynamo job needs only etcd for discovery; a recipe declares a
        ``nats`` service to force one anyway. The collector is independent of
        the discovery planes and the observability preset.
        """
        collector = EffectiveService(
            ServiceConfig(name=OTEL_SERVICE_NAME, type="otel-collector"),
            implicit=True,
            reason="Dynamo lifecycle tracing (independent of observability.enabled)",
        )
        placement = infra_placement(config)
        implied: list[EffectiveService] = []
        if self.uses_discovery_plane:
            implied.append(
                EffectiveService(
                    ServiceConfig(name=ETCD_SERVICE_NAME, type="etcd", placement=placement),
                    implicit=True,
                    reason="frontend.type dynamo",
                )
            )
        implied.append(collector)
        nats_reasons = nats_implied_reasons(config)
        if nats_reasons:
            nats_options = {}
            if config.nats_max_payload_mb is not None:
                nats_options["max_payload_mb"] = config.nats_max_payload_mb
            implied.append(
                EffectiveService(
                    ServiceConfig(name=NATS_SERVICE_NAME, type="nats", placement=placement, options=nats_options),
                    implicit=True,
                    reason=", ".join(nats_reasons),
                )
            )
        return implied

    def parse_health(
        self,
        response_json: dict,
        expected_prefill: int,
        expected_decode: int,
    ) -> WorkerHealthResult:
        """Count the generate instances in a Dynamo /health instance listing (see ``probe_ready``)."""
        return check_dynamo_health(response_json, expected_prefill, expected_decode)

    def probe_ready(
        self, host: str, port: int, expected_prefill: int, expected_decode: int, config: Any
    ) -> WorkerHealthResult:
        """Count instances from ``/health``, asking ``/health?instances=true`` when it answers status-only.

        Frontends before ai-dynamo/dynamo#16454 always list instances in ``/health`` and get the one
        request they always got; newer ones answer ``{"status": "healthy", "stage": "ready"}`` there.
        """
        for endpoint in (self.health_endpoint, HEALTH_INSTANCES_ENDPOINT):
            response = requests.get(f"http://{host}:{port}{endpoint}", timeout=5.0)
            if response.status_code != 200:
                return WorkerHealthResult(ready=False, message=f"{endpoint} returned HTTP {response.status_code}")
            body = response.json()
            if "instances" in body:
                break
        return self.parse_health(body, expected_prefill, expected_decode)

    def health_expectations(self, config: Any, processes: list["Process"] | None) -> tuple[int, int, str]:
        """Dynamo's /health counts registered generate instances.

        A vLLM worker registers one per DP rank (per_gpu launch) or one per
        node-local process (per_node launch). With native-gRPC sidecars, another
        engine registers one per sidecar (``dynamo_sidecar_health_entries``);
        otherwise it registers one per logical worker. Role-specific engines count
        per role: a vLLM prefill engine keeps the vLLM rules, and a TileRT decode
        engine registers one per front process (``engine.dynamo.front_procs``).
        """
        logical_prefill, logical_decode, worker_desc = logical_health_expectations(config)
        if (
            getattr(config, "has_role_backends", False)
            and config.topology.num_agg == 0
            and not isinstance(config.backend, VLLMBackend)
        ):
            # Role-specific engines behind the Dynamo frontend: the serving role is not
            # vLLM, but the prefill role may still run vLLM workers that register
            # in-process, and the decode engine names its own registrations.
            n_prefill = logical_prefill
            prefill_backend = config.backend_for_role("prefill")
            if isinstance(prefill_backend, VLLMBackend):
                n_prefill = vllm_health_entries(config, "prefill", logical_prefill, processes, backend=prefill_backend)
            decode_backend = config.backend_for_role("decode")
            n_decode = (
                decode_backend.dynamo_decode_registrations(logical_decode)
                if isinstance(decode_backend, TileRTBackend)
                else logical_decode
            )
            return (
                n_prefill,
                n_decode,
                f"{n_prefill}P + {n_decode}D Dynamo generate instances; logical workers: {worker_desc}",
            )
        if not isinstance(config.backend, VLLMBackend):
            if processes is None or not (config.dynamo.sidecar or self.dials_native_grpc):
                return logical_prefill, logical_decode, worker_desc
            n_prefill, n_decode = dynamo_sidecar_health_entries(config, processes)
            kind = "Dynamo sidecars" if config.dynamo.sidecar else "directly dialed engines"
            return n_prefill, n_decode, f"{n_prefill}P + {n_decode}D {kind}; logical workers: {worker_desc}"
        if config.topology.num_agg > 0:
            n_prefill = 0
            n_decode = vllm_health_entries(config, "aggregated", logical_decode, processes)
        else:
            n_prefill = vllm_health_entries(config, "prefill", logical_prefill, processes)
            n_decode = vllm_health_entries(config, "decode", logical_decode, processes)
        return (
            n_prefill,
            n_decode,
            f"{n_prefill}P + {n_decode}D Dynamo generate instances; logical workers: {worker_desc}",
        )

    def start_frontends(
        self,
        topology: Any,  # FrontendTopology
        runtime: "RuntimeContext",
        config: Any,  # SrtConfig
        backend: Any,  # Backend
        backend_processes: list["Process"],
        stop_event: "threading.Event | None" = None,  # unused: returns immediately
    ) -> list["ManagedProcess"]:
        """Start dynamo frontends on designated nodes."""
        from srtctl.core.processes import FRONTEND_TERMINATE_TIMEOUT_SECONDS, ManagedProcess

        processes: list[ManagedProcess] = []
        frontend_args = dict(config.frontend.args or {})
        router_policy_config = config.frontend.router_policy_config
        if isinstance(router_policy_config, dict):
            policy_path = runtime.log_dir / ROUTER_POLICY_CONFIG_FILENAME
            policy_path.write_text(yaml.safe_dump(router_policy_config, sort_keys=False))
            logger.info("Dynamo router policy config written to %s", policy_path)
        policy_container_path = router_policy_config_path(router_policy_config)
        if policy_container_path is not None:
            frontend_args["router-policy-config"] = policy_container_path

        for idx, node in enumerate(topology.frontend_nodes):
            logger.info("Starting dynamo frontend %d on %s", idx, node)

            frontend_log = runtime.log_dir / f"{node}_frontend_{idx}.out"
            # srun opens --output on the node that runs the step; the orchestrator copies it to frontend_log.
            srun_output = (
                frontend_log if runtime.frontend_log_dir is None else runtime.frontend_log_dir / frontend_log.name
            )
            cmd = ["python3", "-m", "dynamo.frontend", f"--http-port={topology.frontend_port}"]
            cmd.extend(self.get_managed_frontend_args(config, backend, backend_processes, runtime))
            cmd.extend(self.get_frontend_args_list(frontend_args))

            automatic_nsys = getattr(config, "observability_nsys_enabled", False) is True
            nsys_env: dict[str, str] = {}
            if automatic_nsys:
                cmd, nsys_env = wrap_observability_nsys(
                    cmd,
                    config=config,
                    log_dir=runtime.log_dir,
                    report_name=f"frontend/{node}_frontend_{idx}",
                    frontend=True,
                )
                logger.info("Observability: nsys on frontend %d and all worker ranks", idx)

            cmd = numactl_prefix(config) + cmd

            env_to_set = {
                **(discovery_env(config, runtime) if self.uses_discovery_plane else {}),
                "DYN_REQUEST_PLANE": config.dynamo.request_plane,
                "DYN_SKIP_SGLANG_LOG_FORMATTING": "1",
            }
            if config.dynamo.event_plane:
                env_to_set["DYN_EVENT_PLANE"] = config.dynamo.event_plane

            # Add OTEL env vars (before frontend env so OTEL_SERVICE_NAME can be overridden)
            env_to_set.update(lifecycle_otel_env(config.services, runtime.head_node_ip, "frontend"))
            env_to_set.update(build_otel_env(config.observability, "frontend"))
            env_to_set.update(nsys_env)

            # Add global recipe environment, including values derived from
            # dynamo.source.wheel, before frontend-specific overrides.
            env_to_set.update(runtime.environment)

            # Add frontend env from config
            if config.frontend.env:
                env_to_set.update(config.frontend.env)

            # Build bash preamble (setup script + dynamo install)
            bash_preamble = self._build_preamble(config)

            step_name = f"frontend_{idx}"
            proc = start_srun_process(
                command=cmd,
                nodelist=[node],
                output=str(srun_output),
                container_image=str(runtime.container_image),
                reuse_container=runtime.reuse_container,
                container_prepare_timeout_seconds=runtime.container_prepare_timeout_seconds,
                container_mounts=runtime.container_mounts,
                env_to_set=env_to_set,
                bash_preamble=bash_preamble,
                # Frontend container runs the dynamo install (see _build_preamble), whose
                # cold build needs root inside the container. Remap via enroot env var.
                srun_export_env=container_creation_env(config),
                srun_options=runtime.srun_options,
                # TODO(jthomson): I don't have the faintest clue of
                # why this is needed in later versions of Dynamo, but it is.
                mpi="pmix",
                het_group=runtime.nodes.het_group_for(node),
                step_name=step_name,
            )

            processes.append(
                ManagedProcess(
                    name=step_name,
                    popen=proc,
                    log_file=frontend_log,
                    node=node,
                    critical=True,
                    terminate_timeout=(
                        config.observability.nsys.terminate_timeout
                        if automatic_nsys
                        else FRONTEND_TERMINATE_TIMEOUT_SECONDS
                    ),
                    signal_full=not automatic_nsys,
                    step_name=step_name,
                )
            )

        return processes

    def _build_preamble(self, config: Any) -> str | None:
        """Build bash preamble for dynamo frontend processes."""
        parts = []

        # Custom setup script
        setup_script = getattr(config, "setup_script", None)
        if isinstance(setup_script, str) and setup_script:
            script_name = shlex.quote(setup_script)
            parts.append(
                f"setup_script={script_name} && "
                'script_path="/configs/${setup_script}" && '
                'patch_script_path="/configs/patches/${setup_script}" && '
                'echo "Running setup script: ${script_path} (fallback ${patch_script_path})" && '
                'if [ -f "${script_path}" ]; then bash "${script_path}"; '
                'elif [ -f "${patch_script_path}" ]; then bash "${patch_script_path}"; '
                'else echo "WARNING: ${script_path} or ${patch_script_path} not found"; fi'
            )

        # Dynamo installation (required for dynamo frontend)
        # Skip if dynamo.install is False (container already has dynamo installed)
        if config.dynamo.install:
            parts.append(config.dynamo.get_install_commands())

        if not parts:
            return None

        return " && ".join(parts)
