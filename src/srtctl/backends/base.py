# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Base classes and shared behavior for backend configurations.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Optional, TypeAlias

from marshmallow import ValidationError, fields

from srtctl.ports import DYN_SYSTEM_PORT_BASE, MOONCAKE_HTTP_METADATA_PORT, MOONCAKE_MASTER_PORT

if TYPE_CHECKING:
    from pathlib import Path

    from srtctl.backends.sglang import MooncakeKVStoreConfig
    from srtctl.backends.trtllm import TRTLLMMooncakeKVStoreConfig
    from srtctl.backends.vllm import VLLMFailoverConfig, VLLMMooncakeKVStoreConfig
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.schema import ProfilingConfig
    from srtctl.core.topology import Endpoint, NodePortAllocator, Process


WorkerMode: TypeAlias = Literal["prefill", "decode", "agg"]

# The Mooncake client config srtslurm renders from the mooncake-master service's
# options.store_config into log_dir at job start; log_dir is /logs in every worker.
MOONCAKE_STORE_CONFIG_FILENAME = "mooncake_store_config.json"


class BackendType(str, Enum):
    """Supported backend types."""

    SGLANG = "sglang"
    TRTLLM = "trtllm"
    VLLM = "vllm"
    MOCKER = "mocker"
    ATOM = "atom"
    TILERT = "tilert"
    TOKENSPEED = "tokenspeed"
    CUSTOM = "custom"


@dataclass
class SrunConfig:
    """Configuration for srun process launching.

    Attributes:
        mpi: MPI type (e.g., "pmix" for TRTLLM). None for non-MPI backends.
        oversubscribe: Use --oversubscribe flag (for MPI jobs).
        launch_per_endpoint: If True, launch one srun per endpoint (all nodes together).
                            If False, launch one srun per process (per node).
        cpu_bind: CPU binding mode (e.g., "verbose,none" for TRTLLM). None to omit.
        sequential_node_start: With launch_per_endpoint, how many endpoints that share a
                               leader node start at once, each batch gated on readiness.
                               0 starts every endpoint in parallel.
        kill_on_bad_exit: Pass ``--kill-on-bad-exit=1`` on every endpoint step, so one task
                          exiting non-zero ends the whole step (and srun exits) instead of
                          leaving the other ranks up with no engine behind them.
    """

    mpi: str | None = None
    oversubscribe: bool = False
    launch_per_endpoint: bool = False
    cpu_bind: str | None = None
    sequential_node_start: int = 0
    kill_on_bad_exit: bool = False


@dataclass(frozen=True)
class ProcessGroup:
    """One process-exporter group: every ``cmdline`` regexp must match the space-joined
    argv, or ``comm`` lists 15-character kernel task names."""

    name: str
    cmdline: tuple[str, ...] = ()
    comm: tuple[str, ...] = ()


class RoleSettings(ABC):  # noqa: B024 - its members are declared for the type checker only
    """What an engine reads from one role of the recipe (``roles.<role>``).

    ``srtctl.core.schema.RoleConfig`` inherits this data contract. Keeping the
    contract here lets the schema import engines without a cycle. Concrete
    dataclasses supply the fields and defaults.
    """

    if TYPE_CHECKING:
        # Read-only, as the frozen dataclass fields that implement them are; declared
        # only for the type checker so nothing shadows those fields at runtime.
        @property
        def env(self) -> Mapping[str, str]: ...

        @property
        def args(self) -> Mapping[str, Any]: ...

        @property
        def extra_args(self) -> Sequence[str]: ...

        @property
        def kv_events(self) -> bool | Mapping[str, Any] | None: ...

        @property
        def mooncake_store_config(self) -> Mapping[str, Any]: ...


class BoundRolesField(fields.Field):
    """Marshmallow field for an engine's ``roles``: bound by SrtConfig, never read from a recipe, never dumped."""

    def _deserialize(self, value: Any, attr: str | None, data: Mapping[str, Any] | None, **kwargs: Any) -> Any:
        raise ValidationError("roles are declared at the recipe's top level (roles.<role>), not on the engine")

    def _serialize(self, value: Any, attr: str | None, obj: Any, **kwargs: Any) -> None:
        return None


def role_for_mode(roles: Mapping[str, RoleSettings], mode: str) -> RoleSettings | None:
    """The role a worker mode runs under (``aggregated`` and ``agg`` are both the agg role)."""
    return roles.get("agg" if mode == "aggregated" else mode)


def role_args(roles: Mapping[str, RoleSettings], mode: str) -> dict[str, Any]:
    """``roles.<role>.args`` for a worker mode, as a fresh dict; empty when the role is absent."""
    role = role_for_mode(roles, mode)
    return dict(role.args) if role is not None else {}


def role_env(roles: Mapping[str, RoleSettings], mode: str) -> dict[str, str]:
    """``roles.<role>.env`` for a worker mode, as a fresh dict; empty when the role is absent."""
    role = role_for_mode(roles, mode)
    return dict(role.env) if role is not None else {}


def role_mooncake_store_config(roles: Mapping[str, RoleSettings], mode: str) -> dict[str, Any]:
    """``roles.<role>.mooncake_store_config`` for a worker mode, as a fresh dict; empty when the role is absent."""
    role = role_for_mode(roles, mode)
    return dict(role.mooncake_store_config) if role is not None else {}


def role_kv_events(roles: Mapping[str, RoleSettings], mode: str, defaults: Mapping[str, Any]) -> dict[str, Any] | None:
    """``roles.<role>.kv_events`` for a worker mode over ``defaults``; None when the role publishes none."""
    role = role_for_mode(roles, mode)
    kv_events = role.kv_events if role is not None else None
    if not kv_events:
        return None
    if kv_events is True:
        return dict(defaults)
    return {**defaults, **kv_events}


class Backend(ABC):
    """Abstract base class for backend configurations.

    Concrete frozen dataclasses inherit optional defaults and implement the launch hooks.
    Each backend is responsible for:
    1. Allocating logical endpoints (serving units)
    2. Converting endpoints to physical processes
    3. Building commands to start those processes
    """

    #: A required frontend for engines that implement only one serving topology; None allows any frontend.
    required_frontend: ClassVar[str | None] = None

    #: Path where the engine's own HTTP server serves Prometheus text. Frontends
    #: whose workers are the engine's own server (``direct``) scrape it; see
    #: ``Frontend.worker_metrics_path``.
    prometheus_metrics_path: ClassVar[str] = "/metrics"
    #: Path a gRPC-mode worker serves Prometheus text at on ``Process.grpc_http_port``;
    #: ``None`` when the engine's gRPC server has no HTTP listener.
    grpc_metrics_path: ClassVar[str | None] = None
    #: Environment that turns on the engine's own NVTX ranges; the automatic nsys
    #: preset (``observability.nsys``) sets it on every worker it wraps.
    nvtx_environment: ClassVar[Mapping[str, str]] = {}
    #: Semantic process target name (``main``, ``engine``, ``rank``) -> cmdline
    #: substring matched on the worker node by ``kill`` (with ``process:``) and
    #: ``freeze`` chaos events.
    fault_process_targets: ClassVar[Mapping[str, str]] = {}

    def fault_process_target(self, target: str) -> str | None:
        """Resolve a semantic process target (``main``, ``engine``, or ``rank``) to a cmdline substring."""
        return self.fault_process_targets.get(target)

    @property
    @abstractmethod
    def type(self) -> str:
        """Backend type identifier."""
        raise NotImplementedError

    @property
    def mooncake_kv_store(
        self,
    ) -> "MooncakeKVStoreConfig | VLLMMooncakeKVStoreConfig | TRTLLMMooncakeKVStoreConfig | None":
        """The recipe's Mooncake KV store block, or None when the engine has none.

        Set, it implies the mooncake-master service and the MOONCAKE_* worker
        environment from get_mooncake_worker_env.
        """
        return None

    @property
    def failover(self) -> "VLLMFailoverConfig | None":
        """Shadow engine recovery, or None when the engine has none.

        Set, it implies the gms service and the per-worker environment from
        get_failover_environment.
        """
        return None

    #: process-exporter groups for this engine's processes, in match order (first match
    #: wins): a child that retitles itself or a launcher that wraps a module precedes the
    #: handler whose command line it would otherwise share.
    process_exporter_groups: ClassVar[tuple[ProcessGroup, ...]] = ()

    if TYPE_CHECKING:
        # Bound recipe roles; concrete frozen dataclasses own the field and its serialization.
        # Read-only like that field, and declared only for the type checker.
        @property
        def roles(self) -> Mapping[str, RoleSettings]: ...

    def get_srun_config(self) -> SrunConfig:
        """Get srun configuration for this backend.

        Returns SrunConfig with MPI settings and launch strategy.
        """
        return SrunConfig()

    def launch_settings(self) -> dict[str, str]:
        """Engine-specific launch inputs displayed by dry-run, beyond role args and environment."""
        return {}

    def fatal_log_patterns(self, mode: WorkerMode) -> tuple[str, ...]:
        """Regular expressions that, printed in a worker's log, mean the engine is gone.

        The process monitor fails a critical worker whose srun step is still
        running when a new log line matches one of these (see
        ``ManagedProcess.fatal_log_patterns``). Engines whose step exits with the
        engine answer ``()``; an engine behind a launcher that keeps the step
        alive names the lines the launcher prints once the engine has died.
        """
        return ()

    def get_config_for_mode(self, mode: WorkerMode) -> dict[str, Any]:
        """The role's engine arguments (``roles.<role>.args``) for a worker mode (prefill/decode/agg)."""
        return role_args(self.roles, mode)

    def get_environment_for_mode(self, mode: WorkerMode) -> dict[str, str]:
        """The role's environment (``roles.<role>.env``) for a worker mode, before engine defaults."""
        return role_env(self.roles, mode)

    @abstractmethod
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
    ) -> list["Endpoint"]:
        """Allocate logical endpoints based on resource requirements.

        ``gpu_indices_by_mode`` carries ``roles.<role>.gpu_indices``: the physical
        GPU set of each worker slot on a node of that mode.
        ``colocated_decode`` carries ``roles.decode.nodes: colocate``.
        """
        raise NotImplementedError

    @abstractmethod
    def endpoints_to_processes(
        self,
        endpoints: list["Endpoint"],
        base_sys_port: int = DYN_SYSTEM_PORT_BASE,
        port_allocator: Optional["NodePortAllocator"] = None,
        frontend_type: str = "dynamo",
        dynamo_sidecar: bool = False,
    ) -> list["Process"]:
        """Convert logical endpoints to physical processes."""
        raise NotImplementedError

    @abstractmethod
    def build_worker_command(
        self,
        process: "Process",
        endpoint_processes: list["Process"],
        runtime: "RuntimeContext",
        frontend_type: str = "dynamo",
        nsys_prefix: list[str] | None = None,
        dump_config_path: Optional["Path"] = None,
        profiling: "ProfilingConfig | None" = None,
    ) -> list[str]:
        """Build command to start a worker process."""
        raise NotImplementedError

    def get_process_environment(self, process: "Process") -> dict[str, str]:
        """Get process-specific environment variables.

        Unlike get_environment_for_mode() which returns static env vars per mode,
        this method returns dynamic env vars that depend on the specific process
        (e.g., unique ports allocated to each worker).

        Args:
            process: The process to get environment for.

        Returns:
            Dict of environment variable names to values.
        """
        return {}

    def get_launch_environment(self, process: "Process", runtime: "RuntimeContext", config: Any) -> dict[str, str]:
        """Worker environment that depends on the run (paths, the bound port), beneath the recipe's own environment.

        ``get_process_environment`` sees only the process and overrides the recipe;
        this hook also gets the runtime and the recipe (``SrtConfig``), and any
        variable it returns can be overridden by ``roles.<role>.env`` or
        ``environment``.
        """
        return {}

    def preview_launch_environment(self, config: Any, model_arg: str) -> dict[str, str]:
        """``get_launch_environment`` as far as the recipe alone decides it, for dry-run.

        ``model_arg`` is the model as the worker will see it. A value only the run
        knows is a ``<placeholder>``.
        """
        return {}

    def get_kv_events_config_for_mode(self, mode: WorkerMode) -> dict[str, Any] | None:
        """``roles.<role>.kv_events`` for a worker mode over the engine's defaults; None when it publishes none.

        A worker gets an allocated KV-events port whether or not its role
        publishes, so this, not ``Process.kv_events_port``, says whether it does.
        """
        return None

    def get_mooncake_worker_env(
        self, infra_node_ip: str, local_hostname: str, mode: WorkerMode | None = None
    ) -> dict[str, str]:
        """MOONCAKE_* environment for a worker; empty when mooncake_kv_store is None.

        - MOONCAKE_LOCAL_HOSTNAME defaults to the worker's resolved IP, but the
          user can override it in mooncake_kv_store.env if they need something
          custom (e.g. a specific RDMA NIC IP).
        - MOONCAKE_MASTER and MOONCAKE_TE_META_DATA_SERVER are always set by
          srtslurm to point at the infra-node mooncake_master, and override any
          user-supplied value (the user can't know the infra IP at config time).

        Args:
            infra_node_ip: Resolved IP of the infra node where mooncake_master runs.
            local_hostname: Resolved IP of the worker's own node, for peer-to-peer
                transfers. Defaults to the worker's primary network interface IP.
            mode: The worker's mode, for engines whose client config differs by role.
        """
        store = self.mooncake_kv_store
        if store is None:
            return {}
        return {
            "MOONCAKE_LOCAL_HOSTNAME": local_hostname,
            **store.env,
            "MOONCAKE_MASTER": f"{infra_node_ip}:{MOONCAKE_MASTER_PORT}",
            "MOONCAKE_TE_META_DATA_SERVER": f"http://{infra_node_ip}:{MOONCAKE_HTTP_METADATA_PORT}/metadata",
        }

    def mooncake_store_configs(self, infra_node_ip: str, served_model_name: str) -> dict[str, dict[str, Any]]:
        """Mooncake client configs to write into log_dir before workers start, by file name.

        log_dir is mounted at /logs in every worker, where get_mooncake_worker_env
        points the engine's config path variable (MOONCAKE_CONFIG_PATH; SGLang's
        HiCache client: SGLANG_HICACHE_MOONCAKE_CONFIG_PATH). Empty for an engine
        that reads its Mooncake settings from the MOONCAKE_* environment instead.
        ``served_model_name`` is the name the workers serve, for engines that key the
        pool by the model.
        """
        return {}

    def get_failover_environment(self, process: "Process", job_id: str) -> dict[str, str]:
        """Shadow engine recovery environment for a worker; empty when failover is None."""
        return {}

    def should_set_visible_devices(self) -> bool:
        """Whether the worker stage pins each process to its GPUs with the cluster's device mask.

        The variable is the cluster's ``visible_devices_env`` (CUDA_VISIBLE_DEVICES,
        ROCR_VISIBLE_DEVICES). True for engines that read the environment; an
        engine that takes its devices on the command line answers False.
        """
        return True

    def get_served_model_name(self, default: str) -> str:
        """Get served model name from backend config, or return default."""
        return default

    def get_metrics_path(self, mode: WorkerMode) -> str | None:
        """Effective native worker metrics path for a mode; None when it publishes no metrics."""
        return self.grpc_metrics_path if self.is_grpc_mode(mode) else self.prometheus_metrics_path

    def is_grpc_mode(self, mode: WorkerMode) -> bool:
        """Whether the mode's workers serve gRPC instead of HTTP.

        A static router reads it to advertise ``grpc://`` worker URLs. Defaults
        to ``False``; override for an engine with a gRPC server.
        """
        return False

    def direct_worker_scheme(self, mode: WorkerMode) -> str:
        """URL transport of the engine's native workers behind a static router."""
        return "grpc" if self.is_grpc_mode(mode) else "http"

    def router_worker_address(self, process: "Process", frontend_node: str | None = None) -> tuple[str, int] | None:
        """Listener node and port advertised to a router, or None for an unrouted rank.

        Native HTTP/gRPC listeners belong to the worker node. Engines whose
        connections terminate at the gateway override this without changing
        the physical worker's node or HTTP port.
        """
        return (process.node, process.http_port) if process.http_port > 0 else None

    def owns_dp_ranks(self, process: "Process") -> bool:
        """Whether this worker process runs data-parallel ranks of its own and exports their metrics.

        A custom benchmark gets one metrics URL per logical worker leader, plus
        every follower for which this is true. Defaults to ``False``: a
        follower rank reports through its leader.
        """
        return False

    def runs_dynamo_sidecar(self, process: "Process", endpoint_processes: list["Process"]) -> bool:
        """In Dynamo sidecar mode (``dynamo.sidecar``), whether this process launches a Dynamo sidecar.

        A sidecar starts the Dynamo runtime's system status server on
        ``DYN_SYSTEM_PORT`` (``Process.sys_port``), which serves the runtime's
        ``/metrics``; a process that runs only the native engine binds nothing
        there. ``endpoint_processes`` are every process of the same logical
        worker, as the command builder sees them. Defaults to ``False``: an
        engine without sidecar support runs none.
        """
        return False

    def sidecar_engine_metrics_port(self, process: "Process", endpoint_processes: list["Process"]) -> int | None:
        """In Dynamo sidecar mode, the allocated port the native engine serves Prometheus on.

        The engine serves it at ``prometheus_metrics_path`` on this process's
        node. ``None`` when the process's engine serves no Prometheus endpoint
        (the default, and every engine without sidecar support).
        """
        return None
