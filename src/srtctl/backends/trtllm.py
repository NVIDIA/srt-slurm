# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import builtins
import copy
import math
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple

import yaml
from marshmallow import Schema
from marshmallow_dataclass import dataclass
from pydantic import TypeAdapter
from pydantic import ValidationError as PydanticValidationError

from srtctl.backends.base import (
    Backend,
    BoundRolesField,
    ProcessGroup,
    RoleSettings,
    WorkerMode,
    role_env,
    role_for_mode,
    role_kv_events,
    role_mooncake_store_config,
)
from srtctl.backends.sidecar import build_sidecar_launch_command, get_dynamo_sidecar_config, sidecar_grpc_port
from srtctl.ports import DYN_SYSTEM_PORT_BASE, TRTLLM_DIST_INIT_PORTS

if TYPE_CHECKING:
    from srtctl.backends.base import SrunConfig
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.schema import DynamoConfig, ProfilingConfig
    from srtctl.core.topology import Endpoint, NodePortAllocator, Process
    from srtctl.services.mooncake import MooncakeView


_PYDANTIC_BOOL = TypeAdapter(bool)


def _parse_trtllm_bool(value: Any) -> bool:
    """Parse a boolean flag using Pydantic v2 coercion, matching TensorRT-LLM's ``LlmArgs`` / ``KVEventsConfig``."""
    try:
        return bool(_PYDANTIC_BOOL.validate_python(value))
    except PydanticValidationError:
        return False


# TRT-LLM's Mooncake Store KV connector: the preset name and the module it resolves to.
# TRT-LLM recognizes the connector by the resolved module (``registry.uses_connector``);
# the preset fills ``connector_module`` only when the config leaves it unset.
TRTLLM_MOONCAKE_STORE_CONNECTOR = "mooncake-store"
TRTLLM_MOONCAKE_STORE_MODULE = "tensorrt_llm._torch.pyexecutor.connectors.mooncake_store"

# A role's ``role`` in its Mooncake client config when the recipe does not set one.
# Context servers read and write the pool; generation servers only lend their
# segment, since prompt KV reaches them over the cache transceiver.
TRTLLM_MOONCAKE_DEFAULT_ROLES: dict[str, str] = {"prefill": "both", "agg": "both", "decode": "capacity"}
TRTLLM_MOONCAKE_STORE_ROLES = frozenset({"both", "producer", "consumer", "capacity"})

# Client config keys every server of one pool must agree on, so ``roles.<role>.mooncake_store_config``
# cannot set them: they stay in the ``mooncake-master`` service's ``options.store_config``.
TRTLLM_MOONCAKE_POOL_KEYS: tuple[str, ...] = (
    "model_key",
    "namespace",
    "metadata_server",
    "protocol",
    "master_server_address",
)

# Keys of the ``kv_connector_config.mooncake_store`` block that the client config does
# not read; TRT-LLM would drop them silently.
_TRTLLM_MOONCAKE_BLOCK_ONLY_KEYS: dict[str, str] = {
    "segment_size": "the client config calls it global_segment_size",
    "pool": "srtctl points every role at the mooncake-master service",
    "run_dir": "srtctl hands each role its config through MOONCAKE_CONFIG_PATH",
    "master_timeout": "srtctl starts the master before the workers",
}

# TRT-LLM parses sizes in its Mooncake client config with ``parse_size(...,
# strict_units=True)``: byte counts or binary units only. ``GB``/``MB`` are refused
# because vLLM's reader of the same file scales them by 1024 and TRT-LLM's by 1000.
_TRTLLM_MOONCAKE_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")
_TRTLLM_MOONCAKE_SIZE_UNITS: dict[str, int] = {
    "": 1,
    "b": 1,
    "kib": 1 << 10,
    "mib": 1 << 20,
    "gib": 1 << 30,
    "tib": 1 << 40,
}


def trtllm_mooncake_store_config_filename(mode: WorkerMode) -> str:
    """The client config file srtslurm writes into log_dir (mounted at /logs) for one worker mode."""
    return f"mooncake_store_config_{mode}.json"


def _trtllm_mooncake_size(key: str, value: Any) -> int | str:
    """``value`` in bytes as TRT-LLM's ``parse_size(strict_units=True)`` reads it, or why it cannot."""
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return f"{key} must be a byte count or a size such as '16GiB', got {value!r}"
    if not isinstance(value, str):
        if not math.isfinite(value):
            return f"{key} must be a finite size, got {value!r}"
        return int(value)
    match = _TRTLLM_MOONCAKE_SIZE_RE.match(value)
    scale = _TRTLLM_MOONCAKE_SIZE_UNITS.get(match.group(2).lower()) if match is not None else None
    if match is None or scale is None:
        return f"{key} {value!r} must be a byte count or use a binary unit (KiB, MiB, GiB, TiB); 'GB' is refused"
    return int(float(match.group(1)) * scale)


def trtllm_mooncake_block_only_key_problem(keys: Mapping[str, Any]) -> str | None:
    """Why a key of ``kv_connector_config.mooncake_store`` cannot go in a client config, or None."""
    for key, why in _TRTLLM_MOONCAKE_BLOCK_ONLY_KEYS.items():
        if key in keys:
            hint = " (set global_segment_size)" if key == "segment_size" else "; drop it"
            return f"{key} belongs to the mooncake_store block and the client config ignores it: {why}{hint}"
    return None


def trtllm_mooncake_role_key_problem(keys: Mapping[str, Any]) -> str | None:
    """Why a key cannot go in ``roles.<role>.mooncake_store_config``, or None."""
    pool_wide = [key for key in TRTLLM_MOONCAKE_POOL_KEYS if key in keys]
    if pool_wide:
        return (
            f"{', '.join(pool_wide)} must be the same for every server of the pool; "
            "set it in the mooncake-master service's options.store_config"
        )
    return None


def trtllm_mooncake_store_config_problem(payload: Mapping[str, Any]) -> str | None:
    """Why TRT-LLM would refuse a rendered Mooncake client config, or None.

    Mirrors ``MooncakeStoreConnectorConfig.from_file`` and its ``__post_init__``, which
    reject these in every rank after the model has loaded, so the recipe fails at load.
    """
    model_key = payload.get("model_key")
    if not isinstance(model_key, str) or not model_key.strip():
        return (
            f"model_key must be a non-empty string, got {model_key!r}: TRT-LLM keys the pool by it. "
            "Leave it unset to use the served model name"
        )
    role = payload.get("role")
    if str(role).strip().lower() not in TRTLLM_MOONCAKE_STORE_ROLES:
        return f"role must be one of {sorted(TRTLLM_MOONCAKE_STORE_ROLES)}, got {role!r}"
    if isinstance(payload.get("stage_through_host"), str):
        # TRT-LLM takes bool() of it, so the string "false" would mean true.
        return f"stage_through_host must be true or false, not the string {payload['stage_through_host']!r}"
    for key, minimum in (("global_segment_size", 0), ("local_buffer_size", 1)):
        if key in payload:
            size = _trtllm_mooncake_size(key, payload[key])
            if isinstance(size, str):
                return size
            if size < minimum:
                return f"{key} must be at least {minimum} bytes, got {payload[key]!r}"
    if "transfer_batch_size" in payload:
        # TRT-LLM reads it with int(), so "64" and 64.0 are both 64.
        batch = payload["transfer_batch_size"]
        try:
            count = int(batch)
        except (TypeError, ValueError, OverflowError):
            count = 0
        if isinstance(batch, bool) or count <= 0:
            return f"transfer_batch_size must be a positive integer, got {batch!r}"
    return None


@dataclass(frozen=True)
class TRTLLMMooncakeKVStoreConfig:
    """Mooncake Store pool for TRT-LLM's ``mooncake-store`` KV connector.

    Filled from a declared ``mooncake-master`` service (``services/normalize.py``).
    srtslurm launches the upstream ``mooncake_master`` on the infra node, the same
    master SGLang and vLLM use, and renders one Mooncake client config for every
    role whose ``kv_connector_config`` resolves to the Mooncake Store connector into
    ``/logs/mooncake_store_config_<role>.json``. That role's workers get it as
    ``MOONCAKE_CONFIG_PATH``, which TRT-LLM's connector reads before anything
    else, so ``trtllm-serve`` and ``dynamo.trtllm`` (which provisions no pool of its
    own) join the pool the same way, without ``trtllm-serve mooncake_master``.

    Each config is ``{"role": <role default>, "model_key": <served model name>,
    **store_config, **roles.<role>.mooncake_store_config,
    "master_server_address": "<infra_ip>:8700"}``. The role default is ``both``
    for prefill and agg and ``capacity`` for decode.

    Attributes:
        container: Container image for the master; defaults to the job container.
        env: Environment injected on every worker, e.g. in-process Mooncake ``MC_*`` knobs.
        master_extra_args: Extra arguments appended to the ``mooncake_master`` command.
        store_config: Keys of TRT-LLM's Mooncake client config shared by every role
            (``protocol``, ``device_name``, ``global_segment_size``, ...); a role
            overrides the per-server ones in ``roles.<role>.mooncake_store_config``.
    """

    container: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    master_extra_args: list[str] = field(default_factory=list)
    store_config: dict[str, Any] | None = None

    Schema: ClassVar[builtins.type[Schema]] = Schema


# Log lines that mean the engine behind a TRT-LLM worker step is gone while the
# step itself may stay up. ``trtllm-llmapi-launch`` runs the engine as a child of
# the rank-0 task and prints ``Rank<N> Task exit code: <code>`` when that child
# exits; the follower ranks block in ``MPICommExecutor`` with no timeout, so
# neither srun nor the process registry hears about the death otherwise.
# ``Failed to initialize executor`` is TRT-LLM's own terminal start-up line.
# Deliberately absent: ``Traceback`` (Dynamo logs a "response stream is closed"
# traceback for every request the client cancels at EOS) and ``MPI_Abort``
# (printed on ordinary teardown). A bare-word marker here would fail healthy runs.
TRTLLM_FATAL_LOG_PATTERNS: tuple[str, ...] = (
    r"^Rank\d+ Task exit code: (?!0$)\d+$",
    r"Failed to initialize executor",
)

# DWDP (TRT-LLM's distributed-weight data-parallel prefill, Kimi-K3 on GB300/R200):
# ``dwdp_config: {dwdp_size: N, ...}`` in a role's engine args makes N single-GPU
# ``trtllm-serve`` workers of that role one expert-sharded group. Each worker is
# its own endpoint here (``gpus: 1``), and before loading weights it joins a
# TCPStore rendezvous that TRT-LLM reads from the environment: its own
# ``TRTLLM_DWDP_RANK`` and the group's shared ``TRTLLM_DWDP_MASTER_ADDR`` /
# ``TRTLLM_DWDP_MASTER_PORT``. The rank is the worker's endpoint index (worker 0
# is the master), and the worker stage fills in the master's address from the
# rank-0 endpoint of the same role, since a backend only sees its own process.
#
# The N processes also share the model's ``trust_remote_code`` module cache and
# the CuTe DSL autotuner cache by default, and race on them (a half-written
# ``transformers_modules`` file or a cache owned by another rank fails the
# executor init). Each rank therefore gets a private ``HOME`` /
# ``HF_MODULES_CACHE`` / ``TLLM_AUTOTUNER_CACHE_PATH`` under the job's log dir; a
# recipe that sets any of those three in the role env keeps its own value.
DWDP_RANK_ENV = "TRTLLM_DWDP_RANK"
DWDP_MASTER_ADDR_ENV = "TRTLLM_DWDP_MASTER_ADDR"
DWDP_MASTER_PORT_ENV = "TRTLLM_DWDP_MASTER_PORT"
DWDP_RENDEZVOUS_TIMEOUT_ENV = "TRTLLM_DWDP_RENDEZVOUS_TIMEOUT_S"
DWDP_MASTER_PORT = 29600
DWDP_RENDEZVOUS_TIMEOUT_S = 3600
# Container path of the job's log dir (what build_worker_command writes the engine YAML under).
_CONTAINER_LOG_DIR = "/logs"


class NumaWrapperPolicy(NamedTuple):
    """How configs/numa_cpu_bind.sh applies one numa_memory_bind value.

    Attributes:
        flag: Wrapper flag that selects the memory policy.
        description: Policy description in dry-run output.
    """

    flag: str
    description: str


# numa_memory_bind values whose memory policy configs/numa_cpu_bind.sh applies.
NUMA_WRAPPER_MEMORY_POLICIES: dict[str, NumaWrapperPolicy] = {
    "local": NumaWrapperPolicy("--bind-memory", "strict GPU-local memory binding (numactl --membind=<node>)"),
    "preferred": NumaWrapperPolicy("--prefer-memory", "preferred GPU-local memory (numactl --preferred=<node>)"),
}


@dataclass(frozen=True)
class TRTLLMBackend(Backend):
    """TRTLLM backend configuration and launch implementation.

    This frozen dataclass both holds configuration AND implements the
    Backend methods for process allocation and launching.

    Example YAML:
        engine: trtllm
        roles:
          prefill:
            env:
              CUDA_LAUNCH_BLOCKING: "1"
            args:
              max_batch_size: 256
          decode:
            args:
              max_batch_size: 64
    """

    # Engine type discriminator.
    type: Literal["trtllm"] = "trtllm"
    # trtllm-serve serves Prometheus text at /prometheus/metrics (mounted when
    # return_perf_metrics is true); its /metrics route is JSON iteration stats.
    prometheus_metrics_path: ClassVar[str] = "/prometheus/metrics"
    nvtx_environment: ClassVar[Mapping[str, str]] = {"TLLM_LLMAPI_ENABLE_NVTX": "1", "TLLM_PROFILE_LOG_RANKS": "all"}

    # The roles this engine runs (`roles.<role>` of the recipe), bound by SrtConfig and
    # never written on `engine:`. Per-role env and args (the engine YAML) are read from
    # here, and so are `roles.<role>.extra_args`: extra `trtllm-serve` CLI flags appended
    # verbatim to the worker command (frontend.type: trtllm_serve only -- dynamo.trtllm
    # takes a different CLI).
    #
    # `args` already covers everything that belongs in the engine YAML, which is nearly
    # everything: trtllm-serve merges that file into LlmArgs. But a few of its options
    # configure the OpenAI SERVER layer rather than the engine and have no LlmArgs field,
    # so no YAML key can reach them. The one that matters in practice is `--tool_parser`
    # (a click.Choice consumed directly by the server constructor); note that its sibling
    # `--reasoning_parser` IS forwarded into get_llm_args() and so remains settable from
    # `args`.
    #
    #     roles:
    #       prefill:
    #         extra_args: ["--tool_parser", "glm47"]
    #       decode:
    #         extra_args: ["--tool_parser", "glm47"]
    roles: Mapping[str, RoleSettings] = field(default_factory=dict, metadata={"marshmallow_field": BoundRolesField()})

    # The name clients must use in a request's "model" field.
    # Defaults to the checkpoint directory name.
    #
    #     engine:
    #       type: trtllm
    #       served_model_name: "deepseek-ai/deepseek-r1"
    #
    # Set it when the client cannot be told which name to ask for. agentperf
    # takes the name as a flag, so it never needs this; the MLPerf harness has
    # it fixed in the benchmark definition, so the server must match or every
    # request 404s.
    #
    # Top-level rather than a roles.<role>.args key because a role's args are dumped
    # straight into the engine's YAML file, and this is a launcher flag the
    # engine does not recognise.
    served_model_name: str | None = None

    # Mooncake Store pool for the `mooncake-store` KV connector; a declared
    # mooncake-master service maps here. Never written on `engine`.
    mooncake_kv_store: TRTLLMMooncakeKVStoreConfig | None = None

    # Publish TRT-LLM engine metrics without enabling KV-cache events.
    # Requires a Dynamo build supporting --publish-metrics; set False to omit
    # the flag for older builds. Native trtllm-serve and sidecars are unaffected.
    # Iteration statistics stay off regardless: srtctl bakes
    # enable_iter_perf_stats: false into every engine section unless the recipe
    # or observability sets it (TRTLLM_ENGINE_DEFAULTS), so this flag costs the
    # per-request perf metrics only.
    publish_metrics: bool = True

    # Legacy compatibility flag for Dynamo builds without --publish-metrics.
    # True emits only --publish-events-and-metrics, regardless of publish_metrics.
    # False or None uses publish_metrics instead. Observability does not enable it.
    publish_events_and_metrics: bool | None = None

    # Controls batched startup of workers that share the same node.
    # 0 = start all workers in parallel (no constraint).
    # 1 = fully sequential: one worker at a time, each must be ready before the next.
    # N > 1 = start N workers simultaneously per batch, wait for all to be ready, then next batch.
    # For trtllm_serve: readiness is an HTTP 200 on the worker's http_port.
    # For dynamo.trtllm: readiness is a TCP connection on the worker's sys_port.
    sequential_node_start: int = 0

    # Worker memory policy. None (default) uses `numactl -m 0,1` only for
    # gb200/gb300/vrnvl72 prefill and decode workers (case-sensitive GPU type).
    # True uses nodes 0,1 for any GPU type or mode; False leaves the policy
    # unchanged. CPU binding does not change these policies. "local" requires
    # numa_cpu_bind=True and strictly binds memory to the task GPU's NUMA node.
    # Local mode fails startup if GPU NUMA affinity is unknown. Local memory
    # exhaustion can fail allocations; existing/shared pages are not migrated.
    # "preferred" also requires numa_cpu_bind=True and launches the worker under
    # `numactl --cpunodebind=<node> --preferred=<node>`: allocations prefer the
    # GPU's NUMA node and fall back to other nodes when it is full.
    numa_memory_bind: bool | Literal["local", "preferred"] | None = None

    # Set worker CPU affinity with `numactl --cpunodebind=<node>` before
    # exec so child processes and threads inherit it. Requires numactl.
    # configs/numa_cpu_bind.sh resolves the NUMA node from the task's physical
    # GPU via CUDA_VISIBLE_DEVICES and SLURM_LOCALID, including colocated workers.
    # Defaults TLLM_NUMA_AWARE_WORKER_AFFINITY to 0 for every memory policy so
    # TRT-LLM preserves the launch CPU mask. Explicit roles.<role>.env values
    # override this default; top-level environment overrides both. Enabling
    # native worker affinity explicitly may change the CPU mask after launch.
    # Set numa_memory_bind to "local" for strict memory binding, or "preferred"
    # for GPU-local memory with fallback.
    numa_cpu_bind: bool = False

    Schema: ClassVar[builtins.type[Schema]] = Schema
    process_exporter_groups: ClassVar[tuple[ProcessGroup, ...]] = (
        ProcessGroup("trtllm_llmapi_launch", cmdline=(r"(^|[ /])trtllm-llmapi-launch( |$)",)),
        ProcessGroup("trtllm_engine", cmdline=(r"(^| )tensorrt_llm\.llmapi\.mgmn_worker_node( |$)",)),
        ProcessGroup("dynamo_trtllm", cmdline=(r"dynamo\.trtllm",)),
        ProcessGroup("trtllm_serve", cmdline=("trtllm-serve",)),
    )
    fault_process_targets: ClassVar[Mapping[str, str]] = {
        "main": "dynamo.trtllm",
        "engine": "tensorrt_llm.llmapi.mgmn_worker_node",
        "rank": "tensorrt_llm.llmapi.mgmn_worker_node",
    }

    def __post_init__(self) -> None:
        if self.numa_wrapper_policy is not None and not self.numa_cpu_bind:
            raise ValueError(f"numa_memory_bind: {self.numa_memory_bind} requires numa_cpu_bind: true")

    @property
    def dynamo_metrics_flags(self) -> tuple[str, ...]:
        """Select the legacy combined flag or the metrics-only flag exclusively."""
        if self.publish_events_and_metrics:
            return ("--publish-events-and-metrics",)
        return ("--publish-metrics",) if self.publish_metrics else ()

    # =========================================================================
    # Backend Implementation
    # =========================================================================

    def get_srun_config(self) -> "SrunConfig":
        """TRTLLM uses MPI-style launching (one srun per endpoint with all nodes)."""
        from srtctl.backends.base import SrunConfig

        return SrunConfig(
            mpi="pmix",
            oversubscribe=True,
            launch_per_endpoint=True,
            cpu_bind="verbose,none",
            sequential_node_start=self.sequential_node_start,
            # A rank exiting non-zero (or the rank-zero sidecar) must end the
            # whole endpoint step; the launcher would otherwise keep it up.
            kill_on_bad_exit=True,
        )

    def fatal_log_patterns(self, mode: WorkerMode) -> tuple[str, ...]:
        """The launcher's task-exit line and the executor's start-up failure, for every mode."""
        return TRTLLM_FATAL_LOG_PATTERNS

    def get_extra_args_for_mode(self, mode: WorkerMode) -> list[str]:
        """Extra trtllm-serve CLI flags for this mode (``roles.<role>.extra_args``)."""
        role = role_for_mode(self.roles, mode)
        return list(role.extra_args) if role is not None else []

    def get_environment_for_mode(self, mode: WorkerMode) -> dict[str, str]:
        eplb_prefix = f"moe_shared_{uuid.uuid4().hex}"
        env = {**role_env(self.roles, mode), "TRTLLM_EPLB_SHM_NAME": eplb_prefix}
        if self.numa_cpu_bind:
            env.setdefault("TLLM_NUMA_AWARE_WORKER_AFFINITY", "0")
        return env

    @property
    def numa_wrapper_policy(self) -> NumaWrapperPolicy | None:
        """Resolve the memory policy applied by configs/numa_cpu_bind.sh."""
        policy = self.numa_memory_bind
        return NUMA_WRAPPER_MEMORY_POLICIES[policy] if isinstance(policy, str) else None

    def get_served_model_name(self, default: str) -> str:
        """Get the configured served model name, or return default."""
        return self.served_model_name or default

    def get_kv_events_config_for_mode(self, mode: WorkerMode) -> dict[str, Any] | None:
        """``roles.<role>.kv_events`` for a worker mode over TRT-LLM's ZMQ defaults; None when it publishes none."""
        return role_kv_events(self.roles, mode, {"enable_kv_cache_events": True, "publisher": "zmq"})

    def num_kv_events_publishers(self, mode: WorkerMode) -> int:
        """Consecutive KV-event ZMQ ports an endpoint reserves (one per attention-DP rank, else one)."""
        config = self.get_config_for_mode(mode)
        if not _parse_trtllm_bool(config.get("enable_attention_dp")):
            return 1
        return max(1, int(config.get("tensor_parallel_size") or 1))

    def dwdp_size(self, mode: WorkerMode) -> int:
        """``dwdp_config.dwdp_size`` of a role's engine args; 0 when the role is not a DWDP group."""
        dwdp = self.get_config_for_mode(mode).get("dwdp_config")
        if not isinstance(dwdp, Mapping):
            return 0
        try:
            return int(dwdp.get("dwdp_size") or 0)
        except (TypeError, ValueError):
            return 0

    def dwdp_private_dir(self, process: "Process") -> str:
        """Container path of a DWDP worker's private HOME (module and autotuner caches live under it)."""
        return f"{_CONTAINER_LOG_DIR}/worker_priv/{process.endpoint_mode}_w{process.endpoint_index}"

    def get_process_environment(self, process: "Process") -> dict[str, str]:
        """Per-worker DWDP environment (see the DWDP note at the top of this module); empty otherwise.

        The master address is not known here (another endpoint's node) -- the
        worker stage sets ``TRTLLM_DWDP_MASTER_ADDR`` from the role's rank-0
        endpoint when it sees ``TRTLLM_DWDP_RANK``.
        """
        mode = process.endpoint_mode
        if not self.dwdp_size(mode):
            return {}
        role_env = self.get_environment_for_mode(mode)
        private = self.dwdp_private_dir(process)
        env = {
            DWDP_RANK_ENV: str(process.endpoint_index),
            DWDP_MASTER_PORT_ENV: str(DWDP_MASTER_PORT),
            DWDP_RENDEZVOUS_TIMEOUT_ENV: str(DWDP_RENDEZVOUS_TIMEOUT_S),
        }
        for key, value in (
            ("HOME", private),
            ("HF_MODULES_CACHE", f"{private}/hf_modules"),
            ("TLLM_AUTOTUNER_CACHE_PATH", f"{private}/autotune_cache.json"),
        ):
            if key not in role_env:
                env[key] = value
        # The recipe may pin the port / timeout for the whole role.
        for key in (DWDP_MASTER_PORT_ENV, DWDP_RENDEZVOUS_TIMEOUT_ENV):
            if key in role_env:
                env.pop(key)
        return env

    def uses_mooncake_store(self, mode: WorkerMode) -> bool:
        """Whether this mode's engine config resolves to the Mooncake Store KV connector.

        The rule TRT-LLM applies: compare the resolved module, which the ``mooncake-store``
        preset supplies only when ``connector_module`` is unset.
        """
        connector = self.get_config_for_mode(mode).get("kv_connector_config")
        if not isinstance(connector, Mapping):
            return False
        module = connector.get("connector_module")
        if module is None and connector.get("connector") == TRTLLM_MOONCAKE_STORE_CONNECTOR:
            module = TRTLLM_MOONCAKE_STORE_MODULE
        return module == TRTLLM_MOONCAKE_STORE_MODULE

    def mooncake_store_modes(self) -> tuple[WorkerMode, ...]:
        """The worker modes whose engine config selects the ``mooncake-store`` KV connector."""
        modes: tuple[WorkerMode, ...] = ("prefill", "decode", "agg")
        return tuple(mode for mode in modes if self.uses_mooncake_store(mode))

    def build_mooncake_store_config(
        self, mode: WorkerMode, master: "str | MooncakeView", served_model_name: str
    ) -> dict[str, Any]:
        """The Mooncake client config a ``mode`` worker reads from ``MOONCAKE_CONFIG_PATH``.

        Layers, later wins: the role default and ``model_key`` (the served model name;
        the pool belongs to this job alone), the service's ``options.store_config``, then
        ``roles.<mode>.mooncake_store_config``. Keys pass through to TRT-LLM's reader,
        which supplies its own defaults. ``master_server_address`` is always the primary
        master srtslurm launches; a value set by hand is ignored, as for vLLM.
        """
        from srtctl.services.mooncake import as_view

        primary = as_view(master).require_primary("engine type trtllm")
        payload: dict[str, Any] = {"role": TRTLLM_MOONCAKE_DEFAULT_ROLES[mode], "model_key": served_model_name}
        store = self.mooncake_kv_store
        if store is not None:
            payload.update(store.store_config or {})
        payload.update(role_mooncake_store_config(self.roles, mode))
        payload["master_server_address"] = primary.master_server_address
        return payload

    def mooncake_store_configs(self, master: "str | MooncakeView", served_model_name: str) -> dict[str, dict[str, Any]]:
        """One client config per role that uses the ``mooncake-store`` connector."""
        if self.mooncake_kv_store is None:
            return {}
        return {
            trtllm_mooncake_store_config_filename(mode): self.build_mooncake_store_config(
                mode, master, served_model_name
            )
            for mode in self.mooncake_store_modes()
        }

    def get_mooncake_worker_env(
        self, master: "str | MooncakeView", local_hostname: str, mode: WorkerMode | None = None
    ) -> dict[str, str]:
        """The shared MOONCAKE_* environment plus this role's ``MOONCAKE_CONFIG_PATH``.

        Set on the srun task, so every rank ``trtllm-llmapi-launch`` starts inherits
        it; a path exported from inside the engine process would not reach them.
        """
        env = super().get_mooncake_worker_env(master, local_hostname, mode)
        if env and mode is not None and self.uses_mooncake_store(mode):
            env["MOONCAKE_CONFIG_PATH"] = f"/logs/{trtllm_mooncake_store_config_filename(mode)}"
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
            pack_multinode_workers=True,
        )

    def endpoints_to_processes(
        self,
        endpoints: list["Endpoint"],
        base_sys_port: int = DYN_SYSTEM_PORT_BASE,
        port_allocator: "NodePortAllocator | None" = None,
        frontend_type: str = "dynamo",
        dynamo_sidecar: bool = False,
    ) -> list["Process"]:
        """Convert endpoints to processes, each with its torch.distributed bootstrap port."""
        from srtctl.core.topology import endpoints_to_processes, port_allocator_for

        allocator = port_allocator_for(port_allocator, base_sys_port)
        # TensorRT-LLM attention-DP ranks bind base_port + rank (openengine/kv_events.py:data_parallel_size),
        # so reserve one port per rank to keep co-located workers disjoint.
        kv_events_port_sizes = {endpoint.mode: self.num_kv_events_publishers(endpoint.mode) for endpoint in endpoints}
        processes = endpoints_to_processes(
            endpoints,
            port_allocator=allocator,
            sidecar_grpc=dynamo_sidecar,
            kv_events_port_sizes=kv_events_port_sizes,
        )
        # MASTER_PORT for the endpoint is the leader's; every process gets one so
        # the allocation is uniform and any rank could lead.
        return [replace(p, trtllm_dist_init_port=allocator.next(TRTLLM_DIST_INIT_PORTS)) for p in processes]

    def _wrap_with_numa_cpu_bind(self, cmd: list[str]) -> list[str]:
        """Wrap ``cmd`` in configs/numa_cpu_bind.sh, which numactl-binds per task.

        Applies to all worker modes (prefill/decode/agg) when numa_cpu_bind
        is enabled. The CPU list depends on which physical GPU the task owns
        (resolved from CUDA_VISIBLE_DEVICES and SLURM_LOCALID) and srun sets
        SLURM_LOCALID per-task at launch time — since the same argv is
        replicated across all ranks of the endpoint's srun (MPI-style
        launch), the lookup must happen in a script at runtime rather than
        being baked into the static command list.
        """
        if not self.numa_cpu_bind:
            return cmd
        policy = self.numa_wrapper_policy
        memory_args = [policy.flag] if policy is not None else []
        return ["bash", "/configs/numa_cpu_bind.sh", *memory_args, *cmd]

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
        """Build the command to start a TRTLLM worker process."""

        from srtctl.frontends import get_frontend

        mode = process.endpoint_mode
        config = self.get_config_for_mode(mode)
        # The frontend owns the worker shape; nothing below compares frontend names.
        frontend = get_frontend(frontend_type)

        sidecar_config = get_dynamo_sidecar_config(runtime)
        if sidecar_config is not None and frontend.worker_launch != "dynamo":
            raise ValueError("TensorRT-LLM sidecar mode requires frontend.type: dynamo")

        kv_cfg = self.get_kv_events_config_for_mode(mode) if sidecar_config is not None else None
        if kv_cfg is not None:
            if process.kv_events_port is None:
                raise ValueError(f"roles.{mode}.kv_events requires an allocated kv_events_port")
            config = copy.deepcopy(config)
            kv_cache = dict(config.get("kv_cache_config") or {})
            kv_cache.setdefault("use_kv_cache_manager_v2", True)
            kv_cache.setdefault("enable_block_reuse", True)
            kv_cache["kv_events_config"] = {**kv_cfg, "endpoint": f"tcp://127.0.0.1:{process.kv_events_port}"}
            config["kv_cache_config"] = kv_cache
            config_filename = f"trtllm_config_{mode}_w{process.endpoint_index}.yaml"
        else:
            config_filename = f"trtllm_config_{mode}.yaml"

        # Write config to host path (log_dir)
        host_config_path = runtime.log_dir / config_filename
        host_config_path.write_text(yaml.safe_dump(config))

        # Use container paths for the command (log_dir is mounted to /logs)
        container_config_path = Path("/logs") / config_filename

        # Determine model path: HF model ID or container mount path
        # For HF models (hf:prefix), model_path contains the HF model ID (e.g., "facebook/opt-125m")
        # For local models, model is mounted to /model in the container
        model_arg = runtime.worker_model_arg

        if self.numa_memory_bind is None:
            use_numactl = runtime.gpu_type in ("gb200", "gb300", "vrnvl72") and mode in ("prefill", "decode")
        else:
            use_numactl = self.numa_memory_bind is True
        # Explicit local or preferred mode moves the memory policy into the CPU wrapper.
        numactl_prefix = ["numactl", "-m", "0,1"] if use_numactl else []
        base_prefix = list(nsys_prefix or []) + numactl_prefix + ["trtllm-llmapi-launch"]

        if sidecar_config is not None:
            # The sidecar uses model-path as its Dynamo registration name. Keep the
            # HF ID there while the native engine loads the pinned snapshot.
            sidecar_model_arg = (
                str(runtime.model_path) if runtime.is_hf_model and runtime.hf_snapshot_path else model_arg
            )
            return self._build_sidecar_command(
                process=process,
                endpoint_processes=endpoint_processes,
                config=config,
                model_arg=model_arg,
                sidecar_model_arg=sidecar_model_arg,
                container_config_path=container_config_path,
                base_prefix=base_prefix,
                sidecar_config=sidecar_config,
            )

        # trtllm-serve path: launch an OpenAI-compatible trtllm-serve worker. In
        # disaggregated mode the trtllm_serve frontend fronts these via a static
        # ser.yaml (context/generation server URLs). In aggregated mode the one
        # worker is also the public frontend, so it binds runtime.frontend_port.
        # There is no Dynamo request plane and no --disaggregation-mode: a disagg
        # worker is prefill or decode purely by which list it appears in in ser.yaml.
        if frontend.worker_launch == "direct":
            http_port = runtime.frontend_port if frontend.worker_api_port(mode) == "public" else process.http_port
            cmd = base_prefix + [
                "trtllm-serve",
                model_arg,
                "--host",
                "0.0.0.0",
                "--port",
                str(http_port),
            ]
            # Parallelism also lives in the engine yaml, but pass it explicitly to match
            # the trtllm-serve CLI contract (srun --ntasks == TP*PP is set by the worker stage).
            for flag, key in (
                ("--tensor_parallel_size", "tensor_parallel_size"),
                ("--moe_expert_parallel_size", "moe_expert_parallel_size"),
                ("--pipeline_parallel_size", "pipeline_parallel_size"),
            ):
                value = config.get(key)
                if value is not None:
                    cmd.extend([flag, str(value)])
            # Engine config file. Verified against tensorrt-llm 1.3.0rc15/rc17 and the
            # ai-dynamo tensorrtllm-runtime 1.3.0-dev.1 container, which accept --config;
            # some trtllm-serve builds spell this --extra_llm_api_options.
            cmd.extend(["--config", str(container_config_path)])
            if self.served_model_name:
                cmd.extend(["--served_model_name", self.served_model_name])
            cmd.extend(self.get_extra_args_for_mode(mode))
            return self._wrap_with_numa_cpu_bind(cmd)

        # dynamo.trtllm path (default): workers register into etcd/NATS and the dynamo
        # frontend discovers them.
        cmd = base_prefix + [
            "python3",
            "-m",
            "dynamo.trtllm",
            "--model-path",
            model_arg,
            "--served-model-name",
            self.get_served_model_name(runtime.model_path.name),
        ]

        # Only add disaggregation mode for prefill/decode, not for agg
        if mode != "agg":
            cmd.extend(["--disaggregation-mode", mode])

        cmd.extend(
            [
                "--extra-engine-args",
                str(container_config_path),
                "--request-plane",
                runtime.request_plane,
            ]
        )

        cmd.extend(self.dynamo_metrics_flags)

        return self._wrap_with_numa_cpu_bind(cmd)

    def runs_dynamo_sidecar(self, process: "Process", endpoint_processes: list["Process"]) -> bool:
        """One serving sidecar per endpoint, on global MPI rank zero (the leader node).

        Multi-node attention DP with ``kv_events`` also spawns a relay-only follower
        sidecar on each follower node's ``SLURM_LOCALID == 0``; follower sidecars do
        not register a ``generate`` endpoint, so this stays leader-only.

        The engine's own metrics are a separate listener on the same node
        (``sidecar_engine_metrics_port``); the sidecar bridges neither them nor the
        OpenEngine ``GetLoad`` RPC.
        """
        return process.is_leader

    @staticmethod
    def _has_zmq_kv_events(config: Mapping[str, Any]) -> bool:
        """Whether effective ``kv_cache_config.kv_events_config`` starts TRT-LLM's ZMQ publisher and follower listener.

        Matches TensorRT-LLM ``py_executor_creator.py`` and ``KVEventsConfig.model_post_init``:
        streaming discovery runs only when ``enable_kv_cache_events`` is truthy and
        ``publisher`` resolves to ``"zmq"`` (the default when ``publisher`` is unset/None).
        """
        kv_cache = config.get("kv_cache_config")
        if not isinstance(kv_cache, Mapping):
            return False
        events = kv_cache.get("kv_events_config")
        if not isinstance(events, Mapping) or not _parse_trtllm_bool(events.get("enable_kv_cache_events")):
            return False
        publisher = events.get("publisher")
        return publisher is None or publisher == "zmq"

    @staticmethod
    def _collects_perf_metrics(config: dict[str, Any]) -> bool:
        """TensorRT-LLM's serving-frontend opt-in for performance metrics.

        ``return_perf_metrics: true`` or a ``perf_metrics_output_dir`` turns on
        request-metrics collection and, under OpenEngine, the Prometheus listener
        (``tensorrt_llm/serve/_perf_metrics_config.py``, ``resolve_perf_metrics_config``).
        """
        return bool(config.get("return_perf_metrics")) or config.get("perf_metrics_output_dir") is not None

    def sidecar_engine_metrics_port(self, process: "Process", endpoint_processes: list["Process"]) -> int | None:
        """The leader's HTTP port, where OpenEngine serves ``/prometheus/metrics`` once it collects performance metrics.

        ``tensorrt_llm.commands.serve --grpc --grpc-protocol openengine`` replaces the
        OpenAI HTTP server, so its ``trtllm_*`` families come from a separate Prometheus
        listener (``--openengine-metrics-host`` / ``--openengine-metrics-port``,
        NVIDIA/TensorRT-LLM#21034, ``tensorrt_llm/grpc/openengine/metrics.py``) that the
        engine starts only with the performance-metrics opt-in (``_collects_perf_metrics``).
        It serves the shared ``MetricsCollector``: the per-request histograms and counters,
        plus the iteration gauges (``trtllm_kv_cache_*``) when the role also sets
        ``enable_iter_perf_stats: true``. Rank zero owns the engine and the listener, so
        only the endpoint leader's node serves. A container older than that commit rejects
        the flags, so a recipe for it must leave the opt-in off.
        """
        if not self.runs_dynamo_sidecar(process, endpoint_processes) or process.http_port <= 0:
            return None
        if not self._collects_perf_metrics(self.get_config_for_mode(process.endpoint_mode)):
            return None
        return process.http_port

    def _build_sidecar_command(
        self,
        *,
        process: "Process",
        endpoint_processes: list["Process"],
        config: dict[str, Any],
        model_arg: str,
        sidecar_model_arg: str,
        container_config_path: Path,
        base_prefix: list[str],
        sidecar_config: "DynamoConfig",
    ) -> list[str]:
        """Build a lifecycle-coupled TensorRT-LLM native-gRPC and sidecar launch."""
        grpc_port = sidecar_grpc_port(process)
        engine = self._wrap_with_numa_cpu_bind(
            base_prefix
            + [
                "python3",
                "-m",
                "tensorrt_llm.commands.serve",
                model_arg,
                "--grpc",
                "--grpc-protocol",
                "openengine",
                "--host",
                "127.0.0.1",
                "--port",
                str(grpc_port),
                "--extra_llm_api_options",
                str(container_config_path),
            ],
        )

        if self.served_model_name:
            engine.extend(["--served_model_name", self.served_model_name])
        for flag, key in (
            ("--tensor_parallel_size", "tensor_parallel_size"),
            ("--moe_expert_parallel_size", "moe_expert_parallel_size"),
            ("--pipeline_parallel_size", "pipeline_parallel_size"),
        ):
            if config.get(key) is not None:
                engine.extend([flag, str(config[key])])
        metrics_port = self.sidecar_engine_metrics_port(process, endpoint_processes)
        if metrics_port is not None or self._has_zmq_kv_events(config):
            # Expose per-rank KV occupancy via OpenEngine GetLoad independently of enable_iter_perf_stats.
            engine.append("--openengine-enable-load-metrics")
        if metrics_port is not None:
            # The listener defaults to --host (loopback here) and port 8001. Bind it on
            # every interface at the allocated HTTP port so Tachometer and AIPerf reach
            # it from other nodes and colocated workers never collide.
            engine.extend(["--openengine-metrics-host", "0.0.0.0", "--openengine-metrics-port", str(metrics_port)])

        sidecar = (
            [sidecar_config.sidecar_binary]
            if sidecar_config.sidecar_binary is not None
            else ["python3", "-m", "dynamo.trtllm.sidecar"]
        )
        sidecar.extend(
            [
                "--grpc-endpoint",
                f"127.0.0.1:{grpc_port}",
                "--model-path",
                sidecar_model_arg,
            ]
        )
        if process.endpoint_mode != "agg":
            sidecar.extend(["--disaggregation-mode", process.endpoint_mode])
        context_length = sidecar_config.sidecar_context_length
        if context_length is None:
            context_length = config.get("max_seq_len") or config.get("max-seq-len")
        if context_length is not None:
            sidecar.extend(["--context-length", str(context_length)])
        sidecar.extend(sidecar_config.sidecar_args)

        # Multi-node attention DP publishes each node's KV events locally and exposes a
        # follower NodeMetadataServer on the same gRPC port, so every node's local rank 0
        # runs the sidecar (leader serves; followers auto-enter headless KV relay).
        sidecar_ranks: Literal["global_zero", "local_zero"] = (
            "local_zero"
            if self._has_zmq_kv_events(config)
            and _parse_trtllm_bool(config.get("enable_attention_dp"))
            and len(endpoint_processes) > 1
            else "global_zero"
        )

        return build_sidecar_launch_command(
            engine=engine,
            sidecar=sidecar,
            grpc_port=grpc_port,
            engine_name="TensorRT-LLM",
            startup_timeout=sidecar_config.sidecar_startup_timeout,
            sidecar_ranks=sidecar_ranks,
        )
