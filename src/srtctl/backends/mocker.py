# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Dynamo Mocker backend configuration.

Backend implementation for the dynamo.mocker scheduler simulator.
Used for smoke-testing the full srt-slurm pipeline (SLURM, mounts,
tokenizer, discovery, frontend, benchmark) without loading model weights.

The mocker validates model paths, reads tokenizer config, registers with
etcd/NATS discovery, simulates scheduling and KV cache management, and
generates random tokens at configurable simulated latency.
"""

import builtins
from collections.abc import Mapping, Sequence
from dataclasses import field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
)

from marshmallow import Schema
from marshmallow_dataclass import dataclass

from srtctl.backends.base import Backend, BoundRolesField, RoleSettings, WorkerMode
from srtctl.ports import DYN_SYSTEM_PORT_BASE

if TYPE_CHECKING:
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.schema import ProfilingConfig
    from srtctl.core.topology import Endpoint, NodePortAllocator, Process


@dataclass(frozen=True)
class MockerBackend(Backend):
    """Dynamo Mocker backend configuration and launch implementation.

    This frozen dataclass both holds configuration AND implements the
    Backend methods for process allocation and launching.

    The mocker is a drop-in replacement for real inference backends
    (sglang, vllm, trtllm) that simulates scheduling without loading
    model weights. It validates model paths, loads tokenizer config,
    and registers with etcd/NATS discovery identically to real workers.

    Example YAML:
        backend:
          type: mocker
          speedup_ratio: 100
          engine_type: vllm

    Or with per-mode overrides:
        backend:
          type: mocker
          speedup_ratio: 100
          engine_type: sglang
          mocker_config:
            prefill:
              max-num-seqs: 512
            decode:
              max-num-seqs: 128
    """

    # Engine type discriminator.
    type: Literal["mocker"] = "mocker"

    # Simulation parameters, passed to the Dynamo mocker as the matching `--kebab-case` flags.

    # Engine whose scheduler and KV-cache behavior the mocker simulates (`vllm`, `sglang`, ...).
    engine_type: str = "vllm"
    speedup_ratio: float = 100.0  # How much faster than real time the simulated engine runs
    decode_speedup_ratio: float = 1.0  # Extra speedup applied to decode steps only
    num_gpu_blocks_override: int = 16384  # KV-cache blocks the simulated engine has
    max_num_seqs: int = 256  # Maximum sequences scheduled per step
    max_num_batched_tokens: int = 8192  # Maximum tokens scheduled per step
    block_size: int | None = None  # KV-cache block size in tokens; unset uses the mocker default
    data_parallel_size: int = 1  # Simulated data-parallel ranks per worker
    num_workers: int = 1  # Mocker engines per worker process
    startup_time: float | None = None  # Simulated model-load delay in seconds
    kv_transfer_bandwidth: float | None = None  # Simulated prefill->decode KV transfer bandwidth
    kv_cache_dtype: str | None = None  # KV-cache dtype the simulation sizes blocks for
    enable_prefix_caching: bool = True  # Simulate prefix caching; false passes --no-enable-prefix-caching
    enable_chunked_prefill: bool = True  # Simulate chunked prefill; false passes --no-enable-chunked-prefill
    preemption_mode: str | None = None  # Scheduler preemption policy; unset uses the mocker default

    # The roles this engine runs (`roles.<role>` of the recipe), bound by SrtConfig and
    # never written on `engine:`. Per-role env and args (mocker CLI overrides) are read from here.
    roles: Mapping[str, RoleSettings] = field(default_factory=dict, metadata={"marshmallow_field": BoundRolesField()})

    Schema: ClassVar[builtins.type[Schema]] = Schema
    fault_process_targets: ClassVar[Mapping[str, str]] = {
        "main": "dynamo.mocker",
        "engine": "dynamo.mocker",
        "rank": "dynamo.mocker",
    }

    # =========================================================================
    # Backend Implementation
    # =========================================================================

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
        """Convert endpoints to processes."""
        from srtctl.core.topology import endpoints_to_processes

        return endpoints_to_processes(endpoints, base_sys_port=base_sys_port, port_allocator=port_allocator)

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
        """Build the command to start a mocker worker process.

        Args:
            process: The process to start
            endpoint_processes: All processes for this endpoint (for multi-node)
            runtime: Runtime context with paths and settings
            frontend_type: Frontend type (mocker always uses dynamo discovery)
            nsys_prefix: Optional nsys profiling command prefix
            dump_config_path: Unused (mocker has no config dump)
        """
        mode = process.endpoint_mode
        config = self.get_config_for_mode(mode)

        model_arg = runtime.worker_model_arg

        # Register under the name the benchmark client requests (the model path
        # basename, see SrtConfig.served_model_name). Left to its own devices the
        # mocker derives the name from --model-path, which for the /model mount is
        # "model" and makes every request 404 with "Model not found".
        served_model_name = Path(str(runtime.model_path)).name

        # Start with nsys prefix if provided
        cmd: list[str] = list(nsys_prefix) if nsys_prefix else []

        cmd.extend(
            [
                "python3",
                "-m",
                "dynamo.mocker",
                "--model-path",
                model_arg,
                "--model-name",
                served_model_name,
            ]
        )

        # Disaggregation mode for prefill/decode workers
        if mode != "agg":
            cmd.extend(["--disaggregation-mode", mode])

        # Bootstrap port for prefill workers (disaggregated serving rendezvous)
        if mode == "prefill" and process.bootstrap_port is not None:
            cmd.extend(["--bootstrap-ports", str(process.bootstrap_port)])

        # Core simulation parameters (always emitted)
        cmd.extend(["--engine-type", self.engine_type])
        cmd.extend(["--speedup-ratio", str(self.speedup_ratio)])
        cmd.extend(["--data-parallel-size", str(self.data_parallel_size)])
        cmd.extend(["--num-gpu-blocks-override", str(self.num_gpu_blocks_override)])
        cmd.extend(["--max-num-seqs", str(self.max_num_seqs)])
        cmd.extend(["--max-num-batched-tokens", str(self.max_num_batched_tokens)])

        # Optional parameters (only emitted when non-default)
        if self.decode_speedup_ratio != 1.0:
            cmd.extend(["--decode-speedup-ratio", str(self.decode_speedup_ratio)])
        if self.block_size is not None:
            cmd.extend(["--block-size", str(self.block_size)])
        if self.num_workers > 1:
            cmd.extend(["--num-workers", str(self.num_workers)])
        if self.startup_time is not None:
            cmd.extend(["--startup-time", str(self.startup_time)])
        if self.kv_transfer_bandwidth is not None:
            cmd.extend(["--kv-transfer-bandwidth", str(self.kv_transfer_bandwidth)])
        if self.kv_cache_dtype is not None:
            cmd.extend(["--kv-cache-dtype", self.kv_cache_dtype])
        if not self.enable_prefix_caching:
            cmd.append("--no-enable-prefix-caching")
        if not self.enable_chunked_prefill:
            cmd.append("--no-enable-chunked-prefill")
        if self.preemption_mode is not None:
            cmd.extend(["--preemption-mode", self.preemption_mode])

        # Per-mode config overrides from mocker_config
        cmd.extend(_config_to_cli_args(config))

        return cmd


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
