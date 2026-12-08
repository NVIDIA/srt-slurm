# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ROCm ATOM inference backend."""

from __future__ import annotations

import builtins
import json
from collections.abc import Mapping, Sequence
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from marshmallow import Schema
from marshmallow_dataclass import dataclass

from srtctl.backends.base import Backend, BoundRolesField, RoleSettings, WorkerMode, role_args, role_env
from srtctl.backends.sglang import MooncakeKVStoreConfig
from srtctl.ports import DYN_SYSTEM_PORT_BASE, LMCACHE_SERVER_PORT, MOONCAKE_HTTP_METADATA_PORT, MOONCAKE_MASTER_PORT

if TYPE_CHECKING:
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.schema import ProfilingConfig
    from srtctl.core.topology import Endpoint, NodePortAllocator, Process

# ATOM's Mooncake Store KV offload: ``ATOM_KV_OFFLOAD=mooncake_store`` selects the connector and
# ``ATOM_KV_OFFLOAD_EXTRA_CONFIG`` (a JSON object) carries its ``mooncake_store.*`` settings
# (ROCm/ATOM ``atom/model_engine/arg_utils.py`` and ``atom/kv_transfer/offload/mooncake_store/config.py``).
ATOM_KV_OFFLOAD_ENV = "ATOM_KV_OFFLOAD"
ATOM_KV_OFFLOAD_EXTRA_CONFIG_ENV = "ATOM_KV_OFFLOAD_EXTRA_CONFIG"
ATOM_MOONCAKE_STORE_OFFLOAD = "mooncake_store"
ATOM_MOONCAKE_STORE_KEY_PREFIX = "mooncake_store."
# Settings srtslurm fills from the mooncake-master service (``master``, ``metadata``); ``pools`` names other
# masters, which ATOM refuses next to them. A recipe that sets any of them is refused at load.
ATOM_MOONCAKE_STORE_MANAGED_KEYS = ("master", "metadata", "pools")
_WORKER_MODES: tuple[WorkerMode, ...] = ("prefill", "decode", "agg")


class _KeepPlaceholders(dict):
    """``str.format_map`` mapping that leaves every ``{name}`` as written, like the worker stage's env templating."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


@dataclass(frozen=True)
class AtomBackend(Backend):
    """Launch ``atom.entrypoints.openai_server`` on ROCm workers."""

    # Engine type discriminator.
    type: Literal["atom"] = "atom"
    # The roles this engine runs (`roles.<role>` of the recipe), bound by SrtConfig and
    # never written on `engine:`. Per-role env and native ATOM CLI args are read from here.
    roles: Mapping[str, RoleSettings] = field(default_factory=dict, metadata={"marshmallow_field": BoundRolesField()})
    # KV-transfer connector between prefill and decode workers.
    connector: Literal["mooncake"] = "mooncake"
    # Mooncake transport; unset lets ATOM choose.
    mooncake_protocol: Literal["rdma", "tcp"] | None = None
    # Set by a `mooncake-master` service. Roles whose env sets `ATOM_KV_OFFLOAD: mooncake_store` get the
    # master in `ATOM_KV_OFFLOAD_EXTRA_CONFIG`; `store_config` keys are `mooncake_store.*` settings for them.
    mooncake_kv_store: MooncakeKVStoreConfig | None = None

    Schema: ClassVar[builtins.type[Schema]] = Schema

    def mooncake_store_modes(self) -> tuple[WorkerMode, ...]:
        """The worker modes whose role env turns on ATOM's Mooncake Store offload (``ATOM_KV_OFFLOAD``)."""
        return tuple(
            mode
            for mode in _WORKER_MODES
            if role_env(self.roles, mode).get(ATOM_KV_OFFLOAD_ENV, "").strip().lower() == ATOM_MOONCAKE_STORE_OFFLOAD
        )

    def role_offload_extra_config(self, mode: WorkerMode) -> dict[str, Any]:
        """The role's own ``ATOM_KV_OFFLOAD_EXTRA_CONFIG``, parsed; empty when the role sets none.

        The value is read the way the worker stage templates role env: ``{{`` and ``}}`` stand for
        literal braces. Raises ``ValueError`` when it is not a JSON object.
        """
        raw = role_env(self.roles, mode).get(ATOM_KV_OFFLOAD_EXTRA_CONFIG_ENV, "")
        if not raw.strip():
            return {}
        try:
            extra = json.loads(raw.format_map(_KeepPlaceholders()))
        except (ValueError, IndexError, AttributeError) as exc:
            raise ValueError(f"roles.{mode}.env.{ATOM_KV_OFFLOAD_EXTRA_CONFIG_ENV} is not valid JSON: {exc}") from exc
        if not isinstance(extra, dict):
            # A bad recipe value, reported like the parse error above.
            raise ValueError(f"roles.{mode}.env.{ATOM_KV_OFFLOAD_EXTRA_CONFIG_ENV} must be a JSON object")  # noqa: TRY004
        return extra

    def build_mooncake_store_extra_config(
        self, mode: WorkerMode, infra_node_ip: str, local_hostname: str
    ) -> dict[str, Any]:
        """``ATOM_KV_OFFLOAD_EXTRA_CONFIG`` for a role on the job's shared Mooncake Store, later wins.

        ``options.store_config`` keys (as ``mooncake_store.<key>``), the role's own
        ``ATOM_KV_OFFLOAD_EXTRA_CONFIG`` keys, ``mooncake_store.local_hostname`` defaulting to the
        worker's IP, then ``mooncake_store.master`` / ``mooncake_store.metadata`` naming the master.
        """
        store = self.mooncake_kv_store
        shared = (store.store_config if store is not None else None) or {}
        extra: dict[str, Any] = {f"{ATOM_MOONCAKE_STORE_KEY_PREFIX}{key}": value for key, value in shared.items()}
        extra.update(self.role_offload_extra_config(mode))
        extra.setdefault(f"{ATOM_MOONCAKE_STORE_KEY_PREFIX}local_hostname", local_hostname)
        extra[f"{ATOM_MOONCAKE_STORE_KEY_PREFIX}master"] = f"{infra_node_ip}:{MOONCAKE_MASTER_PORT}"
        extra[f"{ATOM_MOONCAKE_STORE_KEY_PREFIX}metadata"] = (
            f"http://{infra_node_ip}:{MOONCAKE_HTTP_METADATA_PORT}/metadata"
        )
        return extra

    def get_mooncake_worker_env(
        self, infra_node_ip: str, local_hostname: str, mode: WorkerMode | None = None
    ) -> dict[str, str]:
        """The shared MOONCAKE_* environment plus, for Store offload roles, the master in the offload config."""
        env = super().get_mooncake_worker_env(infra_node_ip, local_hostname, mode)
        if env and mode in self.mooncake_store_modes():
            extra = self.build_mooncake_store_extra_config(mode, infra_node_ip, local_hostname)
            env[ATOM_KV_OFFLOAD_EXTRA_CONFIG_ENV] = json.dumps(extra, separators=(",", ":"))
        return env

    def mooncake_store_problem(self, external_master: bool) -> str | None:
        """Why the recipe's mooncake-master service cannot serve these ATOM roles, or None."""
        store = self.mooncake_kv_store
        if store is None:
            return None
        modes = self.mooncake_store_modes()
        if not modes:
            return (
                "a mooncake-master service is configured but no ATOM role sets "
                f"'{ATOM_KV_OFFLOAD_ENV}: {ATOM_MOONCAKE_STORE_OFFLOAD}' in roles.<role>.env, so no worker would "
                "use the master. Set it on the roles that offload KV to the Mooncake Store."
            )
        if external_master:
            return (
                "an external mooncake-master is not supported for ATOM: srtslurm writes the job's infra node "
                f"into {ATOM_KV_OFFLOAD_EXTRA_CONFIG_ENV}'s mooncake_store.master"
            )
        for key in store.store_config or {}:
            if key.startswith(ATOM_MOONCAKE_STORE_KEY_PREFIX):
                return (
                    f"mooncake-master options.store_config key {key!r}: write ATOM settings without the "
                    f"'{ATOM_MOONCAKE_STORE_KEY_PREFIX}' prefix; srtslurm adds it"
                )
            if key in (*ATOM_MOONCAKE_STORE_MANAGED_KEYS, "local_hostname"):
                # local_hostname differs per worker; the others name the job's one master.
                return (
                    f"mooncake-master options.store_config must not set {key!r}: srtslurm points every worker at "
                    "the service's master and its own IP (set a per-role value in roles.<role>.env."
                    f"{ATOM_KV_OFFLOAD_EXTRA_CONFIG_ENV} instead for local_hostname)"
                )
        for mode in modes:
            try:
                extra = self.role_offload_extra_config(mode)
            except ValueError as exc:
                return str(exc)
            managed = [
                f"{ATOM_MOONCAKE_STORE_KEY_PREFIX}{key}"
                for key in ATOM_MOONCAKE_STORE_MANAGED_KEYS
                if f"{ATOM_MOONCAKE_STORE_KEY_PREFIX}{key}" in extra
            ]
            if managed:
                return (
                    f"roles.{mode}.env.{ATOM_KV_OFFLOAD_EXTRA_CONFIG_ENV} sets {managed}, but with a "
                    "mooncake-master service srtslurm points mooncake_store.master and mooncake_store.metadata "
                    "at the job's shared master; drop them"
                )
        return None

    def get_served_model_name(self, default: str) -> str:
        """The name ATOM serves: a role's ``served-model-name``, else its literal ``--model``."""
        for mode in ("prefill", "agg", "decode"):
            args = role_args(self.roles, mode)
            name = args.get("served-model-name") or args.get("served_model_name")
            if name:
                return name
        return default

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
    ) -> list[Endpoint]:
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
        )

    def endpoints_to_processes(
        self,
        endpoints: list[Endpoint],
        base_sys_port: int = DYN_SYSTEM_PORT_BASE,
        port_allocator: NodePortAllocator | None = None,
        frontend_type: str = "atomesh",
        dynamo_sidecar: bool = False,
    ) -> list[Process]:
        if dynamo_sidecar:
            raise ValueError("ATOM does not support Dynamo sidecars")
        from srtctl.core.topology import endpoints_to_processes

        return endpoints_to_processes(endpoints, base_sys_port=base_sys_port, port_allocator=port_allocator)

    def _kv_transfer_config(
        self, process: Process, worker_ip: str, extra_connectors: list[dict[str, Any]]
    ) -> str | None:
        """Mooncake for P/D workers plus the role's extra connectors; several are wrapped in ``multi``."""
        connectors = []
        for connector in extra_connectors:
            if connector.get("kv_connector") == "lmcache_mp":
                # Dial the node-local lmcache-server service unless the recipe set a port.
                extra = {"lmcache.mp.port": LMCACHE_SERVER_PORT, **connector.get("kv_connector_extra_config", {})}
                connector = {**connector, "kv_connector_extra_config": extra}
            connectors.append(connector)
        if process.endpoint_mode in {"prefill", "decode"}:
            if process.nixl_port is None:
                raise ValueError("ATOM P/D worker is missing its Mooncake handshake port")
            mooncake: dict[str, Any] = {
                "kv_role": "kv_producer" if process.endpoint_mode == "prefill" else "kv_consumer",
                "kv_connector": self.connector,
                "proxy_ip": worker_ip,
                "handshake_port": process.nixl_port,
            }
            if self.mooncake_protocol is not None:
                mooncake["protocol"] = self.mooncake_protocol
            connectors.insert(0, mooncake)
        if not connectors:
            return None
        payload = connectors[0] if len(connectors) == 1 else {"kv_connector": "multi", "connectors": connectors}
        return json.dumps(payload, separators=(",", ":"))

    def build_worker_command(
        self,
        process: Process,
        endpoint_processes: list[Process],
        runtime: RuntimeContext,
        frontend_type: str = "atomesh",
        nsys_prefix: list[str] | None = None,
        dump_config_path: Path | None = None,
        profiling: ProfilingConfig | None = None,
    ) -> list[str]:
        if frontend_type != "atomesh":
            raise ValueError(f"backend.type: atom requires frontend.type: atomesh (got {frontend_type!r})")
        if len({item.node for item in endpoint_processes}) != 1:
            raise ValueError("ATOM currently requires each logical endpoint to fit on one Slurm node")

        from srtctl.core.slurm import get_hostname_ip

        worker_ip = get_hostname_ip(process.node, runtime.network_interface)
        config = self.get_config_for_mode(process.endpoint_mode)
        extra_connectors = config.pop("extra-kv-connectors", [])
        reserved = {"model", "host", "server-port", "tp", "tensor-parallel-size", "kv-transfer-config"}
        overlap = reserved.intersection(_canonical_arg_key(key) for key in config)
        if overlap:
            raise ValueError(f"ATOM config cannot override srtctl-managed argument(s): {sorted(overlap)}")

        command = ["env", f"ATOM_HOST_IP={worker_ip}", *(nsys_prefix or [])]
        command.extend(
            [
                "python3",
                "-m",
                "atom.entrypoints.openai_server",
                "--model",
                runtime.worker_model_arg,
                "--host",
                "0.0.0.0",
                "--server-port",
                str(process.http_port),
                "-tp",
                str(_tensor_parallel_size(len(process.gpu_indices), config)),
            ]
        )
        kv_transfer_config = self._kv_transfer_config(process, worker_ip, extra_connectors)
        if kv_transfer_config is not None:
            command.extend(["--kv-transfer-config", kv_transfer_config])
        command.extend(_config_to_cli_args(config))
        return command


def _config_to_cli_args(config: dict[str, Any]) -> list[str]:
    """Preserve ATOM's native CLI spelling, which mixes hyphens and underscores."""
    args: list[str] = []
    for key, value in sorted(config.items()):
        flag = f"--{key}"
        if value is True:
            args.append(flag)
        elif value is False or value is None:
            continue
        elif isinstance(value, list):
            args.extend([flag, *(str(item) for item in value)])
        else:
            args.extend([flag, str(value)])
    return args


def _canonical_arg_key(key: str) -> str:
    return key.lstrip("-").replace("_", "-")


# ATOM sizes a worker as tp x pp x pcp GPUs; decode context parallelism reuses the TP GPUs.
_GPU_SPLITTING_ARGS = ("pipeline-parallel-size", "prefill-context-parallel-size")


def _tensor_parallel_size(gpu_count: int, config: Mapping[str, Any]) -> int:
    """The worker's GPUs left for tensor parallelism after its pipeline and prefill-context stages.

    Reads the arguments ``_config_to_cli_args`` passes: ``null`` and ``false`` are omitted, so they leave ATOM's
    default of 1.
    """
    stages = 1
    seen: set[str] = set()
    for key, value in config.items():
        name = _canonical_arg_key(key)
        if name not in _GPU_SPLITTING_ARGS or value is None or value is False:
            continue
        if name in seen:
            raise ValueError(f"ATOM config sets {name} more than once")
        seen.add(name)
        stages *= int(value)
    if stages < 1 or gpu_count % stages:
        raise ValueError(
            f"ATOM worker has {gpu_count} GPU(s), which its pipeline x prefill-context parallelism of {stages} "
            "does not divide"
        )
    return gpu_count // stages
