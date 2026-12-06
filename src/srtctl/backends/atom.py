# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ROCm ATOM inference backend.

With a ``mooncake-master`` service, the roles that enable ATOM's native Mooncake
Store offload get its client settings from srtctl: a ``mooncake_store`` entry in
``roles.<role>.args.extra-kv-connectors`` gets its ``kv_connector_extra_config``
filled, and a role env with ``ATOM_KV_OFFLOAD: mooncake_store`` gets
``ATOM_KV_OFFLOAD_EXTRA_CONFIG``. The keys are ATOM's
(``atom/kv_transfer/offload/mooncake_store/config.py`` at ROCm/ATOM 6858df15e);
srtctl writes only those the recipe leaves out.
"""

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
from srtctl.ports import DYN_SYSTEM_PORT_BASE, LMCACHE_SERVER_PORT

if TYPE_CHECKING:
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.schema import ProfilingConfig
    from srtctl.core.topology import Endpoint, NodePortAllocator, Process
    from srtctl.services.mooncake import MooncakeView

# ATOM's native Mooncake Store offload: the connector name, and the env pair that enables it
# without one (atom/model_engine/arg_utils.py, kv_offload_connector_config).
ATOM_STORE_CONNECTOR = "mooncake_store"
ATOM_OFFLOAD_ENV = "ATOM_KV_OFFLOAD"
ATOM_OFFLOAD_CONFIG_ENV = "ATOM_KV_OFFLOAD_EXTRA_CONFIG"
# Every key the connector reads (atom/kv_transfer/offload/mooncake_store/config.py); it refuses others.
ATOM_STORE_KEYS = frozenset(
    {
        "mooncake_store.master",
        "mooncake_store.metadata",
        "mooncake_store.pools",
        "mooncake_store.owner_rdma_devices",
        "mooncake_store.rdma_devices",
        "mooncake_store.protocol",
        "mooncake_store.local_hostname",
        "mooncake_store.chunk_tokens",
        "mooncake_store.load_pool_mib",
        "mooncake_store.save_pool_mib",
        "mooncake_store.save_abandon_timeout_s",
    }
)
# Where the Store is: one shared master and metadata server, or per-NIC pools; ATOM takes one or the other.
ATOM_STORE_ADDRESS_KEYS = frozenset({"mooncake_store.master", "mooncake_store.metadata", "mooncake_store.pools"})
ATOM_STORE_HOST_KEY = "mooncake_store.local_hostname"
ATOM_STORE_PROTOCOL_KEY = "mooncake_store.protocol"
# The Store offload refuses any other QP count, in every Mooncake process (mooncake_store/worker.py).
ATOM_QP_ENV = {"MC_NUM_QP_PER_EP": "1"}
# The masters' and stores' env in ATOM's own launcher (.github/scripts/atomesh/pd_server_atom.sh):
# a Mooncake process that sees a GPU probes every buffer through HIP.
ATOM_MOONCAKE_PROCESS_ENV = {"HIP_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": "-1", **ATOM_QP_ENV}


def is_store_connector(connector: object) -> bool:
    """An ``extra-kv-connectors`` entry naming the Mooncake Store, in any case, as ATOM's factory reads it."""
    name = connector.get("kv_connector") if isinstance(connector, dict) else None
    return isinstance(name, str) and name.strip().casefold() == ATOM_STORE_CONNECTOR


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
    # Set by a `mooncake-master` service. Roles that enable ATOM's Mooncake Store offload get its
    # master (or per-NIC pools) filled in; `store_config` holds its other `mooncake_store.*` keys.
    mooncake_kv_store: MooncakeKVStoreConfig | None = None

    Schema: ClassVar[builtins.type[Schema]] = Schema
    mooncake_multi_master: ClassVar[bool] = True

    def get_served_model_name(self, default: str) -> str:
        """The name ATOM serves: a role's ``served-model-name``, else its literal ``--model``."""
        for mode in ("prefill", "agg", "decode"):
            args = role_args(self.roles, mode)
            name = args.get("served-model-name") or args.get("served_model_name")
            if name:
                return name
        return default

    def mooncake_store_opt_ins(self, mode: WorkerMode) -> tuple[str, ...]:
        """How a role enables the Mooncake Store offload: ``connector`` (extra-kv-connectors), ``env``, both, none."""
        connectors = role_args(self.roles, mode).get("extra-kv-connectors") or []
        ways = []
        if any(is_store_connector(c) for c in connectors):
            ways.append("connector")
        # ATOM lowercases ATOM_KV_OFFLOAD (arg_utils.kv_offload_connector_config).
        if str(role_env(self.roles, mode).get(ATOM_OFFLOAD_ENV, "")).strip().lower() == ATOM_STORE_CONNECTOR:
            ways.append("env")
        return tuple(ways)

    def mooncake_store_recipe(self, mode: WorkerMode) -> dict[str, Any] | None:
        """The ``mooncake_store`` keys a role's recipe writes itself: its connector's
        ``kv_connector_extra_config``, none on the env path, None when its env holds its own
        ``ATOM_KV_OFFLOAD_EXTRA_CONFIG`` (srtctl writes none)."""
        if "connector" in self.mooncake_store_opt_ins(mode):
            connectors = role_args(self.roles, mode).get("extra-kv-connectors") or []
            return dict(next(c for c in connectors if is_store_connector(c)).get("kv_connector_extra_config", {}))
        if ATOM_OFFLOAD_CONFIG_ENV in role_env(self.roles, mode):
            return None
        return {}

    def mooncake_store_modes(self) -> tuple[WorkerMode, ...]:
        """The roles that enable the Mooncake Store offload, one way or the other."""
        modes: tuple[WorkerMode, ...] = ("prefill", "decode", "agg")
        return tuple(mode for mode in modes if self.mooncake_store_opt_ins(mode))

    def reads_mooncake_masters(self, mode: WorkerMode) -> bool:
        return self.mooncake_kv_store is not None and bool(self.mooncake_store_opt_ins(mode))

    def reads_mooncake_pools(self, mode: WorkerMode) -> bool:
        """A role srtctl tells where the Store is: opted in, and neither it nor ``store_config`` names an address."""
        if not self.reads_mooncake_masters(mode):
            return False
        recipe = self.mooncake_store_recipe(mode)
        store_config = (self.mooncake_kv_store.store_config if self.mooncake_kv_store is not None else None) or {}
        return recipe is not None and not ATOM_STORE_ADDRESS_KEYS & {*store_config, *recipe}

    def mooncake_process_env(self) -> dict[str, str]:
        return dict(ATOM_MOONCAKE_PROCESS_ENV) if self.mooncake_kv_store is not None else {}

    def mooncake_store_fill(self, view: MooncakeView, node_ip: str, recipe: Mapping[str, Any]) -> dict[str, Any]:
        """A role's ``mooncake_store.*`` keys: the master's ``store_config``, then srtctl's, then the recipe's.

        srtctl writes ``local_hostname`` (the worker's IP) and where the Store is: the
        per-NIC pools when the masters form them, else the primary master. A recipe (or a
        ``store_config``) that names any address key keeps its own and gets none.
        """
        store = self.mooncake_kv_store
        fill: dict[str, Any] = {
            **((store.store_config if store is not None else None) or {}),
            ATOM_STORE_HOST_KEY: node_ip,
        }
        if not ATOM_STORE_ADDRESS_KEYS & {*fill, *recipe}:
            if view.pools:
                fill["mooncake_store.pools"] = {
                    device: {"master": address.master_server_address, "metadata": address.metadata_url}
                    for device, address in sorted(view.pools.items())
                }
            else:
                primary = view.require_primary("engine type atom")
                fill["mooncake_store.master"] = primary.master_server_address
                fill["mooncake_store.metadata"] = primary.metadata_url
        return dict(sorted({**fill, **recipe}.items()))

    def get_mooncake_worker_env(
        self, master: str | MooncakeView, local_hostname: str, mode: WorkerMode | None = None
    ) -> dict[str, str]:
        """``MC_NUM_QP_PER_EP=1`` and ``mooncake_kv_store.env`` for a role that enables the Store offload,
        plus ``ATOM_KV_OFFLOAD_EXTRA_CONFIG`` when it does through ``ATOM_KV_OFFLOAD``.

        ATOM reads no ``MOONCAKE_*`` variable, so none is set. A variable in the role's
        ``env`` wins: a role that writes its own ``ATOM_KV_OFFLOAD_EXTRA_CONFIG`` gets none.
        """
        from srtctl.services.mooncake import as_view

        store = self.mooncake_kv_store
        if store is None:
            return {}
        role = role_env(self.roles, mode) if mode is not None else {}
        ways = self.mooncake_store_opt_ins(mode) if mode is not None else ()
        env = {**ATOM_QP_ENV, **store.env} if ways else dict(store.env)
        if "env" in ways and ATOM_OFFLOAD_CONFIG_ENV not in role:
            fill = self.mooncake_store_fill(as_view(master), local_hostname, {})
            env[ATOM_OFFLOAD_CONFIG_ENV] = json.dumps(fill, separators=(",", ":"), sort_keys=True)
        return {key: value for key, value in env.items() if key not in role}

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
        self,
        process: Process,
        worker_ip: str,
        extra_connectors: list[dict[str, Any]],
        mooncake_view: MooncakeView | None = None,
    ) -> str | None:
        """Mooncake for P/D workers plus the role's extra connectors; several are wrapped in ``multi``.

        With ``mooncake_view`` (a ``mooncake-master`` service runs), a ``mooncake_store``
        connector gets the Store's address and this worker's IP (``mooncake_store_fill``).
        """
        connectors = []
        for connector in extra_connectors:
            if connector.get("kv_connector") == "lmcache_mp":
                # Dial the node-local lmcache-server service unless the recipe set a port.
                extra = {"lmcache.mp.port": LMCACHE_SERVER_PORT, **connector.get("kv_connector_extra_config", {})}
                connector = {**connector, "kv_connector_extra_config": extra}
            elif is_store_connector(connector) and mooncake_view is not None:
                extra = self.mooncake_store_fill(
                    mooncake_view, worker_ip, connector.get("kv_connector_extra_config", {})
                )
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
        from srtctl.services.mooncake import MooncakeMasters

        view = None
        mode = process.endpoint_mode
        if self.reads_mooncake_masters(mode) and isinstance(runtime.mooncake_masters, MooncakeMasters):
            view = runtime.mooncake_masters.view(process.node, f"{mode} worker", self.reads_mooncake_pools(mode))
        kv_transfer_config = self._kv_transfer_config(process, worker_ip, extra_connectors, view)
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
