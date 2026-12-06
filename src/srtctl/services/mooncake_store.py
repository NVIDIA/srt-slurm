# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``type: mooncake-store``: a standalone Mooncake Store process wired to the managed master.

Lets inference workers run embedded Mooncake clients with
``MOONCAKE_GLOBAL_SEGMENT_SIZE=0`` while dedicated per-node stores own the DRAM
segments (decode nodes contribute host memory without an in-process HiCache
pool). Registers with a ``mooncake-master`` service: the only one, or the one
``options.master`` names. Starts before workers and is critical by default.

``options.egm`` lends each NUMA socket's host DRAM as an EGM segment that
clients reach over NVLink, through ``runtime_scripts/mooncake_egm_store.py``
instead of ``mooncake.mooncake_store_service`` (which cannot mount EGM; see the
script). Starting before the workers matters here: the stores size their
segments from free memory before the workers load weights.

``options.client`` runs Mooncake's C++ real client, ``mooncake_client``, instead:
a segment owner that takes the master's address as flags
(``mooncake-store/src/real_client_main.cpp``), the per-NUMA RDMA owners ATOM's
Mooncake Store offload reads from. ``options.numa`` binds a store to a NUMA node
(``services/numa.py``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from marshmallow import ValidationError

from srtctl.ports import MOONCAKE_CLIENT_PORT
from srtctl.runtime_scripts.mooncake_egm_store import P2P_HANDSHAKE, READY_MARKER
from srtctl.services.config import LogProbe, ServiceReadinessConfig
from srtctl.services.mooncake import (
    MooncakeMasterAddress,
    MooncakeMasters,
    as_view,
    master_rdma_device,
    mooncake_masters_of,
    store_master_name,
)
from srtctl.services.numa import NumaBinding, numa_command
from srtctl.services.registry import ServiceKind, ServiceLaunchContext, register_service

if TYPE_CHECKING:
    from srtctl.core.schema import SrtConfig
    from srtctl.services.config import ServiceConfig

# runtime_scripts/ is mounted at /srtctl-runtime in every container.
EGM_LAUNCHER = "/srtctl-runtime/mooncake_egm_store.py"
# What an EGM store's clients must agree on (the mooncake-master service's options.store_config):
# Mooncake mounts an EGM pool only over NVLink, and the stores register through the P2P handshake.
EGM_CLIENT_CONFIG = {"protocol": "nvlink", "metadata_server": P2P_HANDSHAKE}
# Seconds the launcher gives every socket to mount when the recipe sets no readiness timeout.
EGM_STARTUP_TIMEOUT_SECONDS = 600
# The readiness probe outlasts the launcher's startup timeout by this much, so the launcher's own timeout
# fires first: it logs the sockets still pending and stops their stores before the job gives up.
EGM_READINESS_MARGIN_SECONDS = 60
# options.client: Mooncake's C++ real client.
CLIENT_BINARY = "mooncake_client"
# Logged once its segment is mounted, right before the RPC server starts (real_client_main.cpp);
# a mount that fails is LOG(FATAL) "Failed to setup client", which ends the process.
CLIENT_READY_PATTERN = "Starting real client service on "
# Registering a few hundred GiB of hugetlb-backed segment takes minutes.
CLIENT_READY_TIMEOUT_SECONDS = 1800
# What ATOM's atomesh launcher gives its owners (.github/scripts/atomesh/pd_server_atom.sh, 6858df15e):
# no GPU (a process that sees one probes every buffer through HIP), one QP per endpoint (ATOM's Store
# offload refuses another count), glibc's THP malloc so the NICs register the segment in 64 GiB MRs.
CLIENT_DEFAULT_ENV = {
    "HIP_VISIBLE_DEVICES": "-1",
    "CUDA_VISIBLE_DEVICES": "-1",
    "MC_NUM_QP_PER_EP": "1",
    "GLIBC_TUNABLES": "glibc.malloc.hugetlb=1",
    "MC_MAX_MR_SIZE": "68719476736",
}
# RDMA registration pins the whole segment.
CLIENT_PREAMBLE = 'ulimit -l unlimited 2>/dev/null || ulimit -l "$(ulimit -H -l)"'
# Flags srtctl writes from options.client and the bound master; args may not repeat them.
CLIENT_FLAGS = (
    "--host",
    "--port",
    "--master_server_address",
    "--metadata_server",
    "--protocol",
    "--device_names",
    "--global_segment_size",
)
_CLIENT_KEYS = ("global_segment_size", "port", "protocol", "device_names", "local_buffer_size", "threads")
_EGM_KEYS = (
    "lend_gib_per_socket",
    "reserve_gib_per_socket",
    "min_lend_gib",
    "sockets",
    "reclaim_page_cache",
    "local_buffer_size",
)


def _int(raw: dict[str, Any], key: str, default: int | None, minimum: int, label: str) -> int:
    value = raw.get(key, default)
    if value is None:
        raise ValidationError(f"{label}.{key} is required")
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValidationError(f"{label}.{key} must be an integer >= {minimum}; got {value!r}")
    return value


@dataclass(frozen=True)
class MooncakeEgmOptions:
    """``options.egm`` of a ``mooncake-store`` service: what each NUMA socket of a node lends.

    Attributes:
        lend_gib_per_socket: GiB each socket lends at most.
        reserve_gib_per_socket: GiB each socket keeps for the node's own processes.
        min_lend_gib: The launch fails when a socket can lend less.
        sockets: NUMA nodes that lend; None means every node with CPUs.
        reclaim_page_cache: Touch and free a socket-bound buffer before mounting, which evicts page cache.
        local_buffer_size: Bytes of each store process's Mooncake local buffer.
    """

    lend_gib_per_socket: int
    reserve_gib_per_socket: int = 64
    min_lend_gib: int = 32
    sockets: tuple[int, ...] | None = None
    reclaim_page_cache: bool = True
    local_buffer_size: int = 16 << 20

    @classmethod
    def from_service(cls, service: ServiceConfig) -> MooncakeEgmOptions | None:
        """The service's ``options.egm``, validated; None when the service has none."""
        raw = service.options.get("egm")
        if raw is None:
            return None
        label = f"services[{service.name}].options.egm"
        if not isinstance(raw, dict):
            raise ValidationError(f"{label} must be a mapping with at least lend_gib_per_socket")
        unknown = sorted(set(raw) - set(_EGM_KEYS))
        if unknown:
            raise ValidationError(f"{label} has unknown keys {unknown}; known: {', '.join(_EGM_KEYS)}")
        lend = _int(raw, "lend_gib_per_socket", None, 1, label)
        minimum = _int(raw, "min_lend_gib", cls.min_lend_gib, 1, label)
        if lend < minimum:
            raise ValidationError(f"{label}.lend_gib_per_socket ({lend}) is below min_lend_gib ({minimum})")
        sockets_raw = raw.get("sockets", "auto")
        sockets: tuple[int, ...] | None = None
        if sockets_raw != "auto":
            if (
                not isinstance(sockets_raw, list)
                or not sockets_raw
                or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in sockets_raw)
                or len(set(sockets_raw)) != len(sockets_raw)
            ):
                raise ValidationError(
                    f"{label}.sockets must be 'auto' or a list of distinct NUMA node ids; got {sockets_raw!r}"
                )
            sockets = tuple(sockets_raw)
        reclaim = raw.get("reclaim_page_cache", cls.reclaim_page_cache)
        if not isinstance(reclaim, bool):
            raise ValidationError(f"{label}.reclaim_page_cache must be true or false; got {reclaim!r}")
        return cls(
            lend_gib_per_socket=lend,
            reserve_gib_per_socket=_int(raw, "reserve_gib_per_socket", cls.reserve_gib_per_socket, 0, label),
            min_lend_gib=minimum,
            sockets=sockets,
            reclaim_page_cache=reclaim,
            local_buffer_size=_int(raw, "local_buffer_size", cls.local_buffer_size, 0, label),
        )

    def launcher_command(self, startup_timeout_seconds: int) -> list[str]:
        """The ``supervise`` argv of ``runtime_scripts/mooncake_egm_store.py``."""
        command = [
            "python3",
            EGM_LAUNCHER,
            "supervise",
            f"--lend-gib-per-socket={self.lend_gib_per_socket}",
            f"--reserve-gib-per-socket={self.reserve_gib_per_socket}",
            f"--min-lend-gib={self.min_lend_gib}",
            f"--sockets={'auto' if self.sockets is None else ','.join(map(str, self.sockets))}",
            f"--local-buffer-size={self.local_buffer_size}",
            f"--startup-timeout={startup_timeout_seconds}",
        ]
        if not self.reclaim_page_cache:
            command.append("--no-reclaim-page-cache")
        return command


@dataclass(frozen=True)
class MooncakeClientOptions:
    """``options.client`` of a ``mooncake-store`` service: run ``mooncake_client`` as the node's segment owner.

    Attributes:
        global_segment_size: Bytes of DRAM the client mounts as its segment.
        port: The client's RPC port; it also names its abstract socket, so it must differ per node.
        protocol: ``rdma`` or ``tcp``.
        device_names: RDMA devices; default: the bound master's ``options.rdma_device``.
        local_buffer_size: Bytes of the client's local buffer.
        threads: RPC server threads.
    """

    global_segment_size: int
    port: int = MOONCAKE_CLIENT_PORT
    protocol: Literal["rdma", "tcp"] = "rdma"
    device_names: tuple[str, ...] = ()
    local_buffer_size: int = 0
    threads: int = 4

    @classmethod
    def from_service(cls, service: ServiceConfig, master: ServiceConfig | None) -> MooncakeClientOptions | None:
        """The service's ``options.client``, validated; None when the service has none.

        ``master`` is the master the store registers with; without one (a store's ports
        alone are asked for) the RDMA device rules are not checked.
        """
        raw = service.options.get("client")
        if raw is None:
            return None
        label = f"services[{service.name}].options.client"
        if not isinstance(raw, dict):
            raise ValidationError(f"{label} must be a mapping with at least global_segment_size")
        unknown = sorted(set(raw) - set(_CLIENT_KEYS))
        if unknown:
            raise ValidationError(f"{label} has unknown keys {unknown}; known: {', '.join(_CLIENT_KEYS)}")
        port = _int(raw, "port", cls.port, 1024, label)
        if port > 65535:
            raise ValidationError(f"{label}.port must be an integer port in 1024-65535; got {port!r}")
        protocol = raw.get("protocol", cls.protocol)
        if protocol not in ("rdma", "tcp"):
            raise ValidationError(f"{label}.protocol must be rdma or tcp; got {protocol!r}")
        devices_raw = raw.get("device_names")
        if devices_raw is not None and (
            not isinstance(devices_raw, list)
            or any(not isinstance(d, str) or not d.strip() or "," in d for d in devices_raw)
        ):
            raise ValidationError(f"{label}.device_names must be a list of RDMA device names; got {devices_raw!r}")
        devices = tuple(devices_raw or ())
        rail = master_rdma_device(master) if master is not None else None
        if master is not None and protocol == "rdma":
            if not devices and rail is None:
                raise ValidationError(
                    f"{label}.device_names is required with protocol rdma unless services[{master.name}] sets "
                    "options.rdma_device"
                )
            if devices and rail is not None and rail not in devices:
                raise ValidationError(
                    f"{label}.device_names must include {rail}, the rdma_device of services[{master.name}]"
                )
        if not devices and rail is not None and protocol == "rdma":
            devices = (rail,)
        return cls(
            global_segment_size=_int(raw, "global_segment_size", None, 1, label),
            port=port,
            protocol=protocol,
            device_names=devices,
            local_buffer_size=_int(raw, "local_buffer_size", cls.local_buffer_size, 0, label),
            threads=_int(raw, "threads", cls.threads, 1, label),
        )

    def command(self, node_ip: str, master: MooncakeMasterAddress) -> list[str]:
        """The ``mooncake_client`` argv; the flags are ``real_client_main.cpp``'s."""
        return [
            CLIENT_BINARY,
            f"--host={node_ip}",
            f"--port={self.port}",
            f"--master_server_address={master.master_server_address}",
            f"--metadata_server={master.metadata_url}",
            f"--protocol={self.protocol}",
            *([f"--device_names={','.join(self.device_names)}"] if self.device_names else []),
            f"--global_segment_size={self.global_segment_size}",
            f"--local_buffer_size={self.local_buffer_size}",
            f"--threads={self.threads}",
        ]


@register_service("mooncake-store")
class MooncakeStoreService(ServiceKind):
    """Standalone Mooncake Store; one instance per placed node, started before workers."""

    default_command = ("python", "-m", "mooncake.mooncake_store_service")
    default_start = "before_workers"
    default_critical = True
    # egm: lend each NUMA socket's DRAM as an EGM segment (MooncakeEgmOptions).
    # master: the mooncake-master service to register with; required with several.
    # client: run mooncake_client instead (MooncakeClientOptions); numa: services/numa.py.
    option_keys = ("egm", "master", "client", "numa")

    def validate(self, service: ServiceConfig, config: SrtConfig) -> None:
        masters = mooncake_masters_of(config)
        name = store_master_name(service, masters)
        master = next(m for m in masters if m.name == name)
        label = f"services[{service.name}]"
        egm = MooncakeEgmOptions.from_service(service)
        if egm is not None and "client" in service.options:
            raise ValidationError(f"{label}.options: client and egm are different store modes; set one")
        if egm is not None and "numa" in service.options:
            raise ValidationError(f"{label}.options.numa: egm binds each socket itself; drop numa")
        NumaBinding.from_service(service)
        if MooncakeClientOptions.from_service(service, master) is not None:
            if service.command is not None:
                raise ValidationError(
                    f"{label}: options.client builds the mooncake_client command; drop command (use args to "
                    "append flags)"
                )
            if service.effective_per != "node":
                raise ValidationError(
                    f"{label}: options.client runs one mooncake_client per node; placement.per: worker is not supported"
                )
            for arg in service.args:
                flag = str(arg).split("=", 1)[0]
                if flag in CLIENT_FLAGS:
                    raise ValidationError(f"{label}.args: {flag} is set from options.client / the bound master")
        if egm is None:
            return
        if service.command is not None or service.args:
            raise ValidationError(f"{label}: options.egm runs srtctl's EGM store launcher; drop command and args")
        if service.effective_per != "node":
            raise ValidationError(f"{label}: options.egm lends a whole node's sockets; drop placement.per: worker")
        if service.readiness is not None and service.readiness.timeout_seconds <= EGM_READINESS_MARGIN_SECONDS:
            raise ValidationError(
                f"{label}.readiness.timeout_seconds must exceed {EGM_READINESS_MARGIN_SECONDS}: the EGM launcher's "
                f"startup timeout is {EGM_READINESS_MARGIN_SECONDS}s shorter, so it fires first"
            )
        store = config.backend.mooncake_kv_store
        client = (store.store_config if store is not None else None) or {}
        mismatched = {key: client.get(key) for key, value in EGM_CLIENT_CONFIG.items() if client.get(key) != value}
        if mismatched:
            raise ValidationError(
                f"{label}.options.egm: the workers reach EGM segments over NVLink and find them through the P2P "
                "handshake, so the mooncake-master service's options.store_config must set "
                + ", ".join(f"{key}: {value}" for key, value in EGM_CLIENT_CONFIG.items())
                + f" (got {mismatched})"
            )

    def container_fallback(self, config: SrtConfig) -> str | None:
        mooncake_cfg = config.backend.mooncake_kv_store
        return mooncake_cfg.container if mooncake_cfg is not None else None

    @staticmethod
    def _startup_timeout(service: ServiceConfig) -> int:
        if service.readiness is None:
            return EGM_STARTUP_TIMEOUT_SECONDS
        return service.readiness.timeout_seconds - EGM_READINESS_MARGIN_SECONDS

    @staticmethod
    def _client(service: ServiceConfig, ctx: ServiceLaunchContext | None = None) -> MooncakeClientOptions | None:
        """``options.client`` with the bound master's ``rdma_device`` default, when ``ctx`` knows the master."""
        master = None
        masters = getattr(ctx.runtime, "mooncake_masters", None) if ctx is not None else None
        if isinstance(masters, MooncakeMasters):
            master = masters.services[store_master_name(service, list(masters.services.values()))]
        elif ctx is not None and ctx.config is not None:
            declared = mooncake_masters_of(ctx.config)
            name = store_master_name(service, declared)
            master = next(m for m in declared if m.name == name)
        return MooncakeClientOptions.from_service(service, master)

    def build_command(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> list[str]:
        egm = MooncakeEgmOptions.from_service(service)
        if egm is not None:
            return egm.launcher_command(self._startup_timeout(service))
        client = self._client(service, ctx)
        if client is not None:
            return [
                *numa_command(service),
                *client.command(ctx.node_ip, self.bound_master(service, ctx)),
                *service.args,
            ]
        return [*numa_command(service), *service.effective_command]

    def preamble(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> str | None:
        return CLIENT_PREAMBLE if "client" in service.options else None

    def default_environment(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> dict[str, str]:
        if "client" in service.options:
            # The transfer engine binds the node's job IP, not whatever interface it would pick.
            return {**CLIENT_DEFAULT_ENV, "MC_TCP_BIND_ADDRESS": ctx.node_ip}
        # The recipe may pin a specific NIC identity by setting this itself.
        engine = ctx.config.backend.mooncake_process_env() if ctx.config is not None else {}
        return {**engine, "MOONCAKE_LOCAL_HOSTNAME": ctx.node_ip}

    def listen_ports(self, service: ServiceConfig) -> tuple[int, ...]:
        client = MooncakeClientOptions.from_service(service, None)
        return (client.port,) if client is not None else self.default_readiness_ports

    def option_ports(self, service: ServiceConfig) -> dict[str, int]:
        client = MooncakeClientOptions.from_service(service, None)
        return {"client.port": client.port} if client is not None else {}

    @staticmethod
    def bound_master(service: ServiceConfig, ctx: ServiceLaunchContext) -> MooncakeMasterAddress:
        """The master this store registers with, as reached from ``ctx.node``."""
        # A context built without a job (tests, previews) has no resolved masters: the infra node's.
        masters = getattr(ctx.runtime, "mooncake_masters", None)
        if not isinstance(masters, MooncakeMasters):
            return as_view(ctx.runtime.infra_node_ip).require_primary(f"services[{service.name}]")
        name = store_master_name(service, list(masters.services.values()))
        return masters.address(name, ctx.node, f"services[{service.name}]")

    def forced_environment(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> dict[str, str]:
        if "client" in service.options:
            return {}  # mooncake_client reads no MOONCAKE_* environment: its master is on the command line
        master = self.bound_master(service, ctx)
        metadata = master.metadata_url
        if MooncakeEgmOptions.from_service(service) is not None:
            metadata = P2P_HANDSHAKE
        return {"MOONCAKE_MASTER": master.master_server_address, "MOONCAKE_TE_META_DATA_SERVER": metadata}

    def readiness(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> ServiceReadinessConfig | None:
        if "client" in service.options:
            return ServiceReadinessConfig(
                log=LogProbe(pattern=re.escape(CLIENT_READY_PATTERN)), timeout_seconds=CLIENT_READY_TIMEOUT_SECONDS
            )
        if MooncakeEgmOptions.from_service(service) is None:
            return None
        return ServiceReadinessConfig(
            log=LogProbe(pattern=re.escape(READY_MARKER)),
            timeout_seconds=EGM_STARTUP_TIMEOUT_SECONDS + EGM_READINESS_MARGIN_SECONDS,
        )
