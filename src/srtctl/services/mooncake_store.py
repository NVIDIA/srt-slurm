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
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from marshmallow import ValidationError

from srtctl.runtime_scripts.mooncake_egm_store import P2P_HANDSHAKE, READY_MARKER
from srtctl.services.config import LogProbe, ServiceReadinessConfig
from srtctl.services.mooncake import (
    MooncakeMasterAddress,
    MooncakeMasters,
    as_view,
    mooncake_masters_of,
    store_master_name,
)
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


@register_service("mooncake-store")
class MooncakeStoreService(ServiceKind):
    """Standalone Mooncake Store; one instance per placed node, started before workers."""

    default_command = ("python", "-m", "mooncake.mooncake_store_service")
    default_start = "before_workers"
    default_critical = True
    # egm: lend each NUMA socket's DRAM as an EGM segment (MooncakeEgmOptions).
    # master: the mooncake-master service to register with; required with several.
    option_keys = ("egm", "master")

    def validate(self, service: ServiceConfig, config: SrtConfig) -> None:
        store_master_name(service, mooncake_masters_of(config))
        if MooncakeEgmOptions.from_service(service) is None:
            return
        label = f"services[{service.name}]"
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

    def build_command(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> list[str]:
        egm = MooncakeEgmOptions.from_service(service)
        if egm is None:
            return list(service.effective_command)
        return egm.launcher_command(self._startup_timeout(service))

    def default_environment(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> dict[str, str]:
        # The recipe may pin a specific NIC identity by setting this itself.
        return {"MOONCAKE_LOCAL_HOSTNAME": ctx.node_ip}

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
        master = self.bound_master(service, ctx)
        metadata = master.metadata_url
        if MooncakeEgmOptions.from_service(service) is not None:
            metadata = P2P_HANDSHAKE
        return {"MOONCAKE_MASTER": master.master_server_address, "MOONCAKE_TE_META_DATA_SERVER": metadata}

    def readiness(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> ServiceReadinessConfig | None:
        if MooncakeEgmOptions.from_service(service) is None:
            return None
        return ServiceReadinessConfig(
            log=LogProbe(pattern=re.escape(READY_MARKER)),
            timeout_seconds=EGM_STARTUP_TIMEOUT_SECONDS + EGM_READINESS_MARGIN_SECONDS,
        )
