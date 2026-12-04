# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``type: mooncake-store``: a standalone Mooncake Store process wired to the managed master.

Lets inference workers run embedded Mooncake clients with
``MOONCAKE_GLOBAL_SEGMENT_SIZE=0`` while dedicated per-node stores own the DRAM
segments (decode nodes contribute host memory without an in-process HiCache
pool). Requires ``engine.mooncake_kv_store``, which is what launches the master
the store registers with. Starts before workers and is critical by default.
With ``options.egm: true``, the packaged native provider owns a HOST_NUMA
pool over NVLink instead of launching Mooncake's ordinary Store service.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

from marshmallow import ValidationError

from srtctl.ports import MOONCAKE_HTTP_METADATA_PORT, MOONCAKE_MASTER_PORT
from srtctl.services.config import FileProbe, ServiceReadinessConfig
from srtctl.services.mooncake_egm_donor import parse_size
from srtctl.services.registry import ServiceKind, ServiceLaunchContext, register_service

if TYPE_CHECKING:
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.schema import SrtConfig
    from srtctl.services.config import ServiceConfig


@register_service("mooncake-store")
class MooncakeStoreService(ServiceKind):
    """Standalone Mooncake Store; one instance per placed node, started before workers."""

    default_command = ("python", "-m", "mooncake.mooncake_store_service")
    default_start = "before_workers"
    default_critical = True
    option_keys = ("egm", "segment_size", "numa_nodes", "config_path", "ready_file")

    def validate(self, service: ServiceConfig, config: SrtConfig) -> None:
        if config.backend.mooncake_kv_store is None:
            raise ValidationError(
                f"services[{service.name}] (type mooncake-store) requires engine.mooncake_kv_store, "
                "which launches the master the store registers with"
            )

        egm = service.options.get("egm", False)
        if not isinstance(egm, bool):
            raise ValidationError(f"services[{service.name}].options.egm must be a boolean")
        if egm:
            try:
                parse_size(str(service.options.get("segment_size", "")))
            except argparse.ArgumentTypeError as exc:
                raise ValidationError(f"services[{service.name}].options.segment_size: {exc}") from exc
        elif set(service.options) - {"egm"}:
            raise ValidationError(f"services[{service.name}] EGM options require options.egm: true")

    def build_command(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> list[str]:
        if not service.options.get("egm") or service.command is not None:
            return super().build_command(service, ctx)
        return [
            "python3",
            "/logs/mooncake_egm_donor.py",
            "serve",
            "--config",
            str(service.options.get("config_path", "/logs/mooncake_store_config_prefill.json")),
            "--segment-size",
            str(service.options["segment_size"]),
            "--numa-nodes",
            str(service.options.get("numa_nodes", "auto")),
            "--ready-file",
            self._ready_file(service, ctx),
            *service.args,
        ]

    @staticmethod
    def _ready_file(service: ServiceConfig, ctx: ServiceLaunchContext) -> str:
        return str(service.options.get("ready_file", f"/logs/{service.name}_{ctx.index}.ready"))

    def readiness(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> ServiceReadinessConfig | None:
        if not service.options.get("egm"):
            return None
        return ServiceReadinessConfig(
            file=FileProbe(path=self._ready_file(service, ctx).removeprefix("/logs/")),
            timeout_seconds=300,
        )

    def prepare(self, service: ServiceConfig, runtime: RuntimeContext, config: SrtConfig) -> None:
        if service.options.get("egm"):
            # Run the stdlib-only provider directly: containers need Mooncake, not
            # srtctl's orchestration dependencies or a mounted configs patch.
            source = Path(__file__).with_name("mooncake_egm_donor.py")
            (runtime.log_dir / source.name).write_text(source.read_text())

    def container_fallback(self, config: SrtConfig) -> str | None:
        mooncake_cfg = config.backend.mooncake_kv_store
        return mooncake_cfg.container if mooncake_cfg is not None else None

    def default_environment(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> dict[str, str]:
        if service.options.get("egm"):
            return {}
        # The recipe may pin a specific NIC identity by setting this itself.
        return {"MOONCAKE_LOCAL_HOSTNAME": ctx.node_ip}

    def forced_environment(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> dict[str, str]:
        if service.options.get("egm"):
            return {}
        infra_ip = ctx.runtime.infra_node_ip
        return {
            "MOONCAKE_MASTER": f"{infra_ip}:{MOONCAKE_MASTER_PORT}",
            "MOONCAKE_TE_META_DATA_SERVER": f"http://{infra_ip}:{MOONCAKE_HTTP_METADATA_PORT}/metadata",
        }
