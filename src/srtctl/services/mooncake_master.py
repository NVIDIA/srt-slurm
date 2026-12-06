# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``type: mooncake-master``: the Mooncake master that stores and workers register with.

Declared as a ``services:`` entry, or implied by ``engine.mooncake_kv_store``:
either way srtctl injects ``MOONCAKE_MASTER``, ``MOONCAKE_TE_META_DATA_SERVER``,
and ``MOONCAKE_LOCAL_HOSTNAME`` into every worker (``expand_services`` maps a
declared entry onto the internal ``engine.mooncake_kv_store`` field so the
engine-side validation and env injection read one field). vLLM and TRT-LLM
workers also get ``MOONCAKE_CONFIG_PATH``, a client config srtctl renders from
``options.store_config`` (TRT-LLM: one per role, with ``roles.<role>.mooncake_store_config``);
SGLang workers whose role sets ``hicache-storage-backend: mooncake`` get the same
render as ``SGLANG_HICACHE_MOONCAKE_CONFIG_PATH``.
Runs on the infra node, before workers, with the embedded HTTP metadata server
and the metrics endpoint on, all three ports gated. TRT-LLM's
``trtllm-serve mooncake_master`` wraps this same binary, so it is not needed.

A recipe may declare several masters, each with its own ports (``options.rpc_port``,
``metadata_port``, ``metrics_port``) and placement; those engines read the primary one,
and a ``mooncake-store`` picks its own with ``options.master`` (``services/mooncake.py``).
``options.rdma_device`` names the RDMA device a master pools for, ``options.numa``
binds it to a NUMA node (``services/numa.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import astuple
from typing import TYPE_CHECKING

from marshmallow import ValidationError

from srtctl.services.mooncake import (
    DEFAULT_MASTER_PORTS,
    MASTER_OPTION_KEYS,
    MASTER_OPTION_PORTS,
    MASTER_PORT_FLAGS,
    PRIMARY_ONLY_OPTION_KEYS,
    MasterPorts,
    external_address,
    master_ports,
    master_rdma_device,
    mooncake_masters_of,
    primary_master_name,
)
from srtctl.services.numa import NumaBinding, numa_command
from srtctl.services.registry import ServiceKind, ServiceLaunchContext, register_service

if TYPE_CHECKING:
    from srtctl.core.schema import SrtConfig
    from srtctl.services.config import ServiceConfig


def mooncake_master_command(extra_args: Sequence[str] = (), ports: MasterPorts = DEFAULT_MASTER_PORTS) -> list[str]:
    """The master command, including recipe-provided version-specific flags.

    ``--port`` is upstream's deprecated spelling of ``--rpc_port``, still accepted.
    """
    return [
        "mooncake_master",
        f"--port={ports.rpc}",
        "--enable_http_metadata_server=true",
        f"--http_metadata_server_port={ports.metadata}",
        "--eviction_high_watermark_ratio=0.9",
        "--default_kv_lease_ttl=10000",
        "--rpc_thread_num=16",
        "--enable_metric_reporting=true",
        f"--metrics_port={ports.metrics}",
        *extra_args,
    ]


@register_service("mooncake-master")
class MooncakeMasterService(ServiceKind):
    """Mooncake master on the infra node; ``args`` are appended to the fixed command."""

    builds_command = True
    default_start = "before_workers"
    default_critical = True
    default_placement = "infra"
    default_readiness_ports = astuple(DEFAULT_MASTER_PORTS)
    supports_dedicated = True
    supports_external = True
    # rpc_port / metadata_port / metrics_port move the master's ports; rdma_device is the
    # device it pools for; numa binds it; worker-side Mooncake client JSON, primary master
    # only: store_config (vLLM, TRT-LLM, SGLang HiCache), device_names_by_gpu (vLLM).
    option_keys = MASTER_OPTION_KEYS

    def validate(self, service: ServiceConfig, config: SrtConfig) -> None:
        label = f"services[{service.name}]"
        ports = astuple(master_ports(service))
        for port in ports:
            if ports.count(port) > 1:
                raise ValidationError(
                    f"{label}.options: rpc_port, metadata_port and metrics_port must differ; got {port} twice"
                )
        for arg in service.args:
            flag = str(arg).split("=", 1)[0]
            if flag in MASTER_PORT_FLAGS:
                raise ValidationError(
                    f"{label}.args: {flag} is set by srtctl; use options.{MASTER_PORT_FLAGS[flag]} so consumers "
                    "are pointed at the same port"
                )
        if service.external:
            external_address(service)
        master_rdma_device(service)
        NumaBinding.from_service(service)
        if service.enabled and service.name != primary_master_name(mooncake_masters_of(config)):
            for key in PRIMARY_ONLY_OPTION_KEYS:
                if key in service.options:
                    raise ValidationError(
                        f"{label}.options.{key} only applies to the primary mooncake-master "
                        "(the only one, or the one named 'mooncake-master')"
                    )

    def listen_ports(self, service: ServiceConfig) -> tuple[int, ...]:
        # The options, also under a recipe command: they say where consumers are pointed.
        return astuple(master_ports(service))

    def option_ports(self, service: ServiceConfig) -> dict[str, int]:
        return dict(zip(MASTER_OPTION_PORTS, astuple(master_ports(service)), strict=True))

    def build_command(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> list[str]:
        if service.command is not None:
            return [*numa_command(service), *service.effective_command]
        return [*numa_command(service), *mooncake_master_command(service.args, master_ports(service))]

    def default_environment(self, service: ServiceConfig, ctx: ServiceLaunchContext) -> dict[str, str]:
        # What the engine's Mooncake processes need (ATOM: no GPU, one QP per endpoint).
        return ctx.config.backend.mooncake_process_env() if ctx.config is not None else {}

    def container_fallback(self, config: SrtConfig) -> str | None:
        mooncake_cfg = config.backend.mooncake_kv_store
        return mooncake_cfg.container if mooncake_cfg is not None else None
