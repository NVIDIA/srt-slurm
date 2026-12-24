# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Core modules for srtctl.

This package contains:
- config: Configuration loading and validation
- schema: Frozen dataclass schemas (SrtConfig, etc.)
- formatting: FormattablePath and FormattableString for deferred expansion
- runtime: RuntimeContext for computed paths and values
- topology: Endpoint and Process dataclasses for worker allocation
- processes: Process lifecycle management
- slurm: SLURM utilities (srun, nodelist, IP resolution)
- health: HTTP health check and port waiting utilities
- ip_utils: IP address resolution utilities
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from srtctl.backends import (
        Backend,
        BackendConfig,
        BackendType,
        SGLangBackend,
    )

    from .config import (
        find_cluster_config_path,
        get_srtslurm_setting,
        load_config,
    )
    from .formatting import FormattablePath, FormattableString
    from .health import (
        WorkerHealthResult,
        check_dynamo_health,
        check_static_router_health,
        wait_for_etcd,
        wait_for_health,
        wait_for_http_endpoints,
        wait_for_model,
        wait_for_port,
    )
    from .ip_utils import get_local_ip, get_node_ip
    from .processes import (
        ManagedProcess,
        NamedProcesses,
        ProcessRegistry,
        setup_signal_handlers,
        start_process_monitor,
    )
    from .runtime import Nodes, RuntimeContext
    from .schema import (
        DEFAULT_AI_ANALYSIS_PROMPT,
        AIAnalysisConfig,
        BenchmarkConfig,
        ClusterConfig,
        FrontendConfig,
        HealthCheckConfig,
        ModelConfig,
        OutputConfig,
        ProfilingConfig,
        ProfilingPhaseConfig,
        ResourceConfig,
        RoleConfig,
        SlurmConfig,
        SrtConfig,
        Topology,
    )
    from .slurm import (
        get_container_mounts_str,
        get_hostname_ip,
        get_node_ips,
        get_slurm_job_id,
        get_slurm_nodelist,
        run_command,
        start_srun_process,
    )
    from .topology import (
        Endpoint,
        NodePortAllocator,
        Process,
        allocate_endpoints,
        endpoints_to_processes,
    )

__all__ = [
    "DEFAULT_AI_ANALYSIS_PROMPT",
    "AIAnalysisConfig",
    "Backend",
    "BackendConfig",
    "BackendType",
    "BenchmarkConfig",
    "ClusterConfig",
    # Topology (worker allocation)
    "Endpoint",
    # Formatting
    "FormattablePath",
    "FormattableString",
    "FrontendConfig",
    "HealthCheckConfig",
    # Process management
    "ManagedProcess",
    "ModelConfig",
    "NamedProcesses",
    "NodePortAllocator",
    # Runtime
    "Nodes",
    "OutputConfig",
    "Process",
    "ProcessRegistry",
    "ProfilingConfig",
    "ProfilingPhaseConfig",
    "ResourceConfig",
    "RoleConfig",
    "RuntimeContext",
    # Backend configs (re-exported from backends)
    "SGLangBackend",
    "SlurmConfig",
    # Schema types (frozen dataclasses)
    "SrtConfig",
    "Topology",
    "WorkerHealthResult",
    "allocate_endpoints",
    "check_dynamo_health",
    "check_static_router_health",
    "endpoints_to_processes",
    "find_cluster_config_path",
    "get_container_mounts_str",
    "get_hostname_ip",
    "get_local_ip",
    # IP utilities
    "get_node_ip",
    "get_node_ips",
    # SLURM utilities
    "get_slurm_job_id",
    "get_slurm_nodelist",
    "get_srtslurm_setting",
    # Config loading
    "load_config",
    "run_command",
    "setup_signal_handlers",
    "start_process_monitor",
    "start_srun_process",
    "wait_for_etcd",
    "wait_for_health",
    "wait_for_http_endpoints",
    "wait_for_model",
    # Health checks
    "wait_for_port",
]

_EXPORTS = {
    "Backend": "srtctl.backends",
    "BackendConfig": "srtctl.backends",
    "BackendType": "srtctl.backends",
    "SGLangBackend": "srtctl.backends",
    "find_cluster_config_path": "srtctl.core.config",
    "get_srtslurm_setting": "srtctl.core.config",
    "load_config": "srtctl.core.config",
    "FormattablePath": "srtctl.core.formatting",
    "FormattableString": "srtctl.core.formatting",
    "WorkerHealthResult": "srtctl.core.health",
    "check_dynamo_health": "srtctl.core.health",
    "check_static_router_health": "srtctl.core.health",
    "wait_for_etcd": "srtctl.core.health",
    "wait_for_health": "srtctl.core.health",
    "wait_for_http_endpoints": "srtctl.core.health",
    "wait_for_model": "srtctl.core.health",
    "wait_for_port": "srtctl.core.health",
    "get_local_ip": "srtctl.core.ip_utils",
    "get_node_ip": "srtctl.core.ip_utils",
    "ManagedProcess": "srtctl.core.processes",
    "NamedProcesses": "srtctl.core.processes",
    "ProcessRegistry": "srtctl.core.processes",
    "setup_signal_handlers": "srtctl.core.processes",
    "start_process_monitor": "srtctl.core.processes",
    "Nodes": "srtctl.core.runtime",
    "RuntimeContext": "srtctl.core.runtime",
    "DEFAULT_AI_ANALYSIS_PROMPT": "srtctl.core.schema",
    "AIAnalysisConfig": "srtctl.core.schema",
    "BenchmarkConfig": "srtctl.core.schema",
    "ClusterConfig": "srtctl.core.schema",
    "FrontendConfig": "srtctl.core.schema",
    "HealthCheckConfig": "srtctl.core.schema",
    "ModelConfig": "srtctl.core.schema",
    "OutputConfig": "srtctl.core.schema",
    "ProfilingConfig": "srtctl.core.schema",
    "ProfilingPhaseConfig": "srtctl.core.schema",
    "ResourceConfig": "srtctl.core.schema",
    "RoleConfig": "srtctl.core.schema",
    "SlurmConfig": "srtctl.core.schema",
    "SrtConfig": "srtctl.core.schema",
    "Topology": "srtctl.core.schema",
    "get_container_mounts_str": "srtctl.core.slurm",
    "get_hostname_ip": "srtctl.core.slurm",
    "get_node_ips": "srtctl.core.slurm",
    "get_slurm_job_id": "srtctl.core.slurm",
    "get_slurm_nodelist": "srtctl.core.slurm",
    "run_command": "srtctl.core.slurm",
    "start_srun_process": "srtctl.core.slurm",
    "Endpoint": "srtctl.core.topology",
    "NodePortAllocator": "srtctl.core.topology",
    "Process": "srtctl.core.topology",
    "allocate_endpoints": "srtctl.core.topology",
    "endpoints_to_processes": "srtctl.core.topology",
}


_SUBMODULES = {module.removeprefix(f"{__name__}.") for module in _EXPORTS.values() if module.startswith(f"{__name__}.")}


def __getattr__(name: str) -> Any:
    """Import only the module that defines the requested public symbol."""
    if name in _SUBMODULES:
        value = import_module(f"{__name__}.{name}")
    elif name in _EXPORTS:
        value = getattr(import_module(_EXPORTS[name]), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)
