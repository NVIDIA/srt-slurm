# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
srtctl - Benchmark submission framework for distributed serving workloads.

This package provides Python-first orchestration for LLM inference benchmarks
on SLURM clusters, supporting multiple backends:
- SGLang (with prefill/decode disaggregation)
- vLLM (placeholder)
- TensorRT-LLM (placeholder)

Key modules:
- core.config: Configuration loading and validation
- core.schema: Frozen dataclass definitions (SrtConfig, etc.)
- core.runtime: RuntimeContext for computed paths and values
- core.topology: Endpoint and Process dataclasses for worker allocation
- core.processes: Process lifecycle management
- core.slurm: SLURM utilities (srun, nodelist, IP resolution)
- core.health: HTTP health check and port waiting utilities
- core.ip_utils: IP address resolution utilities
- backends: Backend-specific configuration dataclasses
- cli.submit: Job submission interface
- cli.do_sweep: Main orchestration script
- logging_utils: Logging configuration

Usage:
    # Submit with orchestrator (Python-controlled)
    srtctl apply -f config.yaml
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .backends import (
        Backend,
        BackendConfig,
        BackendType,
        SGLangBackend,
    )
    from .core.config import get_srtslurm_setting, load_config
    from .core.formatting import FormattablePath, FormattableString
    from .core.processes import (
        ManagedProcess,
        NamedProcesses,
        ProcessRegistry,
    )
    from .core.runtime import Nodes, RuntimeContext
    from .core.schema import SrtConfig
    from .core.slurm import get_hostname_ip, get_slurm_job_id
    from .core.topology import Endpoint, Process, allocate_endpoints, endpoints_to_processes
    from .logging_utils import setup_logging

    __version__: str

_SUBMODULES = {"core", "backends", "logging_utils", "version"}

__all__ = [
    # Backends
    "Backend",
    "BackendConfig",
    "BackendType",
    # Endpoints
    "Endpoint",
    # Formatting
    "FormattablePath",
    "FormattableString",
    # Process management
    "ManagedProcess",
    "NamedProcesses",
    # Runtime
    "Nodes",
    "Process",
    "ProcessRegistry",
    "RuntimeContext",
    "SGLangBackend",
    "SrtConfig",
    # Version
    "__version__",
    "allocate_endpoints",
    "endpoints_to_processes",
    "get_hostname_ip",
    "get_slurm_job_id",
    "get_srtslurm_setting",
    # Config
    "load_config",
    # Logging
    "setup_logging",
]


def __getattr__(name: str) -> Any:
    """Resolve public names on demand, sharing the core package's export table."""
    if name in _SUBMODULES:
        value = import_module(f"{__name__}.{name}")
    elif name == "__version__":
        from srtctl.version import package_version

        value = package_version()
    elif name == "setup_logging":
        from srtctl.logging_utils import setup_logging

        value = setup_logging
    elif name in __all__:
        value = getattr(import_module("srtctl.core"), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)
