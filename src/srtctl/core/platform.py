# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare a recipe's ``platform:`` block with the machine its job will run on.

``probe_host_platform`` reads this machine; ``job_host_platform`` decides whether
that says anything about the job's node (it does not under Slurm, where the job
runs elsewhere); ``check_platform_compatibility`` lists what is unmet. A fact the
probe could not establish is reported as unverified, never as a mismatch.
``PlatformCheck`` ties them together for one srtctl invocation.
"""

from __future__ import annotations

import os
import platform
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any

from srtctl.core.fingerprint import _run_cmd
from srtctl.core.launcher import launcher_from_name

if TYPE_CHECKING:
    from srtctl.core.schema import ExecutionMode, PlatformCheckMode, PlatformConfig

_KIB_PER_GIB = 1024**2
_MIB_PER_GIB = 1024
_BYTES_PER_GIB = 1024**3

_OS_NAMES = {"Linux": "linux", "Darwin": "macos", "Windows": "windows"}
_ARCH_NAMES = {"x86_64": "x86_64", "amd64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}

_VERSION = re.compile(r"\d+(?:\.\d+)*")
# The nvidia-smi banner says "CUDA Version: 12.8"; newer drivers say "CUDA UMD Version: 13.5".
_CUDA_BANNER = re.compile(r"CUDA (?:UMD )?Version\s*:\s*(\d+(?:\.\d+)*)")
# NVIDIA SoCs whose GPU shares system RAM (DGX Spark, Jetson, DRIVE), as nvidia-smi names them: "NVIDIA GB10",
# "Orin (nvgpu)". Superchips with Grace are not listed: their GPUs have their own HBM.
# An "[N/A]" memory.total proves nothing by itself; a virtualized discrete GPU can report it too.
_UNIFIED_MEMORY_GPU = re.compile(r"\b(?:GB10|Tegra|Orin|Thor)\b", re.IGNORECASE)


@dataclass(frozen=True)
class HostPlatformInfo:
    """What is known about the job's node; ``None`` for a fact that could not be established."""

    os: str | None = None
    execution: ExecutionMode | None = None
    arch: str | None = None
    memory_type: str | None = None
    vidmem_gb: float | None = None
    host_ram_gb: float | None = None
    driver_version: str | None = None
    cuda_version: str | None = None


@dataclass(frozen=True)
class PlatformMismatch:
    """One declared requirement the host does not meet, or that could not be checked."""

    field: str
    required: str
    # What the host has; None when it could not be determined.
    found: str | None

    @property
    def confirmed(self) -> bool:
        """True for a real mismatch, False for a requirement nobody could verify."""
        return self.found is not None

    @property
    def message(self) -> str:
        if self.found is None:
            return f"requires {self.required}; could not be verified from this machine"
        return f"requires {self.required}, found {self.found}"


@dataclass(frozen=True)
class _GpuInfo:
    memory_type: str | None = None
    vidmem_gb: float | None = None
    driver_version: str | None = None
    cuda_version: str | None = None


def _read_text(path: str) -> str:
    try:
        return Path(path).read_text()
    except OSError:
        return ""


def _probe_os() -> str | None:
    name = _OS_NAMES.get(platform.system())
    if name == "linux":
        kernel = _read_text("/proc/version").lower()
        # WSL2 boots Microsoft's own kernel: "5.15.153.1-microsoft-standard-WSL2", early ones without the suffix.
        if "microsoft-standard" in kernel or "wsl2" in kernel:
            return "wsl2"
        # WSL1 ("4.4.0-19041-Microsoft") has no Linux kernel, so it is neither `wsl2` nor native `linux`.
        if "-microsoft" in kernel:
            return None
    return name


def _probe_host_ram_gb(os_name: str | None) -> float | None:
    if os_name == "macos":
        size = _run_cmd("sysctl -n hw.memsize")
        return int(size) / _BYTES_PER_GIB if size and size.isdecimal() else None
    if match := re.search(r"^MemTotal:\s+(\d+) kB", _read_text("/proc/meminfo"), re.MULTILINE):
        return int(match[1]) / _KIB_PER_GIB
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / _BYTES_PER_GIB
    except (AttributeError, OSError, ValueError):  # no sysconf on Windows
        return None


def _probe_nvidia(host_ram_gb: float | None) -> _GpuInfo:
    """The node's NVIDIA GPUs through ``nvidia-smi``; every field None without a working one.

    The memory fields describe all GPUs together, so one GPU that cannot be read leaves them None.
    """
    query = _run_cmd("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits")
    lines = [line for line in (query or "").splitlines() if line.strip()]
    rows = [[cell.strip() for cell in line.rsplit(",", 2)] for line in lines if line.count(",") >= 2]
    if not rows:
        return _GpuInfo()

    memory_type, vidmem_gb = None, None
    framebuffers = [int(memory) for _, memory, _ in rows if memory.isdecimal()]
    # nvidia-smi prints an error message instead of a row for a GPU it cannot open.
    if len(rows) == len(lines):
        if all(_UNIFIED_MEMORY_GPU.search(name) for name, _, _ in rows):
            memory_type, vidmem_gb = "unified", host_ram_gb
        elif len(framebuffers) == len(rows):
            memory_type, vidmem_gb = "dedicated", sum(framebuffers) / _MIB_PER_GIB

    banner = _CUDA_BANNER.search(_run_cmd("nvidia-smi") or "")
    return _GpuInfo(
        memory_type=memory_type,
        vidmem_gb=vidmem_gb,
        driver_version=next((driver for _, _, driver in rows if _VERSION.fullmatch(driver)), None),
        cuda_version=banner[1] if banner else None,
    )


def probe_host_platform(launcher_execution: ExecutionMode | None = None) -> HostPlatformInfo:
    """Describe this machine. ``launcher_execution`` is the launcher's ``execution_mode``."""
    os_name = _probe_os()
    machine = platform.machine().lower()
    arch = _ARCH_NAMES.get(machine, machine or None)
    host_ram_gb = _probe_host_ram_gb(os_name)
    if os_name == "macos":
        # Apple Silicon has one memory pool; the GPU of an Intel Mac is not probed.
        gpu = _GpuInfo(memory_type="unified", vidmem_gb=host_ram_gb) if arch == "arm64" else _GpuInfo()
    else:
        gpu = _probe_nvidia(host_ram_gb)
    return HostPlatformInfo(
        os=os_name,
        execution=launcher_execution,
        arch=arch,
        memory_type=gpu.memory_type,
        vidmem_gb=gpu.vidmem_gb,
        host_ram_gb=host_ram_gb,
        driver_version=gpu.driver_version,
        cuda_version=gpu.cuda_version,
    )


def job_host_platform(cluster_config: Mapping[str, Any] | None) -> HostPlatformInfo:
    """What this machine can say about the node ``cluster_config``'s launcher runs the job on.

    A Slurm login node often differs from the compute nodes (x86_64 in front of Grace,
    no GPU), so only the execution mode is known there.
    """
    launcher = launcher_from_name((cluster_config or {}).get("launcher"))
    if launcher.runs_on_submit_host:
        return probe_host_platform(launcher.execution_mode)
    return HostPlatformInfo(execution=launcher.execution_mode)


def _version_key(version: str) -> tuple[int, ...]:
    """Numeric sort key; trailing zeros do not count, so ``580`` equals ``580.0``."""
    parts = [int(part) for part in version.split(".")]
    while parts and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def _meets_memory_minimum(size: float, minimum: float) -> bool:
    """Whether ``size`` GiB satisfies ``minimum``.

    Drivers and firmware hold back a little: a 24 GiB card reports 23.99, a 96 GiB one 95.6.
    Rounding to the nearest GiB lets a recipe state the nominal size. A fractional minimum
    is not a nominal size, so it is compared as is.
    """
    return size >= minimum or (float(minimum).is_integer() and round(size) >= minimum)


def _short_size(size: float, minimum: float) -> str:
    """``size`` with the fewest decimals, at least one, that still read as less than ``minimum``."""
    return next(text for digits in count(1) if float(text := f"{size:.{digits}f}") < minimum)


def check_platform_compatibility(platform_spec: PlatformConfig, host: HostPlatformInfo) -> list[PlatformMismatch]:
    """Every declared requirement ``host`` does not meet or that cannot be verified, in schema order.

    ``hardware``, ``accelerator`` and ``notes`` are free-form labels and are not compared.
    """
    problems: list[PlatformMismatch] = []

    for name, expected, actual in (
        ("os", platform_spec.os, host.os),
        ("execution", platform_spec.execution, host.execution),
        ("arch", platform_spec.arch, host.arch),
        ("memory_type", platform_spec.memory_type, host.memory_type),
    ):
        if expected is not None and expected != actual:
            problems.append(PlatformMismatch(name, expected, actual))

    for name, minimum, size in (
        ("min_vidmem_gb", platform_spec.min_vidmem_gb, host.vidmem_gb),
        ("min_host_ram_gb", platform_spec.min_host_ram_gb, host.host_ram_gb),
    ):
        if minimum is None:
            continue
        if size is None or not _meets_memory_minimum(size, minimum):
            found = None if size is None else f"{_short_size(size, minimum)} GiB"
            problems.append(PlatformMismatch(name, f"at least {minimum:.10g} GiB", found))

    for name, oldest, version in (
        ("min_driver_version", platform_spec.min_driver_version, host.driver_version),
        ("min_cuda_version", platform_spec.min_cuda_version, host.cuda_version),
    ):
        if oldest is not None and (version is None or _version_key(version) < _version_key(oldest)):
            problems.append(PlatformMismatch(name, f"at least {oldest}", version))

    return problems


class PlatformCheck:
    """The platform check of one srtctl invocation, shared by all its variants and sweep points.

    The mode, the launcher and the host come from one cluster config. Each is read at most
    once, and only when a recipe declares a requirement and the check is not skipped.
    """

    def __init__(self, flag: PlatformCheckMode | None, load_cluster: Callable[[], Mapping[str, Any] | None]) -> None:
        """``flag`` is the command-line mode; ``load_cluster`` returns the ``srtslurm.yaml`` settings."""
        self._flag = flag
        self._load_cluster = load_cluster

    @cached_property
    def _cluster_config(self) -> Mapping[str, Any]:
        return self._load_cluster() or {}

    @cached_property
    def mode(self) -> PlatformCheckMode:
        """The command-line flag, else ``platform_check`` in srtslurm.yaml, else ``skip``."""
        return self._flag or self._cluster_config.get("platform_check") or "skip"

    @cached_property
    def host(self) -> HostPlatformInfo:
        return job_host_platform(self._cluster_config)

    def mismatches(self, platform_spec: PlatformConfig | None) -> list[PlatformMismatch]:
        """The unmet and unverified requirements; empty without requirements or under ``skip``."""
        if platform_spec is None or not platform_spec.declared or self.mode == "skip":
            return []
        return check_platform_compatibility(platform_spec, self.host)
