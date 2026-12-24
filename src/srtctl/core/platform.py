# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare a recipe's ``platform:`` block with the machine its job will run on.

``probe_host_platform`` reads this machine; ``job_host_platform`` decides whether
that says anything about the job's node (it does not under Slurm, where the job
runs elsewhere); ``check_platform_compatibility`` lists what is unmet. A fact the
probe could not establish is reported as unverified, never as a mismatch.
"""

from __future__ import annotations

import os
import platform
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from srtctl.core.fingerprint import _run_cmd
from srtctl.core.launcher import get_launcher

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
# What nvidia-smi prints for memory.total on a GPU without its own framebuffer (GB10 / DGX Spark).
_NO_FRAMEBUFFER = frozenset({"[N/A]", "[Not Supported]"})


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
        if "microsoft" in kernel or "wsl" in kernel:
            return "wsl2"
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
    """The node's NVIDIA GPUs through ``nvidia-smi``; every field None without a working one."""
    query = _run_cmd("nvidia-smi --query-gpu=memory.total,driver_version --format=csv,noheader,nounits")
    rows = [[cell.strip() for cell in line.split(",")] for line in (query or "").splitlines() if line.count(",") == 1]
    if not rows:
        return _GpuInfo()

    memory_type, vidmem_gb = None, None
    framebuffers = [int(memory) for memory, _ in rows if memory.isdecimal()]
    if framebuffers:
        memory_type, vidmem_gb = "dedicated", sum(framebuffers) / _MIB_PER_GIB
    elif all(memory in _NO_FRAMEBUFFER for memory, _ in rows):
        memory_type, vidmem_gb = "unified", host_ram_gb

    banner = _CUDA_BANNER.search(_run_cmd("nvidia-smi") or "")
    return _GpuInfo(
        memory_type=memory_type,
        vidmem_gb=vidmem_gb,
        driver_version=next((driver for _, driver in rows if _VERSION.fullmatch(driver)), None),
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


def job_host_platform() -> HostPlatformInfo:
    """What this machine can say about the node the selected launcher runs the job on.

    A Slurm login node often differs from the compute nodes (x86_64 in front of Grace,
    no GPU), so only the execution mode is known there.
    """
    launcher = get_launcher()
    if launcher.runs_on_submit_host:
        return probe_host_platform(launcher.execution_mode)
    return HostPlatformInfo(execution=launcher.execution_mode)


def _version_key(version: str) -> tuple[int, ...]:
    """Numeric sort key; trailing zeros do not count, so ``580`` equals ``580.0``."""
    parts = [int(part) for part in version.split(".")]
    while parts and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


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
        # Drivers and firmware hold back a little: a 24 GiB card reports 23.99, a 96 GiB one 95.6.
        # Rounding to the nearest GiB lets a recipe state the nominal size.
        if size is None or max(size, round(size)) < minimum:
            problems.append(
                PlatformMismatch(name, f"at least {minimum:g} GiB", None if size is None else f"{size:.1f} GiB")
            )

    for name, oldest, version in (
        ("min_driver_version", platform_spec.min_driver_version, host.driver_version),
        ("min_cuda_version", platform_spec.min_cuda_version, host.cuda_version),
    ):
        if oldest is not None and (version is None or _version_key(version) < _version_key(oldest)):
            problems.append(PlatformMismatch(name, f"at least {oldest}", version))

    return problems


def resolve_platform_check(
    flag: PlatformCheckMode | None, cluster_config: Mapping[str, Any] | None
) -> PlatformCheckMode:
    """The effective mode: the command-line flag, else ``platform_check`` in srtslurm.yaml, else ``skip``."""
    return flag or (cluster_config or {}).get("platform_check") or "skip"
