# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks on what ``make setup`` installed in the srtctl checkout.

``validate_setup`` (``srtctl apply``) fails a submit on them, and the NVIDIA power
default (``SrtConfig``) drops its CPU leg on them, so both read the same answer.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

from srtctl.runtime_scripts.dynamo_wheels import arch_from_binary, detect_target_arch

CPU_POWER_EXPORTER_LABEL = "bin/cpu-power-exporter (compute-arch ACPI CPU power exporter)"


def srtctl_source_dir() -> Path:
    """The srtctl checkout the job runs from: srtslurm.yaml ``srtctl_root``, else this repo."""
    from srtctl.core.config import get_srtslurm_setting

    srtctl_root = get_srtslurm_setting("srtctl_root")
    # src/srtctl/core/setup_checks.py -> the repo root that holds bin/ and configs/.
    return Path(srtctl_root) if srtctl_root else Path(__file__).parent.parent.parent.parent


def cpu_power_exporter_problem(srtctl_source: Path) -> str | None:
    """Why the installed exporter could not run on the compute nodes, if it could not.

    Existence alone is not enough: a partial download leaves a file srun cannot
    execute, and a checkout carried between architectures leaves one built for
    the wrong machine. Either way the failure surfaces only once the allocation
    is already running. The intended architecture is the compute architecture
    make setup ARCH= installed, not this submit host, which is routinely a
    different machine; when neither can be read, nothing is claimed.

    Every config load with the NVIDIA power default asks, and each answer runs
    file(1), so answers are cached per state of the files and environment they read.
    """
    return _cpu_power_exporter_problem(
        str(srtctl_source),
        _stat_key(srtctl_source / "bin" / "cpu-power-exporter"),
        _stat_key(srtctl_source / "bin" / "uv"),
        os.environ.get("DYNAMO_WHEEL_ARCH"),
        os.environ.get("SRTCTL_COMPUTE_ARCH"),
    )


def _stat_key(path: Path) -> tuple[int, int, int] | None:
    """What a change to ``path`` changes: replaced, rewritten or chmod'ed."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size, stat.st_mode)


@functools.lru_cache(maxsize=32)
def _cpu_power_exporter_problem(srtctl_source: str, *_state: object) -> str | None:
    source = Path(srtctl_source)
    exporter = source / "bin" / "cpu-power-exporter"
    if not exporter.is_file():
        return CPU_POWER_EXPORTER_LABEL
    if not os.access(exporter, os.X_OK):
        return f"{CPU_POWER_EXPORTER_LABEL} — present but not executable"
    installed = arch_from_binary(exporter)
    target = detect_target_arch(source)
    if installed is not None and installed != target:
        return f"{CPU_POWER_EXPORTER_LABEL} — built for {installed}, but the compute nodes are {target}"
    return None
