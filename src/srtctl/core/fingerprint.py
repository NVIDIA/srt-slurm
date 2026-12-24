# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Runtime environment fingerprinting and comparison.

Captures the actual state of a container environment (pip packages, GPU info,
framework versions) for reproducibility and debugging. Every operation is
fault-tolerant — probes that fail are logged and skipped, never fatal.

Three main capabilities:
- **capture**: Collect environment fingerprint inside a running container
- **diff**: Compare two fingerprints and produce a structured delta
- **check**: Verify current environment matches a reference fingerprint

Design principles:
- Every probe can fail independently (returns sentinel, never raises)
- All output is deterministically sorted for clean diffs
- Fast — total capture time is ~2 seconds
- Pure functions where possible for testability
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Timeout for external commands (seconds)
_CMD_TIMEOUT = 5

# Sentinel for probes that failed
UNAVAILABLE = "unavailable"

# Framework name -> pip package name mapping.
# Used in both native Python probes and the bash capture script.
FRAMEWORK_PACKAGES: dict[str, str] = {
    "vllm": "vllm",
    "tilert": "tilert",
    "tokenspeed": "tokenspeed",
    "sglang": "sglang",
    "sglang-router": "sglang-router",
    "amd-mori": "amd_mori",
    "tensorrt_llm": "tensorrt-llm",
    "dynamo": "ai-dynamo",
}

_CPU_MODEL_KEYS = {"model name", "cpu model", "hardware"}
_ARM_CPUINFO_KEYS = {
    "cpu implementer",
    "cpu architecture",
    "cpu variant",
    "cpu part",
    "cpu revision",
}


def cpu_model_from_cpuinfo(cpuinfo: str) -> str | None:
    """Extract a useful CPU model string from Linux ``/proc/cpuinfo`` text."""
    arm_fields: dict[str, str] = {}
    processor_label: str | None = None

    for line in cpuinfo.splitlines():
        key, separator, value = line.partition(":")
        if not separator:
            continue
        normalized_key = key.strip().lower()
        normalized_value = value.strip()
        if not normalized_value:
            continue

        if normalized_key in _CPU_MODEL_KEYS:
            return normalized_value

        if normalized_key == "processor" and not normalized_value.isdecimal():
            processor_label = processor_label or normalized_value
        elif normalized_key in _ARM_CPUINFO_KEYS:
            arm_fields.setdefault(normalized_key, normalized_value)

    if processor_label:
        return processor_label

    implementer = arm_fields.get("cpu implementer")
    part = arm_fields.get("cpu part")
    if not implementer and not part:
        return None

    pieces = ["ARM CPU"]
    if implementer:
        pieces.append(f"implementer {implementer}")
    if part:
        pieces.append(f"part {part}")

    details = [
        ("architecture", arm_fields.get("cpu architecture")),
        ("variant", arm_fields.get("cpu variant")),
        ("revision", arm_fields.get("cpu revision")),
    ]
    detail_text = ", ".join(f"{label} {value}" for label, value in details if value)
    if detail_text:
        return f"{' '.join(pieces)} ({detail_text})"
    return " ".join(pieces)


# ============================================================================
# Data Types
# ============================================================================


class CheckStatus(str, Enum):
    """Status of a single check in a comparison."""

    OK = "ok"
    MISMATCH = "mismatch"
    MISSING = "missing"
    EXTRA = "extra"
    ERROR = "error"


@dataclass(frozen=True)
class ProbeResult:
    """Result of a single environment probe."""

    value: Any
    ok: bool = True
    error: str | None = None

    @staticmethod
    def success(value: Any) -> ProbeResult:
        return ProbeResult(value=value, ok=True)

    @staticmethod
    def failure(error: str) -> ProbeResult:
        return ProbeResult(value=UNAVAILABLE, ok=False, error=error)


@dataclass(frozen=True)
class PackageDiff:
    """Diff of a single pip package between two fingerprints."""

    package: str
    status: CheckStatus
    version_a: str | None = None
    version_b: str | None = None


@dataclass(frozen=True)
class FingerprintDiff:
    """Structured diff between two fingerprints."""

    # Scalar field diffs: field_name -> (value_a, value_b)
    field_changes: dict[str, tuple[str, str]] = field(default_factory=dict)
    # Package-level diffs (sorted by package name)
    package_diffs: list[PackageDiff] = field(default_factory=list)
    # Fields present in both with identical values
    matching_fields: list[str] = field(default_factory=list)
    # Package count summary
    packages_matched: int = 0
    packages_changed: int = 0
    packages_added: int = 0
    packages_removed: int = 0


# ============================================================================
# Fixed field order for deterministic output
# ============================================================================

# Keys are written in this order. Anything not in this list is appended
# alphabetically at the end.
_FIELD_ORDER = [
    # Identity
    "hostname",
    "timestamp",
    # Hardware + OS
    "arch",
    "os",
    "cpu",
    "gpu",
    # Core versions
    "python_version",
    "cuda_version",
    "nccl_version",
    # Frameworks (vllm, sglang, trtllm, dynamo, torch)
    "frameworks",
    # Model identity (HF repo, revision)
    "model",
    # Full package list (always last)
    "pip_packages",
]


def _ordered_fingerprint(data: dict[str, Any]) -> dict[str, Any]:
    """Reorder fingerprint dict to canonical field order."""
    ordered: dict[str, Any] = {}
    for key in _FIELD_ORDER:
        if key in data:
            ordered[key] = data[key]
    # Append any extra keys alphabetically
    for key in sorted(data.keys()):
        if key not in ordered:
            ordered[key] = data[key]
    return ordered


# ============================================================================
# Probes — each returns ProbeResult, never raises
# ============================================================================


def _run_cmd(cmd: str, timeout: int = _CMD_TIMEOUT) -> str | None:
    """Run a shell command, return stdout or None on any failure."""
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except subprocess.TimeoutExpired:
        logger.debug("Command timed out (%ds): %s", timeout, cmd)
        return None
    except Exception as e:  # noqa: BLE001
        logger.debug("Command failed: %s — %s", cmd, e)
        return None


def probe_hostname() -> ProbeResult:
    """Get the hostname."""
    try:
        import socket

        return ProbeResult.success(socket.gethostname())
    except Exception as e:  # noqa: BLE001
        return ProbeResult.failure(str(e))


def probe_timestamp() -> ProbeResult:
    """Get current UTC timestamp in ISO format."""
    try:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return ProbeResult.success(ts)
    except Exception as e:  # noqa: BLE001
        return ProbeResult.failure(str(e))


def probe_arch() -> ProbeResult:
    """Get CPU architecture."""
    try:
        return ProbeResult.success(platform.machine())
    except Exception as e:  # noqa: BLE001
        return ProbeResult.failure(str(e))


def probe_os() -> ProbeResult:
    """Get OS description from /etc/os-release."""
    try:
        p = Path("/etc/os-release")
        if p.exists():
            for line in p.read_text().splitlines():
                if line.startswith("PRETTY_NAME="):
                    return ProbeResult.success(line.split("=", 1)[1].strip('"'))
        return ProbeResult.success(platform.platform())
    except Exception as e:  # noqa: BLE001
        return ProbeResult.failure(str(e))


def probe_cpu() -> ProbeResult:
    """Get CPU identity plus the CPUs visible to this process/cgroup."""
    try:
        model = UNAVAILABLE
        cpuinfo = Path("/proc/cpuinfo")
        if sys.platform == "darwin":
            model = _run_cmd("sysctl -n machdep.cpu.brand_string") or UNAVAILABLE
        elif cpuinfo.exists():
            model = cpu_model_from_cpuinfo(cpuinfo.read_text(errors="replace")) or UNAVAILABLE

        affinity_ids: list[int] = []
        with contextlib.suppress(AttributeError, OSError):
            affinity_ids = sorted(os.sched_getaffinity(0))

        slurm = {
            key: os.environ[key]
            for key in (
                "SLURM_CPUS_ON_NODE",
                "SLURM_CPUS_PER_GPU",
                "SLURM_CPUS_PER_TASK",
                "SLURM_JOB_CPUS_PER_NODE",
            )
            if key in os.environ
        }
        return ProbeResult.success(
            {
                "model": model or UNAVAILABLE,
                "logical_cpus": os.cpu_count(),
                "affinity_cpus": len(affinity_ids) if affinity_ids else None,
                "affinity_list": _format_cpu_ids(affinity_ids) if affinity_ids else None,
                "slurm": slurm,
            }
        )
    except Exception as e:  # noqa: BLE001
        return ProbeResult.failure(str(e))


def _format_cpu_ids(cpu_ids: list[int]) -> str:
    """Format sorted CPU IDs as a compact Linux cpuset string."""
    if not cpu_ids:
        return ""

    ranges: list[str] = []
    start = previous = cpu_ids[0]
    for cpu_id in cpu_ids[1:]:
        if cpu_id == previous + 1:
            previous = cpu_id
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = cpu_id
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)


def _apple_gpu() -> dict[str, Any] | None:
    """The GPU of an Apple Silicon Mac: the SoC's name and the memory it shares with the CPU.

    macOS ships the GPU driver, so it has no version of its own. None on an Intel Mac,
    whose GPU sysctl does not describe.
    """
    soc = _run_cmd("sysctl -n machdep.cpu.brand_string") or ""
    if not soc.startswith("Apple"):
        return None
    memsize = _run_cmd("sysctl -n hw.memsize") or ""
    memory = f"{int(memsize) // 1024**2} MiB" if memsize.isdecimal() else UNAVAILABLE
    gpu = {"name": soc, "driver": UNAVAILABLE, "memory": memory, "memory_type": "unified"}
    return {"available": True, "driver": UNAVAILABLE, "gpus": [gpu]}


def probe_gpu() -> ProbeResult:
    """Get GPU info from nvidia-smi (with timeout), or from sysctl on an Apple Silicon Mac."""
    out = _run_cmd("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader")
    if out is None and sys.platform == "darwin" and (apple := _apple_gpu()):
        return ProbeResult.success(apple)
    if out is None:
        return ProbeResult.failure("nvidia-smi unavailable or timed out")

    gpus = []
    driver = UNAVAILABLE
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            gpus.append({"name": parts[0], "driver": parts[1], "memory": parts[2]})
            driver = parts[1]

    return ProbeResult.success({"available": True, "driver": driver, "gpus": gpus})


def probe_python_version() -> ProbeResult:
    """Get Python version."""
    try:
        return ProbeResult.success(platform.python_version())
    except Exception as e:  # noqa: BLE001
        return ProbeResult.failure(str(e))


def probe_cuda_version() -> ProbeResult:
    """Get CUDA toolkit version from nvcc."""
    out = _run_cmd("nvcc --version 2>/dev/null | grep release | awk '{print $6}' | tr -d ,")
    if out:
        return ProbeResult.success(out)
    return ProbeResult.failure("nvcc not found")


def probe_nccl_version() -> ProbeResult:
    """Get NCCL version via PyTorch."""
    out = _run_cmd('python3 -c "import torch; print(torch.cuda.nccl.version())"')
    if out:
        return ProbeResult.success(out)
    return ProbeResult.failure("nccl version unavailable")


def probe_frameworks() -> ProbeResult:
    """Get versions of inference frameworks (only detected ones).

    Uses importlib.metadata instead of importing modules directly to avoid
    loading native CUDA extensions (tensorrt_llm, torch) which fail without
    GPU context.
    """
    versions: dict[str, str] = {}
    for name, pkg in FRAMEWORK_PACKAGES.items():
        v = _run_cmd(f"python3 -c \"import importlib.metadata; print(importlib.metadata.version('{pkg}'))\"")
        if v:
            versions[name] = v
    return ProbeResult.success(versions)


def probe_pip_packages() -> ProbeResult:
    """Get installed pip packages from multiple sources, labeled by source."""
    result: dict[str, list[str]] = {}
    for label, cmd in [
        ("python3", "python3 -m pip freeze 2>/dev/null"),
        ("pip", "pip freeze 2>/dev/null"),
        ("uv", "uv pip freeze 2>/dev/null"),
    ]:
        out = _run_cmd(cmd)
        if out:
            pkgs = sorted(
                [line.strip() for line in out.splitlines() if line.strip() and not line.startswith("#")],
                key=lambda s: s.lower(),
            )
            if pkgs:
                result[label] = pkgs
    return ProbeResult.success(result) if result else ProbeResult.failure("all pip freeze variants failed")


# ============================================================================
# Capture — run all probes, return ordered dict
# ============================================================================

# All probes in execution order
_PROBES: dict[str, Any] = {
    "hostname": probe_hostname,
    "timestamp": probe_timestamp,
    "arch": probe_arch,
    "os": probe_os,
    "cpu": probe_cpu,
    "gpu": probe_gpu,
    "python_version": probe_python_version,
    "cuda_version": probe_cuda_version,
    "nccl_version": probe_nccl_version,
    "frameworks": probe_frameworks,
    "pip_packages": probe_pip_packages,
}


def capture_fingerprint(extra_probes: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run all probes and return an ordered fingerprint dict.

    Every probe is independent — failure of one never affects others.
    Failed probes are included with their sentinel value so diffs can
    distinguish "not installed" from "probe failed".

    Args:
        extra_probes: Optional additional probe functions to run.

    Returns:
        Ordered dict with canonical field order, ready for JSON serialization.
    """
    probes = dict(_PROBES)
    if extra_probes:
        probes.update(extra_probes)

    data: dict[str, Any] = {}
    for name, probe_fn in probes.items():
        try:
            result = probe_fn()
            data[name] = result.value
            if not result.ok:
                logger.debug("Probe %s failed: %s", name, result.error)
        except Exception as e:  # noqa: BLE001
            # Belt-and-suspenders: even if ProbeResult contract is violated
            data[name] = UNAVAILABLE
            logger.debug("Probe %s raised unexpectedly: %s", name, e)

    return _ordered_fingerprint(data)


def write_fingerprint(path: Path, extra_probes: dict[str, Any] | None = None) -> bool:
    """Capture fingerprint and write to a JSON file.

    Returns True on success, False on any failure (never raises).
    """
    try:
        data = capture_fingerprint(extra_probes)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n")
        return True
    except Exception as e:  # noqa: BLE001
        logger.debug("Failed to write fingerprint to %s: %s", path, e)
        return False


def load_fingerprint(path: Path) -> dict[str, Any] | None:
    """Load a fingerprint from a JSON file. Returns None on failure."""
    try:
        return json.loads(path.read_text())
    except Exception as e:  # noqa: BLE001
        logger.debug("Failed to load fingerprint from %s: %s", path, e)
        return None


# ============================================================================
# Diff — compare two fingerprints
# ============================================================================

# Scalar fields that are compared for equality
_DIFF_FIELDS = [
    "arch",
    "os",
    "python_version",
    "cuda_version",
    "nccl_version",
]


def _parse_pip_packages(packages: list[str] | dict[str, list[str]]) -> dict[str, str]:
    """Parse pip freeze output into {package_name: version} dict.

    Accepts either a flat list (legacy) or a labeled dict of lists (new format).
    When given a dict, merges all sources (later sources overwrite earlier).

    Handles both == and @ formats:
        torch==2.6.0  ->  {"torch": "2.6.0"}
        foo @ file:///... -> {"foo": "file:///..."}
    """
    # Handle missing/failed pip data
    if not packages or isinstance(packages, str):
        return {}

    # Normalize: flatten labeled dict into a single list
    if isinstance(packages, dict):
        flat: list[str] = []
        for pkg_list in packages.values():
            if isinstance(pkg_list, list):
                flat.extend(pkg_list)
        packages = flat

    result = {}
    for line in packages:
        if "==" in line:
            name, version = line.split("==", 1)
            result[name.lower()] = version
        elif " @ " in line:
            name, location = line.split(" @ ", 1)
            result[name.lower()] = f"@ {location}"
        else:
            # Fallback: treat whole line as package with unknown version
            result[line.lower()] = "?"
    return result


def diff_fingerprints(a: dict[str, Any], b: dict[str, Any]) -> FingerprintDiff:
    """Compare two fingerprints and return a structured diff.

    Args:
        a: "Before" or "reference" fingerprint
        b: "After" or "current" fingerprint

    Returns:
        FingerprintDiff with field changes and package-level diffs.
    """
    field_changes: dict[str, tuple[str, str]] = {}
    matching_fields: list[str] = []

    # Compare scalar fields
    for field_name in _DIFF_FIELDS:
        val_a = str(a.get(field_name, UNAVAILABLE))
        val_b = str(b.get(field_name, UNAVAILABLE))
        if val_a == val_b:
            matching_fields.append(field_name)
        else:
            field_changes[field_name] = (val_a, val_b)

    # Compare GPU driver separately (nested)
    driver_a = _extract_driver(a)
    driver_b = _extract_driver(b)
    if driver_a == driver_b:
        matching_fields.append("gpu.driver")
    else:
        field_changes["gpu.driver"] = (driver_a, driver_b)

    # Compare pip packages
    pkgs_a = _parse_pip_packages(a.get("pip_packages", []))
    pkgs_b = _parse_pip_packages(b.get("pip_packages", []))

    all_packages = sorted(set(pkgs_a.keys()) | set(pkgs_b.keys()))
    package_diffs: list[PackageDiff] = []
    matched = 0
    changed = 0
    added = 0
    removed = 0

    for pkg in all_packages:
        in_a = pkg in pkgs_a
        in_b = pkg in pkgs_b

        if in_a and in_b:
            if pkgs_a[pkg] == pkgs_b[pkg]:
                matched += 1
            else:
                changed += 1
                package_diffs.append(
                    PackageDiff(
                        package=pkg,
                        status=CheckStatus.MISMATCH,
                        version_a=pkgs_a[pkg],
                        version_b=pkgs_b[pkg],
                    )
                )
        elif in_a and not in_b:
            removed += 1
            package_diffs.append(PackageDiff(package=pkg, status=CheckStatus.MISSING, version_a=pkgs_a[pkg]))
        else:
            added += 1
            package_diffs.append(PackageDiff(package=pkg, status=CheckStatus.EXTRA, version_b=pkgs_b[pkg]))

    return FingerprintDiff(
        field_changes=field_changes,
        package_diffs=package_diffs,
        matching_fields=matching_fields,
        packages_matched=matched,
        packages_changed=changed,
        packages_added=added,
        packages_removed=removed,
    )


def _extract_driver(fingerprint: dict[str, Any]) -> str:
    """Extract GPU driver version from fingerprint, handling nested structure."""
    gpu = fingerprint.get("gpu", {})
    if isinstance(gpu, dict):
        return str(gpu.get("driver", UNAVAILABLE))
    return UNAVAILABLE


# ============================================================================
# Check — verify current environment matches a reference
# ============================================================================


@dataclass(frozen=True)
class CheckResult:
    """Result of checking one aspect of the environment."""

    field: str
    status: CheckStatus
    message: str
    expected: str | None = None
    actual: str | None = None


def check_against_fingerprint(
    reference: dict[str, Any],
    current: dict[str, Any] | None = None,
) -> list[CheckResult]:
    """Check current environment against a reference fingerprint.

    If current is None, captures a fresh fingerprint first.

    Returns:
        List of CheckResult, one per field/package that differs.
        Empty list means everything matches.
    """
    if current is None:
        current = capture_fingerprint()

    diff = diff_fingerprints(reference, current)
    results: list[CheckResult] = []

    # Scalar field mismatches
    for field_name, (expected, actual) in diff.field_changes.items():
        if expected == UNAVAILABLE or actual == UNAVAILABLE:
            results.append(
                CheckResult(
                    field=field_name,
                    status=CheckStatus.ERROR,
                    message=f"{field_name}: could not compare ({expected} vs {actual})",
                    expected=expected,
                    actual=actual,
                )
            )
        else:
            results.append(
                CheckResult(
                    field=field_name,
                    status=CheckStatus.MISMATCH,
                    message=f"{field_name}: {expected} -> {actual}",
                    expected=expected,
                    actual=actual,
                )
            )

    # Package diffs
    for pkg_diff in diff.package_diffs:
        if pkg_diff.status == CheckStatus.MISMATCH:
            results.append(
                CheckResult(
                    field=f"pip:{pkg_diff.package}",
                    status=CheckStatus.MISMATCH,
                    message=f"{pkg_diff.package}: {pkg_diff.version_a} -> {pkg_diff.version_b}",
                    expected=pkg_diff.version_a,
                    actual=pkg_diff.version_b,
                )
            )
        elif pkg_diff.status == CheckStatus.MISSING:
            results.append(
                CheckResult(
                    field=f"pip:{pkg_diff.package}",
                    status=CheckStatus.MISSING,
                    message=f"{pkg_diff.package}=={pkg_diff.version_a} not installed",
                    expected=pkg_diff.version_a,
                )
            )
        elif pkg_diff.status == CheckStatus.EXTRA:
            results.append(
                CheckResult(
                    field=f"pip:{pkg_diff.package}",
                    status=CheckStatus.EXTRA,
                    message=f"{pkg_diff.package}=={pkg_diff.version_b} is extra (not in reference)",
                    actual=pkg_diff.version_b,
                )
            )

    return results


# ============================================================================
# Identity verification — compare recipe identity against runtime fingerprint
# ============================================================================


@dataclass(frozen=True)
class IdentityCheckResult:
    """Result of a single identity check."""

    field: str
    passed: bool
    message: str


def verify_identity(
    identity: Any,
    fingerprints: dict[str, Any],
) -> list[IdentityCheckResult]:
    """Compare recipe identity block against collected runtime fingerprints.

    Returns a list of check results (both passes and failures).

    Args:
        identity: IdentityConfig from the recipe (has .model and .frameworks)
        fingerprints: dict of worker_name -> fingerprint dict
    """
    results: list[IdentityCheckResult] = []
    if not fingerprints:
        return results

    # Use the first worker's fingerprint for verification (they all run in the same container)
    fp = next(iter(fingerprints.values()))

    # --- Model identity ---
    if identity.model:
        fp_model = fp.get("model") or {}

        if identity.model.repo:
            fp_repo = fp_model.get("hf_repo") or fp_model.get("model_id")
            if fp_repo and identity.model.repo == fp_repo:
                results.append(IdentityCheckResult("model.repo", True, f"{identity.model.repo}"))
            elif fp_repo:
                results.append(
                    IdentityCheckResult(
                        "model.repo",
                        False,
                        f"expected '{identity.model.repo}', got '{fp_repo}'",
                    )
                )
            else:
                # HF downloads don't embed the repo name — record as unverifiable
                results.append(
                    IdentityCheckResult(
                        "model.repo",
                        True,
                        f"{identity.model.repo} (declared, not verifiable at runtime)",
                    )
                )

        if identity.model.revision and len(identity.model.revision) >= 7:
            fp_rev = fp_model.get("hf_revision")
            if fp_rev and fp_rev.startswith(identity.model.revision):
                results.append(IdentityCheckResult("model.revision", True, f"{fp_rev[:12]}"))
            elif fp_rev:
                results.append(
                    IdentityCheckResult(
                        "model.revision",
                        False,
                        f"expected '{identity.model.revision[:12]}', got '{fp_rev[:12]}'",
                    )
                )
            else:
                results.append(
                    IdentityCheckResult(
                        "model.revision",
                        False,
                        f"'{identity.model.revision[:12]}' declared but no HF revision found at /model",
                    )
                )

    # --- Container identity (recorded, not verified — Pyxis strips provenance) ---
    if hasattr(identity, "container") and identity.container and identity.container.image:
        results.append(
            IdentityCheckResult(
                "container.image",
                True,
                f"{identity.container.image} (declared, not verifiable at runtime)",
            )
        )

    # --- Framework versions ---
    fp_frameworks = fp.get("frameworks") or {}
    for name, expected_version in (identity.frameworks or {}).items():
        actual_version = fp_frameworks.get(name)
        if actual_version and actual_version == expected_version:
            results.append(IdentityCheckResult(f"frameworks.{name}", True, f"{actual_version}"))
        elif actual_version:
            results.append(
                IdentityCheckResult(
                    f"frameworks.{name}",
                    False,
                    f"expected '{expected_version}', got '{actual_version}'",
                )
            )
        else:
            results.append(
                IdentityCheckResult(
                    f"frameworks.{name}",
                    False,
                    f"'{expected_version}' declared but not detected in runtime",
                )
            )

    return results


def format_identity_verification(results: list[IdentityCheckResult], identity: Any) -> str:
    """Format identity verification results as a banner for the sweep log."""
    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("Identity Verification")
    lines.append("=" * 60)

    if not results:
        lines.append("No identity fields declared — nothing to verify.")
        lines.append("=" * 60)
        return "\n".join(lines)

    passes = [r for r in results if r.passed]
    fails = [r for r in results if not r.passed]

    verified = [r for r in passes if "not verifiable" not in r.message]
    declared = [r for r in passes if "not verifiable" in r.message]

    for r in verified:
        lines.append(f"  OK  {r.field}: {r.message}")
    for r in declared:
        lines.append(f"  --  {r.field}: {r.message}")
    for r in fails:
        lines.append(f"  !!  {r.field}: {r.message}")

    lines.append("")
    parts = []
    if verified:
        parts.append(f"{len(verified)} verified")
    if declared:
        parts.append(f"{len(declared)} declared")
    if fails:
        parts.append(f"{len(fails)} FAILED")
    lines.append(f"Result: {', '.join(parts)}")
    lines.append("=" * 60)
    return "\n".join(lines)


# ============================================================================
# Bash preamble generation — for injection into worker startup
# ============================================================================


def generate_capture_script(output_path: str, model_path: str = "/model") -> str:
    """Generate a bash command that captures a fingerprint inside a container.

    The generated command:
    - Runs the fingerprint capture as a Python script
    - Ignores failures (|| true) so it never blocks the worker
    - Ends with a newline after the heredoc terminator, which must stay alone on its line
    - Takes ~2 seconds

    Args:
        output_path: Path inside the container where fingerprint JSON is written,
                     e.g. "/logs/fingerprint_prefill_w0.json"

    Returns:
        Bash command string safe for inclusion in a preamble chain.
    """
    # We feed python3 a script on stdin, rather than using
    # python3 -c with inline code. This avoids escaping nightmares when
    # the command passes through bash → srun → bash → python.
    script = f"""\
import json, os, subprocess, platform, socket, sys
from pathlib import Path
from datetime import datetime, timezone

def run(cmd, timeout=3):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None

def find_python():
    for p in ['/opt/dynamo/venv/bin/python3', '/opt/venv/bin/python3']:
        if Path(p).exists():
            return p
    return 'python3'

PY = find_python()

def pip_pkgs():
    result = {{}}
    for label, cmd in [
        (PY, f'{{PY}} -m pip freeze 2>/dev/null'.format(PY=PY)),
        ('python3', 'python3 -m pip freeze 2>/dev/null'),
        ('pip', 'pip freeze 2>/dev/null'),
        ('uv', 'uv pip freeze 2>/dev/null'),
    ]:
        out = run(cmd)
        if out:
            pkgs = sorted([l.strip() for l in out.splitlines() if l.strip() and not l.startswith('#')], key=lambda s: s.lower())
            if pkgs:
                result[label] = pkgs
    return result

def apple_gpu():
    soc = run('sysctl -n machdep.cpu.brand_string') or ''
    if not soc.startswith('Apple'):
        return None
    memsize = run('sysctl -n hw.memsize') or ''
    memory = f'{{int(memsize) // 1024**2}} MiB' if memsize.isdecimal() else 'unavailable'
    gpu = {{'name': soc, 'driver': 'unavailable', 'memory': memory, 'memory_type': 'unified'}}
    return {{'available': True, 'driver': 'unavailable', 'gpus': [gpu]}}

def gpu_info():
    out = run('nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader')
    if not out:
        return (apple_gpu() if sys.platform == 'darwin' else None) or {{'available': False}}
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) >= 3:
            gpus.append({{'name': parts[0], 'driver': parts[1], 'memory': parts[2]}})
    return {{'available': True, 'driver': gpus[0]['driver'] if gpus else 'unknown', 'gpus': gpus}}

def cpu_model_from_cpuinfo(cpuinfo_text):
    arm_fields = {{}}
    processor_label = None
    for line in cpuinfo_text.splitlines():
        key, separator, value = line.partition(':')
        if not separator:
            continue
        key = key.strip().lower()
        value = value.strip()
        if not value:
            continue
        if key in ('model name', 'cpu model', 'hardware'):
            return value
        if key == 'processor' and not value.isdecimal():
            processor_label = processor_label or value
        elif key in ('cpu implementer', 'cpu architecture', 'cpu variant', 'cpu part', 'cpu revision'):
            arm_fields.setdefault(key, value)
    if processor_label:
        return processor_label
    implementer = arm_fields.get('cpu implementer')
    part = arm_fields.get('cpu part')
    if not implementer and not part:
        return None
    pieces = ['ARM CPU']
    if implementer:
        pieces.append(f'implementer {{implementer}}')
    if part:
        pieces.append(f'part {{part}}')
    details = [
        ('architecture', arm_fields.get('cpu architecture')),
        ('variant', arm_fields.get('cpu variant')),
        ('revision', arm_fields.get('cpu revision')),
    ]
    detail_text = ', '.join(f'{{label}} {{value}}' for label, value in details if value)
    if detail_text:
        return f"{{' '.join(pieces)}} ({{detail_text}})"
    return ' '.join(pieces)

def cpu_info():
    model = 'unavailable'
    cpuinfo = Path('/proc/cpuinfo')
    if sys.platform == 'darwin':
        model = run('sysctl -n machdep.cpu.brand_string') or 'unavailable'
    elif cpuinfo.exists():
        model = cpu_model_from_cpuinfo(cpuinfo.read_text(errors='replace')) or 'unavailable'
    try:
        affinity_ids = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity_ids = []
    affinity_ranges = []
    if affinity_ids:
        start = previous = affinity_ids[0]
        for cpu_id in affinity_ids[1:]:
            if cpu_id == previous + 1:
                previous = cpu_id
                continue
            affinity_ranges.append(str(start) if start == previous else f'{{start}}-{{previous}}')
            start = previous = cpu_id
        affinity_ranges.append(str(start) if start == previous else f'{{start}}-{{previous}}')
    slurm_keys = ('SLURM_CPUS_ON_NODE', 'SLURM_CPUS_PER_GPU', 'SLURM_CPUS_PER_TASK', 'SLURM_JOB_CPUS_PER_NODE')
    return {{
        'model': model,
        'logical_cpus': os.cpu_count(),
        'affinity_cpus': len(affinity_ids) if affinity_ids else None,
        'affinity_list': ','.join(affinity_ranges) if affinity_ranges else None,
        'slurm': {{key: os.environ[key] for key in slurm_keys if key in os.environ}},
    }}

def framework_versions():
    # Use importlib.metadata for all packages — avoids loading native CUDA
    # extensions (tensorrt_llm, torch) which fail without GPU context.
    versions = {{}}
    for name, pkg in [{", ".join(f"('{n}', '{p}')" for n, p in FRAMEWORK_PACKAGES.items())}]:
        v = run(f"{{PY}} -c \\"import importlib.metadata; print(importlib.metadata.version('{{pkg}}'))\\"".format(PY=PY, pkg=pkg))
        if v:
            versions[name] = v
    return versions

def model_identity(model_path):
    info = {{}}
    mp = Path(model_path) if model_path else None
    if not mp or not mp.exists():
        return None
    if mp.parent.name == 'snapshots' and len(mp.name) == 40 and all(c in '0123456789abcdef' for c in mp.name):
        info['hf_revision'] = mp.name
    # HuggingFace snapshot_download: refs/main has commit SHA
    for refs_path in [mp / '.huggingface' / 'refs' / 'main', mp / 'refs' / 'main']:
        if refs_path.exists():
            info['hf_revision'] = refs_path.read_text().strip()
            break
    # HuggingFace hf download --local-dir: .cache/huggingface/download/*.metadata
    # Line 1 of each .metadata file is the commit hash
    if 'hf_revision' not in info:
        cache_dl = mp / '.cache' / 'huggingface' / 'download'
        if cache_dl.is_dir():
            for meta_file in sorted(cache_dl.glob('*.metadata')):
                try:
                    first_line = meta_file.read_text().splitlines()[0].strip()
                    if len(first_line) == 40 and all(c in '0123456789abcdef' for c in first_line):
                        info['hf_revision'] = first_line
                        break
                except Exception:
                    pass
    # HuggingFace: check .huggingface/download_metadata.json (older format)
    meta = mp / '.huggingface' / 'download_metadata.json'
    if meta.exists():
        try:
            m = json.loads(meta.read_text())
            if 'commit_hash' in m:
                info['hf_revision'] = m['commit_hash']
            if 'repo_id' in m:
                info['hf_repo'] = m['repo_id']
        except Exception:
            pass
    # config.json often has _name_or_path
    config_json = mp / 'config.json'
    if config_json.exists():
        try:
            cfg = json.loads(config_json.read_text())
            if '_name_or_path' in cfg:
                info['model_id'] = cfg['_name_or_path']
        except Exception:
            pass
    return info or None

def env_vars():
    import os
    prefixes = ('CUDA_', 'TORCH_', 'PYTORCH_', 'NCCL_', 'VLLM_', 'SGLANG_', 'SGL_',
                'TRTLLM_', 'TRT_LLM_', 'TENSORRT_', 'HF_', 'TRANSFORMERS_', 'DYN_',
                'NVIDIA_', 'OMPI_', 'UCX_', 'NVSHMEM_')
    secrets = ('TOKEN', 'KEY', 'SECRET', 'PASSWORD', 'CREDENTIAL', 'AUTH')
    result = {{}}
    for k, v in sorted(os.environ.items()):
        if any(k.startswith(p) for p in prefixes):
            if any(s in k.upper() for s in secrets):
                result[k] = '***REDACTED***'
            else:
                result[k] = v
    return result

fp = {{
    'hostname': socket.gethostname(),
    'timestamp': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    'arch': platform.machine(),
    'os': next((l.split('=',1)[1].strip('"') for l in Path('/etc/os-release').read_text().splitlines() if l.startswith('PRETTY_NAME=')), platform.platform()) if Path('/etc/os-release').exists() else platform.platform(),
    'cpu': cpu_info(),
    'gpu': gpu_info(),
    'python_version': platform.python_version(),
    'cuda_version': run('nvcc --version 2>/dev/null | grep release') or 'unavailable',
    'nccl_version': run(f'{{PY}} -c "import torch; print(torch.cuda.nccl.version())"'.format(PY=PY)) or 'unavailable',
    'frameworks': framework_versions(),
    'model': model_identity({model_path!r}),
    'env': env_vars(),
    'pip_packages': pip_pkgs(),
}}
Path('{output_path}').parent.mkdir(parents=True, exist_ok=True)
Path('{output_path}').write_text(json.dumps(fp, indent=2) + '\\n')
"""
    # A quoted heredoc is immune to quoting/escaping issues in the bash → srun chain.
    # It is python3's stdin rather than a file from <(cat <<...): bash 3.2, macOS's /bin/bash,
    # brace-expands a heredoc inside <(...), which turns {'a': b, 'c': d} into a syntax error.
    return f"python3 - <<'__FINGERPRINT_EOF__' || true\n{script}__FINGERPRINT_EOF__\n"


# ============================================================================
# Formatting — human-readable output for CLI
# ============================================================================


def format_diff(diff: FingerprintDiff, verbose: bool = False) -> str:
    """Format a FingerprintDiff as human-readable text for terminal output.

    Args:
        diff: The diff to format.
        verbose: If True, show all package changes. If False, summarize.

    Returns:
        Formatted string ready to print.
    """
    lines: list[str] = []

    # Scalar field changes
    if diff.field_changes:
        lines.append("Runtime changes:")
        for field_name, (val_a, val_b) in diff.field_changes.items():
            lines.append(f"  {field_name:20s} {val_a}  ->  {val_b}")
        lines.append("")

    # Matching fields
    if diff.matching_fields:
        lines.append("Unchanged:")
        for field_name in diff.matching_fields:
            lines.append(f"  {field_name}")
        lines.append("")

    # Package summary
    lines.append(
        f"Packages: {diff.packages_matched} match, "
        f"{diff.packages_changed} changed, "
        f"{diff.packages_added} added, "
        f"{diff.packages_removed} removed"
    )

    # Package details
    changed = [d for d in diff.package_diffs if d.status == CheckStatus.MISMATCH]
    added = [d for d in diff.package_diffs if d.status == CheckStatus.EXTRA]
    removed = [d for d in diff.package_diffs if d.status == CheckStatus.MISSING]

    show_limit = None if verbose else 10

    if changed:
        lines.append("")
        lines.append(f"  Version changes ({len(changed)}):")
        for d in changed[:show_limit]:
            lines.append(f"    {d.package}: {d.version_a}  ->  {d.version_b}")
        if show_limit and len(changed) > show_limit:
            lines.append(f"    ... and {len(changed) - show_limit} more (use --verbose)")

    if added:
        lines.append("")
        lines.append(f"  Added ({len(added)}):")
        for d in added[:show_limit]:
            lines.append(f"    + {d.package}=={d.version_b}")
        if show_limit and len(added) > show_limit:
            lines.append(f"    ... and {len(added) - show_limit} more")

    if removed:
        lines.append("")
        lines.append(f"  Removed ({len(removed)}):")
        for d in removed[:show_limit]:
            lines.append(f"    - {d.package}=={d.version_a}")
        if show_limit and len(removed) > show_limit:
            lines.append(f"    ... and {len(removed) - show_limit} more")

    return "\n".join(lines)


def format_check_results(results: list[CheckResult]) -> str:
    """Format check results as human-readable text.

    Args:
        results: List of check results from check_against_fingerprint.

    Returns:
        Formatted string. Empty results produce "Environment matches fingerprint."
    """
    if not results:
        return "Environment matches fingerprint."

    lines = [f"{len(results)} mismatches found:", ""]

    # Group by type
    field_results = [r for r in results if not r.field.startswith("pip:")]
    pip_results = [r for r in results if r.field.startswith("pip:")]

    if field_results:
        lines.append("Runtime:")
        for r in field_results:
            icon = _status_icon(r.status)
            lines.append(f"  {icon} {r.message}")
        lines.append("")

    if pip_results:
        mismatches = [r for r in pip_results if r.status == CheckStatus.MISMATCH]
        missing = [r for r in pip_results if r.status == CheckStatus.MISSING]
        extra = [r for r in pip_results if r.status == CheckStatus.EXTRA]

        lines.append("Packages:")
        if mismatches:
            lines.append(f"  {len(mismatches)} version mismatches:")
            for r in mismatches:
                lines.append(f"    {r.field.removeprefix('pip:')}: {r.expected} -> {r.actual}")
        if missing:
            lines.append(f"  {len(missing)} missing:")
            for r in missing:
                lines.append(f"    - {r.field.removeprefix('pip:')}=={r.expected}")
        if extra:
            lines.append(f"  {len(extra)} extra:")
            for r in extra:
                lines.append(f"    + {r.field.removeprefix('pip:')}=={r.actual}")

    return "\n".join(lines)


def _status_icon(status: CheckStatus) -> str:
    match status:
        case CheckStatus.OK:
            return "ok"
        case CheckStatus.MISMATCH:
            return "MISMATCH"
        case CheckStatus.MISSING:
            return "MISSING"
        case CheckStatus.EXTRA:
            return "EXTRA"
        case CheckStatus.ERROR:
            return "ERROR"
