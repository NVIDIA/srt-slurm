# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free, read-only description of the machine it runs on (Python 3.9+).

``srtctl targets probe`` calls it here, or sends this source to an SSH target's Python with a request on
stdin. A fact it cannot establish is ``None``, never zero or a guess. Serial numbers and GPU UUIDs are not read.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, TypedDict

COMMAND_SECONDS = 10
# SoCs whose GPU has no memory of its own. Not Grace: a Grace Hopper or Grace Blackwell GPU has.
_UNIFIED_MEMORY_SOC = re.compile(r"\b(GB10|Tegra|Orin|Thor)\b", re.IGNORECASE)
# One GPU of the query in `_accelerators`; a name may contain commas. What the driver does not know is `[N/A]`,
# `[Not Supported]` and the like.
_GPU_LINE = re.compile(r"(?P<name>\S.*?)\s*,\s*(?P<size>\d+|N/A|\[[^\[\]]*\])\s*,\s*(?P<driver>[^,]+)")


class ProbeRequest(TypedDict):
    # The uv executable, and the directories it may be in besides PATH.
    uv: str
    uv_directories: list[str]
    # The srt-slurm checkout to look for (None: none configured) and a file only a usable one has.
    checkout: str | None
    checkout_marker: str
    # Where the client's srtctl is once uploaded (None: never uploaded there), and the file that says it is whole.
    runtime: str | None
    runtime_marker: str


def _run(*command: str) -> tuple[int | None, str]:
    """Exit code and output (stderr when it failed); None as the code when it could not run or finish."""
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, errors="replace", timeout=COMMAND_SECONDS, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, str(exc)
    return result.returncode, (result.stderr if result.returncode else result.stdout).strip()


def _output(*command: str) -> str | None:
    code, text = _run(*command)
    return text if code == 0 and text else None


def _gib(size: float | None) -> float | None:
    return None if size is None else round(size / 1024**3, 1)


def _read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _operating_system() -> dict[str, Any]:
    kernel = platform.system()
    if kernel == "Darwin":
        return {"name": "macos", "version": platform.mac_ver()[0] or None}
    release = dict(re.findall(r'^(\w+)="?([^"\n]*)"?$', _read("/etc/os-release"), re.MULTILINE))
    # Microsoft's kernel names itself; WSL 1 has no Linux kernel, and no GPU.
    version = platform.release().lower()
    if kernel == "Linux" and "microsoft" in version:
        name = "wsl2" if "wsl2" in version or "standard" in version else "wsl"
    else:
        name = kernel.lower()
    return {"name": name, "version": release.get("PRETTY_NAME") or platform.release()}


def _memory_bytes() -> int | None:
    if platform.system() == "Darwin":
        size = _output("sysctl", "-n", "hw.memsize")
        return int(size) if size and size.isdigit() else None
    total = re.search(r"^MemTotal:\s+(\d+) kB", _read("/proc/meminfo"), re.MULTILINE)
    return int(total.group(1)) * 1024 if total else None


def _cpu() -> dict[str, Any]:
    model = None
    if platform.system() == "Darwin":
        model = _output("sysctl", "-n", "machdep.cpu.brand_string")
    else:
        named = re.search(r"^model name\s*:\s*(.+)$", _read("/proc/cpuinfo"), re.MULTILINE)
        if named is None:  # Arm's cpuinfo has only part numbers
            named = re.search(r"^Model name:\s*(.+)$", _output("lscpu") or "", re.MULTILINE)
        model = named.group(1).strip() if named else None
    return {"model": model, "count": os.cpu_count()}


def _nvidia_smi() -> str | None:
    # WSL mounts the Windows driver's tools here, outside a non-interactive session's PATH.
    return shutil.which("nvidia-smi") or shutil.which("nvidia-smi", path="/usr/lib/wsl/lib")


def _accelerators(memory: int | None) -> dict[str, Any]:
    """GPUs and their driver.

    ``memory_type`` is ``dedicated``, ``unified`` (``memory_gib`` is the machine's, shared with the CPU) or None
    when the driver does not report a size and the GPU is not known to share the machine's memory.
    """
    found: dict[str, Any] = {"gpus": [], "driver_version": None, "cuda_version": None, "error": None}
    smi = _nvidia_smi()
    if smi is not None:
        code, listing = _run(smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits")
        if code != 0:
            found["error"] = f"nvidia-smi failed: {listing.splitlines()[0] if listing else 'no output'}"
            return found
        unread = []
        for line in filter(None, map(str.strip, listing.splitlines())):
            gpu = _GPU_LINE.fullmatch(line)
            if gpu is None:  # a warning among the answers
                unread.append(line)
                continue
            size, memory_gib, memory_type = gpu["size"], None, None
            if _UNIFIED_MEMORY_SOC.search(gpu["name"]):
                memory_gib, memory_type = _gib(memory), "unified"
            elif size.isdigit():
                memory_gib, memory_type = round(int(size) / 1024, 1), "dedicated"
            found["gpus"].append({"name": gpu["name"], "memory_gib": memory_gib, "memory_type": memory_type})
            if gpu["driver"][0].isdigit():
                found["driver_version"] = gpu["driver"].strip()
        if unread:
            found["error"] = f"nvidia-smi printed {len(unread)} line(s) that describe no GPU: {unread[0][:200]}"
        cuda = re.search(r"CUDA[A-Z ]*Version\s*:\s*([\d.]+)", _output(smi) or "")
        found["cuda_version"] = cuda.group(1) if cuda else None
    elif platform.system() == "Darwin" and platform.machine() == "arm64":
        found["gpus"].append({"name": _cpu()["model"], "memory_gib": _gib(memory), "memory_type": "unified"})
    return found


def _docker() -> dict[str, Any]:
    if shutil.which("docker") is None:
        return {"available": False, "version": None, "error": "docker is not on PATH"}
    code, text = _run("docker", "version", "--format", "{{.Server.Version}}")
    if code != 0:
        return {"available": False, "version": None, "error": text.splitlines()[-1] if text else "no answer"}
    return {"available": True, "version": text, "error": None}


def _uv(request: ProbeRequest) -> dict[str, Any]:
    name = os.path.expanduser(os.path.expandvars(request["uv"]))  # as ssh_job resolves ssh.uv for a job
    for path in (None, *(os.path.expanduser(directory) for directory in request["uv_directories"])):
        found = shutil.which(name, path=path)
        if found:
            found = os.path.abspath(found)
            version = re.search(r"\d+\.\d+\S*", _output(found, "--version") or "")
            return {"available": True, "path": found, "version": version.group(0) if version else None}
    return {"available": False, "path": None, "version": None}


def _srtctl(request: ProbeRequest) -> dict[str, Any]:
    checkout = request["checkout"]
    result: dict[str, Any] = {"checkout": checkout, "checkout_ready": None, "checkout_commit": None}
    if checkout is not None:
        root = Path(os.path.expandvars(os.path.expanduser(checkout)))
        result["checkout_ready"] = (root / request["checkout_marker"]).is_file()
        if (root / ".git").exists():
            result["checkout_commit"] = _output("git", "-C", str(root), "rev-parse", "--short=12", "HEAD")
    if request["runtime"] is None:
        return {**result, "runtime": None, "runtime_ready": None}
    runtime = Path(os.path.expanduser(request["runtime"]))
    return {**result, "runtime": str(runtime), "runtime_ready": (runtime / request["runtime_marker"]).is_file()}


def probe(request: ProbeRequest) -> dict[str, Any]:
    memory = _memory_bytes()
    return {
        "os": _operating_system(),
        "arch": platform.machine(),
        "cpu": _cpu(),
        "memory_gib": _gib(memory),
        **_accelerators(memory),
        "docker": _docker(),
        "uv": _uv(request),
        "python": platform.python_version(),
        "srtctl": _srtctl(request),
    }


if __name__ == "__main__":
    print(json.dumps(probe(json.load(sys.stdin))), flush=True)
