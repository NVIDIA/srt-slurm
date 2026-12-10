#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage and install exact ai-dynamo wheels for benchmark jobs."""

from __future__ import annotations

import argparse
import fcntl
import importlib.metadata
import os
import platform
import random
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

DEFAULT_INDEX_URL = "https://pypi.org/simple"
DEFAULT_EXTRA_INDEX_URL = "https://pypi.nvidia.com"
DEFAULT_PYTHON_VERSION = "3.12"
Env = Mapping[str, str]

# pip's own defaults are 5 retries and a 15 s socket timeout. These apply only where neither a
# PIP_* environment variable nor a pip config file sets the option (see pip_network_args).
PIP_RETRIES_FALLBACK = "10"
PIP_TIMEOUT_FALLBACK = "60"
# pip's --retries covers getting a response. A connection reset while a wheel body streams fails
# the command (pip 24.0 and 25.3 alike), so the whole command is rerun.
NETWORK_ATTEMPTS = 4
RETRY_BASE_DELAY_SECONDS = 15.0
RETRY_MAX_DELAY_SECONDS = 120.0


def normalize_arch(arch: str) -> str:
    match arch:
        case "aarch64" | "arm64":
            return "aarch64"
        case "x86_64" | "amd64" | "x64":
            return "x86_64"
        case _:
            raise ValueError(f"unsupported Dynamo wheel arch {arch!r}; expected x86_64 or aarch64")


def _describe_file(path: Path) -> str:
    try:
        result = subprocess.run(["file", "-b", str(path)], check=False, capture_output=True, text=True)
    except FileNotFoundError:
        return ""
    return result.stdout.strip()


def arch_from_binary(path: Path) -> str | None:
    """The architecture an installed binary was built for, when it can be read."""
    if not path.exists():
        return None

    description = _describe_file(path)
    if "aarch64" in description or "ARM aarch64" in description:
        return "aarch64"
    if "x86-64" in description or "x86_64" in description:
        return "x86_64"
    return None


def arch_from_uv_binary(source_dir: Path) -> str | None:
    """Infer compute arch from the uv binary installed by make setup ARCH=..."""
    uv_bin = source_dir / "bin" / "uv"
    if not uv_bin.exists():
        return None

    description = _describe_file(uv_bin)
    if "aarch64" in description or "ARM aarch64" in description:
        return "aarch64"
    if "x86-64" in description or "x86_64" in description:
        return "x86_64"
    return None


def _get_env(env: Env | None) -> Env:
    return os.environ if env is None else env


def detect_target_arch(source_dir: Path, env: Env | None = None) -> str:
    runtime_env = _get_env(env)
    if arch := runtime_env.get("DYNAMO_WHEEL_ARCH"):
        return normalize_arch(arch)
    if arch := runtime_env.get("SRTCTL_COMPUTE_ARCH"):
        return normalize_arch(arch)
    if arch := arch_from_uv_binary(source_dir):
        return arch
    return normalize_arch(platform.machine())


def runtime_wheel_pattern(version: str, arch: str) -> str:
    return f"ai_dynamo_runtime-{version}-*{arch}.whl"


def platform_args_for_arch(arch: str) -> list[str]:
    match arch:
        case "aarch64":
            platforms = ["manylinux_2_28_aarch64", "manylinux2014_aarch64"]
        case "x86_64":
            platforms = ["manylinux_2_28_x86_64", "manylinux2014_x86_64"]
        case _:
            raise ValueError(f"unsupported Dynamo wheel arch {arch!r}")

    args: list[str] = []
    for platform_tag in platforms:
        args.extend(["--platform", platform_tag])
    return args


def build_download_command(
    *,
    version: str,
    wheel_dir: Path,
    arch: str,
    python_version: str,
    index_url: str,
    extra_index_url: str,
    network_args: Sequence[str] = (),
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "pip",
        "download",
        *network_args,
        "--no-deps",
        "--pre",
        "--only-binary=:all:",
        "--implementation",
        "cp",
        "--python-version",
        python_version,
        *platform_args_for_arch(arch),
        "--index-url",
        index_url,
        "--extra-index-url",
        extra_index_url,
        "--dest",
        str(wheel_dir),
        f"ai-dynamo-runtime=={version}",
        f"ai-dynamo=={version}",
    ]


def _pip_config_items() -> list[str] | None:
    """``pip config list`` lines, ``<section>.<key>='<value>'``, or None when pip cannot list them.

    The listing covers config files and PIP_* environment variables (section ``:env:``).
    """
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "config", "list"], capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    return result.stdout.splitlines() if result.returncode == 0 else None


def configured_pip_options(pip_command: str) -> set[str]:
    """Option names pip already takes from the environment or a config file for ``pip <pip_command>``."""
    items = _pip_config_items()
    if items is None:
        # Without a listing, at least honor PIP_* variables (PIP_DEFAULT_TIMEOUT -> default-timeout).
        return {name[4:].lower().replace("_", "-") for name in os.environ if name.startswith("PIP_")}
    sections = {"global", pip_command, ":env:"}
    configured: set[str] = set()
    for item in items:
        name, has_value, _ = item.partition("=")
        section, has_key, key = name.rpartition(".")
        if has_value and has_key and section in sections:
            configured.add(key)
    return configured


def pip_network_args(pip_command: str) -> list[str]:
    """``--retries``/``--timeout`` fallbacks for the network options pip has no setting for."""
    configured = configured_pip_options(pip_command)
    args: list[str] = []
    if "retries" not in configured:
        args += ["--retries", PIP_RETRIES_FALLBACK]
    if not configured & {"timeout", "default-timeout"}:
        args += ["--timeout", PIP_TIMEOUT_FALLBACK]
    return args


def run_with_retries(
    command: Sequence[str],
    *,
    what: str,
    attempts: int = NETWORK_ATTEMPTS,
    can_retry: Callable[[], bool] | None = None,
) -> None:
    """Run a network-bound command, retrying a non-zero exit with jittered exponential backoff.

    ``can_retry`` is asked after each failure; returning False ends the retries and re-raises.
    """
    for attempt in range(1, attempts + 1):
        try:
            subprocess.run(list(command), check=True)
            return
        except subprocess.CalledProcessError as exc:
            if attempt == attempts:
                print(f"ERROR: {what} failed after {attempts} attempts (exit {exc.returncode})", flush=True)
                raise
            if can_retry is not None and not can_retry():
                print(f"ERROR: {what} failed (exit {exc.returncode}) and is not safe to retry", flush=True)
                raise
            delay = min(RETRY_BASE_DELAY_SECONDS * 2 ** (attempt - 1), RETRY_MAX_DELAY_SECONDS)
            # Jitter keeps the nodes of one job from retrying against the index in lockstep.
            delay *= random.uniform(0.5, 1.0)
            print(
                f"WARNING: {what} failed (exit {exc.returncode}) on attempt {attempt}/{attempts}; "
                f"retrying in {delay:.0f}s",
                flush=True,
            )
            time.sleep(delay)


def _find_one(wheel_dirs: list[Path], pattern: str) -> Path | None:
    for wheel_dir in wheel_dirs:
        if not wheel_dir.is_dir():
            continue
        match = next(wheel_dir.glob(pattern), None)
        if match is not None:
            return match
    return None


def _runtime_wheel_exists(wheel_dir: Path, version: str, arch: str, pattern_override: str | None = None) -> bool:
    pattern = pattern_override or runtime_wheel_pattern(version, arch)
    return next(wheel_dir.glob(pattern), None) is not None


def prefetch(env: Env | None = None) -> None:
    runtime_env = _get_env(env)
    version = runtime_env.get("DYNAMO_VERSION", "")
    if not version:
        raise SystemExit("ERROR: DYNAMO_VERSION must be set for ai-dynamo wheel prefetch")

    source_dir = Path(runtime_env.get("SRTCTL_SOURCE_DIR", os.getcwd()))
    arch = detect_target_arch(source_dir, runtime_env)
    python_version = runtime_env.get("DYNAMO_PYTHON_VERSION", DEFAULT_PYTHON_VERSION)
    wheel_name = runtime_env.get("DYNAMO_WHEEL_NAME", f"ai_dynamo-{version}-py3-none-any.whl")
    runtime_pattern = runtime_env.get("DYNAMO_RUNTIME_WHEEL_PATTERN") or runtime_wheel_pattern(version, arch)
    wheel_dir = Path(runtime_env.get("DYNAMO_WHEEL_HOST_DIR", source_dir / "wheelhouse" / "dynamo"))
    wheel_path = wheel_dir / wheel_name
    lock_path = wheel_dir / f".{version}.{arch}.lock"

    wheel_dir.mkdir(parents=True, exist_ok=True)

    def wheels_are_ready() -> bool:
        return wheel_path.exists() and _runtime_wheel_exists(wheel_dir, version, arch, runtime_pattern)

    if wheels_are_ready():
        print(f"ai-dynamo wheels already staged for {arch}: {wheel_dir}")
        return

    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if not wheels_are_ready():
            print(f"Staging ai-dynamo wheels for {arch} / CPython {python_version}: {wheel_dir}")
            run_with_retries(
                build_download_command(
                    version=version,
                    wheel_dir=wheel_dir,
                    arch=arch,
                    python_version=python_version,
                    index_url=runtime_env.get("DYNAMO_INDEX_URL", DEFAULT_INDEX_URL),
                    extra_index_url=runtime_env.get("DYNAMO_EXTRA_INDEX_URL", DEFAULT_EXTRA_INDEX_URL),
                    network_args=pip_network_args("download"),
                ),
                # Any failure may be retried: pip download writes a file to --dest only by copying
                # it there after a complete download into a temporary directory.
                what="ai-dynamo wheel download",
            )

    if not wheel_path.exists():
        raise SystemExit(f"ERROR: expected {wheel_path} after download")
    if not _runtime_wheel_exists(wheel_dir, version, arch, runtime_pattern):
        raise SystemExit(f"ERROR: expected {runtime_pattern} in {wheel_dir} after download")


def _already_installed(version: str) -> bool:
    for package in ("ai-dynamo", "ai-dynamo-runtime"):
        try:
            installed = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return False
        if installed != version:
            return False

    try:
        importlib.import_module("dynamo.llm")
    except Exception:  # noqa: BLE001
        return False
    return True


def install(env: Env | None = None) -> None:
    runtime_env = _get_env(env)
    version = runtime_env.get("DYNAMO_VERSION", "")
    if not version:
        raise SystemExit("ERROR: DYNAMO_VERSION must be set for ai-dynamo wheel install")

    if _already_installed(version):
        print(f"ai-dynamo and ai-dynamo-runtime {version} already installed")
        return

    arch = normalize_arch(
        runtime_env.get("DYNAMO_WHEEL_ARCH") or runtime_env.get("SRTCTL_COMPUTE_ARCH") or platform.machine()
    )
    wheel_name = runtime_env.get("DYNAMO_WHEEL_NAME", f"ai_dynamo-{version}-py3-none-any.whl")
    runtime_pattern = runtime_env.get("DYNAMO_RUNTIME_WHEEL_PATTERN") or runtime_wheel_pattern(version, arch)
    wheel_dirs = [Path(item) for item in runtime_env.get("DYNAMO_WHEEL_DIRS", "/srtctl-wheels").split()]

    dynamo_wheel = _find_one(wheel_dirs, wheel_name)
    runtime_wheel = _find_one(wheel_dirs, runtime_pattern)
    if dynamo_wheel is None or runtime_wheel is None:
        dirs = " ".join(str(path) for path in wheel_dirs)
        raise SystemExit(
            f"ERROR: exact ai-dynamo wheels for {version} were not found in {dirs}\n"
            f"ERROR: expected {wheel_name} and {runtime_pattern}"
        )

    find_links_args: list[str] = []
    for wheel_dir in wheel_dirs:
        if wheel_dir.is_dir():
            find_links_args.extend(["--find-links", str(wheel_dir)])

    # Install the exact staged artifacts and resolve their dependencies from the package indexes.
    print(f"Installing ai-dynamo-runtime and ai-dynamo {version} from local wheels with dependencies")
    # pip downloads every distribution before it installs any, so a network failure leaves the
    # installed set as it was and a rerun repeats the same operation. A failure that changed it
    # (an error while installing) is not retried.
    installed_before = _installed_distributions()
    run_with_retries(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            *pip_network_args("install"),
            "--pre",
            "--index-url",
            runtime_env.get("DYNAMO_INDEX_URL", DEFAULT_INDEX_URL),
            "--extra-index-url",
            runtime_env.get("DYNAMO_EXTRA_INDEX_URL", DEFAULT_EXTRA_INDEX_URL),
            *find_links_args,
            str(runtime_wheel),
            str(dynamo_wheel),
        ],
        what="ai-dynamo install",
        can_retry=lambda: _installed_distributions() == installed_before,
    )

    importlib.import_module("dynamo.llm")


def _installed_distributions() -> frozenset[tuple[str, str]]:
    """Name and version of every distribution this interpreter (the one pip installs into) sees.

    A ``.dist-info`` directory without metadata is skipped: pip does not treat it as installed
    either, so a rerun installs that distribution again.
    """
    importlib.invalidate_caches()
    found: set[tuple[str, str]] = set()
    for dist in importlib.metadata.distributions():
        metadata = dist.metadata
        if metadata is None:
            continue
        found.add((metadata["Name"] or "", metadata["Version"] or ""))
    return frozenset(found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prefetch", help="Download exact ai-dynamo wheels for the compute architecture")
    subparsers.add_parser("install", help="Install exact staged ai-dynamo wheels inside a container")
    args = parser.parse_args()

    if args.command == "prefetch":
        prefetch()
    elif args.command == "install":
        install()
    else:
        parser.error(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
