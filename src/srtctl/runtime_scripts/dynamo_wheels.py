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
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path

DEFAULT_INDEX_URL = "https://pypi.org/simple"
DEFAULT_EXTRA_INDEX_URL = "https://pypi.nvidia.com"
DEFAULT_PYTHON_VERSION = "3.12"
# The dependency closure of each version/arch/CPython lives under <wheel dir>/deps/<key>/, so it is
# visible in the container through the existing wheel-dir mount (/srtctl-wheels).
DEPS_SUBDIR = "deps"
# Written last, only once the closure download succeeded: its presence marks a complete closure.
CLOSURE_LOCK_NAME = "requirements.lock"
INSTALL_ATTEMPTS = 3
INSTALL_BACKOFF_SECONDS = 10.0
Env = Mapping[str, str]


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
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "pip",
        "download",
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


def python_tag(python_version: str) -> str:
    """CPython tag for a ``major.minor`` version: ``3.12`` -> ``cp312``."""
    major, minor, *_ = python_version.split(".")
    return f"cp{major}{minor}"


def closure_key(version: str, arch: str, python_version: str) -> str:
    return f"{version}-{arch}-{python_tag(python_version)}"


def closure_dir(wheel_dir: Path, version: str, arch: str, python_version: str) -> Path:
    """Directory holding the staged dependency closure for one version, arch and CPython."""
    return wheel_dir / DEPS_SUBDIR / closure_key(version, arch, python_version)


def build_closure_download_command(
    *,
    wheels: list[Path],
    dest: Path,
    arch: str,
    python_version: str,
    index_url: str,
    extra_index_url: str,
) -> list[str]:
    """pip download of the staged wheels plus every dependency, for the compute platform."""
    return [
        sys.executable,
        "-m",
        "pip",
        "download",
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
        str(dest),
        *(str(wheel) for wheel in wheels),
    ]


_WHEEL_NAME_RE = re.compile(r"^(?P<name>[^-]+)-(?P<version>[^-]+)-")


def _canonical_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def closure_lock_lines(dest: Path) -> list[str]:
    """``name==version`` for every wheel in a downloaded closure, sorted by name."""
    pins: dict[str, str] = {}
    for wheel in dest.glob("*.whl"):
        match = _WHEEL_NAME_RE.match(wheel.name)
        if match is not None:
            pins[_canonical_name(match["name"])] = match["version"]
    return [f"{name}=={pins[name]}" for name in sorted(pins)]


def stage_dependency_closure(
    *,
    wheels: list[Path],
    target: Path,
    arch: str,
    python_version: str,
    index_url: str,
    extra_index_url: str,
) -> bool:
    """Download the full dependency closure of the staged wheels into ``target``.

    The closure is downloaded into a temporary sibling directory and renamed into place
    only after ``pip download`` succeeded and the lock file was written, so a partial
    download is never mistaken for a complete closure. Returns False, with a warning,
    when the download fails: workers then resolve dependencies online, as before.
    The caller holds the per-version/arch prefetch lock.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        print(f"Staging ai-dynamo dependency closure for {arch} / CPython {python_version}: {target}")
        try:
            subprocess.run(
                build_closure_download_command(
                    wheels=wheels,
                    dest=staging,
                    arch=arch,
                    python_version=python_version,
                    index_url=index_url,
                    extra_index_url=extra_index_url,
                ),
                check=True,
            )
        except (subprocess.CalledProcessError, OSError) as exc:
            print(
                f"WARNING: could not stage the ai-dynamo dependency closure ({exc}); "
                "workers will resolve dependencies from the package indexes at startup",
                file=sys.stderr,
            )
            return False

        lines = closure_lock_lines(staging)
        if not lines:
            print(
                f"WARNING: pip download left no wheels in {staging}; "
                "workers will resolve dependencies from the package indexes at startup",
                file=sys.stderr,
            )
            return False
        (staging / CLOSURE_LOCK_NAME).write_text(
            f"# ai-dynamo dependency closure for {target.name}, resolved by pip download\n" + "\n".join(lines) + "\n"
        )
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
        print(f"Staged {len(lines)} wheels; resolved versions in {target / CLOSURE_LOCK_NAME}")
        return True
    finally:
        shutil.rmtree(staging, ignore_errors=True)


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

    deps_dir = closure_dir(wheel_dir, version, arch, python_version)

    def closure_is_ready() -> bool:
        return (deps_dir / CLOSURE_LOCK_NAME).is_file()

    if wheels_are_ready() and closure_is_ready():
        print(f"ai-dynamo wheels and dependency closure already staged for {arch}: {wheel_dir}")
        return

    index_url = runtime_env.get("DYNAMO_INDEX_URL", DEFAULT_INDEX_URL)
    extra_index_url = runtime_env.get("DYNAMO_EXTRA_INDEX_URL", DEFAULT_EXTRA_INDEX_URL)
    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if not wheels_are_ready():
            print(f"Staging ai-dynamo wheels for {arch} / CPython {python_version}: {wheel_dir}")
            subprocess.run(
                build_download_command(
                    version=version,
                    wheel_dir=wheel_dir,
                    arch=arch,
                    python_version=python_version,
                    index_url=index_url,
                    extra_index_url=extra_index_url,
                ),
                check=True,
            )

        if not wheel_path.exists():
            raise SystemExit(f"ERROR: expected {wheel_path} after download")
        runtime_wheel = next(wheel_dir.glob(runtime_pattern), None)
        if runtime_wheel is None:
            raise SystemExit(f"ERROR: expected {runtime_pattern} in {wheel_dir} after download")

        if not closure_is_ready():
            stage_dependency_closure(
                wheels=[runtime_wheel, wheel_path],
                target=deps_dir,
                arch=arch,
                python_version=python_version,
                index_url=index_url,
                extra_index_url=extra_index_url,
            )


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

    # The container's own interpreter decides which closure fits, not the prefetch default.
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    deps_dir = _find_closure(wheel_dirs, version, arch, python_version)
    index_url = runtime_env.get("DYNAMO_INDEX_URL", DEFAULT_INDEX_URL)
    if deps_dir is not None:
        # Offline: every dependency comes from the closure staged at prefetch. The lock file is a
        # record of that resolution, not a constraint: requirements the container already satisfies
        # are kept, exactly as the online resolver would keep them.
        print(f"Installing ai-dynamo-runtime and ai-dynamo {version} offline from staged dependency closure {deps_dir}")
        source_args = ["--no-index", *find_links_args, "--find-links", str(deps_dir)]
    else:
        searched = " ".join(str(path / DEPS_SUBDIR / closure_key(version, arch, python_version)) for path in wheel_dirs)
        print(
            f"WARNING: no staged ai-dynamo dependency closure found (looked for {searched}); "
            f"falling back to online dependency resolution from {index_url}",
            file=sys.stderr,
        )
        source_args = [
            "--index-url",
            index_url,
            "--extra-index-url",
            runtime_env.get("DYNAMO_EXTRA_INDEX_URL", DEFAULT_EXTRA_INDEX_URL),
            *find_links_args,
        ]

    run_pip_with_retries(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--pre",
            "--no-cache-dir",
            *source_args,
            str(runtime_wheel),
            str(dynamo_wheel),
        ]
    )

    importlib.import_module("dynamo.llm")


def _find_closure(wheel_dirs: list[Path], version: str, arch: str, python_version: str) -> Path | None:
    for wheel_dir in wheel_dirs:
        candidate = closure_dir(wheel_dir, version, arch, python_version)
        if (candidate / CLOSURE_LOCK_NAME).is_file():
            return candidate
    return None


def run_pip_with_retries(
    command: list[str],
    *,
    attempts: int = INSTALL_ATTEMPTS,
    backoff_seconds: float = INSTALL_BACKOFF_SECONDS,
) -> None:
    """Run a pip install, retrying the whole install with a fresh ``TMPDIR`` per attempt.

    pip's own ``--retries`` covers only network requests. This also retries failures in
    the local unpack/install steps, such as a wheel vanishing from pip's temporary
    directory. Each attempt gets its own empty temporary directory, removed afterwards.
    """
    for attempt in range(1, attempts + 1):
        tmp_dir = tempfile.mkdtemp(prefix=f"srtctl-dynamo-pip-{attempt}-")
        try:
            subprocess.run(command, check=True, env={**os.environ, "TMPDIR": tmp_dir})
            return
        except (subprocess.CalledProcessError, OSError) as exc:
            print(f"ERROR: ai-dynamo pip install attempt {attempt}/{attempts} failed: {exc}", file=sys.stderr)
            if attempt == attempts:
                raise SystemExit(f"ERROR: ai-dynamo pip install failed after {attempts} attempts") from exc
            delay = backoff_seconds * 2 ** (attempt - 1)
            print(f"Retrying ai-dynamo pip install in {delay:g}s", file=sys.stderr)
            time.sleep(delay)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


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
