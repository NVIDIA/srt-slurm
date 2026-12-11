#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage and install exact ai-dynamo wheels for benchmark jobs."""

from __future__ import annotations

import argparse
import fcntl
import importlib.metadata
import json
import os
import platform
import random
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict

DEFAULT_INDEX_URL = "https://pypi.org/simple"
DEFAULT_EXTRA_INDEX_URL = "https://pypi.nvidia.com"
DEFAULT_PYTHON_VERSION = "3.12"
Env = Mapping[str, str]

# pip's own defaults are 5 retries and a 15 s socket timeout. These apply only where neither a
# PIP_* environment variable nor a pip config file sets the option (see pip_network_args).
PIP_RETRIES_FALLBACK = "10"
PIP_TIMEOUT_FALLBACK = "60"
# pip's --retries covers getting a response. A connection reset while a wheel body streams fails
# the command (pip 24.0 and 25.3 alike), so each network step is rerun as a whole.
NETWORK_ATTEMPTS = 4
RETRY_BASE_DELAY_SECONDS = 15.0
RETRY_MAX_DELAY_SECONDS = 120.0
# `pip install --dry-run --report`, which lists what an install would add, needs pip 22.2.
MIN_PIP_FOR_DRY_RUN_REPORT = (22, 2)


class ArchiveInfo(TypedDict, total=False):
    """``download_info.archive_info`` in a pip installation report."""

    hash: str  # "sha256=<hex>", the older single-hash form
    hashes: dict[str, str]


class DownloadInfo(TypedDict, total=False):
    """``download_info`` of one ``install`` entry in a pip installation report."""

    url: str
    archive_info: ArchiveInfo


class ReportMetadata(TypedDict):
    """The core metadata fields of a report entry that the install uses."""

    name: str
    version: str


class ReportItem(TypedDict, total=False):
    """One ``install`` entry in a pip installation report."""

    download_info: DownloadInfo
    metadata: ReportMetadata
    is_direct: bool  # given as a URL or path rather than found by name
    requested: bool  # named on the command line, here the staged ai-dynamo wheels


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

    The listing covers config files and PIP_* environment variables (section ``:env:``). PIP_QUIET=0
    is set for this probe only: in quiet mode pip prints nothing and still exits 0.
    """
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "config", "list"],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "PIP_QUIET": "0"},
        )
    except OSError:
        return None
    return result.stdout.splitlines() if result.returncode == 0 else None


def _pip_config_keys() -> set[tuple[str, str]] | None:
    """``(section, option)`` for each setting in pip's config files and PIP_* variables (section
    ``:env:``), or None when pip cannot list them."""
    items = _pip_config_items()
    if items is None:
        return None
    keys: set[tuple[str, str]] = set()
    for item in items:
        name, has_value, _ = item.partition("=")
        section, has_key, key = name.rpartition(".")
        if has_value and has_key:
            keys.add((section, key))
    return keys


def configured_pip_options(pip_command: str) -> set[str]:
    """Option names pip already takes from the environment or a config file for ``pip <pip_command>``."""
    keys = _pip_config_keys()
    if keys is None:
        # Without a listing, at least honor PIP_* variables (PIP_DEFAULT_TIMEOUT -> default-timeout).
        return {name[4:].lower().replace("_", "-") for name in os.environ if name.startswith("PIP_")}
    # pip reads [global], then the section named after the command, then PIP_* variables.
    sections = {"global", pip_command, ":env:"}
    return {key for section, key in keys if section in sections}


def pip_network_args(pip_command: str) -> list[str]:
    """``--retries``/``--timeout`` fallbacks for the network options pip has no setting for."""
    configured = configured_pip_options(pip_command)
    args: list[str] = []
    if "retries" not in configured:
        args += ["--retries", PIP_RETRIES_FALLBACK]
    if not configured & {"timeout", "default-timeout"}:
        args += ["--timeout", PIP_TIMEOUT_FALLBACK]
    return args


def run_with_retries(command: Sequence[str], *, what: str, attempts: int = NETWORK_ATTEMPTS) -> None:
    """Run a network-bound command that changes nothing installed, retrying a non-zero exit with
    jittered exponential backoff."""
    for attempt in range(1, attempts + 1):
        try:
            subprocess.run(list(command), check=True)
            return
        except subprocess.CalledProcessError as exc:
            if attempt == attempts:
                print(f"ERROR: {what} failed after {attempts} attempts (exit {exc.returncode})", flush=True)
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

    pip = [sys.executable, "-m", "pip"]
    source_args = [
        "--pre",
        "--index-url",
        runtime_env.get("DYNAMO_INDEX_URL", DEFAULT_INDEX_URL),
        "--extra-index-url",
        runtime_env.get("DYNAMO_EXTRA_INDEX_URL", DEFAULT_EXTRA_INDEX_URL),
        *find_links_args,
    ]
    # Install the exact staged artifacts and resolve their dependencies from the package indexes.
    requirements = [str(runtime_wheel), str(dynamo_wheel)]
    print(f"Installing ai-dynamo-runtime and ai-dynamo {version} from local wheels with dependencies")
    if reason := _online_install_reason():
        print(f"WARNING: {reason}; installing in one attempt without retries")
        install_online(pip, source_args, requirements)
    else:
        install_via_wheelhouse(pip, source_args, requirements)

    importlib.import_module("dynamo.llm")


def _online_install_reason() -> str | None:
    """Why the install cannot be split into resolve, download and offline install, or None."""
    pip_version = _pip_version()
    if pip_version < MIN_PIP_FOR_DRY_RUN_REPORT:
        found = ".".join(map(str, pip_version)) or "missing"
        return f"pip {found} has no install report (needs 22.2)"
    keys = _pip_config_keys()
    if keys is None:
        return "pip cannot list its config"
    # The dry run and the offline install are `pip install`, which reads the [install] section of
    # pip's config files; the download is `pip wheel`, which reads [wheel] instead. Settings there
    # cannot be carried across reliably: pip 25 lists a key once per file that sets it, without
    # saying which value pip uses.
    if sections := sorted({section for section, _ in keys} & {"install", "wheel"}):
        named = " and ".join(f"[{section}]" for section in sections)
        return f"pip config has settings under {named}, read by only one of pip install and pip wheel"
    return None


def install_online(pip: Sequence[str], source_args: Sequence[str], requirements: Sequence[str]) -> None:
    """Resolve, download and install in a single ``pip install``. It writes to site-packages, so it
    is never retried."""
    subprocess.run([*pip, "install", *pip_network_args("install"), *source_args, *requirements], check=True)


def _pip_version() -> tuple[int, ...]:
    """Major and minor version of the pip this interpreter runs, or () when it has none."""
    try:
        version = importlib.metadata.version("pip")
    except importlib.metadata.PackageNotFoundError:
        return ()
    return tuple(int(part) for part in re.findall(r"\d+", version)[:2])


def _sha256(download_info: DownloadInfo) -> str | None:
    archive = download_info.get("archive_info", {})
    sha256 = archive.get("hashes", {}).get("sha256")
    if sha256 is None and archive.get("hash", "").startswith("sha256="):
        sha256 = archive["hash"].removeprefix("sha256=")
    return sha256


def _pin(item: ReportItem) -> str:
    return f"{item['metadata']['name']}=={item['metadata']['version']}"


def dependency_requirements(dependencies: Sequence[ReportItem]) -> list[str]:
    """Requirement-file lines that download exactly the dependencies a dry run resolved.

    Each dependency, which the dry run found by name, is requested again as ``name==version``, so
    pip reads the same indexes and uses the same credentials as the dry run; the report's URLs have
    credentials stripped. Each line carries the sha256 pip resolved, so pip picks and checks that file. pip
    needs a hash on every line once one has one, so hashes are left out when any is unknown.
    """
    pins = [_pin(item) for item in dependencies]
    hashes = [_sha256(item["download_info"]) for item in dependencies]
    if not all(hashes):
        return pins
    return [f"{pin} --hash=sha256:{sha256}" for pin, sha256 in zip(pins, hashes, strict=True)]


def install_via_wheelhouse(pip: Sequence[str], source_args: Sequence[str], requirements: Sequence[str]) -> None:
    """Resolve and download with retries, then install offline in one attempt.

    Only the last step writes to site-packages. A failure there can leave files of a package
    behind before its metadata is written, so that step is never retried. When a missing
    dependency is declared by URL, install_online runs instead.
    """
    with tempfile.TemporaryDirectory(prefix="srtctl-dynamo-") as tmp:
        report_path = Path(tmp) / "report.json"
        requirements_path = Path(tmp) / "dependencies.txt"
        wheelhouse = Path(tmp) / "wheels"
        # A dry run installs nothing, so any failure may be retried.
        run_with_retries(
            [
                *pip,
                "install",
                *pip_network_args("install"),
                "--dry-run",
                "--report",
                str(report_path),
                *source_args,
                *requirements,
            ],
            what="ai-dynamo dependency resolution",
        )
        items: list[ReportItem] = json.loads(report_path.read_text())["install"]
        if not items:
            print("pip reports nothing to install")
            return

        # The staged wheels are installed from their own paths, which stay the same across jobs.
        dependencies = [item for item in items if not item.get("requested")]
        if declared_by_url := [item["metadata"]["name"] for item in dependencies if item.get("is_direct")]:
            # A dependency declared as `name @ url` in package metadata cannot be found by name.
            # The report has its URL with any credentials stripped, and installing it from a
            # wheelhouse would make pip freeze record `name==version` instead of the URL. Only an
            # install from the URL as declared keeps both.
            print(f"WARNING: {', '.join(declared_by_url)} declared by URL; installing in one attempt without retries")
            install_online(pip, source_args, requirements)
            return

        wheelhouse_args: list[str] = []
        if dependencies:
            # Exactly the distributions the dry run would install, not every dependency. pip wheel
            # downloads into a temporary directory and copies a file to --wheel-dir once it is
            # complete, so any failure may be retried.
            print(f"Downloading {len(dependencies)} dependencies to {wheelhouse}")
            requirements_path.write_text("".join(f"{line}\n" for line in dependency_requirements(dependencies)))
            run_with_retries(
                [
                    *pip,
                    "wheel",
                    *pip_network_args("wheel"),
                    "--no-deps",
                    "--wheel-dir",
                    str(wheelhouse),
                    *source_args,
                    "--requirement",
                    str(requirements_path),
                ],
                what="ai-dynamo dependency download",
            )
            wheelhouse_args = ["--find-links", str(wheelhouse)]

        # Dependencies are installed by name and version, so pip records them as `name==version`
        # rather than by the temporary wheelhouse path.
        pins = [_pin(item) for item in dependencies]
        print(f"Installing {len(requirements)} staged wheels and {len(pins)} dependencies offline")
        # --no-index leaves find-links from pip config files and PIP_FIND_LINKS active, so pip could
        # fetch a dependency again here. A blank PIP_FIND_LINKS clears them and keeps every other
        # setting: pip skips an empty value but splits whitespace into an empty list.
        # --find-links then adds only the wheelhouse.
        offline_env = {**os.environ, "PIP_FIND_LINKS": " "}
        subprocess.run(
            [*pip, "install", "--no-index", "--no-deps", *wheelhouse_args, *requirements, *pins],
            check=True,
            env=offline_env,
        )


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
