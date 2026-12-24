# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""This machine's srtctl as an archive that a target without a checkout runs jobs from.

The archive holds the package and the checkout's ``configs/``, with a ``pyproject.toml`` written from the
installed metadata. That file needs neither git nor a build plugin, so the target reports the same srtctl
version as this machine, and it works the same for a checkout, a wheel and an uploaded srtctl.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import srtctl
from srtctl.contract.failures import FailureCode, SrtFailure
from srtctl.runtime_scripts.ssh_job import tree_digest

# Binaries for this machine that `make setup` puts in configs/ (they are git-ignored there).
_INSTALLED = re.compile(
    r"configs/(nats-server|etcd|etcdctl|process-exporter|\.?otelcol-contrib.*|.*\.(whl|deb|tar\.gz))"
)


@dataclass(frozen=True)
class RuntimeBundle:
    """The files of one srtctl: ``(posix path, content, executable)``."""

    files: tuple[tuple[str, bytes, bool], ...]

    @property
    def digest(self) -> str:
        return tree_digest(self.files)

    def archive(self) -> str:
        """The files as a base64 ``tar.gz``."""
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as bundle:
            for name, content, executable in self.files:
                member = tarfile.TarInfo(name)
                member.size, member.mode = len(content), 0o755 if executable else 0o644
                bundle.addfile(member, io.BytesIO(content))
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def _checkout_files(root: Path) -> Iterator[str]:
    """What git tracks or would track: neither installed binaries nor local configuration."""
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "src/srtctl", "configs"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    yield from filter(None, listing.stdout.split("\0"))


def _package_files(package: Path) -> Iterator[tuple[Path, str]]:
    """The files of an srtctl that is not a git checkout."""
    for top, prefix in ((package, "src/srtctl"), (package.parents[1] / "configs", "configs")):
        if prefix == "configs" and not (package.parents[1] / "pyproject.toml").is_file():
            return
        for current, directories, names in os.walk(top):
            directories[:] = [name for name in directories if name != "__pycache__"]
            for name in names:
                path = Path(current, name)
                yield path, f"{prefix}/{path.relative_to(top).as_posix()}"


def _pyproject() -> bytes:
    installed = metadata.metadata("srtctl")
    requirements = [r for r in installed.get_all("Requires-Dist") or [] if "extra ==" not in r]
    # JSON strings and arrays of strings are valid TOML.
    return f"""\
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "srtctl"
version = {json.dumps(installed["Version"])}
requires-python = {json.dumps(installed["Requires-Python"] or ">=3.10")}
dependencies = {json.dumps(requirements)}

[project.scripts]
srtctl = "srtctl.cli.submit:main"

[tool.hatch.build.targets.wheel]
packages = ["src/srtctl"]
""".encode()


def build_runtime_bundle(package: Path | None = None) -> RuntimeBundle:
    """The srtctl this process runs, uncommitted changes included."""
    package = package or Path(srtctl.__file__).resolve().parent
    root = package.parents[1]
    try:
        if (root / ".git").exists() and (root / "src" / "srtctl").samefile(package):
            candidates = [(root / name, name) for name in _checkout_files(root)]
        else:
            candidates = list(_package_files(package))
        files = [("pyproject.toml", _pyproject(), False)]
        for path, name in candidates:
            # The version file is generated at install time and says no more than the metadata.
            if name == "src/srtctl/_version.py" or name.endswith(".pyc") or _INSTALLED.fullmatch(name):
                continue
            if path.is_file():  # a tracked file can be deleted
                files.append((name, path.read_bytes(), os.access(path, os.X_OK)))
    except (OSError, subprocess.CalledProcessError, metadata.PackageNotFoundError) as e:
        raise SrtFailure(
            FailureCode.SETUP_INCOMPLETE,
            f"Cannot package this machine's srtctl for the target: {e}; set ssh.workdir to a checkout there instead",
        ) from e
    return RuntimeBundle(tuple(sorted(files)))
