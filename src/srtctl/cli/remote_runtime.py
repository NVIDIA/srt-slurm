# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""This machine's srtctl as an archive that a target without a checkout runs jobs from.

The archive holds the package and the checkout's ``configs/``, with a ``pyproject.toml`` written from the
installed metadata. That file needs neither git nor a build plugin, so the target reports the same srtctl
version as this machine, and it works the same for a checkout, a wheel and an uploaded srtctl.

What is uploaded is decided by name, never by what happens to be there: files git tracks, and others only
when ``_is_source`` knows their kind. A link, or a file reached through one, is refused: its content comes
from somewhere else on this machine.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import subprocess
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path, PurePosixPath

import srtctl
from srtctl.contract.failures import FailureCode, SrtFailure
from srtctl.runtime_scripts.ssh_job import tree_digest

logger = logging.getLogger(__name__)

# Binaries for this machine that `make setup` puts in configs/ (they are git-ignored there).
_INSTALLED = re.compile(
    r"configs/(nats-server|etcd|etcdctl|process-exporter|\.?otelcol-contrib.*|.*\.(whl|deb|tar\.gz))"
)
# The kinds of file srtctl's own source consists of, by directory (the longest prefix applies); any other file,
# such as an .env, a key or a dataset, is not taken for source. tests/test_ssh.py checks it against what git tracks.
_SOURCE_KINDS: dict[str, frozenset[str]] = {
    "src/srtctl/": frozenset({".py", ".sh", ".j2", ".js", ".css", ".html", ".md", ".LICENSE"}),
    "configs/": frozenset({".sh", ".py"}),
    "configs/expert-distributions/": frozenset({".pt"}),
    "configs/router-plugins/": frozenset({".rs", ".toml"}),
}
_SOURCE_FILES = frozenset({"configs/deepep_config.json", "configs/dcgm-counters-nvswitch.csv"})
# Several times the largest source file; what is larger was put there by something else.
_MAX_SOURCE_BYTES = 2 * 1024 * 1024


def _is_source(name: str, size: int) -> bool:
    """Whether the file ``name`` (posix path in the archive) is one of srtctl's own, when git does not say so."""
    path = PurePosixPath(name)
    if size > _MAX_SOURCE_BYTES or any(part.startswith(".") for part in path.parts):
        return False
    if name in _SOURCE_FILES:
        return True
    prefix = max((prefix for prefix in _SOURCE_KINDS if name.startswith(prefix)), key=len, default=None)
    return prefix is not None and path.suffix in _SOURCE_KINDS[prefix]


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


def _git_files(root: Path, *options: str) -> list[str]:
    listing = subprocess.run(
        ["git", "ls-files", "-z", *options, "--", "src/srtctl", "configs"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return [name for name in listing.stdout.split("\0") if name]


def _checkout_files(root: Path) -> Iterator[tuple[Path, str]]:
    """What git tracks, and new source files it does not ignore: neither installed binaries nor local configuration."""
    for name in _git_files(root, "--cached"):
        yield root / name, name
    for name in _git_files(root, "--others", "--exclude-standard"):
        path = root / name
        if path.is_symlink() or _is_source(name, path.stat().st_size):
            yield path, name
        else:
            logger.warning("Not uploading %s: not a kind of file srtctl's source has; `git add` it to include it", path)


def _package_files(package: Path) -> Iterator[tuple[Path, str]]:
    """The files of an srtctl that is not a git checkout."""
    for top, prefix in ((package, "src/srtctl"), (package.parents[1] / "configs", "configs")):
        if prefix == "configs" and not (package.parents[1] / "pyproject.toml").is_file():
            return
        for current, directories, names in os.walk(top):
            directories[:] = [name for name in directories if name != "__pycache__"]
            links = [name for name in directories if Path(current, name).is_symlink()]  # os.walk does not enter them
            for file_name in (*names, *links):
                path = Path(current, file_name)
                name = f"{prefix}/{path.relative_to(top).as_posix()}"
                if path.is_symlink() or _is_source(name, path.stat().st_size):
                    yield path, name


def _read(path: Path) -> bytes:
    """The content of ``path``, below a resolved root: no part of the way to it may be a link."""
    if path.resolve() != path:
        raise ValueError(f"{path} is a link or below one, so its content is not srtctl's; remove it")
    return path.read_bytes()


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
    package = (package or Path(srtctl.__file__).parent).resolve()
    root = package.parents[1]
    try:
        if (root / ".git").exists() and (root / "src" / "srtctl").samefile(package):
            candidates = list(_checkout_files(root))
        else:
            candidates = list(_package_files(package))
        files = [("pyproject.toml", _pyproject(), False)]
        for path, name in candidates:
            # The version file is generated at install time and says no more than the metadata.
            if name == "src/srtctl/_version.py" or name.endswith(".pyc") or _INSTALLED.fullmatch(name):
                continue
            if path.is_symlink() or path.is_file():  # a tracked file can be deleted
                files.append((name, _read(path), os.access(path, os.X_OK)))
    except (OSError, ValueError, subprocess.CalledProcessError, metadata.PackageNotFoundError) as e:
        raise SrtFailure(
            FailureCode.SETUP_INCOMPLETE,
            f"Cannot package this machine's srtctl for the target: {e}; set ssh.workdir to a checkout there instead",
        ) from e
    return RuntimeBundle(tuple(sorted(files)))
