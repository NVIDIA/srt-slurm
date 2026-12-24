# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install, cache and describe the software ``launcher: host`` runs a job from.

With no container image, a recipe's ``runtime:`` block pins what the image would have. Each way to
install it is one ``Provisioner`` in the registry below, named by the ``RuntimeConfig`` field that
selects it (``archives``, ``packages``, ``git``, ``build_command``): it owns the fields it reads, what
goes into the cache key, and how the installation is made. ``provision`` turns a block into a prefix
(``bin/``, ``lib/``) under ``~/.cache/srtctl/runtimes/<source>/<key>``, built once and shared by every
job whose block hashes to the same key.

A prefix is complete once ``.complete`` exists in it. What a cached one contains is read-only from
then on (``_seal``), so a job cannot change it for the next. Each key has two lock files:

- ``<source>-<key>`` is the lease of the jobs that use the installation. A job holds it shared for as long
  as it runs; whoever deletes a complete one holds it exclusively.
- ``<source>-<key>.build`` admits one builder. The build commands inherit its descriptor, so the kernel
  keeps it locked until the last of them has exited, also when the orchestrator was SIGKILLed. A job that
  waits for a build gets on as soon as the build is done, not when the job that ran it is.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import http.client
import json
import logging
import os
import platform
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import MISSING, Field, dataclass, field, fields, replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import unquote, urlsplit

from marshmallow import ValidationError

from srtctl.contract.failures import FailureCode, SrtFailure
from srtctl.core.isolation import isolated_environment, make_private_home, system_path, user_cache_home
from srtctl.core.source import is_commit_sha, is_full_sha, reject_credentials, resolve_rev, validate_ref

if TYPE_CHECKING:
    from srtctl.core.schema import RuntimeConfig

logger = logging.getLogger(__name__)

CACHE_DIR_ENV = "SRTCTL_RUNTIME_CACHE_DIR"
# The uv executable to run, for a machine whose uv has another name or is not on PATH.
UV_BIN_ENV = "SRTCTL_UV_BIN"
MANIFEST_FILENAME = "runtime_manifest.json"
COMPLETE_FILENAME = ".complete"
# In a job's log directory: the manifests of the runtimes it ran from, for the lockfile.
JOB_RUNTIME_FILENAME = "runtime.json"
RUNTIME_BUILD_FAILED = "RUNTIME_BUILD_FAILED"

# Part of every cache key: bump it when the way a prefix is laid out changes.
_LAYOUT_VERSION = 1
# In a job's scratch directory: its runtimes with `cache: false`.
RUNTIMES_DIR = "runtimes"
_LOCKS_DIR = ".locks"
_STAGING_PREFIX = ".staging-"
_KEY_LENGTH = 16
# What this module creates in a cache directory. Anything else there belongs to somebody else.
_KEY_NAME = re.compile(rf"[0-9a-f]{{{_KEY_LENGTH}}}", re.ASCII)
_STAGING_NAME = re.compile(rf"{re.escape(_STAGING_PREFIX)}([0-9a-f]{{{_KEY_LENGTH}}})-.+", re.ASCII)
_SHA256 = re.compile(r"[0-9a-f]{64}", re.ASCII)
_SHARED_LIBRARY = re.compile(r"\.(so(\.\d+)*|dylib)$", re.ASCII)
_DOWNLOAD_TIMEOUT_SECONDS = 60
# How long to wait for the jobs that only look at a damaged environment before calling it in use.
_CONDEMN_SECONDS = 2.0
_LOG_TAIL_LINES = 20

# What a build may see besides the isolated allowlist: where uv keeps its download cache and Python
# builds, and the agent holding the user's git credentials.
_BUILD_VARIABLES = ("SSH_AUTH_SOCK", "UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "GIT_SSH_COMMAND")


def runtime_failed(message: str) -> SrtFailure:
    return SrtFailure(FailureCode.PREFLIGHT_FAILED, message, subcode=RUNTIME_BUILD_FAILED)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _local_path(text: str) -> Path:
    """A path from a recipe: absolute, ``~`` or ``$VAR``, else relative to the srt-slurm checkout."""
    path = Path(os.path.expanduser(os.path.expandvars(text)))
    if path.is_absolute():
        return path
    return Path(os.environ.get("SRTCTL_SOURCE_DIR") or Path(__file__).resolve().parents[3]) / path


# ============================================================================
# Validation shared by the provisioners
# ============================================================================


def check_archive(url: str, sha256: str | None, *, where: str) -> None:
    """Reject an archive that is not pinned by a full SHA-256, or whose URL cannot be downloaded."""
    reject_credentials(url, where=f"{where}.url")
    if urlsplit(url).scheme not in ("https", "http", "file"):
        raise ValidationError(f"{where}.url must be an https://, http:// or file:// URL, got {url!r}")
    if sha256 is None or not _SHA256.fullmatch(sha256):
        raise ValidationError(f"{where}.sha256 must be the archive's SHA-256 (64 lowercase hex digits), got {sha256!r}")


# ============================================================================
# Building
# ============================================================================


@dataclass(frozen=True)
class BuildContext:
    """Where one environment is built and with what environment its commands run.

    Attributes:
        prefix: The environment's root: ``bin/`` and ``lib/`` go here.
        work: A scratch directory, removed after the build.
        env: The isolated environment build commands run with.
        log: The file their output goes to.
        uv: The uv binary, as ``find_uv`` found it.
        build_lock: Descriptor of the held build lock. Every command inherits it, so the lock outlives
            this process for as long as one of them still writes into the prefix.
    """

    prefix: Path
    work: Path
    env: Mapping[str, str]
    log: Path
    uv: str | None = None
    build_lock: int | None = None

    def run(self, cmd: list[str], *, cwd: Path | None = None, env: Mapping[str, str] | None = None) -> str:
        """Run ``cmd``; its output goes to the log and is returned. Raises ``SrtFailure`` when it fails."""
        with open(self.log, "a+", encoding="utf-8", errors="replace") as log:
            log.write(f"$ {' '.join(cmd)}\n")
            log.flush()
            start = os.fstat(log.fileno()).st_size
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=cwd or self.work,
                    env={**self.env, **(env or {})},
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    pass_fds=() if self.build_lock is None else (self.build_lock,),
                )
            except OSError as exc:
                raise runtime_failed(f"runtime: cannot run {cmd[0]}: {exc}") from exc
            try:
                returncode = proc.wait()
            finally:
                # What the command left in the background, or all of it when a signal ended the job.
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            log.seek(start)
            output = log.read()
        if returncode != 0:
            tail = "\n".join(output.splitlines()[-_LOG_TAIL_LINES:])
            raise runtime_failed(f"runtime: `{cmd[0]}` exited {returncode} (full output: {self.log}):\n{tail}")
        return output

    def install(self, command: str | list[str], *, cwd: Path) -> None:
        """Run a recipe's ``build_command``, which installs into ``$SRT_PREFIX``."""
        self.prefix.mkdir(parents=True, exist_ok=True)
        self.run(_command_line(command), cwd=cwd, env={"SRT_PREFIX": str(self.prefix)})

    def download(self, url: str, sha256: str) -> Path:
        """Fetch ``url`` into ``work`` and check it against ``sha256`` before anything reads it."""
        target = self.work / (PurePosixPath(urlsplit(url).path).name or "archive")
        digest = hashlib.sha256()
        logger.info("runtime: downloading %s", url)
        try:
            with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_SECONDS) as response, open(target, "wb") as f:
                while chunk := response.read(1 << 20):
                    digest.update(chunk)
                    f.write(chunk)
        except (OSError, ValueError, http.client.HTTPException) as exc:
            raise runtime_failed(f"runtime: downloading {url} failed: {exc or type(exc).__name__}") from exc
        if digest.hexdigest() != sha256:
            target.unlink()
            raise runtime_failed(
                f"runtime: {url} has SHA-256 {digest.hexdigest()}, the recipe pins {sha256}; nothing was extracted"
            )
        return target


# ============================================================================
# The registry
# ============================================================================


class Provisioner(ABC):
    """One way to install a ``runtime:``: the fields it reads, what identifies the result, and how to build it."""

    # The RuntimeConfig field that selects it, and its registry name; set by ``register_provisioner``.
    source: ClassVar[str]
    # RuntimeConfig fields it reads besides ``source`` and the common ones; a recipe that sets another is rejected.
    reads: ClassVar[frozenset[str]] = frozenset()
    # Whether the prefix is a virtualenv, which its processes find through VIRTUAL_ENV.
    is_virtualenv: ClassVar[bool] = False
    # Whether a finished prefix still works after a rename. When False it is built in place: its files may
    # name the prefix (an rpath, a script's interpreter line).
    relocatable: ClassVar[bool] = True

    @abstractmethod
    def check(self, spec: RuntimeConfig) -> None:
        """Raise ``ValidationError`` when the fields of this provisioner do not describe an installation."""

    @abstractmethod
    def identity(self, spec: RuntimeConfig) -> dict[str, Any]:
        """Everything that decides what is built, JSON-ready; the cache key is its hash.

        May read local files the recipe names, and resolve an unpinned ``rev``.
        """

    @abstractmethod
    def build(self, spec: RuntimeConfig, identity: Mapping[str, Any], context: BuildContext) -> dict[str, Any]:
        """Fill ``context.prefix`` and return what was resolved (versions, commit), for the manifest."""

    @abstractmethod
    def summary(self, spec: RuntimeConfig) -> str:
        """What the installation contains, in one line."""

    def notes(self, spec: RuntimeConfig) -> list[str]:
        """What a user should know before the job runs."""
        return []

    def unpinned_reason(self, spec: RuntimeConfig) -> str | None:
        """Why ``identity`` cannot be computed without network access; None when it can."""
        return None


# Fields every installation reads, and the one that belongs to the launchers that run images.
_COMMON_FIELDS = frozenset({"cache", "binaries"})
_IMAGE_FIELDS = frozenset({"container"})
_PROVISIONERS: dict[str, Provisioner] = {}


def register_provisioner(source: str) -> Callable[[type[Provisioner]], type[Provisioner]]:
    """Register the ``Provisioner`` that installs a ``runtime:`` whose field ``source`` is set."""

    def register(cls: type[Provisioner]) -> type[Provisioner]:
        cls.source = source
        _PROVISIONERS[source] = cls()
        return cls

    return register


def _default(item: Field) -> Any:
    return item.default if item.default_factory is MISSING else item.default_factory()


def _fields_set(spec: RuntimeConfig) -> list[str]:
    return [item.name for item in fields(spec) if vars(spec)[item.name] != _default(item)]


def _selected(spec: RuntimeConfig) -> list[Provisioner]:
    """The provisioners whose field is set, without those whose field another selected one reads too."""
    present = [_PROVISIONERS[name] for name in _fields_set(spec) if name in _PROVISIONERS]
    return [one for one in present if not any(one.source in other.reads for other in present)]


def find_provisioner(spec: RuntimeConfig) -> Provisioner | None:
    """The provisioner of a valid ``spec``; None when it installs nothing (it only names a container)."""
    return next(iter(_selected(spec)), None)


def check_runtime(spec: RuntimeConfig) -> None:
    """Raise ``ValidationError`` when ``spec`` mixes ways to install, or sets a field nothing would read."""
    selected = _selected(spec)
    if len(selected) > 1:
        raise ValidationError(
            f"runtime takes one of {', '.join(_PROVISIONERS)}, got {' and '.join(one.source for one in selected)}"
        )
    provisioner = selected[0] if selected else None
    accepted = _IMAGE_FIELDS
    if provisioner is not None:
        accepted = accepted | _COMMON_FIELDS | provisioner.reads | {provisioner.source}
    for name in _fields_set(spec):
        if name in accepted:
            continue
        owners = [one.source for one in _PROVISIONERS.values() if name in _COMMON_FIELDS | one.reads]
        used = f"this runtime uses {provisioner.source}" if provisioner else "this runtime installs nothing"
        raise ValidationError(f"runtime.{name} only applies with {' or '.join(owners)}; {used}")
    if provisioner is None:
        return
    for name in spec.binaries:
        if not name or "/" in name:
            raise ValidationError(f"runtime.binaries lists command names in bin/, got {name!r}")
    provisioner.check(spec)


_PINNED_REQUIREMENT = re.compile(r"[\w.-]+(\[[^\]]*\])?\s*===?\s*[^\s*]+", re.ASCII)
# PEP 508 ``name[extras] @ location``. A bare ``git+https://...@rev`` has no name before the first ``@``.
_DIRECT_REFERENCE = re.compile(r"([A-Za-z0-9][\w.-]*\s*(?:\[[^\]]*\])?)\s*@\s*(\S.*)", re.ASCII)
# A URL may contain a semicolon; the one that starts a marker has whitespace beside it.
_MARKER_SEPARATOR = re.compile(r"\s+;\s*|;\s+")
_LOCAL_ARCHIVES = (".whl", ".tar.gz", ".zip")
_URL_DIGEST = re.compile(r"sha256=[0-9a-f]{64}", re.ASCII)


@dataclass(frozen=True)
class _Requirement:
    """One entry of ``runtime.packages``.

    Attributes:
        text: The entry as written, without surrounding whitespace.
        name: ``name[extras]`` of a ``name @ location`` entry; empty for a bare path or URL.
        location: The URL or path it installs from; None for a requirement the index resolves.
        marker: The environment marker after ``;``, or empty.
    """

    text: str
    name: str = ""
    location: str | None = None
    marker: str = ""

    @classmethod
    def from_text(cls, text: str) -> _Requirement:
        text = text.strip()
        body, *rest = _MARKER_SEPARATOR.split(text, maxsplit=1)
        marker = rest[0].strip() if rest else ""
        if direct := _DIRECT_REFERENCE.fullmatch(body):
            return cls(text, direct[1].strip(), direct[2].strip(), marker)
        is_path = body.startswith((".", "/", "~", "$")) or body.endswith(".whl")
        if is_path or "://" in body or body.startswith("file:"):
            return cls(text, "", body, marker)
        return cls(text)

    @property
    def is_git(self) -> bool:
        return self.location is not None and self.location.startswith("git+")

    @property
    def local_path(self) -> Path | None:
        """The file on this machine it installs, however the entry names it; None for anything else."""
        if self.location is None:
            return None
        if self.location.startswith("file:"):
            url = urlsplit(self.location)
            return _local_path(unquote(url.path)) if url.netloc in ("", "localhost") else None
        return None if "://" in self.location else _local_path(self.location)

    def installable(self) -> str:
        """What uv is given: the canonical spelling, with a local file by its absolute path."""
        if self.location is None:
            return self.text
        path = self.local_path
        location = self.location if path is None else path.as_uri() if self.name else str(path)
        # uv needs whitespace before the semicolon: without it the end of the URL is ambiguous.
        return (f"{self.name} @ " if self.name else "") + location + (f" ; {self.marker}" if self.marker else "")


@register_provisioner("packages")
class PackagesProvisioner(Provisioner):
    """A Python environment of its own: ``uv venv`` and ``uv pip install``."""

    reads = frozenset({"python", "index_url", "extra_index_url"})
    is_virtualenv = True

    def check(self, spec: RuntimeConfig) -> None:
        if spec.python is not None and not spec.python.strip():
            raise ValidationError("runtime.python must be a Python version (e.g. '3.12')")
        for package in spec.packages:
            if not package.strip() or package.strip().startswith("-"):
                raise ValidationError(f"runtime.packages takes requirements, not pip options: {package!r}")
            reject_credentials(package, where="runtime.packages")
            requirement = _Requirement.from_text(package)
            if requirement.is_git:
                assert requirement.location is not None
                path = urlsplit(requirement.location.removeprefix("git+").partition("#")[0]).path
                rev = path.rpartition("@")[2] if "@" in path else ""
                validate_ref(rev, where=f"runtime.packages[{package}]")
            local = requirement.local_path
            if local is None and (requirement.location or "").startswith("file:"):
                raise ValidationError(f"runtime.packages: {package!r} names a file on another host")
            if local is not None and not local.name.endswith(_LOCAL_ARCHIVES):
                raise ValidationError(
                    f"runtime.packages: {package!r} is a directory, whose contents the cache cannot pin; "
                    "build a wheel from it, or name a git commit"
                )
        for name, url in (("index_url", spec.index_url), ("extra_index_url", spec.extra_index_url)):
            if url is not None:
                reject_credentials(url, where=f"runtime.{name}")

    def identity(self, spec: RuntimeConfig) -> dict[str, Any]:
        packages: list[str | dict[str, str]] = []
        for package in spec.packages:
            requirement = _Requirement.from_text(package)
            path = requirement.local_path
            if path is None:
                packages.append(requirement.installable())
                continue
            if not path.is_file():
                raise runtime_failed(f"runtime.packages: {path} is not a file")
            packages.append(
                {
                    "file": path.name,
                    "sha256": _file_sha256(path),
                    **({"name": requirement.name} if requirement.name else {}),
                    **({"marker": requirement.marker} if requirement.marker else {}),
                }
            )
        return {
            "python": spec.python,
            "packages": packages,
            "index_url": spec.index_url,
            "extra_index_url": spec.extra_index_url,
        }

    def build(self, spec: RuntimeConfig, identity: Mapping[str, Any], context: BuildContext) -> dict[str, Any]:
        if context.uv is None:
            raise runtime_failed(
                f"runtime.packages needs uv on PATH, or its path in {UV_BIN_ENV}; see https://docs.astral.sh/uv/"
            )
        # Relocatable: the environment is built beside its final place and renamed, and its
        # scripts must not name the directory they were written in.
        version = ("--python", spec.python) if spec.python else ()
        context.run([context.uv, "venv", "--relocatable", *version, str(context.prefix)])
        indexes = [
            *(("--default-index", spec.index_url) if spec.index_url else ()),
            *(("--extra-index-url", spec.extra_index_url) if spec.extra_index_url else ()),
        ]
        python = str(context.prefix / "bin" / "python")
        packages = [_Requirement.from_text(package).installable() for package in spec.packages]
        # Never hard links, uv's default on Linux: `_seal` would make the files of uv's own cache, and with
        # them every other virtualenv's, read-only. "clone" is no way around it: where the filesystem cannot
        # clone, uv may still hard-link.
        options = ["--link-mode", "copy"]
        if spec.cache:
            # Nobody can write bytecode into a sealed environment, so each start would compile it all again.
            options.append("--compile-bytecode")
        context.run([context.uv, "pip", "install", "--python", python, *options, *indexes, "--", *packages])
        freeze = context.run([context.uv, "pip", "freeze", "--python", python])
        version = context.run([python, "-c", "import platform; print(platform.python_version())"])
        installed = [line for line in freeze.splitlines() if "==" in line or " @ " in line]
        return {"python": version.strip(), "packages": installed}

    def summary(self, spec: RuntimeConfig) -> str:
        return f"Python {spec.python or '(any)'}: {', '.join(spec.packages)}"

    def notes(self, spec: RuntimeConfig) -> list[str]:
        loose, urls = [], []
        for requirement in map(_Requirement.from_text, spec.packages):
            if requirement.location is None:
                if not _PINNED_REQUIREMENT.fullmatch(requirement.text.partition(";")[0].strip()):
                    loose.append(requirement.text)
                continue
            fetched = not requirement.is_git and requirement.local_path is None
            if fetched and not _URL_DIGEST.search(urlsplit(requirement.location).fragment):
                urls.append(requirement.text)
        notes = []
        if not spec.python:
            notes.append("no python version: the one uv picks on the first build stays in the cached environment")
        if loose:
            notes.append(
                f"{', '.join(loose)}: no exact version, so the cached environment keeps what was current when it "
                "was first built"
            )
        if urls:
            notes.append(
                f"{', '.join(urls)}: the URL has no #sha256=<digest>, so the cached environment keeps what it served "
                "when it was first built"
            )
        return notes


@register_provisioner("archives")
class ArchivesProvisioner(Provisioner):
    """Prebuilt archives, each checked against its SHA-256, laid out as ``bin/`` and ``lib/``."""

    def check(self, spec: RuntimeConfig) -> None:
        """Nothing beyond what each ``ArchiveAsset`` checks itself."""

    def identity(self, spec: RuntimeConfig) -> dict[str, Any]:
        # The digests alone: the same bytes from a mirror are the same installation.
        return {"archives": [asset.sha256 for asset in spec.archives]}

    def build(self, spec: RuntimeConfig, identity: Mapping[str, Any], context: BuildContext) -> dict[str, Any]:
        for index, asset in enumerate(spec.archives):
            archive = context.download(asset.url, asset.sha256)
            tree = context.work / f"tree-{index}"
            _extract(archive, tree)
            archive.unlink()
            _install_tree(tree, context.prefix)
        _link_libraries(context.prefix)
        return {"archives": [{"url": asset.url, "sha256": asset.sha256} for asset in spec.archives]}

    def summary(self, spec: RuntimeConfig) -> str:
        return ", ".join(f"{asset.url} (sha256 {asset.sha256[:12]})" for asset in spec.archives)


def _extract(archive: Path, target: Path) -> None:
    """Unpack a tar or zip archive; members that would land outside ``target`` are refused."""
    target.mkdir()
    try:
        if tarfile.is_tarfile(archive):
            with tarfile.open(archive) as tar:
                tar.extractall(target, filter="data")
        elif zipfile.is_zipfile(archive):
            _extract_zip(archive, target)
        else:
            raise runtime_failed(f"runtime: {archive.name} is neither a tar (gz, bz2, xz) nor a zip archive")
    except (tarfile.TarError, zipfile.BadZipFile, OSError, EOFError) as exc:
        raise runtime_failed(f"runtime: extracting {archive.name} failed: {exc}") from exc


def _extract_zip(archive: Path, target: Path) -> None:
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            # ``extract`` would drop these parts of the name and write the file somewhere else in ``target``.
            name = PurePosixPath(member.filename)
            if name.is_absolute() or ".." in name.parts:
                raise runtime_failed(f"runtime: {archive.name} contains a path outside it ({member.filename})")
            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise runtime_failed(f"runtime: {archive.name} contains a symlink ({member.filename})")
            path = Path(zipped.extract(member, target))
            # zipfile drops permissions, and a binary has to stay executable.
            if mode & 0o111 and path.is_file():
                path.chmod(0o755)


def _install_tree(tree: Path, prefix: Path) -> None:
    """Move an unpacked archive into ``prefix``.

    Wrapper directories (``llama-b1234/``) are dropped. An archive with ``bin/`` or ``lib/`` keeps its
    layout. One without is a flat release, a binary beside the libraries it loads, and goes into
    ``bin/`` whole: ggml, for one, looks for its backends in the directory of the executable.
    """
    entries = list(tree.iterdir())
    while (
        len(entries) == 1
        and entries[0].is_dir()
        and not entries[0].is_symlink()
        and entries[0].name not in ("bin", "lib")
    ):
        tree = entries[0]
        entries = list(tree.iterdir())
    has_layout = any((tree / name).is_dir() for name in ("bin", "lib"))
    _merge(tree, prefix if has_layout else prefix / "bin")
    _check_links(prefix)


def _check_links(prefix: Path) -> None:
    """Refuse a symlink that leaves ``prefix``: one that stayed inside its archive may not after the move."""
    root = os.path.realpath(prefix)
    for directory, subdirectories, files in os.walk(prefix):
        for name in (*subdirectories, *files):
            path = os.path.join(directory, name)
            if os.path.islink(path) and not Path(os.path.realpath(path)).is_relative_to(root):
                link = os.path.relpath(path, prefix)
                raise runtime_failed(f"runtime: {link} is a symlink out of the environment ({os.readlink(path)})")


def _merge(source: Path, target: Path) -> None:
    """Move ``source``'s contents into ``target``; a file an earlier archive installed is kept."""
    if target.is_symlink():
        raise runtime_failed(
            f"runtime: an archive has a directory {target.name}/ where an earlier one installed a symlink"
        )
    target.mkdir(parents=True, exist_ok=True)
    for entry in source.iterdir():
        destination = target / entry.name
        if entry.is_dir() and not entry.is_symlink() and destination.is_dir():
            _merge(entry, destination)
        elif os.path.lexists(destination):
            logger.warning("runtime: two archives contain %s; keeping the first", destination.name)
        else:
            shutil.move(entry, destination)


def _link_libraries(prefix: Path) -> None:
    """Make the shared libraries of a flat release visible in ``lib/``, which is on the library path."""
    libraries = [path for path in (prefix / "bin").glob("*") if _SHARED_LIBRARY.search(path.name)]
    for library in libraries:
        link = prefix / "lib" / library.name
        link.parent.mkdir(exist_ok=True)
        if not os.path.lexists(link):
            link.symlink_to(Path("..") / "bin" / library.name)


def _check_command(command: str | list[str] | None, *, where: str) -> None:
    words = [command] if isinstance(command, str) else command
    if not words or not words[0].strip():
        raise ValidationError(f"{where} must be a command; it installs into $SRT_PREFIX")


def _command_line(command: str | list[str]) -> list[str]:
    """A ``build_command`` as argv: a string is a bash script, a list runs without a shell."""
    return ["bash", "-euo", "pipefail", "-c", command] if isinstance(command, str) else list(command)


# What separates the words of a shell command, quotes included: a script can be named inside `bash -c '...'`.
_SHELL_WORDS = re.compile(r"""[\s'"`;|&()<>=]+""")


@dataclass(frozen=True)
class _CommandFile:
    """A file on this machine that a ``build_command`` names.

    Attributes:
        path: Where it is.
        relative: Its path below the srt-slurm checkout, when the command names it by that; else None.
        sha256: Of its contents.
    """

    path: Path
    relative: PurePosixPath | None
    sha256: str


def _command_files(command: str | list[str]) -> list[_CommandFile]:
    """The files ``command`` names, whose contents decide what it installs as much as the command does."""
    words = _SHELL_WORDS.split(command) if isinstance(command, str) else command
    found: dict[Path, _CommandFile] = {}
    for word in words:
        if not word or "\n" in word:
            continue
        named = PurePosixPath(os.path.expanduser(os.path.expandvars(word)))
        path = _local_path(word)
        try:
            if not path.is_file():
                continue
            if not named.is_absolute() and ".." in named.parts:
                raise runtime_failed(f"runtime.build_command: name {word} by an absolute path")
            found[path] = _CommandFile(path, None if named.is_absolute() else named, _file_sha256(path))
        except OSError as exc:
            raise runtime_failed(f"runtime.build_command: cannot read {path}: {exc}") from exc
    return [found[path] for path in sorted(found)]


def _files_identity(files: Sequence[_CommandFile]) -> list[dict[str, str]]:
    return [{"file": str(item.relative or item.path), "sha256": item.sha256} for item in files]


@register_provisioner("git")
class GitProvisioner(Provisioner):
    """A git checkout at a commit, patched and built by the recipe's own command."""

    reads = frozenset({"rev", "sha", "path", "patches", "build_command"})
    relocatable = False

    def check(self, spec: RuntimeConfig) -> None:
        if not spec.git or not spec.git.strip():
            raise ValidationError("runtime.git must be a non-empty repository URL")
        reject_credentials(spec.git, where="runtime.git")
        if spec.rev is None:
            raise ValidationError("runtime.git requires rev (commit SHA, tag, or refs/pull/<n>/head)")
        validate_ref(spec.rev, where="runtime")
        if spec.sha is not None and not is_commit_sha(spec.sha):
            raise ValidationError(f"runtime.sha must be a commit SHA, got {spec.sha!r}")
        if spec.path is not None:
            path = PurePosixPath(spec.path.strip())
            if not spec.path.strip() or path.is_absolute() or ".." in path.parts:
                raise ValidationError(f"runtime.path must be a directory inside the clone, got {spec.path!r}")
        if spec.build_command is None:
            raise ValidationError("runtime.git requires build_command; it installs into $SRT_PREFIX")
        _check_command(spec.build_command, where="runtime.build_command")

    def identity(self, spec: RuntimeConfig) -> dict[str, Any]:
        assert spec.git is not None and spec.rev is not None and spec.build_command is not None
        try:
            commit = spec.sha or resolve_rev(spec.git, spec.rev)
        except RuntimeError as exc:
            raise runtime_failed(f"runtime.rev: {exc}") from exc
        patches = []
        for patch in spec.patches:
            path = _local_path(patch)
            if not path.is_file():
                raise runtime_failed(f"runtime.patches: {path} is not a file")
            patches.append({"file": path.name, "sha256": _file_sha256(path)})
        return {
            "git": spec.git,
            "commit": commit,
            "path": spec.path,
            "patches": patches,
            "build_command": spec.build_command,
        }

    def build(self, spec: RuntimeConfig, identity: Mapping[str, Any], context: BuildContext) -> dict[str, Any]:
        assert spec.git is not None and spec.build_command is not None
        checkout = context.work / "source"
        commit = self._checkout(spec, identity["commit"], checkout, context)
        for patch in spec.patches:
            context.run(["git", "apply", "--", str(_local_path(patch))], cwd=checkout)
        directory = checkout / (spec.path or "").strip()
        if not directory.is_dir():
            raise runtime_failed(f"runtime.path: {spec.git} at {spec.rev} has no directory {spec.path}")
        context.install(spec.build_command, cwd=directory)
        return {"git": spec.git, "rev": spec.rev, "commit": commit}

    @staticmethod
    def _checkout(spec: RuntimeConfig, commit: str, target: Path, context: BuildContext) -> str:
        from srtctl.core.config import git_clone_command_prefix

        assert spec.git is not None and spec.rev is not None
        git, rev = git_clone_command_prefix(), spec.rev.strip()
        context.run([*git, "init", "--quiet", str(target)])
        context.run([*git, "remote", "add", "origin", spec.git], cwd=target)
        try:
            context.run([*git, "fetch", "--quiet", "--depth", "1", "origin", commit], cwd=target)
        except SrtFailure:
            # An abbreviated SHA, or a server that does not serve a commit by name. No branch or tag
            # reaches the commit of an unmerged pull request, only the ref the recipe names.
            refspecs = ["+refs/heads/*:refs/remotes/origin/*"]
            if rev.startswith("refs/"):
                refspecs.append(f"+{rev}:refs/srtctl/rev")
            context.run([*git, "fetch", "--quiet", "--tags", "origin", *refspecs], cwd=target)
        # A shallow fetch creates no ref, but the commit itself is there under its SHA.
        context.run([*git, "checkout", "--quiet", "--detach", commit], cwd=target)
        context.run([*git, "submodule", "update", "--quiet", "--init", "--recursive"], cwd=target)
        return context.run(["git", "rev-parse", "HEAD"], cwd=target).strip()

    def unpinned_reason(self, spec: RuntimeConfig) -> str | None:
        if spec.sha is not None or is_full_sha(spec.rev or ""):
            return None
        return f"cached by the commit {spec.rev} resolves to when the job is submitted"

    def summary(self, spec: RuntimeConfig) -> str:
        pinned = f" ({spec.sha[:12]})" if spec.sha else ""
        patches = f" + {len(spec.patches)} patch(es)" if spec.patches else ""
        return f"{spec.git} @ {spec.rev}{pinned}{patches}"


@register_provisioner("build_command")
class InstallerProvisioner(Provisioner):
    """Any installer the recipe names: a vendor script or a package manager, run in a scratch directory."""

    relocatable = False

    def check(self, spec: RuntimeConfig) -> None:
        _check_command(spec.build_command, where="runtime.build_command")

    def identity(self, spec: RuntimeConfig) -> dict[str, Any]:
        assert spec.build_command is not None
        files = _files_identity(_command_files(spec.build_command))
        return {"build_command": spec.build_command, "files": files}

    def build(self, spec: RuntimeConfig, identity: Mapping[str, Any], context: BuildContext) -> dict[str, Any]:
        assert spec.build_command is not None
        # Not in the srt-slurm checkout, where a `uv pip install` would find srtctl's own .venv. The files of the
        # checkout that the command names are copied here instead, exactly the ones the cache key covers.
        directory = context.work / "installer"
        directory.mkdir()
        files = _command_files(spec.build_command)
        for item in files:
            if item.relative is not None:
                target = directory / item.relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item.path, target)
        context.install(spec.build_command, cwd=directory)
        return {"files": _files_identity(files)}

    def summary(self, spec: RuntimeConfig) -> str:
        assert spec.build_command is not None
        command = spec.build_command if isinstance(spec.build_command, str) else shlex.join(spec.build_command)
        return " ".join(command.split())

    def notes(self, spec: RuntimeConfig) -> list[str]:
        return [
            "the cache ID covers the command and the local scripts it names, not what they download; pin versions there"
        ]


# ============================================================================
# The cache
# ============================================================================


def cache_root() -> Path:
    configured = os.environ.get(CACHE_DIR_ENV)
    return Path(configured).expanduser() if configured else Path.home() / ".cache" / "srtctl" / "runtimes"


def _platform_identity() -> dict[str, str]:
    """A cache shared by two machines must not hand one the other's binaries."""
    release = ""
    with contextlib.suppress(OSError):
        info = platform.freedesktop_os_release()
        release = f"{info.get('ID', '')}-{info.get('VERSION_ID', '')}"
    return {"system": platform.system(), "machine": platform.machine(), "release": release}


def spec_hash(source: str, identity: Mapping[str, Any]) -> str:
    document = {"layout": _LAYOUT_VERSION, "source": source, "platform": _platform_identity(), **identity}
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()


def read_manifest(prefix: Path) -> dict[str, Any] | None:
    """The manifest of a complete environment; None when the build never finished."""
    if not (prefix / COMPLETE_FILENAME).exists():
        return None
    try:
        manifest = json.loads((prefix / MANIFEST_FILENAME).read_text())
    except (OSError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) else None


def _write_manifest(prefix: Path, manifest: Mapping[str, Any]) -> None:
    """Replace the manifest atomically: jobs sharing the environment read it while one updates it."""
    fd, staged = tempfile.mkstemp(dir=prefix, prefix=f".{MANIFEST_FILENAME}.")
    with os.fdopen(fd, "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(staged, prefix / MANIFEST_FILENAME)


@contextlib.contextmanager
def _locked(root: Path, source: str, key: str, *, build: bool = False) -> Generator[int]:
    """An open descriptor on a lock file of one environment: its users' lease, or its ``build`` lock.

    Closing it drops the lock, unless a build command that inherited it still runs.
    """
    path = _lock_path(root, source, key, build=build)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        yield fd
    finally:
        os.close(fd)


def _lock_path(root: Path, source: str, key: str, *, build: bool = False) -> Path:
    return root / _LOCKS_DIR / f"{source}-{key}{'.build' if build else ''}"


def _try_flock(fd: int, operation: int) -> bool:
    try:
        fcntl.flock(fd, operation | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


@contextlib.contextmanager
def _claimed(root: Path, source: str, key: str) -> Generator[bool]:
    """Whether nobody uses or builds the environment, which stays so inside the block when true."""
    with _locked(root, source, key, build=True) as build, _locked(root, source, key) as lease:
        yield _try_flock(build, fcntl.LOCK_EX) and _try_flock(lease, fcntl.LOCK_EX)


@dataclass
class InstalledRuntime:
    """An environment a job runs from. Holds its lock, so it stays until ``release``."""

    prefix: Path
    manifest: dict[str, Any]
    is_virtualenv: bool
    _held: contextlib.ExitStack = field(default_factory=contextlib.ExitStack)

    @property
    def bin(self) -> Path:
        return self.prefix / "bin"

    @property
    def lib(self) -> Path | None:
        """The directory for the library path; a virtualenv's ``lib/`` holds Python packages, not libraries."""
        lib = self.prefix / "lib"
        return lib if not self.is_virtualenv and lib.is_dir() else None

    def release(self) -> None:
        self._held.close()


def library_path_variable() -> str:
    return "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"


def _executables(prefix: Path) -> list[Path]:
    found = [path for path in (prefix / "bin").glob("*") if path.is_file() and os.access(path, os.X_OK)]
    return sorted(path for path in found if not _SHARED_LIBRARY.search(path.name))


def _checked_binaries(spec: RuntimeConfig, prefix: Path) -> dict[str, str]:
    """``{command: SHA-256}`` of the environment's ``bin/``; raises when a declared command is missing."""
    found = {path.name: path for path in _executables(prefix)}
    missing = [name for name in spec.binaries if name not in found]
    if missing or not found:
        what = ", ".join(missing) or "any command"
        raise runtime_failed(
            f"runtime: the environment does not provide {what} in bin/ (it has: {', '.join(found) or 'nothing'})"
        )
    return {name: _file_sha256(path) for name, path in found.items()}


def _damage(manifest: Mapping[str, Any], prefix: Path, declared: Iterable[str] = ()) -> str | None:
    """What is wrong with the commands of a complete environment; None when they are what was built.

    Each has to exist and be executable. The ``declared`` ones, which the job relies on, are also hashed.
    """
    recorded = manifest.get("binaries")
    if not isinstance(recorded, dict):
        return "its manifest lists no commands"
    for name, sha256 in recorded.items():
        path = prefix / "bin" / name
        if not (path.is_file() and os.access(path, os.X_OK)):
            return f"{name} is missing from bin/ or not executable"
        if name in declared and _file_sha256(path) != sha256:
            return f"{name} is not the file that was installed"
    return None


def _build(
    spec: RuntimeConfig,
    provisioner: Provisioner,
    identity: Mapping[str, Any],
    prefix: Path,
    log: Path,
    build_lock: int,
) -> None:
    """Build ``prefix`` from nothing and mark it complete, or leave nothing behind. Needs the held build lock."""
    digest = spec_hash(provisioner.source, identity)
    parent = prefix.parent
    parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    for leftover in parent.glob(f"{_STAGING_PREFIX}{digest[:_KEY_LENGTH]}-*"):
        remove_tree(leftover)
    remove_tree(prefix)
    if os.path.lexists(prefix):
        raise runtime_failed(f"runtime: cannot remove what is left of an earlier build in {prefix}")
    staging = Path(tempfile.mkdtemp(prefix=f"{_STAGING_PREFIX}{digest[:_KEY_LENGTH]}-", dir=parent))
    logger.info("runtime: building %s environment %s (output: %s)", provisioner.source, digest[:_KEY_LENGTH], log)
    target = staging / "prefix" if provisioner.relocatable else prefix
    try:
        work = staging / "work"
        work.mkdir()
        context = BuildContext(
            prefix=target, work=work, env=_build_environment(work), log=log, uv=find_uv(), build_lock=build_lock
        )
        resolved = provisioner.build(spec, identity, context)
        now = _now()
        manifest = {
            "spec_hash": digest,
            "source": provisioner.source,
            "summary": provisioner.summary(spec),
            "platform": _platform_identity(),
            "resolved": resolved,
            "binaries": _checked_binaries(spec, target),
            "created": now,
            "last_used": now,
        }
        _write_manifest(target, manifest)
        if target != prefix:
            os.rename(target, prefix)
        if spec.cache:
            # Before the marker, so that a complete one is always sealed.
            _seal(prefix)
        (prefix / COMPLETE_FILENAME).touch()
    except BaseException:
        remove_tree(prefix)
        raise
    finally:
        remove_tree(staging)


def _seal(prefix: Path) -> None:
    """Make everything in a cached ``prefix`` read-only, so a job that installs into it fails instead of changing it
    for the jobs after it.

    ``prefix`` itself stays writable, for the manifest and the ``.complete`` marker. Not touched are symlinks, which
    chmod would follow (a virtualenv's ``bin/python``), and files with a hard link outside: their mode belongs to
    a package manager's cache as well. root writes to read-only files all the same.
    """
    entries: list[tuple[str, os.stat_result]] = []
    links: Counter[tuple[int, int]] = Counter()
    for directory, subdirectories, files in os.walk(prefix):
        for name in (*subdirectories, *files):
            path = os.path.join(directory, name)
            info = os.lstat(path)
            if not stat.S_ISLNK(info.st_mode):
                entries.append((path, info))
                links[info.st_dev, info.st_ino] += 1
    for path, info in entries:
        if not stat.S_ISDIR(info.st_mode) and info.st_nlink > links[info.st_dev, info.st_ino]:
            continue
        try:
            os.chmod(path, stat.S_IMODE(info.st_mode) & ~0o222)
        except OSError as exc:
            logger.warning("runtime: could not make %s read-only: %s", path, exc)


def _build_environment(work: Path) -> dict[str, str]:
    """What build commands see: no variable of the caller that the cache key does not cover.

    HOME is the real one, for the user's git and netrc credentials and uv's download cache.
    """
    home, tmp = work / "home", work / "tmp"
    make_private_home(home)
    tmp.mkdir()
    env = isolated_environment(os.environ, home=home, tmp=tmp, path=system_path(), keep=_BUILD_VARIABLES)
    env["HOME"] = os.path.expanduser("~")
    env["XDG_CACHE_HOME"] = user_cache_home(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    # A user's uv.toml or pip settings could name another index, which the cache key would not show.
    env["UV_NO_CONFIG"] = "1"
    return env


def find_uv() -> str | None:
    """The uv ``SRTCTL_UV_BIN`` names, else uv on PATH, else where the standalone installer puts it."""
    named = os.environ.get(UV_BIN_ENV)
    if named and (uv := shutil.which(named)):
        return uv
    return shutil.which("uv") or shutil.which("uv", path=str(Path.home() / ".local" / "bin"))


def remove_tree(path: Path) -> None:
    """Remove a directory, including the read-only ones a build may leave (a Go module cache).

    Symlinks in it are removed, never followed. What cannot be removed stays, with a warning.
    """
    if path.is_symlink() or not path.exists():
        return

    def open_up(directory: str) -> None:
        # Deleting an entry takes write permission on its directory, not on the entry.
        if not os.path.islink(directory):
            with contextlib.suppress(OSError):
                os.chmod(directory, 0o700)

    open_up(str(path))
    # Top-down, so each directory is readable before the walk enters it.
    for parent, directories, _ in os.walk(path):
        for name in directories:
            open_up(os.path.join(parent, name))
    shutil.rmtree(path, ignore_errors=True)
    if path.exists():
        logger.warning("Could not remove all of %s", path)


def _condemn(prefix: Path, lease: int) -> None:
    """Mark a damaged environment incomplete, so it is built again; refuse while another job runs from it."""
    deadline = time.monotonic() + _CONDEMN_SECONDS
    while not _try_flock(lease, fcntl.LOCK_EX):
        if time.monotonic() >= deadline:
            raise runtime_failed(
                f"runtime: {prefix} is damaged and another job is running from it, so it cannot be built again now"
            )
        time.sleep(0.05)
    (prefix / COMPLETE_FILENAME).unlink(missing_ok=True)
    fcntl.flock(lease, fcntl.LOCK_UN)


def provision(
    spec: RuntimeConfig, *, scratch: Path, log_dir: Path | None = None, expected: Sequence[str] = ()
) -> InstalledRuntime:
    """The environment ``spec`` describes: from the cache, or built now. ``spec`` has to install something.

    ``scratch`` is the job's own directory, where a ``cache: false`` environment lives. ``expected`` are commands
    the job relies on although ``spec`` declares no ``binaries``: those it has are checked for damage.
    """
    provisioner = find_provisioner(spec)
    if provisioner is None:
        raise ValueError("this runtime: installs nothing")
    source, relied_on = provisioner.source, spec.binaries or expected
    identity = provisioner.identity(spec)
    key = spec_hash(source, identity)[:_KEY_LENGTH]
    log = (log_dir or scratch) / f"runtime_{source}_{key}.log"
    for note in provisioner.notes(spec):
        logger.warning("runtime: %s", note)
    root = cache_root() if spec.cache else scratch / RUNTIMES_DIR
    prefix = root / source / key
    with contextlib.ExitStack() as held:
        lease = held.enter_context(_locked(root, source, key))
        # Shared from here on. `runtime gc` can run between a build and this job's lease, so what was
        # built is looked up again.
        fcntl.flock(lease, fcntl.LOCK_SH)
        while (manifest := read_manifest(prefix)) is None or _damage(manifest, prefix, relied_on):
            fcntl.flock(lease, fcntl.LOCK_UN)
            with _locked(root, source, key, build=True) as build_lock:
                if not _try_flock(build_lock, fcntl.LOCK_EX):
                    logger.info(
                        "runtime: waiting for another job that builds %s environment %s, or for what is left of an "
                        "interrupted build (`fuser -v %s` lists the processes)",
                        source,
                        key,
                        _lock_path(root, source, key, build=True),
                    )
                    fcntl.flock(build_lock, fcntl.LOCK_EX)
                manifest, damage = read_manifest(prefix), "no manifest"
                if manifest is not None and (damage := _damage(manifest, prefix, relied_on)):
                    logger.warning("runtime: %s is damaged (%s); building it again", prefix, damage)
                    _condemn(prefix, lease)
                    manifest = None
                if manifest is None:
                    _build(spec, provisioner, identity, prefix, log, build_lock)
                    built = read_manifest(prefix)
                    # The build's scratch directory is gone now, and a command may only have linked to it.
                    if built is None or (damage := _damage(built, prefix, relied_on)):
                        (prefix / COMPLETE_FILENAME).unlink(missing_ok=True)
                        raise runtime_failed(f"runtime: the build left {prefix} incomplete: {damage}")
                fcntl.flock(lease, fcntl.LOCK_SH)
        # A cached environment may have been built by a recipe that declared fewer binaries.
        if missing := [name for name in spec.binaries if name not in manifest["binaries"]]:
            raise runtime_failed(f"runtime: {prefix} does not provide {', '.join(missing)} in bin/")
        manifest["last_used"] = _now()
        with contextlib.suppress(OSError):
            _write_manifest(prefix, manifest)
        logger.info("runtime: using %s environment %s", source, prefix)
        return InstalledRuntime(prefix, manifest, provisioner.is_virtualenv, held.pop_all())
    raise AssertionError("unreachable")  # ExitStack never swallows an exception here


# ============================================================================
# Inspection, for `srtctl runtime`, dry-run and the lockfile
# ============================================================================


@dataclass(frozen=True)
class CachedRuntime:
    """One directory of the cache. ``manifest`` is None when its build never finished."""

    source: str
    key: str
    prefix: Path
    manifest: dict[str, Any] | None

    @property
    def last_used(self) -> datetime | None:
        with contextlib.suppress(KeyError, TypeError, ValueError):
            stamp = datetime.strptime((self.manifest or {})["last_used"], "%Y-%m-%dT%H:%M:%SZ")
            return stamp.replace(tzinfo=timezone.utc)
        return None

    def size_bytes(self) -> int:
        total = 0
        for directory, _, names in os.walk(self.prefix):
            for name in names:
                with contextlib.suppress(OSError):
                    total += os.lstat(os.path.join(directory, name)).st_size
        return total


def cached_runtimes() -> list[CachedRuntime]:
    """Every environment in the cache, unfinished builds included.

    Only directories named by a cache key count: the root can be shared (``SRTCTL_RUNTIME_CACHE_DIR``), where
    ``packages/tools`` is somebody else's.
    """
    root = cache_root()
    found = []
    for source in sorted(_PROVISIONERS):
        directory = root / source
        for prefix in sorted(directory.iterdir()) if directory.is_dir() else ():
            if _KEY_NAME.fullmatch(prefix.name) and prefix.is_dir() and not prefix.is_symlink():
                found.append(CachedRuntime(source, prefix.name, prefix, read_manifest(prefix)))
    return found


def _staging_directories(root: Path) -> list[tuple[str, CachedRuntime]]:
    """``(key, directory)`` of every staging directory; the key's build lock tells whether it is live."""
    found = []
    for source in sorted(_PROVISIONERS):
        for path in sorted((root / source).glob(f"{_STAGING_PREFIX}*")):
            if (match := _STAGING_NAME.fullmatch(path.name)) and path.is_dir() and not path.is_symlink():
                found.append((match[1], CachedRuntime(source, path.name, path, None)))
    return found


@dataclass(frozen=True)
class GcResult:
    removed: list[tuple[CachedRuntime, int]]  # with the bytes it took
    in_use: list[CachedRuntime]


def collect_garbage(*, unused_before: datetime | None, dry_run: bool = False) -> GcResult:
    """Remove environments last used before ``unused_before`` (None: all of them), and unfinished builds.

    One a job holds or builds is kept whatever its age. What an interrupted build left in its staging
    directory is listed under that directory's name. ``dry_run`` reports the same and removes nothing.
    """
    root = cache_root()
    result = GcResult([], [])

    def recently_used(env: CachedRuntime) -> bool:
        return unused_before is not None and env.last_used is not None and env.last_used >= unused_before

    # An environment before its staging directory: a `git` build leaves both.
    candidates = [(env.key, env) for env in cached_runtimes()] + _staging_directories(root)
    for key, env in candidates:
        if recently_used(env):
            continue
        with _claimed(root, env.source, key) as claimed:
            if not claimed:
                result.in_use.append(env)
                continue
            # A job can have finished with it, or built it, since the directory was listed.
            env = replace(env, manifest=read_manifest(env.prefix))
            if recently_used(env) or not env.prefix.is_dir():
                continue
            size = env.size_bytes()
            if not dry_run:
                # The sentinel first: a removal cut short must not leave an environment that looks whole.
                (env.prefix / COMPLETE_FILENAME).unlink(missing_ok=True)
                remove_tree(env.prefix)
            result.removed.append((env, size))
    return result


def expected_prefix(spec: RuntimeConfig) -> tuple[Path | None, str]:
    """Where ``spec`` would run from and whether it is built already, without network access."""
    provisioner = find_provisioner(spec)
    if provisioner is None:
        return None, "installs nothing"
    if not spec.cache:
        return None, "built in the job's scratch directory, deleted with it"
    if reason := provisioner.unpinned_reason(spec):
        return None, reason
    try:
        key = spec_hash(provisioner.source, provisioner.identity(spec))[:_KEY_LENGTH]
    except SrtFailure as exc:
        return None, exc.message
    prefix = cache_root() / provisioner.source / key
    manifest = read_manifest(prefix)
    if manifest is None:
        return prefix, "not built yet; the job builds it"
    damage = _damage(manifest, prefix, spec.binaries)
    return prefix, f"cached but damaged: {damage}; the job builds it again" if damage else "cached"


def write_job_runtime(log_dir: Path, manifests: Mapping[str, Mapping[str, Any]]) -> None:
    """Record which environments a job ran from (``server``, ``benchmark``) in its log directory."""
    (log_dir / JOB_RUNTIME_FILENAME).write_text(json.dumps(manifests, indent=2) + "\n")


def load_job_runtime(log_dir: Path) -> dict[str, Any] | None:
    """What ``write_job_runtime`` recorded; None for a job that installed none."""
    try:
        recorded = json.loads((log_dir / JOB_RUNTIME_FILENAME).read_text())
    except (OSError, ValueError):
        return None
    return recorded if isinstance(recorded, dict) and recorded else None
