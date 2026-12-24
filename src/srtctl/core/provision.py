# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build, cache and describe the software environment ``launcher: host`` runs a job from.

With no container image, a recipe's ``provision:`` block pins what the image would have. Each
``kind`` is one ``Provisioner`` in the registry below: it owns the fields it reads, what goes into
the cache key, and how the environment is built. ``provision`` turns a block into a prefix
(``bin/``, ``lib/``) under ``~/.cache/srtctl/envs/<kind>/<key>``, built once and shared by every
job whose block hashes to the same key.

A prefix is complete once ``.complete`` exists in it. Each key has two lock files:

- ``<kind>-<key>`` is the lease of the jobs that use the environment. A job holds it shared for as long
  as it runs; whoever deletes a complete environment holds it exclusively.
- ``<kind>-<key>.build`` admits one builder. The build commands inherit its descriptor, so the kernel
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
from collections.abc import Callable, Generator, Iterable, Mapping
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import unquote, urlsplit

from marshmallow import ValidationError

from srtctl.contract.failures import FailureCode, SrtFailure
from srtctl.core.isolation import isolated_environment, make_private_home, system_path, user_cache_home
from srtctl.core.source import is_commit_sha, reject_credentials, resolve_rev, validate_ref

if TYPE_CHECKING:
    from srtctl.core.schema import ArchiveAsset, ProvisionConfig

logger = logging.getLogger(__name__)

ENV_CACHE_DIR_ENV = "SRTCTL_ENV_CACHE_DIR"
# The uv executable to run, for a machine whose uv has another name or is not on PATH.
UV_BIN_ENV = "SRTCTL_UV_BIN"
MANIFEST_FILENAME = "provision_manifest.json"
COMPLETE_FILENAME = ".complete"
# In a job's log directory: the manifests of the environments it ran from, for the lockfile.
JOB_PROVISION_FILENAME = "provision.json"
PROVISION_FAILED = "PROVISION_FAILED"

# Part of every cache key: bump it when the way a prefix is laid out changes.
_LAYOUT_VERSION = 1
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


def provision_failed(message: str) -> SrtFailure:
    return SrtFailure(FailureCode.PREFLIGHT_FAILED, message, subcode=PROVISION_FAILED)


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
# Validation shared by the kinds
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
                raise provision_failed(f"provision: cannot run {cmd[0]}: {exc}") from exc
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
            raise provision_failed(f"provision: `{cmd[0]}` exited {returncode} (full output: {self.log}):\n{tail}")
        return output

    def download(self, url: str, sha256: str) -> Path:
        """Fetch ``url`` into ``work`` and check it against ``sha256`` before anything reads it."""
        target = self.work / (PurePosixPath(urlsplit(url).path).name or "archive")
        digest = hashlib.sha256()
        logger.info("provision: downloading %s", url)
        try:
            with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_SECONDS) as response, open(target, "wb") as f:
                while chunk := response.read(1 << 20):
                    digest.update(chunk)
                    f.write(chunk)
        except (OSError, ValueError, http.client.HTTPException) as exc:
            raise provision_failed(f"provision: downloading {url} failed: {exc or type(exc).__name__}") from exc
        if digest.hexdigest() != sha256:
            target.unlink()
            raise provision_failed(
                f"provision: {url} has SHA-256 {digest.hexdigest()}, the recipe pins {sha256}; nothing was extracted"
            )
        return target


# ============================================================================
# The registry
# ============================================================================


class Provisioner(ABC):
    """One ``provision.kind``: the fields it reads, what identifies its environment, and how to build it."""

    # The registry name, set by ``register_provisioner``.
    kind: ClassVar[str]
    # ProvisionConfig fields this kind reads besides the common ones; a recipe that sets another is rejected.
    reads: ClassVar[frozenset[str]]
    # Whether the prefix is a virtualenv, which its processes find through VIRTUAL_ENV.
    is_virtualenv: ClassVar[bool] = False
    # Whether a finished prefix still works after a rename. When False it is built in place: its files may
    # name the prefix (an rpath, a script's interpreter line).
    relocatable: ClassVar[bool] = True

    def check(self, spec: ProvisionConfig) -> None:
        """Raise ``ValidationError`` when ``spec`` does not describe an environment of this kind."""
        stray = [
            item.name
            for item in fields(spec)
            if item.name not in _COMMON_FIELDS | self.reads and _is_set(vars(spec)[item.name])
        ]
        if stray:
            raise ValidationError(
                f"provision.kind: {self.kind} does not use {', '.join(stray)}; it reads {', '.join(sorted(self.reads))}"
            )
        for name in spec.binaries:
            if not name or "/" in name:
                raise ValidationError(f"provision.binaries lists command names in bin/, got {name!r}")
        self.check_fields(spec)

    @abstractmethod
    def check_fields(self, spec: ProvisionConfig) -> None:
        """The rules of this kind's own fields."""

    @abstractmethod
    def identity(self, spec: ProvisionConfig) -> dict[str, Any]:
        """Everything that decides what is built, JSON-ready; the cache key is its hash.

        May read local files the recipe names, and resolve an unpinned ``rev``.
        """

    @abstractmethod
    def build(self, spec: ProvisionConfig, identity: Mapping[str, Any], context: BuildContext) -> dict[str, Any]:
        """Fill ``context.prefix`` and return what was resolved (versions, commit), for the manifest."""

    @abstractmethod
    def summary(self, spec: ProvisionConfig) -> str:
        """What the environment contains, in one line."""

    def notes(self, spec: ProvisionConfig) -> list[str]:
        """What a user should know before the job runs."""
        return []

    def unpinned_reason(self, spec: ProvisionConfig) -> str | None:
        """Why ``identity`` cannot be computed without network access; None when it can."""
        return None


_COMMON_FIELDS = frozenset({"kind", "policy", "binaries"})
_PROVISIONERS: dict[str, Provisioner] = {}


def _is_set(value: Any) -> bool:
    return value is not None and value != []


def register_provisioner(kind: str) -> Callable[[type[Provisioner]], type[Provisioner]]:
    """Register a ``Provisioner`` as ``provision.kind: <kind>``."""

    def register(cls: type[Provisioner]) -> type[Provisioner]:
        cls.kind = kind
        _PROVISIONERS[kind] = cls()
        return cls

    return register


def get_provisioner(kind: str) -> Provisioner:
    if kind not in _PROVISIONERS:
        raise ValidationError(f"Unknown provision.kind {kind!r}. Available: {', '.join(sorted(_PROVISIONERS))}")
    return _PROVISIONERS[kind]


_PINNED_REQUIREMENT = re.compile(r"[\w.-]+(\[[^\]]*\])?\s*===?\s*[^\s*]+", re.ASCII)
# PEP 508 ``name[extras] @ location``. A bare ``git+https://...@rev`` has no name before the first ``@``.
_DIRECT_REFERENCE = re.compile(r"([A-Za-z0-9][\w.-]*\s*(?:\[[^\]]*\])?)\s*@\s*(\S.*)", re.ASCII)
# A URL may contain a semicolon; the one that starts a marker has whitespace beside it.
_MARKER_SEPARATOR = re.compile(r"\s+;\s*|;\s+")
_LOCAL_ARCHIVES = (".whl", ".tar.gz", ".zip")
_URL_DIGEST = re.compile(r"sha256=[0-9a-f]{64}", re.ASCII)


@dataclass(frozen=True)
class _Requirement:
    """One entry of ``provision.packages``.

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


@register_provisioner("uv")
class UvProvisioner(Provisioner):
    """A Python environment of its own: ``uv venv`` and ``uv pip install``."""

    reads = frozenset({"python", "packages", "index_url", "extra_index_url"})
    is_virtualenv = True

    def check_fields(self, spec: ProvisionConfig) -> None:
        if not spec.python:
            raise ValidationError("provision.python is required for kind: uv (e.g. '3.12')")
        if not spec.packages:
            raise ValidationError("provision.packages must list what kind: uv installs")
        for package in spec.packages:
            if not package.strip() or package.strip().startswith("-"):
                raise ValidationError(f"provision.packages takes requirements, not pip options: {package!r}")
            reject_credentials(package, where="provision.packages")
            requirement = _Requirement.from_text(package)
            if requirement.is_git:
                assert requirement.location is not None
                path = urlsplit(requirement.location.removeprefix("git+").partition("#")[0]).path
                rev = path.rpartition("@")[2] if "@" in path else ""
                validate_ref(rev, where=f"provision.packages[{package}]")
            local = requirement.local_path
            if local is None and (requirement.location or "").startswith("file:"):
                raise ValidationError(f"provision.packages: {package!r} names a file on another host")
            if local is not None and not local.name.endswith(_LOCAL_ARCHIVES):
                raise ValidationError(
                    f"provision.packages: {package!r} is a directory, whose contents the cache cannot pin; "
                    "build a wheel from it, or name a git commit"
                )
        for name, url in (("index_url", spec.index_url), ("extra_index_url", spec.extra_index_url)):
            if url is not None:
                reject_credentials(url, where=f"provision.{name}")

    def identity(self, spec: ProvisionConfig) -> dict[str, Any]:
        packages: list[str | dict[str, str]] = []
        for package in spec.packages:
            requirement = _Requirement.from_text(package)
            path = requirement.local_path
            if path is None:
                packages.append(requirement.installable())
                continue
            if not path.is_file():
                raise provision_failed(f"provision.packages: {path} is not a file")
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

    def build(self, spec: ProvisionConfig, identity: Mapping[str, Any], context: BuildContext) -> dict[str, Any]:
        if context.uv is None:
            raise provision_failed(
                f"provision.kind: uv needs uv on PATH, or its path in {UV_BIN_ENV}; see https://docs.astral.sh/uv/"
            )
        assert spec.python is not None
        # Relocatable: the environment is built beside its final place and renamed, and its
        # scripts must not name the directory they were written in.
        context.run([context.uv, "venv", "--relocatable", "--python", spec.python, str(context.prefix)])
        indexes = [
            *(("--default-index", spec.index_url) if spec.index_url else ()),
            *(("--extra-index-url", spec.extra_index_url) if spec.extra_index_url else ()),
        ]
        python = str(context.prefix / "bin" / "python")
        packages = [_Requirement.from_text(package).installable() for package in spec.packages]
        context.run([context.uv, "pip", "install", "--python", python, *indexes, "--", *packages])
        freeze = context.run([context.uv, "pip", "freeze", "--python", python])
        version = context.run([python, "-c", "import platform; print(platform.python_version())"])
        installed = [line for line in freeze.splitlines() if "==" in line or " @ " in line]
        return {"python": version.strip(), "packages": installed}

    def summary(self, spec: ProvisionConfig) -> str:
        return f"Python {spec.python}: {', '.join(spec.packages)}"

    def notes(self, spec: ProvisionConfig) -> list[str]:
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


@register_provisioner("release")
class ReleaseProvisioner(Provisioner):
    """Prebuilt archives, each checked against its SHA-256, laid out as ``bin/`` and ``lib/``."""

    reads = frozenset({"url", "sha256", "companions"})

    def check_fields(self, spec: ProvisionConfig) -> None:
        if not spec.url:
            raise ValidationError("provision.url is required for kind: release")
        check_archive(spec.url, spec.sha256, where="provision")

    @staticmethod
    def _archives(spec: ProvisionConfig) -> list[tuple[str, str]]:
        companions: list[ArchiveAsset] = spec.companions
        assert spec.url is not None and spec.sha256 is not None
        return [(spec.url, spec.sha256), *((asset.url, asset.sha256) for asset in companions)]

    def identity(self, spec: ProvisionConfig) -> dict[str, Any]:
        # The digests alone: the same bytes from a mirror are the same environment.
        return {"archives": [sha256 for _, sha256 in self._archives(spec)]}

    def build(self, spec: ProvisionConfig, identity: Mapping[str, Any], context: BuildContext) -> dict[str, Any]:
        archives = self._archives(spec)
        for index, (url, sha256) in enumerate(archives):
            archive = context.download(url, sha256)
            tree = context.work / f"tree-{index}"
            _extract(archive, tree)
            archive.unlink()
            _install_tree(tree, context.prefix)
        _link_libraries(context.prefix)
        return {"archives": [{"url": url, "sha256": sha256} for url, sha256 in archives]}

    def summary(self, spec: ProvisionConfig) -> str:
        return ", ".join(f"{url} (sha256 {sha256[:12]})" for url, sha256 in self._archives(spec))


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
            raise provision_failed(f"provision: {archive.name} is neither a tar (gz, bz2, xz) nor a zip archive")
    except (tarfile.TarError, zipfile.BadZipFile, OSError, EOFError) as exc:
        raise provision_failed(f"provision: extracting {archive.name} failed: {exc}") from exc


def _extract_zip(archive: Path, target: Path) -> None:
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            # ``extract`` would drop these parts of the name and write the file somewhere else in ``target``.
            name = PurePosixPath(member.filename)
            if name.is_absolute() or ".." in name.parts:
                raise provision_failed(f"provision: {archive.name} contains a path outside it ({member.filename})")
            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise provision_failed(f"provision: {archive.name} contains a symlink ({member.filename})")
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
                raise provision_failed(f"provision: {link} is a symlink out of the environment ({os.readlink(path)})")


def _merge(source: Path, target: Path) -> None:
    """Move ``source``'s contents into ``target``; a file an earlier archive installed is kept."""
    if target.is_symlink():
        raise provision_failed(
            f"provision: an archive has a directory {target.name}/ where an earlier one installed a symlink"
        )
    target.mkdir(parents=True, exist_ok=True)
    for entry in source.iterdir():
        destination = target / entry.name
        if entry.is_dir() and not entry.is_symlink() and destination.is_dir():
            _merge(entry, destination)
        elif os.path.lexists(destination):
            logger.warning("provision: two archives contain %s; keeping the first", destination.name)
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


@register_provisioner("source")
class SourceProvisioner(Provisioner):
    """A git checkout at a commit, patched and built by the recipe's own command."""

    reads = frozenset({"repo", "rev", "sha", "patches", "build_command"})
    relocatable = False

    def check_fields(self, spec: ProvisionConfig) -> None:
        if not spec.repo or not spec.repo.strip():
            raise ValidationError("provision.repo is required for kind: source")
        reject_credentials(spec.repo, where="provision.repo")
        validate_ref(spec.rev or "", where="provision")
        if spec.sha is not None and not is_commit_sha(spec.sha):
            raise ValidationError(f"provision.sha must be a commit SHA, got {spec.sha!r}")
        if not spec.build_command or not spec.build_command.strip():
            raise ValidationError("provision.build_command is required for kind: source; it installs into $SRT_PREFIX")

    def identity(self, spec: ProvisionConfig) -> dict[str, Any]:
        assert spec.repo is not None and spec.rev is not None
        try:
            commit = spec.sha or resolve_rev(spec.repo, spec.rev)
        except RuntimeError as exc:
            raise provision_failed(f"provision.rev: {exc}") from exc
        patches = []
        for patch in spec.patches:
            path = _local_path(patch)
            if not path.is_file():
                raise provision_failed(f"provision.patches: {path} is not a file")
            patches.append({"file": path.name, "sha256": _file_sha256(path)})
        return {"repo": spec.repo, "commit": commit, "patches": patches, "build_command": spec.build_command}

    def build(self, spec: ProvisionConfig, identity: Mapping[str, Any], context: BuildContext) -> dict[str, Any]:
        assert spec.repo is not None and spec.build_command is not None
        checkout = context.work / "source"
        commit = self._checkout(spec, identity["commit"], checkout, context)
        for patch in spec.patches:
            context.run(["git", "apply", "--", str(_local_path(patch))], cwd=checkout)
        context.prefix.mkdir(parents=True, exist_ok=True)
        environment = {"SRT_PREFIX": str(context.prefix)}
        context.run(["bash", "-euo", "pipefail", "-c", spec.build_command], cwd=checkout, env=environment)
        return {"repo": spec.repo, "rev": spec.rev, "commit": commit}

    @staticmethod
    def _checkout(spec: ProvisionConfig, commit: str, target: Path, context: BuildContext) -> str:
        from srtctl.core.config import git_clone_command_prefix

        assert spec.repo is not None and spec.rev is not None
        git, rev = git_clone_command_prefix(), spec.rev.strip()
        context.run([*git, "init", "--quiet", str(target)])
        context.run([*git, "remote", "add", "origin", spec.repo], cwd=target)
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

    def unpinned_reason(self, spec: ProvisionConfig) -> str | None:
        if spec.sha is not None or is_commit_sha(spec.rev or ""):
            return None
        return f"cached by the commit {spec.rev} resolves to when the job is submitted"

    def summary(self, spec: ProvisionConfig) -> str:
        pinned = f" ({spec.sha[:12]})" if spec.sha else ""
        patches = f" + {len(spec.patches)} patch(es)" if spec.patches else ""
        return f"{spec.repo} @ {spec.rev}{pinned}{patches}"


# ============================================================================
# The cache
# ============================================================================


def cache_root() -> Path:
    configured = os.environ.get(ENV_CACHE_DIR_ENV)
    return Path(configured).expanduser() if configured else Path.home() / ".cache" / "srtctl" / "envs"


def _platform_identity() -> dict[str, str]:
    """A cache shared by two machines must not hand one the other's binaries."""
    release = ""
    with contextlib.suppress(OSError):
        info = platform.freedesktop_os_release()
        release = f"{info.get('ID', '')}-{info.get('VERSION_ID', '')}"
    return {"system": platform.system(), "machine": platform.machine(), "release": release}


def spec_hash(kind: str, identity: Mapping[str, Any]) -> str:
    document = {"layout": _LAYOUT_VERSION, "kind": kind, "platform": _platform_identity(), **identity}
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
def _locked(root: Path, kind: str, key: str, *, build: bool = False) -> Generator[int]:
    """An open descriptor on a lock file of one environment: its users' lease, or its ``build`` lock.

    Closing it drops the lock, unless a build command that inherited it still runs.
    """
    path = _lock_path(root, kind, key, build=build)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        yield fd
    finally:
        os.close(fd)


def _lock_path(root: Path, kind: str, key: str, *, build: bool = False) -> Path:
    return root / _LOCKS_DIR / f"{kind}-{key}{'.build' if build else ''}"


def _try_flock(fd: int, operation: int) -> bool:
    try:
        fcntl.flock(fd, operation | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


@contextlib.contextmanager
def _claimed(root: Path, kind: str, key: str) -> Generator[bool]:
    """Whether nobody uses or builds the environment, which stays so inside the block when true."""
    with _locked(root, kind, key, build=True) as build, _locked(root, kind, key) as lease:
        yield _try_flock(build, fcntl.LOCK_EX) and _try_flock(lease, fcntl.LOCK_EX)


@dataclass
class ProvisionedEnv:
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


def _checked_binaries(spec: ProvisionConfig, prefix: Path) -> dict[str, str]:
    """``{command: SHA-256}`` of the environment's ``bin/``; raises when a declared command is missing."""
    found = {path.name: path for path in _executables(prefix)}
    missing = [name for name in spec.binaries if name not in found]
    if missing or not found:
        what = ", ".join(missing) or "any command"
        raise provision_failed(
            f"provision: the environment does not provide {what} in bin/ (it has: {', '.join(found) or 'nothing'})"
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
    spec: ProvisionConfig,
    provisioner: Provisioner,
    identity: Mapping[str, Any],
    prefix: Path,
    log: Path,
    build_lock: int,
) -> None:
    """Build ``prefix`` from nothing and mark it complete, or leave nothing behind. Needs the held build lock."""
    digest = spec_hash(spec.kind, identity)
    parent = prefix.parent
    parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    for leftover in parent.glob(f"{_STAGING_PREFIX}{digest[:_KEY_LENGTH]}-*"):
        remove_tree(leftover)
    remove_tree(prefix)
    if os.path.lexists(prefix):
        raise provision_failed(f"provision: cannot remove what is left of an earlier build in {prefix}")
    staging = Path(tempfile.mkdtemp(prefix=f"{_STAGING_PREFIX}{digest[:_KEY_LENGTH]}-", dir=parent))
    logger.info("provision: building %s environment %s (output: %s)", spec.kind, digest[:_KEY_LENGTH], log)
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
            "kind": spec.kind,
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
        (prefix / COMPLETE_FILENAME).touch()
    except BaseException:
        remove_tree(prefix)
        raise
    finally:
        remove_tree(staging)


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
            raise provision_failed(
                f"provision: {prefix} is damaged and another job is running from it, so it cannot be built again now"
            )
        time.sleep(0.05)
    (prefix / COMPLETE_FILENAME).unlink(missing_ok=True)
    fcntl.flock(lease, fcntl.LOCK_UN)


def provision(spec: ProvisionConfig, *, scratch: Path, log_dir: Path | None = None) -> ProvisionedEnv:
    """The environment ``spec`` describes: from the cache, or built now.

    ``scratch`` is the job's own directory, where a ``policy: ephemeral`` environment lives.
    """
    provisioner = get_provisioner(spec.kind)
    identity = provisioner.identity(spec)
    key = spec_hash(spec.kind, identity)[:_KEY_LENGTH]
    log = (log_dir or scratch) / f"provision_{spec.kind}_{key}.log"
    for note in provisioner.notes(spec):
        logger.warning("provision: %s", note)
    root = scratch / "envs" if spec.policy == "ephemeral" else cache_root()
    prefix = root / spec.kind / key
    with contextlib.ExitStack() as held:
        lease = held.enter_context(_locked(root, spec.kind, key))
        # Shared from here on. `env gc` can run between a build and this job's lease, so what was
        # built is looked up again.
        fcntl.flock(lease, fcntl.LOCK_SH)
        while (manifest := read_manifest(prefix)) is None or _damage(manifest, prefix, spec.binaries):
            fcntl.flock(lease, fcntl.LOCK_UN)
            with _locked(root, spec.kind, key, build=True) as build_lock:
                if not _try_flock(build_lock, fcntl.LOCK_EX):
                    logger.info(
                        "provision: waiting for another job that builds %s environment %s, or for what is left of an "
                        "interrupted build (`fuser -v %s` lists the processes)",
                        spec.kind,
                        key,
                        _lock_path(root, spec.kind, key, build=True),
                    )
                    fcntl.flock(build_lock, fcntl.LOCK_EX)
                manifest, damage = read_manifest(prefix), "no manifest"
                if manifest is not None and (damage := _damage(manifest, prefix, spec.binaries)):
                    logger.warning("provision: %s is damaged (%s); building it again", prefix, damage)
                    _condemn(prefix, lease)
                    manifest = None
                if manifest is None:
                    _build(spec, provisioner, identity, prefix, log, build_lock)
                    built = read_manifest(prefix)
                    # The build's scratch directory is gone now, and a command may only have linked to it.
                    if built is None or (damage := _damage(built, prefix, spec.binaries)):
                        (prefix / COMPLETE_FILENAME).unlink(missing_ok=True)
                        raise provision_failed(f"provision: the build left {prefix} incomplete: {damage}")
                fcntl.flock(lease, fcntl.LOCK_SH)
        # A cached environment may have been built by a recipe that declared fewer binaries.
        if missing := [name for name in spec.binaries if name not in manifest["binaries"]]:
            raise provision_failed(f"provision: {prefix} does not provide {', '.join(missing)} in bin/")
        manifest["last_used"] = _now()
        with contextlib.suppress(OSError):
            _write_manifest(prefix, manifest)
        logger.info("provision: using %s environment %s", spec.kind, prefix)
        return ProvisionedEnv(prefix, manifest, provisioner.is_virtualenv, held.pop_all())
    raise AssertionError("unreachable")  # ExitStack never swallows an exception here


# ============================================================================
# Inspection, for `srtctl env`, dry-run and the lockfile
# ============================================================================


@dataclass(frozen=True)
class CachedEnv:
    """One directory of the cache. ``manifest`` is None when its build never finished."""

    kind: str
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


def cached_envs() -> list[CachedEnv]:
    """Every environment in the cache, unfinished builds included.

    Only directories named by a cache key count: the root can be shared (``SRTCTL_ENV_CACHE_DIR``), where
    ``uv/tools`` is somebody else's.
    """
    root = cache_root()
    found = []
    for kind in sorted(_PROVISIONERS):
        directory = root / kind
        for prefix in sorted(directory.iterdir()) if directory.is_dir() else ():
            if _KEY_NAME.fullmatch(prefix.name) and prefix.is_dir() and not prefix.is_symlink():
                found.append(CachedEnv(kind, prefix.name, prefix, read_manifest(prefix)))
    return found


def _staging_directories(root: Path) -> list[tuple[str, CachedEnv]]:
    """``(key, directory)`` of every staging directory; the key's build lock tells whether it is live."""
    found = []
    for kind in sorted(_PROVISIONERS):
        for path in sorted((root / kind).glob(f"{_STAGING_PREFIX}*")):
            if (match := _STAGING_NAME.fullmatch(path.name)) and path.is_dir() and not path.is_symlink():
                found.append((match[1], CachedEnv(kind, path.name, path, None)))
    return found


@dataclass(frozen=True)
class GcResult:
    removed: list[tuple[CachedEnv, int]]  # with the bytes it took
    in_use: list[CachedEnv]


def collect_garbage(*, unused_before: datetime | None, dry_run: bool = False) -> GcResult:
    """Remove environments last used before ``unused_before`` (None: all of them), and unfinished builds.

    One a job holds or builds is kept whatever its age. What an interrupted build left in its staging
    directory is listed under that directory's name. ``dry_run`` reports the same and removes nothing.
    """
    root = cache_root()
    result = GcResult([], [])

    def recently_used(env: CachedEnv) -> bool:
        return unused_before is not None and env.last_used is not None and env.last_used >= unused_before

    # An environment before its staging directory: a `source` build leaves both.
    candidates = [(env.key, env) for env in cached_envs()] + _staging_directories(root)
    for key, env in candidates:
        if recently_used(env):
            continue
        with _claimed(root, env.kind, key) as claimed:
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


def expected_prefix(spec: ProvisionConfig) -> tuple[Path | None, str]:
    """Where ``spec`` would run from and whether it is built already, without network access."""
    if spec.policy == "ephemeral":
        return None, "built in the job's scratch directory, deleted with it"
    provisioner = get_provisioner(spec.kind)
    if reason := provisioner.unpinned_reason(spec):
        return None, reason
    try:
        key = spec_hash(spec.kind, provisioner.identity(spec))[:_KEY_LENGTH]
    except SrtFailure as exc:
        return None, exc.message
    prefix = cache_root() / spec.kind / key
    manifest = read_manifest(prefix)
    if manifest is None:
        return prefix, "not built yet; the job builds it"
    damage = _damage(manifest, prefix, spec.binaries)
    return prefix, f"cached but damaged: {damage}; the job builds it again" if damage else "cached"


def write_job_provision(log_dir: Path, manifests: Mapping[str, Mapping[str, Any]]) -> None:
    """Record which environments a job ran from (``server``, ``benchmark``) in its log directory."""
    (log_dir / JOB_PROVISION_FILENAME).write_text(json.dumps(manifests, indent=2) + "\n")


def load_job_provision(log_dir: Path) -> dict[str, Any] | None:
    """What ``write_job_provision`` recorded; None for a job without a ``provision:``."""
    try:
        recorded = json.loads((log_dir / JOB_PROVISION_FILENAME).read_text())
    except (OSError, ValueError):
        return None
    return recorded if isinstance(recorded, dict) and recorded else None
