# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One way to say "this code, from git": the ``source:`` shape.

Used by ``services[].source`` (build a sidecar before launching it) and
``dynamo.source`` (which Dynamo to install). A source names a repository and an
immutable ref. Because a ref like ``refs/pull/14000/head`` moves, ``srtctl apply``
resolves every non-SHA ``rev`` to a commit with ``git ls-remote`` and records it
as ``sha`` in the submitted ``config.yaml`` (see :func:`pin_source_revs`), so the
job builds exactly what the lockfile says and build caches key on the commit.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from typing import Any, ClassVar

from marshmallow import Schema, ValidationError
from marshmallow_dataclass import dataclass

logger = logging.getLogger(__name__)

# Branch names that move out from under a build. Tags, SHAs, and PR head refs are fine.
MOVING_REFS: frozenset[str] = frozenset({"main", "master", "HEAD"})

# The user part of an http(s) URL, and a password of any other (``ssh://git@host`` names no secret).
_URL_CREDENTIALS = re.compile(r"(https?://)[^/\s]*@|(://)[^/\s@:]*:[^/\s]*@")

# 4 is git's minimum abbreviation; recipes may pin abbreviated hashes like "abc123".
_SHA_RE = re.compile(r"^[0-9a-f]{4,40}$")


def reject_credentials(url: str, *, where: str) -> None:
    """A recipe is copied to the job's output and lockfile, so a token in a URL would be published."""
    if _URL_CREDENTIALS.search(url):
        raise ValidationError(f"{where} must not contain credentials; put them in ~/.netrc")


def redact_credentials(text: str) -> str:
    """``text`` with the credentials of every URL in it replaced, for logs and error messages."""
    return _URL_CREDENTIALS.sub(lambda match: f"{match[1] or match[2]}***@", text)


def is_commit_sha(rev: str) -> bool:
    """Whether ``rev`` already names a commit (4 to 40 hex chars, an abbreviated or full SHA)."""
    return bool(_SHA_RE.match(rev.strip()))


def validate_ref(rev: str, *, where: str) -> None:
    """Reject empty or moving refs; ``where`` labels the recipe path in the error."""
    if not rev.strip():
        raise ValidationError(f"{where}.rev must be a non-empty ref (commit SHA, tag, or refs/pull/<n>/head)")
    if rev.strip() in MOVING_REFS:
        raise ValidationError(
            f"{where}.rev must be an immutable ref (commit SHA, tag, or refs/pull/<n>/head), "
            f"not a moving branch name: {rev!r}"
        )


def resolve_rev(git: str, rev: str, *, timeout: float = 60.0) -> str:
    """Resolve ``rev`` in ``git`` to a commit SHA with ``git ls-remote``.

    A SHA is returned as-is. For a tag the peeled commit (``<ref>^{}``) is
    preferred over the tag object so annotated and lightweight tags resolve
    the same way. Raises ``RuntimeError`` when the ref does not exist or the
    remote cannot be reached; its message names no credentials of the URL.
    """
    rev = rev.strip()
    if is_commit_sha(rev):
        return rev
    patterns = [rev, f"refs/tags/{rev}", f"refs/heads/{rev}"] if not rev.startswith("refs/") else [rev]
    cmd = ["git", "-c", "http.version=HTTP/1.1", "ls-remote", git, *patterns, *(f"{p}^{{}}" for p in patterns)]
    git_env = {k: v for k, v in os.environ.items() if k in ("HOME", "USER", "SSH_AUTH_SOCK", "GIT_SSH_COMMAND")}
    git_env["GIT_TERMINAL_PROMPT"] = "0"
    git_env["PATH"] = os.environ.get("PATH", "/usr/bin:/bin:/usr/local/bin")
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=git_env,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        # Not chained: the exception carries the command line, credentials included.
        reason = f"timed out after {timeout:g}s" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
        raise RuntimeError(redact_credentials(f"git ls-remote {git} {rev} failed: {reason}")) from None
    if result.returncode != 0:
        message = f"git ls-remote {git} {rev} failed (exit {result.returncode}): {result.stderr.strip()}"
        raise RuntimeError(redact_credentials(message))
    found: dict[str, str] = {}
    for line in result.stdout.splitlines():
        sha, _, ref = line.partition("\t")
        if sha and ref:
            found[ref] = sha
    for pattern in patterns:
        for candidate in (f"{pattern}^{{}}", pattern):
            if candidate in found:
                return found[candidate]
    raise RuntimeError(redact_credentials(f"ref {rev!r} not found in {git}"))


@dataclass(frozen=True)
class SourceConfig:
    """A git repository at an immutable ref.

    Attributes:
        git: Repository URL to clone.
        rev: Immutable ref: a commit SHA, a tag, or ``refs/pull/<n>/head`` for
            an unmerged PR. Branch names are rejected because they move.
        path: Optional subdirectory of the clone to build and run from.
        sha: The commit ``rev`` resolved to. Filled in by ``srtctl apply`` at
            submit time; write it yourself only to pin an exact commit while
            keeping the human-readable ``rev`` beside it.
    """

    git: str
    rev: str
    path: str | None = None
    sha: str | None = None

    Schema: ClassVar[type[Schema]] = Schema

    def __post_init__(self) -> None:
        if not self.git.strip():
            raise ValidationError("source.git must be a non-empty repository URL")
        validate_ref(self.rev, where="source")
        if self.path is not None and not self.path.strip():
            raise ValidationError("source.path must not be blank when set")
        if self.sha is not None and not is_commit_sha(self.sha):
            raise ValidationError(f"source.sha must be a commit SHA, got {self.sha!r}")

    @property
    def checkout(self) -> str:
        """What to actually check out: the pinned commit when present, else the ref."""
        return self.sha or self.rev.strip()


@dataclass(frozen=True)
class DynamoSourceConfig:
    """Where Dynamo comes from. Exactly one of ``git``, ``pypi``, or ``wheel``.

    Attributes:
        git: Repository URL to build from (default upstream when ``rev`` is set
            without it). Builds ``ai-dynamo-runtime`` with maturin and installs
            ``ai-dynamo`` from the checkout; cached on ``/configs`` by commit.
        rev: Immutable ref in ``git``: commit SHA, tag, or ``refs/pull/<n>/head``.
        sha: The commit ``rev`` resolved to; filled in by ``srtctl apply``.
        patches: Cargo dependency replacements applied tree-wide before the
            build.
        router_plugin_crate: Rust crate of custom router plugins (worker-selection
            policies, request classifiers) to link into the Dynamo frontend built
            from ``git``. A path under srtctl's ``configs/`` directory, or an
            absolute path inside the container. The crate exposes
            ``pub fn register(&mut RouterPluginRegistry)``; select its policy types
            under ``frontend.router_policy_config.worker_selection``. The build cache is keyed by the
            crate's contents, so an edited crate is rebuilt on the next job.
        pypi: Release version from PyPI.
        wheel: Staged nightly ``ai-dynamo`` version.
    """

    DEFAULT_GIT: ClassVar[str] = "https://github.com/ai-dynamo/dynamo.git"

    git: str | None = None
    rev: str | None = None
    sha: str | None = None
    patches: list[str] | None = None
    router_plugin_crate: str | None = None
    pypi: str | None = None
    wheel: str | None = None

    Schema: ClassVar[type[Schema]] = Schema

    def __post_init__(self) -> None:
        if self.rev is not None and self.git is None:
            object.__setattr__(self, "git", self.DEFAULT_GIT)
        chosen = [name for name, on in (("git", self.git), ("pypi", self.pypi), ("wheel", self.wheel)) if on]
        if len(chosen) != 1:
            raise ValidationError(
                f"dynamo.source needs exactly one of git (with rev), pypi, or wheel; got {', '.join(chosen) or 'none'}"
            )
        if self.git is not None:
            if not self.git.strip():
                raise ValidationError("dynamo.source.git must be a non-empty repository URL")
            if self.rev is None:
                raise ValidationError("dynamo.source.git requires rev (commit SHA, tag, or refs/pull/<n>/head)")
            validate_ref(self.rev, where="dynamo.source")
        elif self.rev is not None or self.sha is not None or self.patches or self.router_plugin_crate is not None:
            raise ValidationError("dynamo.source.rev, sha, patches, and router_plugin_crate only apply to a git source")
        if self.router_plugin_crate is not None and not self.router_plugin_crate.strip():
            raise ValidationError("dynamo.source.router_plugin_crate must be a non-empty path")
        if self.sha is not None and not is_commit_sha(self.sha):
            raise ValidationError(f"dynamo.source.sha must be a commit SHA, got {self.sha!r}")
        for name in ("pypi", "wheel"):
            value = getattr(self, name)
            if value is not None and not value.strip():
                raise ValidationError(f"dynamo.source.{name} must be a non-empty version")
        if self.wheel is not None and (self.wheel.endswith(".whl") or "/" in self.wheel):
            raise ValidationError(
                "dynamo.source.wheel must be a package version like '1.2.0.dev20260426', not a filename"
            )

    @property
    def checkout(self) -> str | None:
        """Commit or ref to check out for a git source; None otherwise."""
        if self.git is None or self.rev is None:
            return None
        return self.sha or self.rev.strip()


# Recipe blocks whose ``rev`` is pinned at submit time -> the key holding their repository.
_PINNED_BLOCKS = {"source": "git", "provision": "repo"}


def pin_source_revs(document: Any, *, resolve=None, pin_provision: bool = True) -> list[str]:
    """Resolve every unpinned ``source.rev`` or ``provision.rev`` in a raw recipe document to a ``sha``, in place.

    Walks the whole document (plain, sweep, and override-format files alike),
    so it works on the comment-preserving ``ruamel`` tree before any reader
    sees it. A ``source`` mapping is any dict under the key ``source`` with
    ``git`` and ``rev`` and no ``sha``; a ``provision`` one names its repository ``repo``. ``pin_provision=False`` skips
    those, for a launcher that runs images and never builds them. A resolution failure is logged and left
    unpinned rather than blocking the submit; the install path then fetches
    the ref by name on the compute node.

    Raises ``ValidationError`` before running git when a ``provision`` repository has credentials in its
    URL: the document is not validated yet, and the schema would only reject it afterwards.

    Returns one human-readable note per pinned source.
    """
    resolve = resolve or resolve_rev
    notes: list[str] = []

    def walk(node: Any, path: tuple[Any, ...]) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                url_key = _PINNED_BLOCKS.get(key)
                if url_key and isinstance(value, dict) and value.get(url_key) and value.get("rev"):
                    if key == "provision":
                        if not pin_provision:
                            continue
                        reject_credentials(str(value[url_key]), where=".".join(map(str, (*path, key, url_key))))
                    if not value.get("sha"):
                        git, rev = str(value[url_key]), str(value["rev"])
                        dotted = ".".join(str(p) for p in (*path, key))
                        if is_commit_sha(rev):
                            continue
                        try:
                            sha = resolve(git, rev)
                        except RuntimeError as exc:
                            logger.warning(
                                "%s: could not pin rev %r (%s); the job will fetch the ref by name and "
                                "any build cache keys on the ref, not the commit",
                                dotted,
                                rev,
                                exc,
                            )
                            continue
                        value["sha"] = sha
                        notes.append(f"{dotted}: {rev} -> {sha}")
                    continue
                if isinstance(value, dict | list):
                    walk(value, (*path, key))
        elif isinstance(node, list):
            for index, item in enumerate(node):
                walk(item, (*path, index))

    walk(document, ())
    return notes


__all__ = [
    "MOVING_REFS",
    "DynamoSourceConfig",
    "SourceConfig",
    "is_commit_sha",
    "pin_source_revs",
    "redact_credentials",
    "reject_credentials",
    "resolve_rev",
    "validate_ref",
]
