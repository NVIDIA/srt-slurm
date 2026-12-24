# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unpack a job's files that arrive as a tar stream from an SSH target.

The target is another machine, so the names in its archive are input: nothing may be written outside the
job's directory, and nothing at all when the transfer is refused or cut off.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import tarfile
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import IO

from srtctl.runtime_scripts.ssh_job import is_safe_member


class UnsafeArchiveError(ValueError):
    """An archive entry, or a link already in the destination, would write outside the job's directory."""


def _receive(stream: IO[bytes], staging: Path) -> list[Path]:
    names = []
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            if not is_safe_member(member):
                raise UnsafeArchiveError(
                    f"refused archive entry {member.name!r}: not a file inside the job's directory"
                )
            source = archive.extractfile(member)
            assert source is not None  # a regular file
            name = Path(member.name)
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as target:
                shutil.copyfileobj(source, target)
            os.utime(path, (member.mtime, member.mtime))
            names.append(name)
    return names


def _merge(names: list[Path], staging: Path, destination: Path) -> None:
    """Move the received files into ``destination``; other files there, such as your own notes, stay."""
    for name in names:
        for parent in [destination, *(destination / p for p in reversed(name.parents[:-1]))]:
            if parent.is_symlink():
                raise UnsafeArchiveError(f"{parent} is a link; pull into another --output")
            if parent.exists() and not parent.is_dir():
                raise UnsafeArchiveError(f"{parent} is a file here and a directory on the target")
        if (destination / name).is_dir():
            raise UnsafeArchiveError(f"{destination / name} is a directory here and a file on the target")
    # As private as on the target: the recipe and the settings that ran it are in there.
    destination.mkdir(mode=0o700, exist_ok=True)
    for name in names:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging / name, target)


def receive_job(stream: IO[bytes], destination: Path, confirm: Callable[[], None]) -> list[Path]:
    """Unpack ``stream`` into ``destination``; return the names written.

    ``confirm`` runs once the stream has ended and raises when the sender failed; only after it do the
    files appear.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        names = _receive(stream, staging)
        with contextlib.suppress(OSError):
            stream.read()  # the padding after the archive, so that the sender can end
        confirm()
        _merge(names, staging, destination)
        return names
    finally:
        shutil.rmtree(staging, ignore_errors=True)
