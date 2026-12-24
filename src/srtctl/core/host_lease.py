# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One ``launcher: host`` job at a time on a machine, and no leftover server on its ports.

Slurm gives a job its nodes and a container job at least has a name to find it by. On a bare
host two jobs would share GPUs and ports and both would report numbers. ``acquire_host_lease``
holds an ``flock`` for the life of the orchestrator process, so the kernel releases it however
that process ends; the JSON beside the lock only says who holds it. ``port_in_use`` finds what
the lease cannot: a server somebody started outside srtctl.

The lease file lives in the user's cache directory, so it covers one user's jobs.
"""

from __future__ import annotations

import errno
import fcntl
import json
import logging
import os
import re
import socket
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from srtctl.contract.failures import FailureCode, SrtFailure

logger = logging.getLogger(__name__)

LEASE_DIR_ENV = "SRTCTL_LEASE_DIR"
# Set by `srtctl apply --allow-shared-host`; the job script and the orchestrator inherit it.
ALLOW_SHARED_ENV = "SRTCTL_ALLOW_SHARED_HOST"

HOST_BUSY = "HOST_BUSY"
HOST_LEASE_UNAVAILABLE = "HOST_LEASE_UNAVAILABLE"
PORT_IN_USE = "PORT_IN_USE"

# A probe (``host_lease_holder``) holds the lock for an instant; a job starting then must not be refused.
_ATTEMPTS = 5
_RETRY_SECONDS = 0.1


def lease_dir() -> Path:
    configured = os.environ.get(LEASE_DIR_ENV)
    return Path(configured).expanduser() if configured else Path.home() / ".cache" / "srtctl" / "leases"


def lease_path(hostname: str | None = None) -> Path:
    """This host's lease file; the name keeps machines that share a home directory apart."""
    name = re.sub(r"[^\w.-]", "_", hostname or socket.gethostname())
    return lease_dir() / f"{name}.lock"


class HostLease:
    """The held lock. ``release`` is idempotent; the kernel releases it if the process dies first."""

    def __init__(self, path: Path, fd: int) -> None:
        self.path = path
        self._fd: int | None = fd

    def release(self) -> None:
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        # Never unlinked: a second job could then lock a new file of the same name while a third
        # still waits on this one.
        with suppress(OSError):
            os.ftruncate(fd, 0)
        os.close(fd)


def _read_holder(fd: int) -> dict[str, Any]:
    try:
        holder = json.loads(os.pread(fd, 65536, 0) or b"{}")
    except ValueError:
        return {}
    return holder if isinstance(holder, dict) else {}


def _describe(holder: Mapping[str, Any]) -> str:
    if not holder.get("job_id"):
        return "another job (it has not recorded its ID yet)"
    text = f"job {holder['job_id']} (pid {holder.get('pid')}"
    if holder.get("recipe_name"):
        text += f", recipe {holder['recipe_name']}"
    if holder.get("started_at"):
        text += f", since {holder['started_at']}"
    return text + ")"


def host_busy(holder: Mapping[str, Any]) -> SrtFailure:
    """The failure for a job refused because ``holder`` runs on this machine."""
    return SrtFailure(
        FailureCode.PREFLIGHT_FAILED,
        f"{_describe(holder)} is already running on {holder.get('hostname') or socket.gethostname()}. "
        "Two jobs on one machine share its GPUs and ports, so neither result would be valid. Wait for it or stop it, "
        "or pass --allow-shared-host (host_exclusive: false in srtslurm.yaml) if they use different GPUs and ports",
        subcode=HOST_BUSY,
    )


def _unavailable(path: Path, exc: OSError) -> SrtFailure:
    return SrtFailure(
        FailureCode.PREFLIGHT_FAILED,
        f"cannot take the host lease {path}: {exc}. Set {LEASE_DIR_ENV} to a writable local directory, or "
        "host_exclusive: false in srtslurm.yaml",
        subcode=HOST_LEASE_UNAVAILABLE,
    )


def acquire_host_lease(*, job_id: str, recipe_name: str, gpus: Sequence[int]) -> HostLease:
    """Take this host's lease, or raise ``SrtFailure`` naming the job that holds it.

    What an earlier holder left in the file means nothing once the lock is free, and is overwritten.
    """
    path = lease_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    except OSError as exc:
        raise _unavailable(path, exc) from exc
    try:
        for attempt in range(_ATTEMPTS):
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if attempt == _ATTEMPTS - 1:
                    raise host_busy(_read_holder(fd)) from None
                time.sleep(_RETRY_SECONDS)
        metadata = {
            "job_id": job_id,
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "recipe_name": recipe_name,
            "gpus": list(gpus),
        }
        os.ftruncate(fd, 0)
        os.pwrite(fd, json.dumps(metadata, indent=2).encode(), 0)
    except OSError as exc:  # a filesystem without locks, or a full one
        os.close(fd)
        raise _unavailable(path, exc) from exc
    except BaseException:
        os.close(fd)
        raise
    logger.info("Holding the lease on this host: %s", path)
    return HostLease(path, fd)


def host_lease_holder() -> dict[str, Any] | None:
    """Who holds this host's lease right now; None when it is free."""
    path = lease_path()
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return None
    except BlockingIOError:
        return _read_holder(fd)
    finally:
        os.close(fd)


def port_in_use(port: int) -> bool:
    """Whether something on this machine already listens on TCP ``port``.

    Binding finds a listener on any IPv4 address, and ``SO_REUSEADDR`` keeps a connection in
    TIME_WAIT from counting as one. BSD and macOS let a wildcard and a loopback bind coexist, so
    both are tried. Connecting finds an IPv6-only listener and one on a port this user may not bind.
    """
    for address in ("0.0.0.0", "127.0.0.1"):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((address, port))
            except OSError as exc:
                if exc.errno == errno.EADDRINUSE:
                    return True
    for family, address in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.5)
                # A connect to a free ephemeral port can, very rarely, reach itself.
                if probe.connect_ex((address, port)) == 0 and probe.getsockname() != probe.getpeername():
                    return True
        except OSError:
            continue  # no IPv6 here
    return False


def ports_in_use(ports: Mapping[int, str]) -> dict[int, str]:
    """The entries of ``ports`` (port -> what the job uses it for) something already listens on."""
    return {port: owner for port, owner in sorted(ports.items()) if port_in_use(port)}


def require_free_ports(ports: Mapping[int, str]) -> None:
    """Raise ``SrtFailure`` naming every port of ``ports`` that is taken."""
    held = ports_in_use(ports)
    if not held:
        return
    what = "; ".join(f"port {port} ({owner})" for port, owner in held.items())
    first = next(iter(held))
    raise SrtFailure(
        FailureCode.PREFLIGHT_FAILED,
        f"already in use on this machine: {what}. The job would measure that server, or fail to start its own. "
        f"Find it with `lsof -nP -iTCP:{first} -sTCP:LISTEN` and stop it",
        subcode=PORT_IN_USE,
    )
