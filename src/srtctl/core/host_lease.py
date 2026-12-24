# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One ``launcher: host`` job at a time on a machine, and no leftover server on its ports.

Slurm gives a job its nodes and a container job at least has a name to find it by. On a bare
host two jobs would share GPUs and ports and both would report numbers. ``acquire_host_lease``
holds an ``flock`` for the life of the orchestrator process, so the kernel releases it however
that process ends; the JSON in the locked file only says who holds it. ``port_in_use`` finds what
the lease cannot: a server somebody started outside srtctl.

An exclusive job (the default) locks the host's file ``LOCK_EX``. A job that shares the machine
(``--allow-shared-host``) locks it ``LOCK_SH`` and also holds a locked file of its own in the
``.shared`` directory beside it. That file names the job to one that is refused because of it, and makes
the job visible when it started beside an exclusive one and could not get the shared lock.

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
import tempfile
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


def lease_path() -> Path:
    """This host's lease file; the name keeps machines that share a home directory apart."""
    name = re.sub(r"[^\w.-]", "_", socket.gethostname())
    return lease_dir() / f"{name}.lock"


def _shared_dir() -> Path:
    """The files of the jobs that share this host, one locked file per job."""
    return lease_path().with_suffix(".shared")


class HostLease:
    """The held locks. ``release`` is idempotent; the kernel releases them if the process dies first.

    ``record`` is the descriptor of the file that describes this job, ``record_path`` the file itself when it
    is this job's own (a shared lease), and ``shared_lock`` the host file's descriptor of such a lease.
    """

    def __init__(self, record: int | None, *, record_path: Path | None = None, shared_lock: int | None = None) -> None:
        self._record = record
        self._record_path = record_path
        self._shared_lock = shared_lock

    def release(self) -> None:
        record, self._record = self._record, None
        shared_lock, self._shared_lock = self._shared_lock, None
        if record is not None:
            # The host's file is never unlinked: a second job could then lock a new file of the same
            # name while a third still waits on this one.
            with suppress(OSError):
                if self._record_path is not None:
                    self._record_path.unlink(missing_ok=True)
                else:
                    os.ftruncate(record, 0)
            os.close(record)
        if shared_lock is not None:
            os.close(shared_lock)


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


def _open_host_file() -> int:
    path = lease_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)


def _try_flock(fd: int, operation: int) -> bool:
    """Take the lock, waiting out a probe but not a job."""
    for attempt in range(_ATTEMPTS):
        try:
            fcntl.flock(fd, operation | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if attempt < _ATTEMPTS - 1:
                time.sleep(_RETRY_SECONDS)
    return False


def acquire_host_lease(*, job_id: str, recipe_name: str, gpus: Sequence[int], exclusive: bool = True) -> HostLease:
    """Take this host's lease for a job.

    An ``exclusive`` one raises ``SrtFailure`` naming the job when any other holds a lease. A shared one is
    never refused, sharing being what the user asked for, but keeps exclusive jobs from starting beside it.
    """
    metadata = {
        "job_id": job_id,
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "recipe_name": recipe_name,
        "gpus": list(gpus),
    }
    record = json.dumps(metadata, indent=2).encode()
    return _acquire_exclusive(record) if exclusive else _acquire_shared(record)


def _acquire_exclusive(record: bytes) -> HostLease:
    """What an earlier holder left in the file means nothing once the lock is free, and is overwritten."""
    path = lease_path()
    try:
        fd = _open_host_file()
    except OSError as exc:
        raise _unavailable(path, exc) from exc
    try:
        if not _try_flock(fd, fcntl.LOCK_EX):
            raise host_busy(_first_shared_holder() or _read_holder(fd))
        # After taking the lock: a shared job writes its file before it tries the lock, so of two that
        # start together at least one sees the other.
        if (holder := _first_shared_holder()) is not None:
            raise host_busy(holder)
        os.ftruncate(fd, 0)
        os.pwrite(fd, record, 0)
    except OSError as exc:  # a filesystem without locks, or a full one
        os.close(fd)
        raise _unavailable(path, exc) from exc
    except BaseException:
        os.close(fd)
        raise
    logger.info("Holding the lease on this host: %s", path)
    return HostLease(fd)


def _acquire_shared(record: bytes) -> HostLease:
    directory = _shared_dir()
    own: int | None = None
    lock: int | None = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        # Locked and written before it gets the name that a scan looks at.
        own, staged = tempfile.mkstemp(dir=directory, prefix=".")
        fcntl.flock(own, fcntl.LOCK_EX)
        os.pwrite(own, record, 0)
        path = directory / f"{Path(staged).name.lstrip('.')}.json"
        os.rename(staged, path)
        lock = _open_host_file()
        if not _try_flock(lock, fcntl.LOCK_SH):
            logger.warning("Sharing this machine with %s, which was started to have it alone", _holder_of(lock))
            os.close(lock)
            lock = None
    except OSError as exc:
        # The user asked for no exclusivity, so a missing lease is no reason not to run.
        logger.warning("Cannot record this job in %s, so exclusive jobs will not see it: %s", directory, exc)
        for fd in (own, lock):
            if fd is not None:
                os.close(fd)
        return HostLease(None)
    logger.info("Holding a shared lease on this host: %s", path)
    return HostLease(own, record_path=path, shared_lock=lock)


def _holder_of(fd: int) -> str:
    return _describe(_read_holder(fd))


def _is_held(fd: int) -> bool:
    """Whether a job holds the lock of an open file. The probe is shared, so two never see each other."""
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    return False


def _first_shared_holder() -> dict[str, Any] | None:
    """A running job that shares this host; the files of jobs that were killed are removed on the way."""
    for path in sorted(_shared_dir().glob("*.json")):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        except FileNotFoundError:
            continue  # released since the listing
        try:
            if _is_held(fd):
                return _read_holder(fd)
            path.unlink(missing_ok=True)
        finally:
            os.close(fd)
    return None


def host_lease_holder() -> dict[str, Any] | None:
    """A job that keeps an exclusive one from starting on this host right now; None when there is none."""
    try:
        fd = os.open(lease_path(), os.O_RDONLY | os.O_CLOEXEC)
    except FileNotFoundError:
        return _first_shared_holder()
    try:
        if _is_held(fd):
            return _read_holder(fd)
    finally:
        os.close(fd)
    return _first_shared_holder()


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
