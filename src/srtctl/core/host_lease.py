# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One ``launcher: host`` job at a time on a machine, and no leftover server on its ports.

Slurm gives a job its nodes and a container job at least has a name to find it by. On a bare
host two jobs would share GPUs and ports and both would report numbers. ``acquire_host_lease``
holds an ``flock`` for the life of the orchestrator process, so the kernel releases it however
that process ends; the JSON in the locked file only says who holds it. ``port_in_use`` finds what
the lease cannot: a server somebody started outside srtctl.

An exclusive job (the default) locks the host's file ``LOCK_EX``, and one that shares the machine
(``--shared-host``) locks it ``LOCK_SH``. Every job also holds a locked file of its own in the
``.jobs`` directory beside it: a line that describes the job, then one per process group it started
(``core/host_processes.py``) and one for each that ended. The file of a shared job names it to one that is
refused because of it, and makes the job visible when it started beside an exclusive one and could not
get the shared lock.

A job deletes its file when it releases the lease. One that is unlocked is therefore what a job left that
was killed, and an exclusive job is refused while process groups in it still run (``require_no_orphans``);
``srtctl host cleanup`` stops them. A file is only ever locked by the job that created it, so an unlocked one
stays unlocked.

The lease lives in the user's cache directory, so it covers one user's jobs.
"""

from __future__ import annotations

import errno
import fcntl
import json
import logging
import os
import re
import shlex
import socket
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from srtctl.contract.failures import FailureCode, SrtFailure
from srtctl.core.host_processes import (
    ProcessRecord,
    ProcessState,
    ProcessStatus,
    check_processes,
    stop_processes,
    utc_now,
)

logger = logging.getLogger(__name__)

LEASE_DIR_ENV = "SRTCTL_LEASE_DIR"
# Set by `srtctl apply --shared-host`; the job script and the orchestrator inherit it.
ALLOW_SHARED_ENV = "SRTCTL_SHARED_HOST"

HOST_BUSY = "HOST_BUSY"
HOST_LEASE_UNAVAILABLE = "HOST_LEASE_UNAVAILABLE"
HOST_ORPHANS = "HOST_ORPHANS"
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


def _jobs_dir() -> Path:
    """The files of this host's jobs, one locked file per job."""
    return lease_path().with_suffix(".jobs")


class HostLease:
    """The held locks. ``release`` is idempotent; the kernel releases them if the process dies first.

    ``job_file`` is the descriptor of this job's own file and ``path`` that file, ``host_lock`` the descriptor
    of the host's file. A shared job may have neither.
    """

    def __init__(
        self,
        job_file: int | None = None,
        path: Path | None = None,
        host_lock: int | None = None,
        *,
        exclusive: bool = False,
    ) -> None:
        self._job_file = job_file
        self._path = path
        self._host_lock = host_lock
        self._exclusive = exclusive
        # Reentrant for a signal handler that stops the job's processes on the same thread.
        self._writing = threading.RLock()

    def add_process(self, record: ProcessRecord) -> None:
        """Note a process group the job started, for ``srtctl host`` to find if the job is killed."""
        self._append(record.to_json())

    def remove_process(self, record: ProcessRecord) -> None:
        """Note that the group has ended. Its ID means nothing from now on."""
        self._append({_ENDED: record.pgid})

    def _append(self, line: Mapping[str, Any]) -> None:
        with self._writing:
            if self._job_file is None:
                return
            try:
                os.write(self._job_file, json.dumps(line).encode() + b"\n")
            except OSError as exc:
                logger.warning("Cannot note a process in %s, so a crash would leave it unnoticed: %s", self._path, exc)

    def release(self) -> None:
        with self._writing:
            job_file, self._job_file = self._job_file, None
            host_lock, self._host_lock = self._host_lock, None
            if job_file is not None:
                with suppress(OSError):
                    if self._path is not None:
                        self._path.unlink(missing_ok=True)
                os.close(job_file)
            if host_lock is not None:
                # The host's file is never unlinked: a second job could then lock a new file of the same
                # name while a third still waits on this one.
                if self._exclusive:
                    with suppress(OSError):
                        os.ftruncate(host_lock, 0)
                os.close(host_lock)


# The key of the line that says a process group has ended.
_ENDED = "ended"


def _read_lines(fd: int) -> list[dict[str, Any]]:
    """The JSON objects in an open file, one per line; a line that is damaged is left out."""
    with open(fd, "rb", closefd=False) as file:
        file.seek(0)
        content = file.read()
    lines = []
    for line in content.splitlines():
        with suppress(ValueError):
            if isinstance(data := json.loads(line), dict):
                lines.append(data)
    return lines


def _read_holder(fd: int) -> dict[str, Any]:
    return next(iter(_read_lines(fd)), {})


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
        "or pass --shared-host (host_exclusive: false in srtslurm.yaml) if they use different GPUs and ports",
        subcode=HOST_BUSY,
    )


def _cleanup_command(job: HostJob) -> str:
    return f"srtctl host cleanup --job-id {shlex.quote(job.job_id)}" if job.job_id else "srtctl host cleanup"


def _orphaned(jobs: Sequence[tuple[HostJob, Sequence[ProcessStatus]]]) -> SrtFailure:
    """The failure for a job refused because of what killed jobs left running."""
    left = "; ".join(
        f"job {job.job_id} was killed and left {', '.join(status.record.describe() for status in statuses)}"
        for job, statuses in jobs
    )
    commands = " and ".join(dict.fromkeys(f"`{_cleanup_command(job)}`" for job, _ in jobs))
    return SrtFailure(
        FailureCode.PREFLIGHT_FAILED,
        f"processes of an earlier job still run on {socket.gethostname()}: {left}. They can hold GPU memory and ports. "
        f"Stop them with {commands}; `srtctl host cleanup --dry-run` lists what that would stop",
        subcode=HOST_ORPHANS,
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

    An ``exclusive`` one raises ``SrtFailure`` naming the job when any other holds a lease, or was killed and left
    processes running. A shared one is never refused, sharing being what the user asked for, but keeps exclusive
    jobs from starting beside it.
    """
    metadata = {
        "job_id": job_id,
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "started_at": utc_now(),
        "recipe_name": recipe_name,
        "gpus": list(gpus),
    }
    return _acquire_exclusive(metadata) if exclusive else _acquire_shared(metadata)


def _create_job_file(metadata: Mapping[str, Any], *, exclusive: bool) -> tuple[int, Path]:
    """This job's own file, locked; it stays locked until the descriptor is closed."""
    directory = _jobs_dir()
    directory.mkdir(parents=True, exist_ok=True)
    # Locked and written before it gets the name that a scan looks at.
    fd, staged = tempfile.mkstemp(dir=directory, prefix=".")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.write(fd, json.dumps({**metadata, "exclusive": exclusive}).encode() + b"\n")
        path = directory / f"{Path(staged).name.lstrip('.')}.jsonl"
        os.rename(staged, path)
    except BaseException:
        Path(staged).unlink(missing_ok=True)
        os.close(fd)
        raise
    return fd, path


def _acquire_exclusive(metadata: Mapping[str, Any]) -> HostLease:
    """What an earlier holder left in the host's file means nothing once the lock is free, and is overwritten."""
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
        require_no_orphans()
        os.ftruncate(fd, 0)
        os.pwrite(fd, json.dumps(metadata).encode() + b"\n", 0)
        job_file, job_path = _create_job_file(metadata, exclusive=True)
    except OSError as exc:  # a filesystem without locks, or a full one
        os.close(fd)
        raise _unavailable(path, exc) from exc
    except BaseException:
        os.close(fd)
        raise
    logger.info("Holding the lease on this host: %s", path)
    return HostLease(job_file, job_path, fd, exclusive=True)


def _acquire_shared(metadata: Mapping[str, Any]) -> HostLease:
    own: int | None = None
    lock: int | None = None
    try:
        own, path = _create_job_file(metadata, exclusive=False)
        lock = _open_host_file()
        if not _try_flock(lock, fcntl.LOCK_SH):
            logger.warning("Sharing this machine with %s, which was started to have it alone", _holder_of(lock))
            os.close(lock)
            lock = None
    except OSError as exc:
        # The user asked for no exclusivity, so a missing lease is no reason not to run.
        logger.warning(
            "Cannot record this job in %s, so exclusive jobs will not see it and `srtctl host cleanup` cannot find "
            "what it leaves if it is killed: %s",
            _jobs_dir(),
            exc,
        )
        for fd in (own, lock):
            if fd is not None:
                os.close(fd)
        return HostLease()
    logger.info("Holding a shared lease on this host: %s", path)
    try:
        require_no_orphans()
    except SrtFailure as failure:
        logger.warning("Sharing this machine: %s", failure.message)
    return HostLease(own, path, lock)


def _holder_of(fd: int) -> str:
    return _describe(_read_holder(fd))


def _is_held(fd: int) -> bool:
    """Whether a job holds the lock of an open file. The probe is shared, so two never see each other."""
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    return False


@dataclass(frozen=True)
class HostJob:
    """A job's file. A job that is not ``active`` was killed before it could delete it."""

    path: Path
    active: bool
    metadata: Mapping[str, Any]
    # The process groups it started that it did not see end.
    processes: tuple[ProcessRecord, ...]

    @property
    def job_id(self) -> str:
        return str(self.metadata.get("job_id") or "")


def _tracked_processes(lines: Sequence[Mapping[str, Any]]) -> tuple[ProcessRecord, ...]:
    tracked: dict[int, ProcessRecord] = {}
    for line in lines:
        if _ENDED in line:
            tracked = {pgid: record for pgid, record in tracked.items() if pgid != line[_ENDED]}
        elif (record := ProcessRecord.from_json(line)) is not None:
            tracked[record.pgid] = record
    return tuple(tracked.values())


def host_jobs() -> list[HostJob]:
    """The jobs of this host that run or were killed, oldest first."""
    jobs = []
    for path in _jobs_dir().glob("*.jsonl"):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        except FileNotFoundError:
            continue  # released since the listing
        try:
            active = _is_held(fd)
            if os.fstat(fd).st_nlink == 0:
                continue  # released since it was opened
            metadata, *lines = _read_lines(fd) or [{}]
        finally:
            os.close(fd)
        jobs.append(HostJob(path, active, metadata, _tracked_processes(lines)))
    return sorted(jobs, key=lambda job: (str(job.metadata.get("started_at") or ""), job.job_id, job.path.name))


def require_no_orphans() -> None:
    """Raise ``SrtFailure`` naming the process groups that killed jobs left running on this host.

    Files of killed jobs that left nothing are removed on the way. A group that cannot be told from an unrelated
    one is only warned about: it may have nothing to do with srtctl.
    """
    orphaned = []
    for job in host_jobs():
        if job.active:
            continue
        statuses = check_processes(job.processes)
        if all(status.state is ProcessState.DEAD for status in statuses):
            job.path.unlink(missing_ok=True)
        if alive := [status for status in statuses if status.state is ProcessState.ALIVE]:
            orphaned.append((job, alive))
        for status in statuses:
            if status.state is ProcessState.UNVERIFIABLE:
                logger.warning(
                    "Job %s was killed, and %s may still be running: %s. See `srtctl host status`",
                    job.job_id,
                    status.record.describe(),
                    status.detail,
                )
    if orphaned:
        raise _orphaned(orphaned)


def clean_up_job(job: HostJob, *, grace: float) -> list[ProcessStatus]:
    """Stop what a killed job left running, and delete its file once nothing in it runs any more.

    Returns what became of each of its process groups. The file stays while a group survived or cannot be verified.
    """
    if job.active:
        raise ValueError(f"job {job.job_id} is running")
    statuses = stop_processes(job.processes, grace=grace)
    if all(status.state is ProcessState.DEAD for status in statuses):
        job.path.unlink(missing_ok=True)
    return statuses


def _first_shared_holder() -> dict[str, Any] | None:
    """A running job that shares this host. An exclusive one is found by its lock on the host's file."""
    for job in host_jobs():
        if job.active and not job.metadata.get("exclusive"):
            return dict(job.metadata)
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
