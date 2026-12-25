# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The process groups of ``launcher: host`` jobs: how one is recorded, recognized later and stopped.

An orchestrator that is SIGKILLed, by the kernel's out-of-memory killer for one, stops nothing it
started. Its inference servers go on holding GPU or unified memory and ports. Each job therefore
writes a ``ProcessRecord`` per process group to its lease file (``core/host_lease.py``), and
``check_processes`` tells from the records, in another process and possibly days later, what is left.

A process ID alone proves nothing by then, since the kernel hands it out again. A group counts as the
job's only when its systemd scope, whose name is unique, is active, or when its leader still runs
and started when the record says. Anything else that is alive is ``UNVERIFIABLE`` and is never signalled.
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# ``ps`` prints whole seconds, and on Linux derives them from the uptime, so two calls can differ by one.
_START_TOLERANCE = timedelta(seconds=5)
_PS_TIMEOUT_SECONDS = 15
_SYSTEMCTL_TIMEOUT_SECONDS = 15
_POLL_SECONDS = 0.2
# How long SIGKILL may take: freeing tens of GB of memory is not instant.
_KILL_WAIT_SECONDS = 10.0


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime(_TIME_FORMAT)


def killpg(pgid: int, sig: signal.Signals) -> None:
    """Signal a process group; one that is already gone is not an error."""
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass
    except PermissionError as exc:
        # macOS also answers this for a group of which only zombies are left.
        logger.warning("killpg %s %d failed: %s", sig.name, pgid, exc)


# -- systemd scopes ----------------------------------------------------------


def _systemctl(*args: str) -> subprocess.CompletedProcess[str] | None:
    """``systemctl --user``; None, with a warning, when it cannot be asked."""
    try:
        return subprocess.run(
            ["systemctl", "--user", *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_SYSTEMCTL_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("systemctl --user %s failed: %s", " ".join(args), exc)
        return None


def scope_is_active(unit: str) -> bool | None:
    """Whether ``unit`` still has processes; None when systemd cannot be asked.

    ``show`` rather than ``is-active``: it reports a unit systemd already collected as inactive with
    exit code 0, so that is told apart from a manager that does not answer.
    """
    shown = _systemctl("show", "--property=ActiveState", "--value", unit)
    if shown is None or shown.returncode != 0 or not (state := shown.stdout.strip()):
        return None
    return state not in ("inactive", "failed")


def stop_scope(unit: str) -> None:
    """End every process of ``unit``, sessions of their own included. One that is already gone is not an error."""
    # SIGKILL first: `stop` alone would send SIGTERM and wait up to 90 s. The step's own process had its SIGTERM.
    for action in (["kill", "--signal=KILL"], ["stop"]):
        result = _systemctl(*action, unit)
        if result is None or result.returncode == 0:
            continue
        if scope_is_active(unit) is False:
            return
        logger.warning(
            "systemctl --user %s %s exited %d, so processes of that step may still be running: %s",
            action[0],
            unit,
            result.returncode,
            result.stderr.strip(),
        )


# -- the process table -------------------------------------------------------


@dataclass(frozen=True)
class _Member:
    """One process of a group."""

    pid: int
    started: datetime
    zombie: bool

    def is_same(self, other: _Member) -> bool:
        return self.pid == other.pid and abs(self.started - other.started) <= _START_TOLERANCE


def _ps(*args: str) -> str | None:
    """The output of ``ps`` with start times in UTC and English; None when it cannot be asked."""
    try:
        result = subprocess.run(
            ["ps", *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            env={**os.environ, "LC_ALL": "C", "TZ": "UTC0"},
            timeout=_PS_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("ps failed: %s", exc)
        return None
    return result.stdout if result.returncode == 0 else None


def _parse_started(words: Sequence[str]) -> datetime | None:
    """``ps -o lstart=``, such as ``Thu Dec 24 09:05:00 2026``."""
    try:
        return datetime.strptime(" ".join(words), "%a %b %d %H:%M:%S %Y").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def process_start_time(pid: int) -> str | None:
    """When ``pid`` started, in UTC; None when it is gone or this ``ps`` cannot tell (BusyBox)."""
    started = _parse_started((_ps("-o", "lstart=", "-p", str(pid)) or "").split())
    return started.strftime(_TIME_FORMAT) if started else None


def _process_groups() -> dict[int, list[_Member]] | None:
    """Every process on this machine by group ID; None when ``ps`` cannot tell."""
    groups: dict[int, list[_Member]] = {}
    # One -o per column: BSD's ps takes everything after the first `=` of a list as a header.
    for line in (_ps("-A", "-o", "pid=", "-o", "pgid=", "-o", "stat=", "-o", "lstart=") or "").splitlines():
        words = line.split()
        if len(words) < 4 or not (words[0].isdigit() and words[1].isdigit()):
            continue
        if (started := _parse_started(words[3:])) is not None:
            member = _Member(pid=int(words[0]), started=started, zombie=words[2].startswith("Z"))
            groups.setdefault(int(words[1]), []).append(member)
    return groups or None


# -- records -----------------------------------------------------------------


@dataclass(frozen=True)
class ProcessRecord:
    """One process group a host job started.

    Attributes:
        job_id: The job.
        step_name: The launch's step name.
        pgid: The process group; its leader is the process the job started, so ``pid`` is the same number.
        pid: The leader.
        start_time_utc: When the leader started according to ``ps``; None when it could not be read.
        systemd_unit: The transient scope the group runs in; None without a systemd user manager.
        created_at: When this was recorded.
    """

    job_id: str
    step_name: str
    pgid: int
    pid: int
    start_time_utc: str | None
    systemd_unit: str | None
    created_at: str

    @classmethod
    def from_process(cls, pid: int, *, job_id: str, step_name: str, systemd_unit: str | None) -> ProcessRecord:
        """The record of a process just started as the leader of a group of its own."""
        return cls(
            job_id=job_id,
            step_name=step_name,
            pgid=pid,
            pid=pid,
            start_time_utc=process_start_time(pid),
            systemd_unit=systemd_unit,
            created_at=utc_now(),
        )

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ProcessRecord | None:
        """The record in one line of a lease file; None for one that is damaged."""
        pgid, pid, started, unit = (data.get(name) for name in ("pgid", "pid", "start_time_utc", "systemd_unit"))
        # killpg(1) signals every process of the user, and killpg(0) this one's own group.
        if type(pgid) is not int or pgid <= 1 or pid != pgid:
            return None
        return cls(
            job_id=str(data.get("job_id") or ""),
            step_name=str(data.get("step_name") or ""),
            pgid=pgid,
            pid=pgid,
            start_time_utc=started if isinstance(started, str) else None,
            systemd_unit=unit if isinstance(unit, str) and unit else None,
            created_at=str(data.get("created_at") or ""),
        )

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def started(self) -> datetime | None:
        try:
            return datetime.strptime(self.start_time_utc or "", _TIME_FORMAT).replace(tzinfo=timezone.utc)
        except ValueError:
            return None

    def describe(self) -> str:
        unit = f", {self.systemd_unit}" if self.systemd_unit else ""
        return f"{self.step_name} (pgid {self.pgid}{unit})"


class ProcessState(str, Enum):
    ALIVE = "alive"
    """It runs, and it is the group that was recorded."""
    DEAD = "dead"
    UNVERIFIABLE = "unverifiable"
    """A group with that ID runs, and nothing shows that it is the recorded one."""


@dataclass(frozen=True)
class ProcessStatus:
    """What became of a recorded process group."""

    record: ProcessRecord
    state: ProcessState
    detail: str = ""
    # How an ALIVE one was recognized, which is also how it is signalled: by its scope or by these members.
    by_scope: bool = False
    members: tuple[_Member, ...] = ()


def check_processes(records: Sequence[ProcessRecord]) -> list[ProcessStatus]:
    """What became of each of ``records``."""
    if not records:
        return []
    groups = _process_groups()
    has_systemd = shutil.which("systemctl") is not None
    return [_check(record, groups, has_systemd) for record in records]


def _check(record: ProcessRecord, groups: Mapping[int, list[_Member]] | None, has_systemd: bool) -> ProcessStatus:
    in_scope = scope_is_active(record.systemd_unit) if record.systemd_unit and has_systemd else None
    if in_scope:
        return ProcessStatus(record, ProcessState.ALIVE, "its scope is active", by_scope=True)

    def unverifiable(why: str) -> ProcessStatus:
        if in_scope is False:
            # The recorded processes ended with their scope, so a group of that ID is a later one.
            return ProcessStatus(record, ProcessState.DEAD)
        return ProcessStatus(record, ProcessState.UNVERIFIABLE, why)

    if groups is None:
        return unverifiable("ps does not list this machine's processes")
    # A zombie holds nothing and cannot be signalled, but one that led the group still says when it started.
    group = groups.get(record.pgid, [])
    running = tuple(member for member in group if not member.zombie)
    if not running:
        return ProcessStatus(record, ProcessState.DEAD)
    leader = next((member for member in group if member.pid == record.pid), None)
    if leader is None:
        return unverifiable("its leader has exited, so nothing shows whose the processes left in the group are")
    if record.started is None:
        return unverifiable("its start time was not recorded")
    if abs(leader.started - record.started) > _START_TOLERANCE:
        return unverifiable(
            f"the process ID was reused: the process that has it started at {leader.started.strftime(_TIME_FORMAT)}, "
            f"the job's at {record.start_time_utc}"
        )
    return ProcessStatus(record, ProcessState.ALIVE, members=running)


def _follow(status: ProcessStatus, groups: Mapping[int, list[_Member]] | None) -> ProcessStatus:
    """What became of an ALIVE group since ``status``.

    Its leader may be the first to exit once it is signalled. A process that was in the group at the last
    look and still is shows that this is the same one: the kernel does not reuse the ID of a group that has members.
    """
    if status.by_scope:
        gone = scope_is_active(status.record.systemd_unit or "") is False
        return replace(status, state=ProcessState.DEAD, detail="") if gone else status
    if groups is None:
        return status
    running = tuple(member for member in groups.get(status.record.pgid, []) if not member.zombie)
    if not running:
        return replace(status, state=ProcessState.DEAD, detail="", members=())
    if not any(member.is_same(known) for member in running for known in status.members):
        why = "every process in the group changed while it was being stopped"
        return replace(status, state=ProcessState.UNVERIFIABLE, detail=why, members=())
    return replace(status, members=running)


def _wait_gone(statuses: dict[int, ProcessStatus], seconds: float) -> None:
    """Update the ALIVE ones of ``statuses`` until none is left or ``seconds`` have passed; looks at least once."""
    deadline = time.monotonic() + seconds
    while alive := {index: status for index, status in statuses.items() if status.state is ProcessState.ALIVE}:
        groups = _process_groups() if any(not status.by_scope for status in alive.values()) else None
        statuses.update({index: _follow(status, groups) for index, status in alive.items()})
        if time.monotonic() >= deadline:
            return
        time.sleep(_POLL_SECONDS)


def stop_processes(records: Sequence[ProcessRecord], *, grace: float) -> list[ProcessStatus]:
    """Stop those of ``records`` that are verifiably alive: SIGTERM, and SIGKILL after ``grace`` seconds.

    Returns what became of each. ``DEAD`` includes those that were gone before; an ``ALIVE`` one survived SIGKILL.
    """
    statuses = dict(enumerate(check_processes(records)))
    for status in statuses.values():
        if status.state is not ProcessState.ALIVE:
            continue
        if status.by_scope:
            _systemctl("kill", "--signal=TERM", status.record.systemd_unit or "")
        else:
            killpg(status.record.pgid, signal.SIGTERM)
    _wait_gone(statuses, grace)
    for index, status in statuses.items():
        if status.state is not ProcessState.ALIVE:
            continue
        if status.by_scope:
            stop_scope(status.record.systemd_unit or "")
        else:
            killpg(status.record.pgid, signal.SIGKILL)
        statuses[index] = replace(status, detail="it survived SIGKILL")
    _wait_gone(statuses, _KILL_WAIT_SECONDS)
    return list(statuses.values())
