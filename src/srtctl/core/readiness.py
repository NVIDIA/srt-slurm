# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic readiness probes: is this process ready, by its own definition?

The worker and frontend health checks in :mod:`srtctl.core.health` know what a
Dynamo or SGLang endpoint looks like. A user-declared service does not have that
luxury, so ``services[].readiness`` picks one of four generic probes:

- ``tcp``: a port accepts a connection,
- ``http``: a URL returns an expected status,
- ``log``: the process log matches a regular expression.
- ``file``: a fresh marker file exists under the run's shared logs directory.

:func:`wait_until_ready` runs one probe until it passes, the deadline expires,
or the process dies, checking liveness between attempts so a crashed service
fails at once instead of after the full timeout.
"""

from __future__ import annotations

import contextlib
import logging
import os
import queue
import re
import signal
import socket
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, TypeVar

import requests

from srtctl.core.log_spool import live_path

if TYPE_CHECKING:
    from srtctl.services.config import FileProbe, HttpProbe, LogProbe, TcpProbe

logger = logging.getLogger(__name__)

T = TypeVar("T")


class ProcessDied(RuntimeError):
    """The probed process exited before its probe passed."""


class ReadinessWait:
    """What bounds one wait for readiness: a single deadline, and reasons to give up before it.

    The polling loop and every probe it calls share one instance, so a slow probe can
    neither outlast the deadline nor hide that the run stopped or the worker exited.
    """

    #: How often a blocked wait looks for a reason to give up.
    POLL_SECONDS: ClassVar[float] = 0.2

    def __init__(
        self,
        timeout: float,
        stop_event: threading.Event | None = None,
        abort_when: Callable[[], str | None] | None = None,
    ) -> None:
        self._deadline = time.monotonic() + timeout
        self._stop_event = stop_event
        self._abort_when = abort_when
        self._abort_reason: str | None = None
        self._warned: set[str] = set()

    def abort_reason(self) -> str | None:
        """Why waiting longer is pointless; the first reason found is kept."""
        if self._abort_reason is None:
            if self._stop_event is not None and self._stop_event.is_set():
                self._abort_reason = "the run stopped"
            elif self._abort_when is not None:
                self._abort_reason = self._abort_when() or None
        return self._abort_reason

    @property
    def over(self) -> bool:
        """Whether nothing a probe reports can count any more: the wait was given up, or its time is up."""
        return self.abort_reason() is not None or time.monotonic() >= self._deadline

    def budget(self, limit: float = float("inf")) -> float:
        """Seconds one step may take: ``limit``, or what is left before the deadline. Always positive."""
        return max(0.001, min(limit, self._deadline - time.monotonic()))

    def sleep(self, seconds: float) -> None:
        """Sleep, but return as soon as the wait is over."""
        until = time.monotonic() + seconds
        while not self.over:
            left = until - time.monotonic()
            if left <= 0:
                return
            pause = self.budget(min(self.POLL_SECONDS, left))
            if self._stop_event is not None:
                self._stop_event.wait(pause)
            else:
                time.sleep(pause)

    def run(self, call: Callable[[], T]) -> T | None:
        """Result of ``call``, or None once the wait is over, whatever ``call`` is still blocked on.

        It runs on a daemon thread, which neither delays an abort nor holds up the
        orchestrator's exit. An exception it raises is raised here.
        """
        if self.over:
            return None
        outcome: queue.Queue[tuple[T | None, Exception | None]] = queue.Queue()

        def target() -> None:
            try:
                outcome.put((call(), None))
            except Exception as exc:  # noqa: BLE001 - re-raised by the waiting thread
                outcome.put((None, exc))

        threading.Thread(target=target, name="readiness-probe", daemon=True).start()
        while not self.over:
            try:
                result, error = outcome.get(timeout=self.budget(self.POLL_SECONDS))
            except queue.Empty:
                continue
            if error is not None:
                raise error
            return result
        return None

    def warn_once(self, message: str, *args: object) -> None:
        """Log a warning the first time this wait gives it, not on every poll."""
        if message not in self._warned:
            self._warned.add(message)
            logger.warning(message, *args)


def probe_tcp(host: str, port: int, *, connect_timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=connect_timeout):
            return True
    except (TimeoutError, ConnectionRefusedError, OSError):
        return False


def probe_http(host: str, port: int, path: str, status: int, *, request_timeout: float = 5.0) -> bool:
    try:
        return requests.get(f"http://{host}:{port}{path}", timeout=request_timeout).status_code == status
    except requests.exceptions.RequestException:
        return False


def probe_log(log_file: Path | None, pattern: str) -> bool:
    if log_file is None or not live_path(log_file).exists():
        return False
    try:
        text = live_path(log_file).read_text(errors="replace")
    except OSError:
        return False
    return re.search(pattern, text, flags=re.MULTILINE) is not None


def probe_file(log_file: Path | None, path: str) -> bool:
    """Read a marker beside the service log; shared storage makes it visible from every service node."""
    if log_file is None:
        return False
    try:
        return (log_file.parent / path).is_file()
    except OSError:
        return False


def probe_command(
    command: Sequence[str],
    env: Mapping[str, str],
    wait: ReadinessWait,
    *,
    cwd: Path | None = None,
    timeout: float = 60.0,
) -> tuple[bool, str]:
    """Run ``command`` on this host: whether it exited 0, and what happened.

    ``env`` is added to this process's environment. The command's process group is
    killed after ``timeout`` seconds, or earlier once ``wait`` is over.
    """
    # A file, not a pipe: a descendant that outlives the command, or left its process
    # group, keeps a pipe open, and reading to the end of it would never return.
    with tempfile.TemporaryFile() as output:
        try:
            proc = subprocess.Popen(
                list(command),
                env={**os.environ, **env},
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            return False, f"could not start: {exc}"
        timeout = wait.budget(timeout)
        deadline = time.monotonic() + timeout
        while True:
            try:
                proc.wait(timeout=min(ReadinessWait.POLL_SECONDS, max(0.0, deadline - time.monotonic())))
                break
            except subprocess.TimeoutExpired:
                reason = wait.abort_reason()
                if reason is None and time.monotonic() < deadline:
                    continue
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=1.0)
                return False, f"killed: {reason}" if reason else f"killed after {timeout:.3g}s"
        # pread, because a descendant still writing shares the file's offset.
        tail = os.pread(output.fileno(), 1000, max(0, os.fstat(output.fileno()).st_size - 1000))
        last_line = tail.decode(errors="replace").strip().rsplit("\n", 1)[-1][-200:]
    return proc.returncode == 0, f"exit code {proc.returncode}" + (f": {last_line}" if last_line else "")


def run_probe(probe: TcpProbe | HttpProbe | LogProbe | FileProbe, *, host: str, log_file: Path | None) -> bool:
    """Run one probe attempt against ``host`` (and ``log_file`` for log probes)."""
    from srtctl.services.config import FileProbe, HttpProbe, LogProbe, TcpProbe

    if isinstance(probe, TcpProbe):
        return probe_tcp(host, probe.port)
    if isinstance(probe, HttpProbe):
        return probe_http(host, probe.port, probe.path, probe.status)
    if isinstance(probe, LogProbe):
        return probe_log(log_file, probe.pattern)
    if isinstance(probe, FileProbe):
        return probe_file(log_file, probe.path)
    raise TypeError(f"unknown probe type {type(probe).__name__}")


def wait_until_ready(
    probe: TcpProbe | HttpProbe | LogProbe | FileProbe,
    *,
    host: str,
    log_file: Path | None,
    timeout: float,
    interval: float,
    is_alive: Callable[[], bool],
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """Probe until it passes (True), the deadline passes (False), or the process dies (:class:`ProcessDied`).

    Liveness is checked after every failed attempt, so a process that exits
    never waits out the full ``timeout``.
    """
    deadline = clock() + timeout
    while True:
        if run_probe(probe, host=host, log_file=log_file):
            return True
        if not is_alive():
            raise ProcessDied("process exited before its readiness probe passed")
        remaining = deadline - clock()
        if remaining <= 0:
            return False
        sleep(min(interval, remaining))
