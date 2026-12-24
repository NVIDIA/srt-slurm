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
import re
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import requests

from srtctl.core.log_spool import live_path

if TYPE_CHECKING:
    from srtctl.services.config import FileProbe, HttpProbe, LogProbe, TcpProbe

logger = logging.getLogger(__name__)


class ProcessDied(RuntimeError):
    """The probed process exited before its probe passed."""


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
    *,
    cwd: Path | None = None,
    timeout: float = 60.0,
    stop_event: threading.Event | None = None,
) -> tuple[bool, str]:
    """Run ``command`` on this host: whether it exited 0, and what happened.

    ``env`` is added to this process's environment. The command and everything it
    started are killed after ``timeout`` seconds or once ``stop_event`` is set.
    """
    try:
        proc = subprocess.Popen(
            list(command),
            env={**os.environ, **env},
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
        )
    except OSError as exc:
        return False, f"could not start: {exc}"
    deadline = time.monotonic() + timeout
    while True:
        try:
            output, _ = proc.communicate(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            stopped = stop_event is not None and stop_event.is_set()
            if not stopped and time.monotonic() < deadline:
                continue
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            return False, "killed: the run stopped" if stopped else f"killed after {timeout:g}s"
    last_line = output.strip().rsplit("\n", 1)[-1][-200:]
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
