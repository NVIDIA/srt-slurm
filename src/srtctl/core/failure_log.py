# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Coordinator-side failure records: ``logs/failures.jsonl``, the sweep-log human line and the optional stdout copy."""

import logging
import os
import re
import threading
from pathlib import Path

from srtctl.contract.failures import Cause, SrtFailure, as_failure
from srtctl.core.jsonl_log import JsonlLog
from srtctl.core.launcher import get_launcher
from srtctl.core.processes import ProcessRegistry
from srtctl.core.schema import ReportingConfig, ReportingFailuresConfig

logger = logging.getLogger(__name__)

FAILURES_FILE = "failures.jsonl"
CAUSE_TAIL_LINES = 20
CAUSE_MAX_CHARS = 4000
_ANSI_RE = re.compile(r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def _cause_message(detail: str) -> str | None:
    """A process's log excerpt as a record field: terminal escapes removed, the end kept within the cap."""
    text = _ANSI_RE.sub("", detail).strip()
    if len(text) > CAUSE_MAX_CHARS:
        tail = text[-CAUSE_MAX_CHARS:]
        # Start at a whole line, unless the last line alone exceeds the cap.
        text = tail.partition("\n")[2] or tail
    return text or None


class FailureLog:
    """Writes failure records for one job attempt."""

    def __init__(
        self, log_dir: Path, *, slurm_job_id: str, restart_count: int, file: bool = True, stdout: bool = False
    ) -> None:
        self.log_dir = log_dir
        self._sink = JsonlLog(log_dir / FAILURES_FILE, prefix="SRT_FAILURE", file=file, stdout=stdout)
        self.identity = {"slurm_job_id": slurm_job_id, "restart_count": restart_count}
        self._written_processes: set[str] = set()
        self._recorded: list[BaseException] = []
        self._enabled = True
        self.written = False
        self.primary: SrtFailure | None = None
        self.registry: ProcessRegistry | None = None
        self.stop_event: threading.Event | None = None

    @classmethod
    def disabled(cls) -> "FailureLog":
        """A log that writes nothing."""
        log = cls(Path(), slurm_job_id="", restart_count=0, file=False)
        log._enabled = False
        return log

    @classmethod
    def from_env(cls, config_path: Path) -> "FailureLog | None":
        """The log for the running job, or None outside a job."""
        job_id = get_launcher().job_id()
        if job_id is None:
            return None
        output_dir = os.environ.get("SRTCTL_OUTPUT_DIR")
        log_dir = (Path(output_dir) if output_dir else config_path.parent) / "logs"
        return cls(log_dir, slurm_job_id=job_id, restart_count=int(os.environ.get("SLURM_RESTART_COUNT", "0")))

    def configure(self, reporting: ReportingConfig | None) -> None:
        """Apply the recipe's ``reporting.failures`` toggles; defaults when unset."""
        toggles = (reporting.failures if reporting else None) or ReportingFailuresConfig()
        self._sink.file, self._sink.stdout = toggles.file, toggles.stdout

    def rotate(self) -> None:
        """Move a previous attempt's file to the next free ``failures.<N>.jsonl``."""
        if self._enabled:
            self._sink.rotate()

    def write(self, failure: SrtFailure) -> None:
        """Log the human line and append the record; never raises."""
        if not self._enabled:
            return
        failure.identity = dict(self.identity)
        logger.error(failure.human_line())
        self.written = True
        self.primary = self.primary or failure
        self._sink.append(failure.record())

    def flush_process_failures(self) -> bool:
        """Write a record per newly failed process; return whether any process failed."""
        if not self._enabled or self.registry is None:
            return False
        stopping = self.stop_event is not None and self.stop_event.is_set()
        if self.registry.received_signal is None and not stopping:
            # A process can die between monitor ticks; once shutdown starts, exits are cleanup's.
            self.registry.check_failures()
        failed = self.registry.failures(tail_lines=CAUSE_TAIL_LINES, skip=self._written_processes)
        for name, code, exit_code, detail in failed:
            self._written_processes.add(name)
            cause = Cause(producer=name, return_code=exit_code, message=_cause_message(detail))
            self.write(SrtFailure(code, f"Process {name} failed", cause=cause))
        return bool(self._written_processes)

    def write_unless_process_failed(self, failure: SrtFailure) -> None:
        """Write ``failure`` only when no process failure explains it."""
        if not self.flush_process_failures():
            self.write(failure)

    def record_exception(self, exc: BaseException) -> None:
        """Record a raised exception once, however many handlers see it."""
        if not any(exc is seen for seen in self._recorded):
            self._recorded.append(exc)
            self.write_unless_process_failed(as_failure(exc))
