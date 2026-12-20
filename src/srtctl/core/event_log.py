# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Coordinator-side runtime events: ``logs/events.jsonl`` and the optional stdout copy."""

import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from srtctl.contract.events import EVENTS_SCHEMA_VERSION, EventStage, StageOutcome
from srtctl.core.failure_log import FailureLog
from srtctl.core.jsonl_log import JsonlLog
from srtctl.core.schema import ReportingConfig, ReportingEventsConfig

EVENTS_FILE = "events.jsonl"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class StageHandle:
    """What a stage body reports to its finished event."""

    failed: bool = False
    exit_code: int | None = None


class EventLog:
    """Writes stage events for one job attempt."""

    def __init__(self, failures: FailureLog, *, file: bool = True, stdout: bool = False) -> None:
        self._failures = failures
        self._sink = JsonlLog(failures.log_dir / EVENTS_FILE, prefix="SRT_EVENT", file=file, stdout=stdout)
        self._started_at = _now_iso()
        self._origin = time.monotonic()
        self._lock = threading.Lock()
        self._sequence = 0
        self._enabled = True

    @classmethod
    def disabled(cls) -> "EventLog":
        """A log that writes nothing."""
        log = cls(FailureLog.disabled(), file=False)
        log._enabled = False
        return log

    def configure(self, reporting: ReportingConfig | None) -> None:
        """Apply the recipe's ``reporting.events`` toggles; defaults when unset."""
        toggles = (reporting.events if reporting else None) or ReportingEventsConfig()
        self._sink.file, self._sink.stdout = toggles.file, toggles.stdout

    def rotate(self) -> None:
        """Move a previous attempt's file to the next free ``events.<N>.jsonl``."""
        if self._enabled:
            self._sink.rotate()

    @contextmanager
    def stage(self, name: EventStage, *, when: bool = True, record_failures: bool = True) -> Generator[StageHandle]:
        """Write ``started`` and ``finished`` events around the body."""
        handle = StageHandle()
        if not (when and self._enabled):
            yield handle
            return
        start = self._write(name, phase="started")
        failed = True
        try:
            yield handle
            failed = handle.failed
        except Exception as exc:
            if record_failures:
                self._failures.record_exception(exc)
            raise
        finally:
            outcome = StageOutcome.FAILED if failed else StageOutcome.SUCCESS
            fields: dict[str, Any] = {"stage_start_sequence": start, "outcome": outcome.value}
            primary = self._failures.primary
            if failed and record_failures and primary is not None:
                fields |= {"code": primary.code.value, "error": primary.message}
            if handle.exit_code is not None:
                fields |= {"exit_code": handle.exit_code, "completed_at": _now_iso()}
            self._write(name, phase="finished", **fields)

    def _write(self, name: EventStage, **fields: Any) -> int:
        with self._lock:
            self._sequence += 1
            self._sink.append(
                {
                    "schema_version": EVENTS_SCHEMA_VERSION,
                    "kind": "stage",
                    **self._failures.identity,
                    "sequence": self._sequence,
                    "started_at": self._started_at,
                    "updated_at": _now_iso(),
                    "elapsed_ms": round((time.monotonic() - self._origin) * 1000),
                    "stage": name.value,
                    **fields,
                }
            )
            return self._sequence
