# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Best-effort side files that cannot hold the sample writer lock."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from abc import ABC, abstractmethod
from contextlib import suppress
from pathlib import Path
from typing import Any, Generic, TextIO, TypeVar

logger = logging.getLogger(__name__)
_MAX_PENDING_RECORDS = 128

T = TypeVar("T")


class BackgroundFileWriter(ABC, Generic[T]):
    """Bounded queue; only the daemon performs potentially blocking file I/O.

    A full queue drops the newest record and an ``OSError`` ends the file; neither reaches the caller.
    """

    _record_unit = "records"

    def __init__(self, path: Path, thread_name: str):
        self._path = path
        self._queue: queue.Queue[T | None] = queue.Queue(_MAX_PENDING_RECORDS)
        self._stopped = threading.Event()
        self._lock = threading.Lock()
        self._dropped = 0
        self._thread = threading.Thread(target=self._run, name=thread_name, daemon=True)
        self._thread.start()

    def record(self, record: T) -> None:
        with self._lock:
            if self._stopped.is_set():
                return
            try:
                self._queue.put_nowait(record)
            except queue.Full:
                self._dropped += 1

    def close(self, deadline: float) -> None:
        with self._lock:
            self._stopped.set()
            # A full queue drains naturally after the stop flag is set.
            with suppress(queue.Full):
                self._queue.put_nowait(None)
        self._thread.join(timeout=max(0.0, deadline - time.monotonic()))
        with self._queue.mutex:
            queued = sum(record is not None for record in self._queue.queue) if self._thread.is_alive() else 0
        if self._dropped or queued:
            logger.warning(
                "%s fell behind: %d %s dropped, %d still queued at close",
                self._path.name,
                self._dropped,
                self._record_unit,
                queued,
            )

    def _run(self) -> None:
        try:
            with self._path.open("w", newline="", encoding="utf-8") as handle:
                self._begin(handle)
                while True:
                    record = self._queue.get()
                    if record is None:
                        break
                    self._write(handle, record)
                    handle.flush()
                    if self._stopped.is_set() and self._queue.empty():
                        break
                self._end(handle)
        except OSError:
            self._stopped.set()
            logger.warning("%s unavailable", self._path.name, exc_info=True)

    def _begin(self, handle: TextIO) -> None:
        pass

    @abstractmethod
    def _write(self, handle: TextIO, record: T) -> None: ...

    def _end(self, handle: TextIO) -> None:
        pass


class ScrapeDiagnostics(BackgroundFileWriter[dict[str, Any]]):
    """Per-scrape timing records in JSON Lines, closed by a summary of dropped records."""

    def __init__(self, path: Path):
        super().__init__(path, "PowerScrapeDiagnostics")

    def _write(self, handle: TextIO, record: dict[str, Any]) -> None:
        handle.write(json.dumps(record, separators=(",", ":")) + "\n")

    def _end(self, handle: TextIO) -> None:
        handle.write(json.dumps({"event": "diagnostic_summary", "dropped_records": self._dropped}) + "\n")
