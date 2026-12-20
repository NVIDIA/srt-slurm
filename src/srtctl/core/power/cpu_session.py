# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Head-node CPU power collector.

Best-effort and fully decoupled from the GPU power pipeline's lifecycle: no
failure here — an unresolvable node, an unreachable exporter, a malformed
scrape, a wedged collector thread — is ever raised into the caller. The only
durable output is ``cpu/samples.csv`` and a non-authoritative
``cpu_manifest.json`` written at teardown.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from srtctl.core.power.contract import CPU_MANIFEST_FILENAME, CPU_SAMPLES_FILENAME, atomic_write_json
from srtctl.core.power.cpu_parser import parse_cpu_scrape
from srtctl.core.power.cpu_samples import CpuSampleRow, CpuSampleWriter
from srtctl.core.power.scrape_collector import ScrapeCollector, ScrapeSettings

logger = logging.getLogger(__name__)


CpuPowerSessionSettings = ScrapeSettings


@dataclass
class _NodeStats:
    resolved_mode: str = "unknown"
    scrape_count: int = 0
    error_count: int = 0


class CpuPowerCollector(ScrapeCollector):
    """Best-effort head-node collector for ``cpu-power-exporter``."""

    label = "CPU power"

    def __init__(self, *, settings: CpuPowerSessionSettings, nodes: Sequence[str]):
        super().__init__(settings=settings, nodes=nodes)
        self._writer_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._writer: CpuSampleWriter | None = None
        self._started_at_unix: float | None = None
        self._stats: dict[str, _NodeStats] = {node: _NodeStats() for node in self._nodes}

    @property
    def samples_path(self) -> Path:
        return self._settings.power_dir / CPU_SAMPLES_FILENAME

    @property
    def manifest_path(self) -> Path:
        return self._settings.power_dir / CPU_MANIFEST_FILENAME

    def start(self) -> None:
        """Open the writer, resolve endpoints, and start the collector thread."""
        try:
            self._writer = CpuSampleWriter(self.samples_path)
        except OSError:
            logger.exception("Failed to open cpu/samples.csv writer; CPU power collection disabled")
            return
        self._started_at_unix = time.time()
        super().start()

    def _parse(self, hostname: str, timestamp_unix: float, body: str) -> tuple[str, list[CpuSampleRow]]:
        scrape = parse_cpu_scrape(body)
        if not scrape.readings:
            return "unknown", []
        rows = [
            CpuSampleRow(
                timestamp_unix=timestamp_unix,
                hostname=hostname,
                sample=sample,
                total_power_w=scrape.total_power_w,
            )
            for sample in scrape.sockets
        ]
        return scrape.mode, rows

    def _record(self, results: list[tuple[str, tuple[str, list[CpuSampleRow]] | None]]) -> None:
        rows: list[CpuSampleRow] = []
        for hostname, parsed in results:
            mode, node_rows = parsed or ("unknown", [])
            rows.extend(node_rows)
            with self._stats_lock:
                stats = self._stats.setdefault(hostname, _NodeStats())
                stats.scrape_count += 1
                if mode != "unknown":
                    stats.resolved_mode = mode
                if not node_rows:
                    stats.error_count += 1

        with self._writer_lock:
            if self._writer is not None:
                self._writer.append(rows)
                self._writer.flush()

    def stop_and_finalize(self) -> None:
        """Stop the collector, close the writer, and write the provenance manifest."""
        self._stop_thread()
        with self._writer_lock:
            if self._writer is not None:
                try:
                    self._writer.close()
                except OSError:
                    logger.exception("Failed to close cpu/samples.csv writer")

        self._write_manifest()

    def _write_manifest(self) -> None:
        with self._stats_lock:
            nodes = {
                hostname: {
                    "resolved_mode": stats.resolved_mode,
                    "scrape_count": stats.scrape_count,
                    "error_count": stats.error_count,
                }
                for hostname, stats in sorted(self._stats.items())
            }
        payload = {
            "schema_version": 1,
            "producer": "srt-slurm.cpu-power",
            "producer_git_commit": self._settings.producer_git_commit,
            "started_at_unix": self._started_at_unix,
            "stopped_at_unix": time.time(),
            "nodes": nodes,
        }
        try:
            atomic_write_json(self.manifest_path, payload)
        except OSError:
            logger.exception("Failed to write cpu_manifest.json")
