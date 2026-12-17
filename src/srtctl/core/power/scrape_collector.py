# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Best-effort head-node loop that scrapes one exporter port on every worker node.

Nothing here is raised into the caller: an unresolvable node, an unreachable
exporter or a failing cycle is logged and the loop goes on.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import requests

from srtctl.core.power.session import _run_daemon_workers
from srtctl.core.slurm import get_hostname_ip

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScrapeEndpoint:
    hostname: str
    url: str


@dataclass(frozen=True)
class ScrapeSettings:
    power_dir: Path
    sample_interval_seconds: float
    request_timeout_seconds: float
    collector_join_timeout_seconds: float
    exporter_port: int
    network_interface: str | None = None
    producer_git_commit: str | None = None


class ScrapeCollector:
    """Scrape every endpoint each interval; subclasses parse a body and record a cycle."""

    label: ClassVar[str]

    def __init__(
        self,
        *,
        settings: ScrapeSettings,
        nodes: Sequence[str],
        endpoints: Sequence[ScrapeEndpoint] | None = None,
    ):
        self._settings = settings
        self._nodes = list(nodes)
        self._endpoints = list(endpoints) if endpoints is not None else None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._endpoints is None:
            self._endpoints = []
            for node in self._nodes:
                try:
                    ip = get_hostname_ip(node, self._settings.network_interface)
                except Exception:
                    logger.warning("%s endpoint resolution failed for %s", self.label, node, exc_info=True)
                    continue
                if ip:
                    url = f"http://{ip}:{self._settings.exporter_port}/metrics"
                    self._endpoints.append(ScrapeEndpoint(hostname=node, url=url))
        self._thread = threading.Thread(target=self._run, name=type(self).__name__, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        next_cycle = time.monotonic()
        while not self._stop.is_set():
            try:
                self.collect_once()
            except Exception:
                logger.exception("%s collector cycle failed; continuing", self.label)
            next_cycle += self._settings.sample_interval_seconds
            self._stop.wait(max(0.0, next_cycle - time.monotonic()))

    def collect_once(self) -> None:
        if not self._endpoints:
            return
        results, failures = _run_daemon_workers(
            [(f"{type(self).__name__}-{endpoint.hostname}", self._poll, endpoint) for endpoint in self._endpoints],
            deadline=time.monotonic() + 2 * self._settings.request_timeout_seconds + 1.0,
        )
        for failure in failures:
            logger.warning("%s scrape worker raised: %s", self.label, failure)
        self._record(sorted(results, key=lambda result: result[0]))

    def _poll(self, endpoint: ScrapeEndpoint) -> tuple[str, Any]:
        try:
            response = requests.get(endpoint.url, timeout=self._settings.request_timeout_seconds)
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.debug("%s scrape failed for %s: %s", self.label, endpoint.hostname, exc)
            return endpoint.hostname, None
        return endpoint.hostname, self._parse(endpoint.hostname, time.time(), response.text)

    def _parse(self, hostname: str, timestamp_unix: float, body: str) -> Any:
        """One node's scrape, in the scrape worker thread."""
        raise NotImplementedError

    def _record(self, results: list[tuple[str, Any]]) -> None:
        """One cycle's ``(hostname, parsed or None)`` pairs, sorted by host, in the collector thread."""
        raise NotImplementedError

    def _stop_thread(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._settings.collector_join_timeout_seconds)
            if self._thread.is_alive():
                logger.warning(
                    "%s collector thread did not stop within %.1fs",
                    self.label,
                    self._settings.collector_join_timeout_seconds,
                )
