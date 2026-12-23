# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Head-node NVSwitch power collector for ``telemetry.nvswitch_exporter``.

Switch power comes from the host's DCGM hostengine, which can restart under a running
job, so it has its own exporter and collector: losing the hostengine stops only
``nvswitch_samples.csv``, never GPU power. The file is outside the manifest and validator.
"""

from __future__ import annotations

import csv
import logging
import math
import threading
from collections import Counter
from collections.abc import Sequence
from typing import TextIO

from prometheus_client.parser import text_string_to_metric_families

from srtctl.core.power.contract import NVSWITCH_SAMPLES_FILENAME
from srtctl.core.power.scrape_collector import ScrapeCollector, ScrapeEndpoint, ScrapeSettings

logger = logging.getLogger(__name__)

# DCGM fields 705-707 on FE_SWITCH entities, in watts (DCGM dcgm_fields.h). DCGM maps only
# VDD on NVLink 5 switches (DcgmNvsdmManager.cpp); NVLink 4 switches split their power across
# all three. go-dcgm before 1.4601 knows only the names without _WATTS.
RAILS = ("vdd_w", "dvdd_w", "hvdd_w")
_RAIL_BY_METRIC = {
    f"DCGM_FI_DEV_NVSWITCH_POWER_{rail.removesuffix('_w').upper()}{suffix}": rail
    for rail in RAILS
    for suffix in ("", "_WATTS")
}
SCHEMA_VERSION = 1
HEADER = ("schema_version", "timestamp_unix", "scrape_seq", "hostname", "switch", "gpu_model", *RAILS)


def parse_switch_scrape(text: str) -> tuple[str, dict[str, dict[str, float]]]:
    """Return the scrape's GPU ``modelName`` and each switch's rail watts.

    The n-th repeat of a label becomes ``<label>#<n>`` (label shapes per exporter version are
    in docs/power-telemetry.md). A label whose rails repeat unevenly cannot be aligned and is dropped.
    """
    rails: dict[tuple[str, str], list[float]] = {}
    gpu_models: set[str] = set()
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            rail = _RAIL_BY_METRIC.get(sample.name)
            label = sample.labels.get("nvswitch", "").strip()
            if rail is None:
                if "modelName" in sample.labels:
                    gpu_models.add(sample.labels["modelName"].strip())
            elif label:
                rails.setdefault((label, rail), []).append(sample.value)

    repeats: dict[str, set[int]] = {}
    for (label, _), values in rails.items():
        repeats.setdefault(label, set()).add(len(values))
    switches: dict[tuple[str, int], dict[str, float]] = {}
    for (label, rail), values in rails.items():
        if len(repeats[label]) == 1:
            for n, watts in enumerate(values):
                # A 0 W rail is unreported, but its switch still counts toward the label's repeats.
                found = switches.setdefault((label, n), {})
                if math.isfinite(watts) and watts > 0:
                    found[rail] = float(watts)
    gpu_model = next(iter(gpu_models)) if len(gpu_models) == 1 else ""
    return gpu_model, {f"{label}#{n}" if n else label: found for (label, n), found in sorted(switches.items())}


class NvSwitchPowerCollector(ScrapeCollector):
    """Writes one ``nvswitch_samples.csv`` row per switch per scrape."""

    label = "NVSwitch power"

    def __init__(
        self,
        *,
        settings: ScrapeSettings,
        nodes: Sequence[str],
        endpoints: Sequence[ScrapeEndpoint] | None = None,
    ):
        super().__init__(settings=settings, nodes=nodes, endpoints=endpoints)
        self.samples_path = settings.power_dir / NVSWITCH_SAMPLES_FILENAME
        self._file: TextIO | None = None
        # A cycle that outlives the join timeout must not write after finalize closes the file.
        self._writer_lock = threading.Lock()
        self._closed = False
        self._failed = False
        self._scrape_seq = 0
        # Repeats of one label are named by scrape order, so a host reporting fewer repeats
        # than before skipped a switch and its rows would land on the wrong switch.
        self._repeats: dict[str, Counter[str]] = {}
        self._tallies: dict[str, Counter[str]] = {node: Counter() for node in nodes}

    def _parse(
        self, hostname: str, timestamp_unix: float, body: str
    ) -> tuple[float, str, dict[str, dict[str, float]]] | None:
        try:
            return (timestamp_unix, *parse_switch_scrape(body))
        except ValueError as exc:
            logger.debug("NVSwitch scrape from %s did not parse: %s", hostname, exc)
            return None

    def _record(self, results: list[tuple[str, tuple[float, str, dict[str, dict[str, float]]] | None]]) -> None:
        scrape_seq, self._scrape_seq = self._scrape_seq, self._scrape_seq + 1
        rows = []
        for hostname, scrape in results:
            tally = self._tallies[hostname]
            if scrape is None:
                tally["failed"] += 1
                continue
            timestamp_unix, gpu_model, switches = scrape
            repeats = Counter(switch.partition("#")[0] for switch in switches)
            seen = self._repeats.setdefault(hostname, Counter())
            if not switches or any(n > 1 and repeats[label] < n for label, n in seen.items()):
                tally["empty"] += 1
                continue
            seen |= repeats
            tally["rows"] += sum(1 for found in switches.values() if found)
            rows += [
                [SCHEMA_VERSION, repr(timestamp_unix), scrape_seq, hostname, switch, gpu_model]
                + [repr(found[rail]) if rail in found else "" for rail in RAILS]
                for switch, found in switches.items()
                if found
            ]
        with self._writer_lock:
            if not rows or self._failed or self._closed:
                return
            try:
                if self._file is None:
                    self.samples_path.parent.mkdir(parents=True, exist_ok=True)
                    self._file = open(self.samples_path, "w", newline="", encoding="utf-8")  # noqa: SIM115
                    csv.writer(self._file).writerow(HEADER)
                csv.writer(self._file).writerows(rows)
                self._file.flush()
            except OSError:
                logger.exception("NVSwitch samples write failed; switch power is no longer recorded")
                self._failed = True

    def stop_and_finalize(self) -> None:
        self._stop_thread()
        with self._writer_lock:
            self._closed = True
            if self._file is not None:
                self._file.close()
        # Endpoints stay None only when start() never ran; the telemetry stage skips start()
        # after a failed exporter launch, so that is the cause named here.
        started = self._endpoints is not None
        resolved = {endpoint.hostname for endpoint in self._endpoints or ()}
        # A node that recorded no switch power is a warning, each with its own cause: the leg is
        # on by default for every GPU type the default table lists, so an empty one must not pass
        # unnoticed. The job itself is unaffected.
        for hostname, tally in sorted(self._tallies.items()):
            if not started:
                logger.warning(
                    "NVSwitch power on %s: no rows, collection never started (see the exporter launch error above)",
                    hostname,
                )
                continue
            if hostname not in resolved:
                logger.warning("NVSwitch power on %s: no rows, its address did not resolve", hostname)
                continue
            logger.log(
                logging.INFO if tally["rows"] else logging.WARNING,
                "NVSwitch power on %s: %d rows, %d failed scrapes, %d scrapes without switch rows",
                hostname,
                tally["rows"],
                tally["failed"],
                tally["empty"],
            )
