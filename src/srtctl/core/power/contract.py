# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned wire format shared by every dcgm-power artifact writer and reader."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, TypeGuard, cast

from srtctl.core.power.cpu_rails import COMPONENT_RAIL_COLUMN_NAMES
from srtctl.core.power.cpu_rails import RAIL_COLUMN_NAMES as CPU_RAIL_COLUMN_NAMES

SCHEMA_VERSION = 1
# The samples CSV is versioned independently: SCHEMA_VERSION is shared with
# manifest.json and with measurement-window files whose writer keeps its own copy.
SAMPLES_SCHEMA_VERSION_V1 = 1
SAMPLES_SCHEMA_VERSION_V2 = 2
SAMPLES_SCHEMA_VERSION = 3

PRODUCER = "srt-slurm.dcgm-power"
POWER_METRIC = "DCGM_FI_DEV_POWER_USAGE"
POWER_UNIT = "W"
POWER_SCOPE = "gpu_device_board_as_reported_by_dcgm"
CLOCK_SOURCE = "head_node_unix_clock"

GPU_UTIL_METRIC = "DCGM_FI_DEV_GPU_UTIL"
SM_ACTIVE_METRIC = "DCGM_FI_PROF_SM_ACTIVE"
TEMPERATURE_METRIC = "DCGM_FI_DEV_GPU_TEMP"
# Physical sanity bound for GPU temperature; exporter blank/error sentinels (DCGM's
# are near 2**31) fall far outside it.
MAX_TEMPERATURE_C = 200.0


@dataclass(frozen=True)
class UtilizationMetric:
    """An optional per-GPU utilization column and the DCGM field that feeds it."""

    column: str
    metric: str
    unit: str
    max_value: float


# Load-bearing in two ways: each ``column`` must equal a field name on both
# ``parser.PowerReading`` and ``samples.SampleRow`` (they are splatted in as
# keyword arguments), and tuple order defines the trailing SAMPLES_HEADER columns.
# ``test_utilization_metrics_are_pinned`` fails if either coupling is broken.
UTILIZATION_METRICS: tuple[UtilizationMetric, ...] = (
    UtilizationMetric(column="gpu_util_pct", metric=GPU_UTIL_METRIC, unit="percent", max_value=100.0),
    UtilizationMetric(column="sm_active", metric=SM_ACTIVE_METRIC, unit="fraction", max_value=1.0),
)

# Directory names whose samples.csv is CPU power: "cpu" is the head-node
# scraper's power/cpu/, "cpu_power" is the host-side collector's default
# telemetry.cpu_power.storage_subdir. Anything else is the GPU leg.
CPU_SAMPLES_DIRNAMES = ("cpu", "cpu_power")

MANIFEST_FILENAME = "manifest.json"
SAMPLES_FILENAME = "samples.csv"
NVSWITCH_SAMPLES_FILENAME = "nvswitch_samples.csv"
WINDOWS_DIRNAME = "windows"
# Outside the publication contract; header is these key columns, then the extra metric and label names.
EXTRA_METRICS_FILENAME = "extra-metrics.csv"
EXTRA_METRICS_SCHEMA_VERSION = 1
EXTRA_METRICS_KEY_COLUMNS = (
    "schema_version",
    "timestamp_unix",
    "scrape_seq",
    "hostname",
    "gpu_index",
    "gpu_uuid",
)
# `kind: dcgm` defaults: extras that dcgm-exporter's image `default-counters.csv` enables.
DCGM_EXTRA_METRICS = ("DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION",)
DCGM_EXTRA_LABELS = ("DCGM_FI_DRIVER_VERSION",)

SAMPLES_HEADER_V1 = (
    "schema_version",
    "timestamp_unix",
    "scrape_seq",
    "hostname",
    "gpu_index",
    "gpu_uuid",
    "power_w",
)
SAMPLES_HEADER_V2 = (*SAMPLES_HEADER_V1, *(metric.column for metric in UTILIZATION_METRICS))
SAMPLES_HEADER = (*SAMPLES_HEADER_V2, "temperature_c")

CPU_SCHEMA_VERSION_V1 = 1
CPU_SCHEMA_VERSION_V2 = 2
# v2 pivots to one row per (timestamp, hostname, socket): power_w is the
# socket's authoritative figure (ACPI "total" envelope or the DCGM value),
# with the ACPI component rails as their own columns. v1 wrote one row per
# rail, which left readers to work out which rows were the same socket.
# v3 appends module_w before total_power_w: superchip module power, a superset
# of power_w (it includes the GPUs), so it is never summed into total_power_w.
CPU_SCHEMA_VERSION = 3
CPU_SAMPLES_FILENAME = "samples.csv"  # written under <power_dir>/cpu/
CPU_MANIFEST_FILENAME = "cpu_manifest.json"  # written under <power_dir>/cpu/, non-authoritative

CPU_SAMPLES_HEADER_V1 = (
    "schema_version",
    "timestamp_unix",
    "hostname",
    "source",
    "sensor",
    "socket_id",
    "power_w",
    "total_power_w",
)
CPU_SAMPLES_HEADER_V2 = (*CPU_SAMPLES_HEADER_V1[:-1], *COMPONENT_RAIL_COLUMN_NAMES, "total_power_w")
CPU_SAMPLES_HEADER = (
    "schema_version",
    "timestamp_unix",
    "hostname",
    "source",
    "sensor",  # the sensor that fed power_w (provenance only)
    "socket_id",
    "power_w",  # ACPI: the socket "total" envelope; DCGM: field 1130 (= the CPU rail; DCGM has no envelope field)
    *CPU_RAIL_COLUMN_NAMES,  # cpu_rail_w, soc_w, dram_w -- ACPI: from hwmon; DCGM: cpu_rail_w=1130, soc_w=1132; module_w -- NVML
    "total_power_w",  # node aggregate: sum of power_w over sockets
)
# NOTE: in ACPI mode, power_w / total_power_w carry only "total"-kind channels
# (e.g. "Grace Power Socket N" or a platform's generic "Total Power socket N"
# rail). Real hardware traces show the total rail ~93-104W vs cpu_rail+soc
# ~53-58W for the same socket -- total is a separate, larger measurement of
# the whole Grace SoC power boundary, not literally cpu_rail + soc.
# In DCGM mode power_w is field 1130, which DCGM's sysmon reads from the
# "CPU Power Socket N" hwmon channel -- the cpu_rail, not the envelope (see
# cpu_rails.DCGM_FIELD_RAIL_KINDS). DCGM-mode CPU power is therefore about
# half of ACPI-mode CPU power for the same hardware and must not be compared
# with it as like-for-like.

MAX_SAMPLE_GAP_SECONDS = 3.0
MAX_MISSING_SAMPLE_WINDOW_FRACTION = 0.05
COLLECT_CYCLE_TIMEOUT_GRACE_SECONDS = 1.0

BENCHMARK_TYPE_SA_BENCH = "sa-bench"

CONTAINER_LOG_DIR = "/logs"
MEASUREMENT_WINDOW_DIR_ENV = "SRT_MEASUREMENT_WINDOW_DIR"


class Reason:
    """Stable machine-readable reason codes recorded in artifacts."""

    EXPORTER_STARTUP_TIMEOUT = "exporter_startup_timeout"
    EXPORTER_LAUNCH_FAILED = "exporter_launch_failed"
    # The exporter image is a local path missing on the node running the telemetry stage;
    # the exporter is not started (the power telemetry default with preflight off).
    EXPORTER_IMAGE_MISSING = "exporter_image_missing"
    EXPORTER_EXITED = "exporter_exited"
    ENDPOINT_TIMEOUT = "endpoint_timeout"
    ENDPOINT_HTTP_ERROR = "endpoint_http_error"
    ENDPOINT_PARSE_ERROR = "endpoint_parse_error"
    ENDPOINT_RESOLUTION_FAILED = "endpoint_resolution_failed"
    POWER_METRIC_MISSING = "power_metric_missing"
    DUPLICATE_POWER_METRIC = "duplicate_power_metric"
    SAMPLES_CSV_MISSING = "samples_csv_missing"
    SAMPLES_CSV_HEADER_MISMATCH = "samples_csv_header_mismatch"
    SAMPLES_CSV_MALFORMED = "samples_csv_malformed"
    SAMPLES_DIGEST_UNAVAILABLE = "samples_digest_unavailable"
    DUPLICATE_SAMPLE_ROW = "duplicate_sample_row"
    GPU_INDEX_MISSING = "gpu_index_missing"
    GPU_UUID_MISSING = "gpu_uuid_missing"
    INVALID_POWER_VALUE = "invalid_power_value"
    WORKER_IDENTITY_INVALID = "worker_identity_invalid"
    WORKER_GPU_UUID_MISMATCH = "worker_gpu_uuid_mismatch"
    UNEXPECTED_DEVICE = "unexpected_device"
    EXPECTED_DEVICE_MISSING = "expected_device_missing"
    GPU_UUID_CHANGED = "gpu_uuid_changed"
    MIG_INSTANCE_UNSUPPORTED = "mig_instance_unsupported"
    TIMESTAMP_NON_MONOTONIC = "timestamp_non_monotonic"
    CONFLICTING_WORKER_ROLES = "conflicting_worker_roles"
    CONFLICTING_HET_GROUPS = "conflicting_het_groups"
    COLLECTOR_EXCEPTION = "collector_exception"
    COLLECTOR_INTERRUPTED = "collector_interrupted"
    COLLECTOR_JOIN_TIMEOUT = "collector_join_timeout"
    BENCHMARK_CHILD_REAP_TIMEOUT = "benchmark_child_reap_timeout"
    MEASUREMENT_WINDOW_MISSING = "measurement_window_missing"
    MEASUREMENT_WINDOW_UNEXPECTED = "measurement_window_unexpected"
    MEASUREMENT_WINDOW_DUPLICATE = "measurement_window_duplicate"
    MEASUREMENT_WINDOW_MALFORMED = "measurement_window_malformed"
    MEASUREMENT_WINDOW_ARTIFACT_PATH_INVALID = "measurement_window_artifact_path_invalid"
    MEASUREMENT_WINDOW_INCOMPLETE = "measurement_window_incomplete"
    MEASUREMENT_WINDOW_RESULT_MISSING = "measurement_window_result_missing"
    MEASUREMENT_WINDOW_RESULT_MISMATCH = "measurement_window_result_mismatch"
    MEASUREMENT_WINDOW_RESULT_PATH_INVALID = "measurement_window_result_path_invalid"
    MEASUREMENT_WINDOW_CLOCK_MISMATCH = "measurement_window_clock_mismatch"
    MEASUREMENT_WINDOW_NOT_BRACKETED = "measurement_window_not_bracketed"
    SAMPLE_GAP_EXCEEDED = "sample_gap_exceeded"
    SAMPLE_LOSS_EXCEEDED = "sample_loss_exceeded"
    # A node whose clock feeds an artifact could not prove NTP synchronisation
    # before servers started; sample and window timestamps are not comparable.
    CLOCK_SYNC_UNVERIFIED = "clock_sync_unverified"


ALL_REASON_CODES: frozenset[str] = frozenset(
    cast(str, value) for name, value in vars(Reason).items() if name.isupper() and isinstance(value, str)
)


FATAL_LIFECYCLE_REASONS = (
    Reason.EXPORTER_EXITED,
    Reason.COLLECTOR_EXCEPTION,
    Reason.COLLECTOR_INTERRUPTED,
    Reason.COLLECTOR_JOIN_TIMEOUT,
    Reason.BENCHMARK_CHILD_REAP_TIMEOUT,
)


OPERATIONAL_FAILURE_REASONS = (
    Reason.BENCHMARK_CHILD_REAP_TIMEOUT,
    Reason.COLLECTOR_JOIN_TIMEOUT,
)

STARTUP_FAILURE_REASONS = (
    Reason.EXPORTER_STARTUP_TIMEOUT,
    Reason.EXPORTER_LAUNCH_FAILED,
    Reason.EXPORTER_IMAGE_MISSING,
    Reason.ENDPOINT_RESOLUTION_FAILED,
)


def is_safe_relative_subpath(value: str) -> bool:
    """Whether ``value`` is a relative POSIX path that stays below its root."""
    if not value or value.startswith(("/", "~")):
        return False
    parts = PurePosixPath(value).parts
    return bool(parts) and not any(part in ("..", "") for part in parts)


def is_finite_number(value: Any) -> TypeGuard[int | float]:
    """Whether ``value`` is a finite real number; bools are not numbers here."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_valid_temperature_c(value: float) -> bool:
    """Shared value domain; scrape and CSV readers own their distinct rejection effects."""
    return math.isfinite(value) and -273.15 <= value <= MAX_TEMPERATURE_C


def dedupe(values: list[str]) -> tuple[str, ...]:
    """First-seen-order deduplication for reason-code accumulation."""
    return tuple(dict.fromkeys(values))


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 digest of the exact bytes at ``path``."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    """Replace ``path`` with serialized JSON and leave no partial file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", text=True)
    try:
        try:
            handle = os.fdopen(fd, "w", encoding="utf-8", closefd=False)
            with handle:
                handle.write(json.dumps(payload, indent=2, sort_keys=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            os.close(fd)
        os.replace(temp_path, path)
    except BaseException:
        Path(temp_path).unlink(missing_ok=True)
        raise
