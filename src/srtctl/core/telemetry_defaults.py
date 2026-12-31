# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The power telemetry default table: which ``telemetry`` block a recipe gets by GPU type.

The table is data, ``configs/telemetry-defaults.yaml`` in the srtctl checkout (srtslurm.yaml
``srtctl_root``, else this repo), so GPU and vendor names live in that one file, never in Python.
A cluster replaces it with srtslurm.yaml ``default_telemetry: <path>`` or switches it off with
``default_telemetry: off``. Each row names GPU types and the block they get::

    - name: example            # used in logs only
      gpu_types: [type-a, type-b]
      telemetry:               # TelemetryConfig keys; srtctl adds enabled and origin
        dcgm_exporter: {container_image: registry#exporter:tag, port: 9401}
        cpu_power_exporter: {port: 9405, source: auto}

``resolve_config_with_defaults`` (core/config.py) looks a recipe up here and fills its block; the
cluster's ``default_gpu_exporter`` / ``default_nvswitch_exporter`` replace or switch off a row's
``dcgm_exporter`` / ``nvswitch_exporter`` (``fill_telemetry_default``).
A table that cannot be read as above fails the submit, naming the file.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from srtctl.contract.failures import FailureCode, SrtFailure
from srtctl.core.cluster_settings import ClusterSettings
from srtctl.core.yaml_io import yaml_load

logger = logging.getLogger(__name__)

TABLE_RELATIVE_PATH = Path("configs") / "telemetry-defaults.yaml"
_ROW_KEYS = frozenset({"name", "gpu_types", "telemetry"})
# srtctl writes these into the filled block; a row that set them would decide for srtctl.
_RESERVED_TELEMETRY_KEYS = frozenset({"enabled", "origin"})


class TelemetryDefaultsError(SrtFailure, ValueError):
    """The power telemetry default table cannot be used."""

    def __init__(self, path: Path, problem: str) -> None:
        super().__init__(
            FailureCode.SETUP_INCOMPLETE,
            f"power telemetry default table {path}: {problem}",
            subcode="telemetry_defaults_invalid",
        )


@dataclass(frozen=True)
class TelemetryDefaultRow:
    """One table row: the ``telemetry`` block recipes on ``gpu_types`` get."""

    name: str
    gpu_types: tuple[str, ...]
    telemetry: Mapping[str, Any]


def normalize_gpu_type(value: object) -> str:
    """A GPU type as the table compares it: trimmed and lower-cased."""
    return str(value or "").strip().lower()


def table_path(cluster_config: Mapping[str, Any]) -> Path | None:
    """The table this cluster uses, or None when srtslurm.yaml switches the default off.

    ``default_telemetry`` unset: the checkout's ``configs/telemetry-defaults.yaml``. A path:
    that file. ``off`` (YAML reads a bare ``off`` as false) or ``false``: no default.

    A relative path is read against the directory of the srtslurm.yaml the cluster config was
    loaded from, which ``load_cluster_config`` records on its result (``source_path``); the file
    is not looked up again here. A mapping that was not loaded from a file (one a caller built)
    has no such directory, so its relative path is used as written, against the working directory.
    """
    setting = cluster_config.get("default_telemetry")
    if setting is False or (isinstance(setting, str) and setting.strip().lower() in ("off", "false")):
        return None
    if not names_a_table(cluster_config):
        return checkout_dir(cluster_config) / TABLE_RELATIVE_PATH
    path = Path(str(setting)).expanduser()
    if not path.is_absolute():
        source_path = cluster_config.source_path if isinstance(cluster_config, ClusterSettings) else None
        path = (Path(source_path).parent if source_path else Path.cwd()) / path
    return path


def names_a_table(cluster_config: Mapping[str, Any]) -> bool:
    """srtslurm.yaml ``default_telemetry`` is a path the cluster wrote (not unset, ``off`` or ``false``).

    Such a table must exist: only the checkout's own table may be missing (an older checkout).
    """
    setting = cluster_config.get("default_telemetry")
    return isinstance(setting, str) and setting.strip().lower() not in ("off", "false")


def checkout_dir(cluster_config: Mapping[str, Any]) -> Path:
    """The srtctl checkout the job runs from: srtslurm.yaml ``srtctl_root``, else this repo."""
    srtctl_root = cluster_config.get("srtctl_root")
    # src/srtctl/core/telemetry_defaults.py -> the repo root that holds bin/ and configs/.
    return Path(srtctl_root) if srtctl_root else Path(__file__).resolve().parent.parent.parent.parent


def load_table(path: Path, *, must_exist: bool = False) -> tuple[TelemetryDefaultRow, ...] | None:
    """The rows of the table at ``path``; None when the file does not exist (an older checkout).

    ``must_exist`` is for a table srtslurm.yaml names (:func:`names_a_table`): a missing file is
    then an error too. Raises :class:`TelemetryDefaultsError` for anything that stops the table
    being used. Cached per state of the file, since every config load on a cluster may ask.
    """
    try:
        stat = path.stat()
    except FileNotFoundError:
        if must_exist:
            raise TelemetryDefaultsError(
                path, "does not exist; srtslurm.yaml default_telemetry names it (a path to a table, or off)"
            ) from None
        return None
    except OSError as exc:
        raise TelemetryDefaultsError(path, f"cannot be read: {exc}") from exc
    return _load_table(str(path), stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=8)
def _load_table(path_text: str, *_state: object) -> tuple[TelemetryDefaultRow, ...]:
    path = Path(path_text)
    try:
        document = yaml_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise TelemetryDefaultsError(path, f"cannot be read: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise TelemetryDefaultsError(path, f"is not UTF-8 text: {exc}") from exc
    except yaml.YAMLError as exc:
        raise TelemetryDefaultsError(path, f"is not valid YAML: {exc}") from exc
    if document is None:
        return ()
    if not isinstance(document, list):
        raise TelemetryDefaultsError(path, "must be a list of rows (name, gpu_types, telemetry)")
    rows: list[TelemetryDefaultRow] = []
    owner: dict[str, str] = {}  # GPU type -> the row that lists it
    names: dict[str, int] = {}  # row name -> its 1-based position
    for index, raw in enumerate(document):
        rows.append(_parse_row(path, index, raw, owner, names))
    return tuple(rows)


def _parse_row(
    path: Path, index: int, raw: object, owner: dict[str, str], names: dict[str, int]
) -> TelemetryDefaultRow:
    where = f"row {index + 1}"
    if not isinstance(raw, Mapping):
        raise TelemetryDefaultsError(path, f"{where} must be a mapping with name, gpu_types and telemetry")
    unknown = sorted(set(map(str, raw)) - _ROW_KEYS)
    missing = sorted(_ROW_KEYS - set(map(str, raw)))
    if unknown or missing:
        detail = "; ".join(
            part
            for part in (
                f"unknown keys {', '.join(unknown)}" if unknown else "",
                f"missing keys {', '.join(missing)}" if missing else "",
            )
            if part
        )
        raise TelemetryDefaultsError(path, f"{where}: {detail}")
    name = raw["name"]
    if not isinstance(name, str) or not name.strip():
        raise TelemetryDefaultsError(path, f"{where}: name must be a non-empty string")
    if name in names:
        raise TelemetryDefaultsError(path, f"{where}: name {name!r} is already used by row {names[name]}")
    names[name] = index + 1
    where = f"row {name!r}"
    gpu_types = raw["gpu_types"]
    if not isinstance(gpu_types, list) or not gpu_types:
        raise TelemetryDefaultsError(path, f"{where}: gpu_types must be a non-empty list")
    normalized: list[str] = []
    for gpu_type in gpu_types:
        key = normalize_gpu_type(gpu_type)
        if not isinstance(gpu_type, str) or not key:
            raise TelemetryDefaultsError(path, f"{where}: every gpu_types entry must be a non-empty string")
        if key in normalized:
            raise TelemetryDefaultsError(path, f"{where}: gpu_types lists {key!r} more than once")
        if key in owner:
            raise TelemetryDefaultsError(
                path, f"gpu_type {key!r} is in row {owner[key]!r} and row {name!r}; a gpu_type may be in one row only"
            )
        owner[key] = name
        normalized.append(key)
    telemetry = raw["telemetry"]
    if not isinstance(telemetry, Mapping):
        raise TelemetryDefaultsError(path, f"{where}: telemetry must be a mapping")
    reserved = sorted(_RESERVED_TELEMETRY_KEYS.intersection(telemetry))
    if reserved:
        raise TelemetryDefaultsError(path, f"{where}: telemetry must not set {', '.join(reserved)}; srtctl sets it")
    _check_telemetry_block(path, where, telemetry)
    return TelemetryDefaultRow(name=name, gpu_types=tuple(normalized), telemetry=dict(telemetry))


def _check_telemetry_block(path: Path, where: str, telemetry: Mapping[str, Any]) -> None:
    """Load the row's block as a recipe ``telemetry`` block, so a typo fails here and not per job.

    The row's ``cpu_power`` gets the checks a recipe's gets. No recipe can set ``cpu_power`` under
    the default (naming it is the recipe's own power choice), so a value that fails them would
    fail every recipe on the row. Its directory must also be one the power energy report counts
    as CPU power (``CPU_SAMPLES_DIRNAMES``).
    """
    from marshmallow import ValidationError as MarshmallowValidationError

    from srtctl.core.schema import TelemetryConfig, cached_schema, cpu_power_problems, telemetry_output_problems

    try:
        block = cached_schema(TelemetryConfig).load({**telemetry, "enabled": True})
    except (MarshmallowValidationError, ValueError, TypeError) as exc:
        detail = exc.normalized_messages() if isinstance(exc, MarshmallowValidationError) else exc
        raise TelemetryDefaultsError(path, f"{where}: telemetry is not a valid telemetry block: {detail}") from exc
    problems = [*cpu_power_problems(block), *telemetry_output_problems(block)]
    if problems:
        raise TelemetryDefaultsError(path, f"{where}: {problems[0]}")
    # The energy report tells CPU samples from GPU samples by the directory name alone.
    from srtctl.core.power.contract import CPU_SAMPLES_DIRNAMES

    cpu_dir = block.cpu_power.storage_subdir
    if Path(cpu_dir).name not in CPU_SAMPLES_DIRNAMES:
        raise TelemetryDefaultsError(
            path,
            f"{where}: telemetry.cpu_power.storage_subdir {cpu_dir!r} must be named "
            f"{' or '.join(CPU_SAMPLES_DIRNAMES)}; the power energy report reads samples under any other "
            "directory name as GPU power",
        )


def find_row(rows: tuple[TelemetryDefaultRow, ...], gpu_type: object) -> TelemetryDefaultRow | None:
    """The row listing ``gpu_type`` (compared trimmed and lower-cased), if any."""
    key = normalize_gpu_type(gpu_type)
    if not key:
        return None
    return next((row for row in rows if key in row.gpu_types), None)
