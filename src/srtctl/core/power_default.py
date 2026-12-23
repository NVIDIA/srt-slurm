# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The power telemetry default, finished at submit and written into the job's runtime config.

``resolve_config_with_defaults`` (``core/config.py``) fills the default from the table
(``core/telemetry_defaults.py``) into a recipe that made no power choice and marks the block
``origin: default``; building the ``SrtConfig`` drops what the config alone shows cannot run
(``SrtConfig._apply_telemetry_default_gate``) and reads nothing from the host.
:func:`decide_power_default` adds the submit host's checks (a local exporter image, the
``bin/cpu-power-exporter`` binary, srtslurm.yaml ``port_bases``) and drops what fails them.
Only ``srtctl apply``, ``dry-run`` and ``render`` call it, through :func:`prepare_power_default`,
which also writes the decided block into the runtime config the job runs, so the job never
reads the table or decides again (docs/power-telemetry.md).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from srtctl.core.config import cluster_port_bases, recipe_power_choice, telemetry_default_row
from srtctl.core.schema import (
    TELEMETRY_DEFAULT_OFF,
    TELEMETRY_LEG_FIELDS,
    TELEMETRY_ORIGIN_DEFAULT,
    TelemetryConfig,
)

if TYPE_CHECKING:
    from srtctl.core.schema import SrtConfig

logger = logging.getLogger(__name__)

# Starts every runtime config srtctl writes into a render directory (config_resolved.yaml,
# config_<variant>.yaml). `srtctl render` removes an earlier render's runtime configs by this
# line, so a file of the user's in that directory is never taken for one.
RUNTIME_CONFIG_MARKER = "# Written by srtctl at submit."
# Heads a runtime config whose telemetry block srtctl wrote.
RUNTIME_CONFIG_HEADER = (
    f"{RUNTIME_CONFIG_MARKER} The telemetry block is srtctl's power telemetry default decision\n"
    "# (docs/power-telemetry.md); everything else is the recipe as submitted.\n"
)


@dataclass(frozen=True)
class PowerDefaultDecision:
    """What the power telemetry default did for one job.

    Attributes:
        applied: srtctl filled the default (the recipe left power to it and its GPU type has a row).
        legs: The power legs that run (``GPU``, ``CPU``, ``NVSwitch``).
        reasons: Why a leg or the whole default was dropped, or why it was not applied.
    """

    applied: bool
    legs: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()

    @property
    def gpu(self) -> bool:
        return "GPU" in self.legs

    @property
    def cpu(self) -> bool:
        return "CPU" in self.legs

    def to_dict(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "gpu": self.gpu,
            "cpu": self.cpu,
            "nvswitch": "NVSwitch" in self.legs,
            "reasons": list(self.reasons),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PowerDefaultDecision:
        legs = tuple(name for name, key in (("GPU", "gpu"), ("CPU", "cpu"), ("NVSwitch", "nvswitch")) if data.get(key))
        return cls(
            applied=bool(data.get("applied")),
            legs=legs,
            reasons=tuple(str(reason) for reason in data.get("reasons") or ()),
        )

    def summary(self) -> str:
        """One line for logs and the dry-run table."""
        legs = ", ".join(f"{name} power {'on' if name in self.legs else 'off'}" for name in TELEMETRY_LEG_FIELDS)
        return f"{'applied' if self.applied else 'not applied'} ({legs})"


def _gate_reasons(config: SrtConfig) -> tuple[str, ...]:
    return tuple(getattr(config, "_telemetry_default_reasons", ()))


def describe_power_default(config: SrtConfig) -> PowerDefaultDecision:
    """The decision a loaded config carries; reads nothing from the host."""
    legs = tuple(config.telemetry_legs())
    if config.telemetry.from_default:
        return PowerDefaultDecision(True, legs, _gate_reasons(config))
    return PowerDefaultDecision(False, legs)


def load_power_default_record(output_dir: Path, job_id: str, config: SrtConfig) -> dict[str, Any]:
    """The job's power default record: ``power_default`` from ``<job_id>.json``, written at submit.

    A job without that record (a rendered script, a hand-run ``do_sweep``) gets the legs its
    config carries, without reasons.
    """
    try:
        record = json.loads((output_dir / f"{job_id}.json").read_text()).get("power_default")
    except (OSError, TypeError, ValueError, AttributeError):
        record = None
    if isinstance(record, dict):
        return record
    return describe_power_default(config).to_dict()


def _with_telemetry(config: SrtConfig, telemetry: TelemetryConfig) -> SrtConfig:
    """A copy of ``config`` with ``telemetry`` swapped in and the telemetry checks run on it.

    Only the telemetry block changes, so the rest of ``__post_init__`` is not run again: its
    checks passed at load and its warnings (e.g. the sidecar hint) were already printed. The
    copy keeps whatever else the instance carries, such as a lockfile's ``_lock_data``.
    """
    replaced = copy.copy(config)
    object.__setattr__(replaced, "telemetry", telemetry)
    replaced._validate_decided_telemetry()
    return replaced


def _local_image_blockers(name: str, exporter: Any, *, preflight: bool) -> list[str]:
    if exporter is None or not preflight or exporter.binary:
        # With preflight off the image may exist only on the compute nodes; the telemetry
        # stage checks it there and records exporter_image_missing instead of waiting.
        return []
    from srtctl.core.validation import unavailable_local_container

    if unavailable_local_container(exporter.container_image):
        return [
            (
                f"{name}.container_image {exporter.container_image!r} is a local container path that does not "
                "exist on this host"
            )
        ]
    return []


def _port_base_blockers(config: SrtConfig, name: str, exporter: Any) -> list[str]:
    if exporter is None:
        return []
    try:
        port_bases = cluster_port_bases()
    except ValueError as exc:
        # srtctl apply rejects it with this message before submitting.
        return [f"srtslurm.yaml port_bases is invalid: {exc}"]
    return config._default_exporter_port_base_conflicts(name, exporter.port, port_bases)


def _host_blockers(config: SrtConfig, leg: str, *, preflight: bool) -> list[str]:
    """Why a leg of a default-filled block cannot run on the job, from this submit host."""
    telemetry = config.telemetry
    if leg == "GPU":
        exporter = telemetry.dcgm_exporter
        return [
            *_local_image_blockers("telemetry.dcgm_exporter", exporter, preflight=preflight),
            *_port_base_blockers(config, "telemetry.dcgm_exporter", exporter),
        ]
    if leg == "CPU":
        if telemetry.cpu_power_exporter is None:
            return []
        from srtctl.core.setup_checks import cpu_power_exporter_problem, srtctl_source_dir

        blockers: list[str] = []
        problem = cpu_power_exporter_problem(srtctl_source_dir())
        if problem is not None:
            blockers.append(f"{problem} is missing or cannot run; run make setup ARCH=<compute_arch>")
        return [*blockers, *_port_base_blockers(config, "telemetry.cpu_power_exporter", telemetry.cpu_power_exporter)]
    exporter = telemetry.nvswitch_exporter
    return [
        *_local_image_blockers("telemetry.nvswitch_exporter", exporter, preflight=preflight),
        *_port_base_blockers(config, "telemetry.nvswitch_exporter", exporter),
    ]


def decide_power_default(config: SrtConfig, *, preflight: bool) -> tuple[SrtConfig, PowerDefaultDecision]:
    """Finish a default-filled telemetry block on the submit host: drop each leg the host cannot run.

    The load already dropped what the config alone rules out. Here a GPU or NVSwitch exporter
    image that is a local path missing on this host (only when ``preflight`` is on for this
    submit: ``--no-preflight`` and srtslurm.yaml ``preflight: false`` keep images on the compute
    nodes), a missing ``bin/cpu-power-exporter``, and a port the srtslurm.yaml ``port_bases``
    hand to a worker drop that leg; with neither GPU nor CPU power left the block is off.

    A config that is not default-filled (the recipe's own telemetry) is returned unchanged with
    the decision it carries; nothing is checked.
    """
    telemetry = config.telemetry
    if not telemetry.from_default or not telemetry.enabled:
        return config, describe_power_default(config)

    reasons = list(_gate_reasons(config))
    dropped: dict[str, None] = {}
    for leg, attr in TELEMETRY_LEG_FIELDS.items():
        blockers = _host_blockers(config, leg, preflight=preflight)
        if blockers:
            logger.warning("Power telemetry default: %s power skipped: %s", leg, "; ".join(blockers))
            reasons += [f"{leg} power skipped: {reason}" for reason in blockers]
            dropped[attr] = None
    if not dropped:
        return config, PowerDefaultDecision(True, tuple(config.telemetry_legs()), tuple(reasons))

    decided = dataclasses.replace(config.telemetry, **dropped)
    if decided.dcgm_exporter is None and decided.cpu_power_exporter is None and not decided.cpu_power.enabled:
        # NVSwitch power rides on a GPU or CPU leg (_validate_telemetry), so it goes too.
        logger.warning("Power telemetry default skipped: neither GPU nor CPU power can run")
        reasons.append("skipped: neither GPU nor CPU power can run")
        decided = dataclasses.replace(decided, **TELEMETRY_DEFAULT_OFF)
    config = _with_telemetry(config, decided)
    object.__setattr__(config, "_telemetry_default_reasons", tuple(reasons))
    return config, PowerDefaultDecision(True, tuple(config.telemetry_legs()), tuple(reasons))


def decided_telemetry_block(
    recipe_telemetry: Mapping[str, Any] | None, config: SrtConfig, decision: PowerDefaultDecision
) -> dict[str, Any]:
    """The ``telemetry`` block a runtime config carries, so the job's loader adds nothing to it.

    Applied: the recipe's own keys, every value the table row set (anything that differs from
    the ``TelemetryConfig`` defaults), ``enabled``, each leg's exporter as resolved at submit, and
    ``origin: default``. A dropped leg is an explicit null, which keeps the job's loader from adding
    the cluster exporter back; the job never reads the table.

    Not applied, and the recipe wrote ``enabled: true``: the recipe's keys plus each leg as
    resolved at submit (a leg that does not run is an explicit null) and no ``origin``. Naming the
    legs makes the block the recipe's own power choice, so the job's loader does not look the
    default up again. Not applied otherwise: the recipe's keys with ``enabled: false``.
    """
    tuning = copy.deepcopy(dict(recipe_telemetry or {}))
    telemetry = config.telemetry
    if not decision.applied and not telemetry.enabled:
        return {**tuning, "enabled": False}
    dumped = TelemetryConfig.Schema().dump(telemetry)
    legs = {
        attr: None if dumped.get(attr) is None else _set_fields(dumped[attr]) for attr in TELEMETRY_LEG_FIELDS.values()
    }
    if not decision.applied:
        return {**tuning, **legs}
    defaults = TelemetryConfig.Schema().dump(TelemetryConfig())
    block: dict[str, Any] = {key: value for key, value in dumped.items() if key in tuning or value != defaults.get(key)}
    block.update(legs)
    block["enabled"] = telemetry.enabled
    block["origin"] = TELEMETRY_ORIGIN_DEFAULT
    return block


def _set_fields(exporter: Mapping[str, Any]) -> dict[str, Any]:
    """An exporter dump without its unset fields.

    Every optional exporter field defaults to ``None``, so leaving it out loads the same exporter;
    written out it would be a blank ``command:`` line in the runtime config. A dropped leg is a
    whole exporter set to null, which ``runtime_config_text`` still writes explicitly.
    """
    return {key: value for key, value in exporter.items() if value is not None}


def runtime_config_text(
    recipe_text: str, config: SrtConfig, decision: PowerDefaultDecision, *, source: Path | str | None = None
) -> str:
    """``recipe_text`` with its ``telemetry`` key replaced by the decided block, comments kept.

    A null in the block (a dropped leg) is written as a literal ``null``, not an empty value.
    ``source`` names the recipe in the error for one the comment-keeping reader cannot take.
    """
    from srtctl.core.yaml_utils import EXPLICIT_NULL, dump_yaml_with_comments

    # A runtime config submitted again already starts with the header.
    document = _load_recipe_with_comments(recipe_text.removeprefix(RUNTIME_CONFIG_HEADER), source)
    recipe_telemetry = document.get("telemetry")
    block = decided_telemetry_block(
        recipe_telemetry if isinstance(recipe_telemetry, Mapping) else None, config, decision
    )
    document["telemetry"] = {key: EXPLICIT_NULL if value is None else value for key, value in block.items()}
    return RUNTIME_CONFIG_HEADER + (dump_yaml_with_comments(document) or "")


def _load_recipe_with_comments(recipe_text: str, source: Path | str | None) -> Any:
    """The recipe as the comment-keeping reader loads it, or a recipe error that names the problem.

    The recipe itself was loaded with PyYAML, which keeps the last of two equal keys; the
    comment-keeping reader rejects them, and its own message is a multi-line parser trace.
    """
    from ruamel.yaml.constructor import DuplicateKeyError
    from ruamel.yaml.error import MarkedYAMLError
    from ruamel.yaml.error import YAMLError as RuamelYAMLError

    from srtctl.contract.failures import RecipeInvalidError
    from srtctl.core.yaml_utils import load_yaml_text_with_comments

    where = f"recipe {source}" if source is not None else "recipe"
    try:
        return load_yaml_text_with_comments(recipe_text)
    except RuamelYAMLError as exc:
        problem = (exc.problem if isinstance(exc, MarkedYAMLError) else None) or str(exc).splitlines()[0]
        mark = exc.problem_mark if isinstance(exc, MarkedYAMLError) else None
        line = f" at line {mark.line + 1}" if mark is not None else ""
        if isinstance(exc, DuplicateKeyError):
            raise RecipeInvalidError(
                f"{where}: {problem}{line}; a key may be set once in a mapping, remove one of the two"
            ) from exc
        raise RecipeInvalidError(
            f"{where}: cannot be rewritten with the decided telemetry block: {problem}{line}"
        ) from exc


def prepare_power_default(
    recipe_text: str | None,
    config: SrtConfig,
    *,
    preflight: bool,
    cluster_config: Mapping[str, Any] | None,
    source: Path | str | None = None,
) -> tuple[SrtConfig, PowerDefaultDecision, str | None]:
    """Decide the power default for one submitted job and build its runtime config text.

    ``recipe_text`` is the recipe that would run (the file, an override variant, a sweep
    point, a runtime config or lockfile submitted again) and ``source`` the file it came from,
    for error messages. Returns the decided config, the decision, and the runtime config text.
    That text is None when the recipe names its own power components or turns telemetry off:
    the recipe then runs as written. Every other recipe gets one, so the job's loader finds a
    decided block and never looks the default up: a block srtctl filled (``origin: default``,
    also when it is submitted again, so the job runs the legs this host decided), a bare
    ``enabled: true`` the default does not apply to, and a recipe with no power at all.
    ``cluster_config`` is the srtslurm.yaml the config was loaded with; it names why a default
    was not applied.
    """
    filled = config.telemetry.from_default
    config, decision = decide_power_default(config, preflight=preflight)
    if recipe_text is None:
        return config, decision, None
    raw = yaml.safe_load(recipe_text)
    chosen = recipe_power_choice(raw) if isinstance(raw, Mapping) else None
    if not filled:
        if chosen is None or chosen:
            if chosen:
                decision = dataclasses.replace(decision, reasons=(f"recipe telemetry sets {', '.join(chosen)}",))
            return config, decision, None
        _row, reason = telemetry_default_row(raw, cluster_config)
        if reason is not None:
            decision = dataclasses.replace(decision, reasons=(reason,))
    return config, decision, runtime_config_text(recipe_text, config, decision, source=source)
