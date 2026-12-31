# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The power telemetry default, finished at submit and written into the job's runtime config.

``resolve_config_with_defaults`` (``core/config.py``) fills the default from the table
(``core/telemetry_defaults.py``) into a recipe that made no power choice and marks the block
``origin: default``; building the ``SrtConfig`` judges the merged block from the config alone
(``SrtConfig._apply_telemetry_default_gate``: GPU power is dropped with a warning where the recipe
or cluster cannot support it, anything else that does not validate fails the load) and reads
nothing from the host. :func:`decide_power_default` adds the submit host's checks (a local
exporter image, the ``bin/cpu-power-exporter`` binary, srtslurm.yaml ``port_bases``) and fails the
submit, naming the fix, on any of them.
Only ``srtctl apply``, ``dry-run`` and ``render`` call it, through :func:`prepare_power_default`,
which also writes the decided block into the runtime config the job runs, so the job never
reads the table or decides again (docs/power-telemetry.md).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from srtctl.contract.failures import FailureCode, RecipeInvalidError, SrtFailure
from srtctl.core.config import cluster_port_bases, recipe_power_choice, telemetry_default_row
from srtctl.core.schema import (
    TELEMETRY_DEFAULT_LEG_FIXES,
    TELEMETRY_LEG_FIELDS,
    TELEMETRY_ORIGIN_DEFAULT,
    TelemetryConfig,
    cached_schema,
    telemetry_default_error,
)
from srtctl.core.yaml_io import yaml_load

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

    @property
    def nvswitch(self) -> bool:
        return "NVSwitch" in self.legs

    def to_dict(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "gpu": self.gpu,
            "cpu": self.cpu,
            "nvswitch": self.nvswitch,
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


def describe_power_default(config: SrtConfig) -> PowerDefaultDecision:
    """The decision a loaded config carries; reads nothing from the host."""
    legs = tuple(config.telemetry_legs())
    if config.telemetry.from_default:
        return PowerDefaultDecision(True, legs, config.telemetry_default_reasons)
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


class PowerDefaultError(SrtFailure, ValueError):
    """A default-filled telemetry block cannot run on the job for a reason the submitter can fix."""

    def __init__(self, problems: Sequence[HostProblem]) -> None:
        super().__init__(
            problems[0].code,
            telemetry_default_error([(found.problem, found.fix) for found in problems]),
            subcode="power_default",
        )


@dataclass(frozen=True)
class HostProblem:
    """One thing on the submit host that stops a default leg, how to fix it, and its failure code."""

    problem: str
    fix: str
    code: FailureCode


def _local_image_problems(name: str, cluster_key: str, exporter: Any, *, preflight: bool) -> list[HostProblem]:
    if exporter is None or not preflight or exporter.binary:
        # With preflight off the image may exist only on the compute nodes; the telemetry
        # stage checks it there and records exporter_image_missing instead of waiting.
        return []
    from srtctl.core.validation import unavailable_local_container

    if not unavailable_local_container(exporter.container_image):
        return []
    return [
        HostProblem(
            f"{name}.container_image {exporter.container_image!r} is a local container path that does not "
            "exist on this host",
            f"put the image there, or name one that exists in srtslurm.yaml {cluster_key}.container_image; "
            "if it exists on the compute nodes only, submit with --no-preflight",
            FailureCode.PREFLIGHT_FAILED,
        )
    ]


def _port_problems(
    config: SrtConfig, leg: str, name: str, exporter: Any, port_bases: dict[str, int]
) -> list[HostProblem]:
    if exporter is None:
        return []
    fix = (
        "move srtslurm.yaml port_bases or the Tachometer process exporter off that port, or "
        f"{TELEMETRY_DEFAULT_LEG_FIXES[leg]}"
    )
    return [
        HostProblem(conflict, fix, FailureCode.RECIPE_INVALID)
        for conflict in config.default_exporter_port_base_conflicts(name, exporter.port, port_bases)
    ]


def _host_problems(config: SrtConfig, *, preflight: bool) -> list[HostProblem]:
    """Why a default-filled block cannot run on the job, as far as only this submit host can tell."""
    telemetry = config.telemetry
    problems: list[HostProblem] = []
    if telemetry.cpu_power_exporter is not None:
        from srtctl.core.setup_checks import cpu_power_exporter_problem, srtctl_source_dir

        checkout = srtctl_source_dir()
        problem = cpu_power_exporter_problem(checkout)
        if problem is not None:
            problems.append(
                HostProblem(
                    f"{problem} is missing or cannot run",
                    f"run make setup ARCH=<compute_arch> in the srtctl checkout {checkout}",
                    FailureCode.SETUP_INCOMPLETE,
                )
            )
    exporters = (
        ("GPU", "telemetry.dcgm_exporter", "default_gpu_exporter", telemetry.dcgm_exporter),
        ("NVSwitch", "telemetry.nvswitch_exporter", "default_nvswitch_exporter", telemetry.nvswitch_exporter),
    )
    for _leg, name, cluster_key, exporter in exporters:
        problems += _local_image_problems(name, cluster_key, exporter, preflight=preflight)
    try:
        port_bases = cluster_port_bases()
    except ValueError as exc:
        # srtctl apply rejects it with this message before submitting.
        return [
            *problems,
            HostProblem(
                f"srtslurm.yaml port_bases is invalid: {exc}", "correct port_bases", FailureCode.RECIPE_INVALID
            ),
        ]
    for leg, name, _cluster_key, exporter in (
        *exporters,
        ("CPU", "telemetry.cpu_power_exporter", "", telemetry.cpu_power_exporter),
    ):
        problems += _port_problems(config, leg, name, exporter, port_bases)
    return problems


def decide_power_default(config: SrtConfig, *, preflight: bool) -> tuple[SrtConfig, PowerDefaultDecision]:
    """Finish a default-filled telemetry block on the submit host: fail what the host cannot run.

    The load already judged what the config alone shows (GPU power dropped where the recipe or
    cluster cannot support it, the rest of the merged block validated). Here the submit host
    adds what only it can see, each a :class:`PowerDefaultError` naming the fix: a missing or
    unrunnable ``bin/cpu-power-exporter``, a GPU or NVSwitch exporter image that is a local path
    missing on this host (only when ``preflight`` is on for this submit: ``--no-preflight`` and
    srtslurm.yaml ``preflight: false`` keep images on the compute nodes), and an exporter port the
    srtslurm.yaml ``port_bases`` hand to a worker or the Tachometer process exporter uses.

    A config that is not default-filled (the recipe's own telemetry) is returned unchanged with
    the decision it carries; nothing is checked.
    """
    telemetry = config.telemetry
    if not telemetry.from_default or not telemetry.enabled:
        return config, describe_power_default(config)
    problems = _host_problems(config, preflight=preflight)
    if problems:
        raise PowerDefaultError(problems)
    return config, describe_power_default(config)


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
    schema = cached_schema(TelemetryConfig)
    dumped = schema.dump(telemetry)
    legs = {
        attr: None if dumped.get(attr) is None else _set_fields(dumped[attr]) for attr in TELEMETRY_LEG_FIELDS.values()
    }
    if not decision.applied:
        return {**tuning, **legs}
    defaults = schema.dump(TelemetryConfig())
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
    A lockfile's ``lock:`` section stays last and as written: whatever follows it is dropped when
    the job locks its config again.
    """
    from srtctl.core.lockfile import split_lock_section
    from srtctl.core.yaml_utils import dump_yaml_with_comments

    # A runtime config submitted again already starts with the header.
    recipe, lock_section = split_lock_section(recipe_text.removeprefix(RUNTIME_CONFIG_HEADER))
    document = _load_recipe_with_comments(recipe, source)
    recipe_telemetry = document.get("telemetry")
    if not isinstance(recipe_telemetry, Mapping):
        recipe_telemetry = None
    block = _writable(decided_telemetry_block(recipe_telemetry, config, decision))
    if recipe_telemetry:
        # In place, new keys first: a comment belongs to the key it follows, and the one after the
        # block hangs on the block's last key.
        for key in [key for key in recipe_telemetry if key not in block]:
            del recipe_telemetry[key]
        for key in reversed(block):
            if key not in recipe_telemetry:
                recipe_telemetry.insert(0, key, block[key])
            elif recipe_telemetry[key] != block[key]:
                recipe_telemetry[key] = block[key]
    else:
        document["telemetry"] = block
    return RUNTIME_CONFIG_HEADER + (dump_yaml_with_comments(document) or "") + lock_section


def _writable(value: Any) -> Any:
    """``value`` as the runtime config spells it, so the job's YAML reader gets the same value back.

    A null is written out, and a string that reader would take for something else ("off", "010")
    is quoted; the comment-keeping dumper follows YAML 1.2, where those are plain strings.
    """
    from ruamel.yaml.scalarstring import DoubleQuotedScalarString

    from srtctl.core.yaml_utils import EXPLICIT_NULL

    if value is None:
        return EXPLICIT_NULL
    if isinstance(value, Mapping):
        return {key: _writable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_writable(item) for item in value]
    if isinstance(value, str) and not _reads_as_itself(value):
        return DoubleQuotedScalarString(value)
    return value


def _reads_as_itself(text: str) -> bool:
    import yaml

    try:
        return yaml_load(text) == text
    except yaml.YAMLError:
        return True  # the dumper quotes what is not a plain scalar


def _load_recipe_with_comments(recipe_text: str, source: Path | str | None) -> Any:
    """The recipe as the comment-keeping reader loads it, or a recipe error that names the problem.

    The recipe itself was loaded with PyYAML, which keeps the last of two equal keys; the
    comment-keeping reader rejects them, and its own message is a multi-line parser trace.
    """
    from ruamel.yaml.constructor import DuplicateKeyError
    from ruamel.yaml.error import MarkedYAMLError
    from ruamel.yaml.error import YAMLError as RuamelYAMLError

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
    raw = yaml_load(recipe_text)
    chosen = recipe_power_choice(raw) if isinstance(raw, Mapping) else None
    if not filled:
        if chosen is None or chosen:
            if chosen:
                decision = dataclasses.replace(decision, reasons=(f"recipe telemetry sets {', '.join(chosen)}",))
            return config, decision, None
        _row, reason = telemetry_default_row(raw, cluster_config)
        if reason is not None:
            decision = dataclasses.replace(decision, reasons=(reason,))
    try:
        return config, decision, runtime_config_text(recipe_text, config, decision, source=source)
    except RecipeInvalidError as exc:
        if filled:
            raise
        # The default adds nothing here, so a recipe only the comment-keeping reader rejects runs as written.
        logger.warning("Submitting the recipe as written, without the power telemetry decision: %s", exc)
        return config, decision, None
