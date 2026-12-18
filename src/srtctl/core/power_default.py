# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The NVIDIA power default, decided once at submit and written into the job's runtime config.

``apply_nvidia_power_default`` (``core/config.py``) adds the default to a recipe that made no
power choice and marks it ``origin: nvidia_default_pending``; building the ``SrtConfig`` reads
nothing from the host for it. :func:`decide_power_default` is the one place that decides what
of it can run: it checks the config and the submit host (a local exporter image, the
``bin/cpu-power-exporter`` binary, srtslurm.yaml ``port_bases``), drops what cannot run, and
marks the block ``origin: nvidia_default``. Only ``srtctl apply``, ``dry-run`` and ``render``
call it, through :func:`prepare_power_default`, which also writes the decided block into the
runtime config the job runs, so the job never decides again (docs/power-telemetry.md).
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

from srtctl.core.config import (
    NVIDIA_POWER_DEFAULT,
    cluster_port_bases,
    nvidia_power_default_skip_reason,
    recipe_power_choice,
)
from srtctl.core.schema import (
    TELEMETRY_ORIGIN_NVIDIA_DEFAULT,
    TELEMETRY_ORIGIN_NVIDIA_DEFAULT_PENDING,
    CpuPowerExporterConfig,
    TelemetryConfig,
    TelemetryExporterConfig,
)

if TYPE_CHECKING:
    from srtctl.core.schema import SrtConfig

logger = logging.getLogger(__name__)

# Heads a runtime config whose telemetry block srtctl wrote (config_resolved.yaml, config_<variant>.yaml).
RUNTIME_CONFIG_HEADER = (
    "# Written by srtctl at submit. The telemetry block is srtctl's NVIDIA power default decision\n"
    "# (docs/power-telemetry.md); everything else is the recipe as submitted.\n"
)


@dataclass(frozen=True)
class PowerDefaultDecision:
    """What the NVIDIA power default did for one job.

    Attributes:
        applied: srtctl added the default (the recipe left power to it, on an NVIDIA platform).
        gpu: GPU power telemetry runs.
        cpu: CPU power telemetry (``cpu_power_exporter``) runs.
        reasons: Why a leg or the whole default was dropped, or why it was not applied.
    """

    applied: bool
    gpu: bool
    cpu: bool
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"applied": self.applied, "gpu": self.gpu, "cpu": self.cpu, "reasons": list(self.reasons)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PowerDefaultDecision:
        return cls(
            applied=bool(data.get("applied")),
            gpu=bool(data.get("gpu")),
            cpu=bool(data.get("cpu")),
            reasons=tuple(str(reason) for reason in data.get("reasons") or ()),
        )

    def summary(self) -> str:
        """One line for logs and the dry-run table."""
        legs = f"GPU power {'on' if self.gpu else 'off'}, CPU power {'on' if self.cpu else 'off'}"
        return f"{'applied' if self.applied else 'not applied'} ({legs})"


def _legs(telemetry: TelemetryConfig) -> tuple[bool, bool]:
    return (
        telemetry.enabled and telemetry.dcgm_exporter is not None,
        telemetry.enabled and telemetry.cpu_power_exporter is not None,
    )


def describe_power_default(config: SrtConfig) -> PowerDefaultDecision:
    """The decision a loaded, already decided config carries; reads nothing from the host."""
    telemetry = config.telemetry
    require_power_default_decided(config)
    gpu, cpu = _legs(telemetry)
    if telemetry.origin == TELEMETRY_ORIGIN_NVIDIA_DEFAULT:
        return PowerDefaultDecision(True, gpu, cpu, ("decided at submit (telemetry.origin: nvidia_default)",))
    return PowerDefaultDecision(False, gpu, cpu)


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


def require_power_default_decided(config: SrtConfig) -> None:
    """Raise when an undecided NVIDIA power default reaches code that runs the job."""
    # Compares the origin rather than the property so a stand-in config (tests) passes.
    if config.telemetry.origin == TELEMETRY_ORIGIN_NVIDIA_DEFAULT_PENDING:
        raise RuntimeError(
            "telemetry.origin is nvidia_default_pending: the NVIDIA power default was never decided. "
            "srtctl apply / render decide it and write the job's runtime config (config_resolved.yaml); "
            "run the job from that file, not from the raw recipe"
        )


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


def _gpu_host_blockers(telemetry: TelemetryConfig, *, preflight: bool) -> list[str]:
    exporter = telemetry.dcgm_exporter
    if exporter is None or not preflight:
        # With preflight off the image may exist only on the compute nodes; the telemetry
        # stage checks it there and records exporter_image_missing instead of waiting.
        return []
    from srtctl.core.validation import unavailable_local_container

    if unavailable_local_container(exporter.container_image):
        return [
            (
                f"telemetry.dcgm_exporter.container_image {exporter.container_image!r} is a local container "
                "path that does not exist on this host"
            )
        ]
    return []


def _cpu_host_blockers(config: SrtConfig) -> list[str]:
    if config.telemetry.cpu_power_exporter is None:
        return []
    from srtctl.core.setup_checks import cpu_power_exporter_problem, srtctl_source_dir

    blockers: list[str] = []
    problem = cpu_power_exporter_problem(srtctl_source_dir())
    if problem is not None:
        blockers.append(f"{problem} is missing or cannot run; run make setup ARCH=<compute_arch>")
    try:
        port_bases = cluster_port_bases()
    except ValueError as exc:
        # srtctl apply rejects it with this message before submitting.
        return [*blockers, f"srtslurm.yaml port_bases is invalid: {exc}"]
    return [*blockers, *config._cpu_power_default_port_conflicts(port_bases)]


def decide_power_default(config: SrtConfig, *, preflight: bool) -> tuple[SrtConfig, PowerDefaultDecision]:
    """Decide what of a pending NVIDIA power default can run; the only place that decision is made.

    A whole-run blocker turns the default off and clears both legs; a GPU- or CPU-only
    blocker drops that leg; with no leg left the default is off. Every exit path marks the
    block ``origin: nvidia_default``. A missing local GPU exporter image is a blocker only
    when ``preflight`` is on for this submit (``--no-preflight`` and srtslurm.yaml
    ``preflight: false`` turn it off), since those clusters keep images on the compute nodes.

    A config that is not pending (the recipe's own telemetry, or a block decided earlier) is
    returned unchanged with the decision it already carries; nothing is checked again.
    """
    telemetry = config.telemetry
    if not telemetry.power_default_pending:
        return config, describe_power_default(config)

    decided = dataclasses.replace(telemetry, origin=TELEMETRY_ORIGIN_NVIDIA_DEFAULT)
    whole_run = config._power_default_whole_run_blockers()
    if whole_run:
        logger.warning("NVIDIA power default skipped: %s", "; ".join(whole_run))
        decided = dataclasses.replace(decided, enabled=False, dcgm_exporter=None, cpu_power_exporter=None)
        return _with_telemetry(config, decided), PowerDefaultDecision(
            True, False, False, tuple(f"skipped: {reason}" for reason in whole_run)
        )

    reasons: list[str] = []
    gpu = [*config._power_default_gpu_blockers(), *_gpu_host_blockers(telemetry, preflight=preflight)]
    if gpu:
        logger.warning("NVIDIA power default: GPU power skipped: %s", "; ".join(gpu))
        reasons += [f"GPU power skipped: {reason}" for reason in gpu]
        decided = dataclasses.replace(decided, dcgm_exporter=None)
        # The CPU checks below see the job without the GPU exporter (its port is free again).
        config = _with_telemetry(config, dataclasses.replace(decided, origin=telemetry.origin))

    cpu = _cpu_host_blockers(config)
    if cpu:
        logger.warning("NVIDIA power default: CPU power skipped: %s", "; ".join(cpu))
        reasons += [f"CPU power skipped: {reason}" for reason in cpu]
        decided = dataclasses.replace(decided, cpu_power_exporter=None)

    if decided.dcgm_exporter is None and decided.cpu_power_exporter is None and not decided.cpu_power.enabled:
        logger.warning("NVIDIA power default skipped: neither GPU nor CPU power can run")
        reasons.append("skipped: neither GPU nor CPU power can run")
        decided = dataclasses.replace(decided, enabled=False)

    gpu_on, cpu_on = _legs(decided)
    return _with_telemetry(config, decided), PowerDefaultDecision(True, gpu_on, cpu_on, tuple(reasons))


def decided_telemetry_block(
    recipe_telemetry: Mapping[str, Any] | None, config: SrtConfig, decision: PowerDefaultDecision
) -> dict[str, Any]:
    """The ``telemetry`` block a runtime config carries for a recipe that made no power choice.

    Only the default's keys and the recipe's own tuning keys, never the full ``TelemetryConfig``
    dump: the job may run a newer checkout. The GPU exporter is the one resolved at submit; a
    dropped leg is an explicit null, which keeps the job's loader from adding the cluster
    exporter back. A default that was not applied is written as ``enabled: false`` so the job's
    loader does not add it.
    """
    tuning = copy.deepcopy(dict(recipe_telemetry or {}))
    if not decision.applied:
        return {**tuning, "enabled": False}
    telemetry = config.telemetry
    exporter = telemetry.dcgm_exporter
    cpu_exporter = telemetry.cpu_power_exporter
    return {
        **copy.deepcopy(NVIDIA_POWER_DEFAULT),
        **tuning,
        "enabled": telemetry.enabled,
        "dcgm_exporter": None if exporter is None else _set_fields(TelemetryExporterConfig.Schema().dump(exporter)),
        "cpu_power_exporter": (
            None if cpu_exporter is None else _set_fields(CpuPowerExporterConfig.Schema().dump(cpu_exporter))
        ),
        "origin": TELEMETRY_ORIGIN_NVIDIA_DEFAULT,
    }


def _set_fields(exporter: Mapping[str, Any]) -> dict[str, Any]:
    """An exporter dump without its unset fields.

    Every optional exporter field defaults to ``None``, so leaving it out loads the same exporter;
    written out it would be a blank ``command:`` line in the runtime config. A dropped leg is a
    whole exporter set to null, which ``runtime_config_text`` still writes explicitly.
    """
    return {key: value for key, value in exporter.items() if value is not None}


def runtime_config_text(recipe_text: str, config: SrtConfig, decision: PowerDefaultDecision) -> str:
    """``recipe_text`` with its ``telemetry`` key replaced by the decided block, comments kept.

    A null in the block (a dropped leg) is written as a literal ``null``, not an empty value.
    """
    from srtctl.core.yaml_utils import EXPLICIT_NULL, dump_yaml_with_comments, load_yaml_text_with_comments

    document = load_yaml_text_with_comments(recipe_text)
    recipe_telemetry = document.get("telemetry")
    block = decided_telemetry_block(
        recipe_telemetry if isinstance(recipe_telemetry, Mapping) else None, config, decision
    )
    document["telemetry"] = {key: EXPLICIT_NULL if value is None else value for key, value in block.items()}
    return RUNTIME_CONFIG_HEADER + (dump_yaml_with_comments(document) or "")


def prepare_power_default(
    recipe_text: str | None,
    config: SrtConfig,
    *,
    preflight: bool,
    cluster_config: Mapping[str, Any] | None,
) -> tuple[SrtConfig, PowerDefaultDecision, str | None]:
    """Decide the power default for one submitted job and build its runtime config text.

    ``recipe_text`` is the recipe that would run (the file, an override variant, a sweep
    point). Returns the decided config, the decision, and the runtime config text, which is
    None when the recipe made its own power choice (the recipe runs as written).
    ``cluster_config`` is the srtslurm.yaml the config was loaded with; it names why a
    default was not applied.
    """
    config, decision = decide_power_default(config, preflight=preflight)
    if recipe_text is None:
        return config, decision, None
    raw = yaml.safe_load(recipe_text)
    chosen = recipe_power_choice(raw) if isinstance(raw, Mapping) else None
    if chosen is None or chosen:
        if not decision.applied and chosen:
            decision = dataclasses.replace(decision, reasons=(f"recipe telemetry sets {', '.join(chosen)}",))
        return config, decision, None
    if not decision.applied:
        reason = nvidia_power_default_skip_reason(raw, cluster_config)
        if reason is not None:
            decision = dataclasses.replace(decision, reasons=(reason,))
    return config, decision, runtime_config_text(recipe_text, config, decision)
