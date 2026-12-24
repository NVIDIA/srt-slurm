# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a command's jobs run: ``--target``, the ``targets:`` inventory and the settings each one selects.

``resolve_target_cluster_config`` is the only reader of ``targets``. ``read_cluster_config`` and
``load_cluster_config`` (``core/config.py``) call it, so everything that reads srtslurm.yaml sees the
selected target's settings as if they were written there, and nothing else knows targets exist.
"""

from __future__ import annotations

import os
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from srtctl.contract.failures import ClusterConfigError
from srtctl.core.launcher import DEFAULT_LAUNCHER, SINGLE_MACHINE_LAUNCHER, launchers
from srtctl.core.schema import TargetConfig

# This machine, without any ``ssh``. Always a target; an inventory entry of this name adds settings to it.
LOCALHOST = "localhost"
# The job script exports these (`job_config_environment`), so that the orchestrator resolves the same settings.
TARGET_ENV = "SRTCTL_TARGET"
CLUSTER_CONFIG_ENV = "SRTSLURM_CONFIG"
USER_TARGETS_ENV = "SRTCTL_TARGETS_CONFIG"
# srtslurm.yaml keys about reaching a target; they mean nothing to a job that is already there.
DISPATCH_KEYS = ("ssh", "targets")
# TargetConfig fields named differently in ClusterConfig; ``description`` has no counterpart.
_CLUSTER_KEYS = {"environment": "default_environment"}

_cli_target: str | None = None


@dataclass(frozen=True)
class NamedTarget:
    """One inventory entry: its keys as written, and the same validated."""

    name: str
    written: dict[str, Any]
    config: TargetConfig
    source: Path


@contextmanager
def select_target(name: str | None) -> Generator[None]:
    """Resolve the cluster configuration for ``name`` (``--target``) meanwhile; None changes nothing."""
    global _cli_target
    previous = _cli_target
    _cli_target = name if name is not None else previous
    try:
        yield
    finally:
        _cli_target = previous


def selected_target() -> str | None:
    """The target this process resolves settings for: ``--target``, else the one its job was submitted with."""
    return _cli_target if _cli_target is not None else os.environ.get(TARGET_ENV) or None


def user_targets_path() -> Path:
    """The user's own inventory, shared by every srtslurm.yaml."""
    configured = os.environ.get(USER_TARGETS_ENV)
    return Path(configured) if configured else Path.home() / ".config" / "srtctl" / "targets.yaml"


def job_config_environment(cluster_path: Path | None) -> dict[str, str]:
    """What a job script exports so that the orchestrator, in another directory, reads the same settings.

    ``cluster_path`` is the srtslurm.yaml this process found, which it may have found from its own directory.
    """
    environment = {}
    if cluster_path is not None:
        environment[CLUSTER_CONFIG_ENV] = str(cluster_path.absolute())
    if (target := selected_target()) is not None:
        environment[TARGET_ENV] = target
        if (user_targets := user_targets_path()).exists():
            environment[USER_TARGETS_ENV] = str(user_targets.absolute())
    return environment


def read_yaml_mapping(path: Path, what: str) -> dict[str, Any] | None:
    """The mapping in ``path`` as written; None when it is empty.

    Raises:
        ClusterConfigError: The file cannot be read or is not a YAML mapping.
    """
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError) as e:
        raise ClusterConfigError(f"Cannot read {what} {path}: {e}") from e
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ClusterConfigError(f"Invalid {what} {path}: expected a mapping, got {type(raw).__name__}")
    return raw


def _entries(targets: Any, source: Path) -> dict[str, NamedTarget]:
    if targets is None:
        return {}
    if not isinstance(targets, dict):
        raise ClusterConfigError(f"Invalid targets in {source}: expected a mapping of names to settings")
    entries = {}
    for name, written in targets.items():
        name = str(name)
        try:
            if not isinstance(written, dict):
                # Not taken for an entry without settings: that would be this machine's Slurm cluster.
                raise TypeError(
                    f"expected a mapping of settings, got {type(written).__name__}; write {{}} for one without any"
                )
            config = cast(TargetConfig, TargetConfig.Schema().load(written))
            if name == LOCALHOST and config.ssh is not None:
                raise ValueError("localhost is this machine; give an SSH target another name")
            if name == LOCALHOST and config.launcher and not launchers()[config.launcher].supports_ssh:
                raise ValueError(
                    f"localhost runs jobs on this machine, which launcher: {config.launcher} does not; "
                    "give that target another name"
                )
        except Exception as e:
            raise ClusterConfigError(f"Invalid targets.{name} in {source}: {e}") from e
        entries[name] = NamedTarget(name, dict(written), config, source)
    return entries


def target_inventory(cluster: Mapping[str, Any], cluster_path: Path | None) -> dict[str, NamedTarget]:
    """Every named target: the user's file, under the ``targets`` of srtslurm.yaml.

    An entry in srtslurm.yaml replaces the user's of the same name; the two are not merged.
    """
    entries: dict[str, NamedTarget] = {}
    path = user_targets_path()
    if path.exists():
        user = read_yaml_mapping(path, "targets file") or {}
        if unknown := sorted(map(str, set(user) - {"targets"})):
            raise ClusterConfigError(f"Invalid targets file {path}: only `targets` goes here, not {', '.join(unknown)}")
        entries.update(_entries(user.get("targets"), path))
    if cluster_path is not None:
        entries.update(_entries(cluster.get("targets"), cluster_path))
    return entries


def launcher_for(target: TargetConfig, name: str, cluster_launcher: str) -> str:
    """The launcher ``target`` runs under, given the one srtslurm.yaml sets."""
    if target.launcher is not None:
        return target.launcher
    if target.ssh is not None:
        return SINGLE_MACHINE_LAUNCHER
    # `localhost` keeps a launcher that already runs jobs on this machine.
    here = launchers().get(cluster_launcher)
    if name == LOCALHOST and here is not None and not here.supports_ssh:
        return SINGLE_MACHINE_LAUNCHER
    return cluster_launcher


def resolve_target_cluster_config(
    cluster: Mapping[str, Any] | None, cluster_path: Path | None = None
) -> dict[str, Any] | None:
    """The srtslurm.yaml keys that apply to the selected target; ``cluster`` itself when none is selected.

    ``cluster`` holds the keys as written, and so does the result: the target's keys in place of the
    same ones, without ``targets`` and without any other target's ``ssh``.

    - ``localhost`` is this machine: ``launcher: host``, unless srtslurm.yaml sets ``docker``.
    - A name in the inventory selects that entry.
    - Any other ``--target`` is an SSH destination: an alias in ``~/.ssh/config`` or ``user@host``.
    """
    name = selected_target()
    if name is None:
        return None if cluster is None else dict(cluster)
    base = dict(cluster or {})
    entry = target_inventory(base, cluster_path).get(name)
    if entry is not None:
        config, written = entry.config, entry.written
    elif name == LOCALHOST:
        config, written = TargetConfig(), {}
    elif _cli_target is None:
        # A job never runs on an ad hoc SSH target from here: it must not take one for its own machine.
        raise ClusterConfigError(
            f"{TARGET_ENV}={name}, but no such target is in srtslurm.yaml or {user_targets_path()}"
        )
    else:
        written = {"ssh": {"host": name}}
        try:
            config = cast(TargetConfig, TargetConfig.Schema().load(written))
        except Exception as e:
            raise ClusterConfigError(f"--target {name!r} is not a target name or an SSH destination: {e}") from e
    resolved = {key: value for key, value in base.items() if key not in DISPATCH_KEYS}
    for key, value in written.items():
        if key != "description":
            resolved[_CLUSTER_KEYS.get(key, key)] = value
    resolved["launcher"] = launcher_for(config, name, base.get("launcher") or DEFAULT_LAUNCHER)
    return resolved
