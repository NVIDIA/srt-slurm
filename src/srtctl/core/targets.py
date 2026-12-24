# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a command's jobs run: ``--target``, ``default_target``, the ``targets:`` inventory and what each one sets.

``resolve_target`` is the only reader of ``targets`` and ``default_target``. ``selected_target``,
``read_cluster_config`` and ``load_cluster_config`` (``core/config.py``) call it, so everything that
reads srtslurm.yaml sees the selected target's settings as if they were written there.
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
from srtctl.core.schema import SSHConfig, TargetConfig

# This machine, without any ``ssh``. Always a target; an inventory entry of this name adds settings to it.
LOCALHOST = "localhost"
# The job script exports these (`job_config_environment`), so that the orchestrator resolves the same settings.
TARGET_ENV = "SRTCTL_TARGET"
CLUSTER_CONFIG_ENV = "SRTSLURM_CONFIG"
USER_TARGETS_ENV = "SRTCTL_TARGETS_CONFIG"
# srtslurm.yaml keys that choose a target. The selected target's settings are without them: a job sent there must
# not be sent on.
_SELECTION_KEYS = ("default_target", "targets")
# The TargetConfig fields that are about the target itself; every other one is a ClusterConfig field.
_TARGET_ONLY_KEYS = ("description", "ssh")

_cli_target: str | None = None


@dataclass(frozen=True)
class NamedTarget:
    """One inventory entry: its keys as written, and the same validated."""

    name: str
    written: dict[str, Any]
    config: TargetConfig
    source: Path


@dataclass(frozen=True)
class ResolvedTarget:
    """Where a command's jobs run, and the srtslurm.yaml settings that apply there."""

    # None when nothing selects a target: srtslurm.yaml then applies as written.
    name: str | None
    # The SSH machine the whole job runs on; None when jobs start from this one.
    ssh: SSHConfig | None
    # The keys as written, without schema defaults; None when nothing sets any.
    settings: dict[str, Any] | None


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


def _selected_name(cluster: Mapping[str, Any], cluster_path: Path | None) -> tuple[str | None, str]:
    """The target's name and what selected it: ``--target``, else ``SRTCTL_TARGET``, else ``default_target``."""
    if _cli_target is not None:
        return _cli_target, "--target"
    if (name := os.environ.get(TARGET_ENV)) is not None:
        return name or None, TARGET_ENV  # empty: no target, whatever default_target says
    name = cluster.get("default_target")
    if name is not None and not isinstance(name, str):
        raise ClusterConfigError(f"Invalid default_target in {cluster_path}: expected a target name, got {name!r}")
    return name, "default_target"


def user_targets_path() -> Path:
    """The user's own inventory, shared by every srtslurm.yaml."""
    configured = os.environ.get(USER_TARGETS_ENV)
    return Path(configured) if configured else Path.home() / ".config" / "srtctl" / "targets.yaml"


def job_config_environment(cluster_path: Path | None, target: str | None) -> dict[str, str]:
    """What a job script exports so that the orchestrator, in another directory, reads the same settings.

    ``cluster_path`` is the srtslurm.yaml this process found, which it may have found from its own directory, and
    ``target`` the target it resolved. The job gets that one, or none, whatever ``default_target`` says by then.
    """
    environment = {}
    if cluster_path is not None:
        environment[CLUSTER_CONFIG_ENV] = str(cluster_path.absolute())
        environment[TARGET_ENV] = ""
    if target is not None:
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


def resolve_target(cluster: Mapping[str, Any] | None, cluster_path: Path | None = None) -> ResolvedTarget:
    """The selected target and its settings; ``cluster`` itself when none is selected.

    ``cluster`` holds the srtslurm.yaml keys as written, and so do the settings: the target's keys in place
    of the same ones, without the keys that choose a target.

    - ``localhost`` is this machine: ``launcher: host``, unless srtslurm.yaml sets ``docker``.
    - A name in the inventory selects that entry.
    - Any other ``--target`` is an SSH destination: an alias in ``~/.ssh/config`` or ``user@host``.
    """
    base = dict(cluster or {})
    name, selected_by = _selected_name(base, cluster_path)
    if name is None:
        return ResolvedTarget(None, None, None if cluster is None else base)
    entry = target_inventory(base, cluster_path).get(name)
    if entry is not None:
        config, written = entry.config, entry.written
    elif name == LOCALHOST:
        config, written = TargetConfig(), {}
    elif _cli_target is None:
        # Only a name typed now may be an ad hoc SSH destination. A job must not take one for its own machine,
        # and SSH machines that commands use without naming them are configured in `targets`.
        raise ClusterConfigError(
            f"{selected_by} is {name!r}, but no such target is in {cluster_path or 'srtslurm.yaml'} "
            f"or {user_targets_path()}"
        )
    else:
        written = {"ssh": {"host": name}}
        try:
            config = cast(TargetConfig, TargetConfig.Schema().load(written))
        except Exception as e:
            raise ClusterConfigError(f"--target {name!r} is not a target name or an SSH destination: {e}") from e
    settings = {key: value for key, value in base.items() if key not in _SELECTION_KEYS}
    settings |= {key: value for key, value in written.items() if key not in _TARGET_ONLY_KEYS}
    settings["launcher"] = launcher_for(config, name, base.get("launcher") or DEFAULT_LAUNCHER)
    return ResolvedTarget(name, config.ssh, settings)
