# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``srtctl target``: what ``--target`` can name, and what one of those machines is."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table
from rich.text import Text

import srtctl
from srtctl.cli import remote
from srtctl.core.config import find_cluster_config_path
from srtctl.core.launcher import DEFAULT_LAUNCHER
from srtctl.core.schema import SSHConfig
from srtctl.core.targets import launcher_for, read_yaml_mapping, target_inventory, user_targets_path
from srtctl.runtime_scripts import ssh_job, target_probe
from srtctl.runtime_scripts.target_probe import ProbeRequest

# nvidia-smi, docker and git may each take their own timeout on a machine in trouble.
PROBE_TIMEOUT_SECONDS = 90


def add_arguments(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="target_action", required=True)
    listing = commands.add_parser("list", help="List the named targets in srtslurm.yaml and your own targets file")
    probe = commands.add_parser(
        "probe", help="Report a target's hardware, driver, Docker, uv and srtctl, without changing it"
    )
    probe.add_argument("target_name", metavar="target", help="`localhost`, a name in `targets`, or an SSH destination")
    for command in (listing, probe):
        command.add_argument("--json", action="store_true", dest="json_output", help="Print JSON")


def list_targets() -> list[dict[str, Any]]:
    """One row per named target, with the launcher it resolves to and whether it is ``default_target``."""
    path = find_cluster_config_path()
    cluster = (read_yaml_mapping(path, "cluster config") if path else None) or {}
    launcher = cluster.get("launcher") or DEFAULT_LAUNCHER
    return [
        {
            "name": entry.name,
            "launcher": launcher_for(entry.config, entry.name, launcher),
            "ssh_host": entry.config.ssh.host if entry.config.ssh else None,
            "default": entry.name == cluster.get("default_target"),
            "description": entry.config.description,
            "source": str(entry.source),
        }
        for _name, entry in sorted(target_inventory(cluster, path).items())
    ]


def probe_target() -> dict[str, Any]:
    """Describe the selected target: this machine, or the one its ``ssh`` names."""
    client = remote.ssh_client()
    if client is None:
        # A job here runs the uv this names, when it is set.
        config, bundle = SSHConfig(host="localhost", uv=os.environ.get(ssh_job.UV_BIN_ENV) or "uv"), None
        root = Path(srtctl.__file__).resolve().parents[2]
        checkout = str(root) if (root / ssh_job.CHECKOUT_MARKER).is_file() else None
    else:
        config, bundle, checkout = client.config, client.bundle, client.config.workdir
    request: ProbeRequest = {
        "uv": config.uv,
        "uv_directories": [*([f"{checkout}/bin"] if checkout else []), *ssh_job.UV_DIRECTORIES],
        "checkout": checkout,
        "checkout_marker": ssh_job.CHECKOUT_MARKER,
        "runtime": f"{ssh_job.RUNTIME_ROOT}/{bundle.digest}" if bundle is not None else None,
        "runtime_marker": ssh_job.COMPLETE,
    }
    if client is None:
        facts = target_probe.probe(request)
    else:
        facts = client.exchange(
            f"SSH probe of {config.host}", json.dumps(request), helper=target_probe, timeout=PROBE_TIMEOUT_SECONDS
        )
    return {"ssh_host": None if client is None else config.host, **facts}


def _yes(ready: bool, detail: str | None) -> str:
    return f"{'yes' if ready else 'no'}{f' ({detail})' if detail else ''}"


def _print_probe(facts: dict[str, Any], console: Console) -> None:
    unknown = "unknown"
    cpu, docker, uv, own = facts["cpu"], facts["docker"], facts["uv"], facts["srtctl"]
    rows = [
        ("SSH host", facts["ssh_host"] or "none: this machine"),
        ("OS", f"{facts['os']['name']} {facts['os']['version'] or ''}, {facts['arch']}"),
        ("CPU", f"{cpu['model'] or unknown}, {cpu['count'] or unknown} logical CPUs"),
        ("Memory", unknown if facts["memory_gib"] is None else f"{facts['memory_gib']} GiB"),
    ]
    for gpu in facts["gpus"]:
        size = unknown if gpu["memory_gib"] is None else f"{gpu['memory_gib']} GiB"
        rows.append(("GPU", f"{gpu['name'] or unknown}, {' '.join(filter(None, (size, gpu['memory_type'])))} memory"))
    if facts["error"] or not facts["gpus"]:
        rows.append(("GPU", facts["error"] or "none found"))
    if facts["driver_version"]:
        rows.append(("NVIDIA driver", f"{facts['driver_version']}, CUDA {facts['cuda_version'] or unknown}"))
    rows += [
        ("Docker", _yes(docker["available"], docker["version"] or docker["error"])),
        ("uv", _yes(uv["available"], f"{uv['version'] or unknown}, {uv['path']}" if uv["path"] else None)),
        ("Python", facts["python"]),
    ]
    if own["checkout"] is not None:
        rows.append(("Checkout", f"{own['checkout']}: {_yes(own['checkout_ready'], own['checkout_commit'])}"))
    if own["runtime"] is not None:
        rows.append(("Uploaded srtctl", f"{own['runtime']}: {_yes(own['runtime_ready'], None)}"))
    for label, value in rows:
        console.print(f"{label + ':':<17}{value}", markup=False, highlight=False, soft_wrap=True)


def _print_list(targets: list[dict[str, Any]], console: Console) -> None:
    if not targets:
        console.print(
            f"No named targets in srtslurm.yaml or {user_targets_path()}. "
            "`localhost` and any SSH destination work without an entry.",
            markup=False,
            soft_wrap=True,
        )
        return
    table = Table("Name", "Launcher", "SSH host", "Description", "Defined in")
    for target in targets:
        name = f"{target['name']} (default)" if target["default"] else target["name"]
        row = (name, target["launcher"], target["ssh_host"], target["description"], target["source"])
        table.add_row(*(Text(value or "-") for value in row))
    console.print(table)


def run_target_command(args: argparse.Namespace, console: Console) -> int:
    if args.target_action == "list":
        targets = list_targets()
        if args.json_output:
            print(json.dumps(targets, indent=2))
        else:
            _print_list(targets, console)
        return 0
    facts = probe_target()
    if args.json_output:
        print(json.dumps(facts, indent=2))
    else:
        _print_probe(facts, console)
    return 0
