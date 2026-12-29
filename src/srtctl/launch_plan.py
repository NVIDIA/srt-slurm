# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``launch_plan.yaml``: every process a rendered job launches, as plain data.

``srtctl render --to DIR`` writes it next to ``render.json``. The plan comes from the
orchestrator's own launch calls: the job runs under ``srtctl.mock`` (srun faked, no
waits) on the planned allocation, and every named srun call becomes one entry per
process, keyed ``<component>/<worker>/<rank>``. Values only known inside the job are
written as tokens. ``docs/launch-plan.md`` is the reference for the format and rules.

Recording (``_record``) runs the orchestrator; everything after it is a pure function
of the recorded launches (``build_launch_plan``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import logging
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
from collections import defaultdict
from collections.abc import Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import yaml

if TYPE_CHECKING:
    from srtctl.cli.do_sweep import SweepOrchestrator
    from srtctl.core.topology import Process

__all__ = [
    "LAUNCH_PLAN_FILENAME",
    "RANDOM_VALUES",
    "SCHEMA_VERSION",
    "Launch",
    "LaunchPlanError",
    "PortRef",
    "Recording",
    "build_launch_plan",
    "dump_launch_plan",
    "generate_launch_plan",
    "normalize_command",
    "scan_ports",
    "write_launch_plan",
]

SCHEMA_VERSION = 1
LAUNCH_PLAN_FILENAME = "launch_plan.yaml"

# The job id the plan is recorded under, written as <job_id>. Long enough to never be a port.
PLAN_JOB_ID = "987654321"

# Values generated fresh on every launch, written as <random>. The launch snapshots reuse them.
RANDOM_VALUES = (
    re.compile(r"(?<=moe_shared_)[0-9a-f]{32}"),
    # Observability nsys: a fresh control-step id and report barrier per wrapped launch.
    re.compile(r'(?<="step": ")[0-9a-f]{32}'),
    re.compile(r"(?<=/profiles/\.stopped/)[0-9a-f]{32}"),
)


class LaunchPlanError(RuntimeError):
    """The recipe's launch could not be written as a launch plan."""


# Slurm commands that start, change or cancel jobs. Recording runs in the user's own
# process (often on a login node), so one that gets past the mock must not run.
_SLURM_COMMANDS = frozenset({"srun", "sbatch", "salloc", "scancel", "scontrol", "sattach"})

# Recording changes process-wide state (working directory, os.environ, signal handlers,
# logging), so two recordings in one process run one after the other.
_RECORD_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Recorded launches: the input of the pure plan builder.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Launch:
    """One recorded srun call.

    ``origin`` is the stage that made it: ``worker``, ``service``, ``telemetry``,
    ``benchmark``, or ``other`` (frontends, eval).
    """

    step: str | None
    origin: str
    argv: tuple[str, ...]
    nodes: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    image: str | None = None
    container: str | None = None
    mounts: tuple[str, ...] = ()


@dataclass(frozen=True)
class Supervisor:
    """A Dynamo sidecar supervisor script (``bash -lc <script>``) and the two commands it starts."""

    engine: tuple[str, ...]
    sidecar: tuple[str, ...] | None
    rank_zero_only: bool


@dataclass(frozen=True)
class ServiceInstance:
    """One instance of a service: ``index`` in its placement, or the worker it is attached to."""

    name: str
    index: int
    process: Process | None
    telemetry: bool


@dataclass(frozen=True)
class Recording:
    """Everything one recorded job gives the plan builder."""

    name: str
    total_nodes: int
    launches: tuple[Launch, ...]
    # Worker step name -> the processes that launch runs (several for one MPI endpoint).
    workers: Mapping[str, tuple[Process, ...]]
    # (mode, index) -> the worker's nodes in rank order.
    endpoint_nodes: Mapping[tuple[str, int], tuple[str, ...]]
    # Service step name -> instance.
    services: Mapping[str, ServiceInstance]
    # Every worker process of the job, for port kinds.
    processes: tuple[Process, ...]
    # Supervisor script -> what it starts.
    supervisors: Mapping[str, Supervisor]
    # Node address -> node name.
    node_of_ip: Mapping[str, str]
    # Host paths written as a token (``<srtctl>``, ``<logs>``), in any order.
    path_tokens: Mapping[str, str]
    job_id: str = PLAN_JOB_ID


# ---------------------------------------------------------------------------
# Commands.
# ---------------------------------------------------------------------------


def _split_command(argv: Sequence[str]) -> tuple[list[str], list[list[str]]]:
    """The head (tokens before the first ``--`` token) and the ``--flag`` groups, in argv order.

    ``--flag=value`` is split on its first ``=``; each ``--flag`` takes the tokens up to
    the next token that starts with ``--``.
    """
    tokens: list[str] = []
    for token in argv:
        if token.startswith("--") and "=" in token:
            tokens.extend(token.split("=", 1))
        else:
            tokens.append(token)
    head: list[str] = []
    groups: list[list[str]] = []
    for token in tokens:
        if token.startswith("--"):
            groups.append([token])
        elif groups:
            groups[-1].append(token)
        else:
            head.append(token)
    return head, groups


def normalize_command(argv: Sequence[str]) -> list[str]:
    """The ``command`` field: the head as one item, then one item per ``--flag`` group sorted by flag.

    The sort is stable, so a repeated flag keeps its order; tokens are joined with
    single spaces, unquoted. The rule knows no program: wrappers stay in the head.
    """
    head, groups = _split_command(argv)
    groups.sort(key=lambda group: group[0])
    return ([" ".join(head)] if head else []) + [" ".join(group) for group in groups]


# ---------------------------------------------------------------------------
# Ports.
# ---------------------------------------------------------------------------

# docs/launch-plan.md repeats these patterns verbatim; tests/test_launch_plan.py keeps the two equal.
# A host is an IPv4 address, ``*``, ``[::]``, or a host name with at least one letter (no ``_``).
_HOST = r"(?P<host>\d{1,3}(?:\.\d{1,3}){3}|\*|\[::\]|[A-Za-z0-9.-]*[A-Za-z][A-Za-z0-9.-]*)"
# A port not followed by a word character or a dot (``:0.5``, ``:8b`` are not ports).
_PORT = r"(?P<port>\d{1,5})(?![\w.])"
# An address starts after ``://`` or after a character that cannot be part of one.
_START = r"(?<![\w.:\[\]*-])"
# ``host:port`` (also inside ``scheme://host:port/...``), or ``:port`` with no host.
_ADDRESS = re.compile(rf"(?:(?<=://)|{_START}){_HOST}:{_PORT}|{_START}:(?P<bare>\d{{1,5}})(?![\w.])")
# Hosts that mean "this process's own listener".
_SERVE_HOSTS = frozenset({"0.0.0.0", "*", "[::]"})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1"})
# Origins whose processes only connect: a port they get without a host belongs to a server
# whose host they get separately (the benchmark's SRT_FRONTEND_PORT), so they serve nothing.
_CLIENT_ORIGINS = frozenset({"benchmark"})


@dataclass(frozen=True)
class PortRef:
    """One port found in a flag or env value; ``host`` is None when it is written without one."""

    source: str
    port: int
    host: str | None

    @property
    def serves(self) -> bool:
        return self.host is None or self.host in _SERVE_HOSTS


def _names_port(name: str) -> bool:
    """Whether ``name`` contains the word ``port`` (split on non-alphanumerics and camelCase)."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    return any(word.lower() == "port" for word in re.split(r"[^A-Za-z0-9]+", spaced))


def _as_port(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        port = value
    elif isinstance(value, str) and value.isdigit():
        port = int(value)
    else:
        return None
    return port if 1 <= port <= 65535 else None


def _leaf_ports(name: str, value: object) -> list[tuple[int, str | None]]:
    """Ports in one scalar value: the whole value under a port name, else every address in it."""
    port = _as_port(value) if _names_port(name) else None
    if port is not None:
        return [(port, None)]
    if not isinstance(value, str):
        return []
    found: list[tuple[int, str | None]] = []
    for match in _ADDRESS.finditer(value):
        if match.group("bare") is not None:
            port = _as_port(match.group("bare"))
            host = None
        else:
            port = _as_port(match.group("port"))
            host = match.group("host")
        if port is not None:
            found.append((port, host))
    return found


def _json_leaves(source: str, name: str, value: object) -> Iterator[tuple[str, str, object]]:
    """``(source, name, scalar)`` for every scalar in a JSON value, with dotted keys."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _json_leaves(f"{source}.{key}", str(key), item)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _json_leaves(f"{source}.{index}", name, item)
    else:
        yield source, name, value


def _source_ports(source: str, name: str, values: Sequence[str]) -> list[PortRef]:
    """Every port in one source; several get ``[i]`` suffixes in the order written."""
    found: list[tuple[str, int, str | None]] = []
    for value in values:
        parsed: object = None
        if value.lstrip().startswith(("{", "[")):
            with contextlib.suppress(ValueError):
                parsed = json.loads(value)
        if isinstance(parsed, dict | list):
            for leaf_source, leaf_name, leaf in _json_leaves(source, name, parsed):
                found.extend((leaf_source, port, host) for port, host in _leaf_ports(leaf_name, leaf))
        else:
            found.extend((source, port, host) for port, host in _leaf_ports(name, value))
    counts: dict[str, int] = defaultdict(int)
    for leaf_source, _, _ in found:
        counts[leaf_source] += 1
    seen: dict[str, int] = defaultdict(int)
    refs: list[PortRef] = []
    for leaf_source, port, host in found:
        if counts[leaf_source] > 1:
            refs.append(PortRef(f"{leaf_source}[{seen[leaf_source]}]", port, host))
            seen[leaf_source] += 1
        else:
            refs.append(PortRef(leaf_source, port, host))
    return refs


def scan_ports(argv: Sequence[str], env: Mapping[str, str]) -> list[PortRef]:
    """The ports of one process: its ``--flag`` values and env values (the command head is not read)."""
    _, groups = _split_command(argv)
    by_flag: dict[str, list[str]] = defaultdict(list)
    for flag, *values in groups:
        by_flag[flag].extend(values)
    refs: list[PortRef] = []
    for flag, values in by_flag.items():
        refs.extend(_source_ports(f"flag:{flag}", flag, values))
    for name, value in env.items():
        refs.extend(_source_ports(f"env:{name}", name, [value]))
    return refs


def _allocated_kinds(processes: Sequence[Process]) -> dict[int, set[str]]:
    """Port -> the ``Process`` fields (minus ``_port``) it was allocated as."""
    kinds: dict[int, set[str]] = defaultdict(set)
    for process in processes:
        for item in dataclasses.fields(process):
            value = getattr(process, item.name)
            if item.name.endswith("_port") and isinstance(value, int) and value > 0:
                kinds[value].add(item.name.removesuffix("_port"))
    return kinds


def _fixed_kinds() -> dict[int, set[str]]:
    """Port -> the fixed ``*_PORT`` constants of ``srtctl.ports`` (lower case, minus ``_PORT``) it equals."""
    from srtctl import ports

    kinds: dict[int, set[str]] = defaultdict(set)
    for name, value in vars(ports).items():
        if name.endswith("_PORT") and isinstance(value, int) and not isinstance(value, bool):
            kinds[value].add(name.removesuffix("_PORT").lower())
    return kinds


def _unique(table: Mapping[int, set[str]], port: int) -> str | None:
    names = table.get(port)
    return next(iter(names)) if names and len(names) == 1 else None


# ---------------------------------------------------------------------------
# Tokens.
# ---------------------------------------------------------------------------


class _Tokens:
    """Writes run-specific values as tokens: paths, node addresses, the job id, random values."""

    def __init__(self, recording: Recording) -> None:
        # Longest first, so a path inside another is replaced by its own token.
        paths = sorted(recording.path_tokens.items(), key=lambda item: -len(item[0]))
        self._paths = [(re.compile(rf"(?<![\w.-]){re.escape(path)}(?![\w.-])"), token) for path, token in paths if path]
        self._ips = [
            (re.compile(rf"(?<![\d.]){re.escape(ip)}(?!\.?\d)"), f"<ip:{node}>")
            for ip, node in sorted(recording.node_of_ip.items(), key=lambda item: -len(item[0]))
        ]
        self._job_id = re.compile(rf"(?<!\d){re.escape(recording.job_id)}(?!\d)")

    def __call__(self, text: str) -> str:
        for pattern, token in [*self._paths, *self._ips]:
            text = pattern.sub(token, text)
        text = self._job_id.sub("<job_id>", text)
        for pattern in RANDOM_VALUES:
            text = pattern.sub("<random>", text)
        return text


def _natural_key(text: str) -> list[str | int]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]


# ---------------------------------------------------------------------------
# The plan builder.
# ---------------------------------------------------------------------------


@dataclass
class _Entry:
    """One process of the plan before its fields are written."""

    base: str  # <component>/<worker>/<rank>
    argv: tuple[str, ...]
    node: str | None
    gpus: list[int] | None
    launch: Launch
    # The allocation this process was given (empty for processes outside the worker topology).
    own: tuple[Process, ...] = ()
    dp_rank: int | None = None
    engine_id: int = 0
    key: str = ""
    refs: list[PortRef] = field(default_factory=list)


_RELAUNCH = re.compile(r"(?P<step>.+)_r\d+")
_INDEXED_STEP = re.compile(r"(?P<name>.+)_(?P<index>\d+)")


def _find_supervisor(argv: Sequence[str], supervisors: Mapping[str, Supervisor]) -> tuple[int, Supervisor] | None:
    for i in range(len(argv) - 2):
        if argv[i] == "bash" and argv[i + 1] == "-lc" and argv[i + 2] in supervisors:
            return i, supervisors[argv[i + 2]]
    return None


def _node_rank(recording: Recording, process: Process) -> int:
    """The position of the process's node in its worker (``Process.node_rank`` holds the DP rank for some engines)."""
    return recording.endpoint_nodes[(process.endpoint_mode, process.endpoint_index)].index(process.node)


def _process_entry(base: str, argv: tuple[str, ...], launch: Launch, process: Process) -> _Entry:
    """An entry run by a process of the worker topology (or by a service attached to one), on its node and GPUs."""
    return _Entry(
        base=base,
        argv=argv,
        node=process.node,
        gpus=sorted(process.gpu_indices),
        launch=launch,
        own=(process,),
        dp_rank=process.dp_rank,
        engine_id=process.engine_id,
    )


def _process_entries(recording: Recording, launch: Launch, processes: Sequence[Process]) -> Iterator[_Entry]:
    """A worker launch: one engine entry per process, and a sidecar entry where a sidecar starts."""
    found = _find_supervisor(launch.argv, recording.supervisors)
    engine_argv = launch.argv
    sidecar_argv: tuple[str, ...] | None = None
    rank_zero_only = False
    if found is not None:
        at, supervisor = found
        prefix, suffix = launch.argv[:at], launch.argv[at + 3 :]
        engine_argv = (*prefix, *supervisor.engine, *suffix)
        if supervisor.sidecar is not None:
            sidecar_argv = (*prefix, *supervisor.sidecar, *suffix)
        rank_zero_only = supervisor.rank_zero_only
    for position, process in enumerate(processes):
        mode, index, rank = process.endpoint_mode, process.endpoint_index, _node_rank(recording, process)
        yield _process_entry(f"{mode}/{index}/{rank}", engine_argv, launch, process)
        # A rank-zero-only sidecar starts in the first task of the step: the endpoint's leader.
        if sidecar_argv is not None and (position == 0 or not rank_zero_only):
            yield _process_entry(f"{mode}-sidecar/{index}/{rank}", sidecar_argv, launch, process)


def _entries(recording: Recording) -> list[_Entry]:
    """Every process of the plan, in launch order, with its 3-part key."""
    entries: list[_Entry] = []
    seen: set[str] = set()
    for launch in recording.launches:
        step = launch.step
        # Unnamed steps are internal one-shots (host setup, model staging, clone/build, postprocess);
        # the telemetry stage's are observers (tachometer, exporters, power identity).
        if not step or launch.origin == "telemetry" or step in seen:
            continue
        seen.add(step)
        relaunch = _RELAUNCH.fullmatch(step)
        if relaunch is not None and relaunch.group("step") in recording.workers:
            continue
        if step in recording.workers:
            entries.extend(_process_entries(recording, launch, recording.workers[step]))
            continue
        if step in recording.services:
            instance = recording.services[step]
            if instance.telemetry:
                continue
            process = instance.process
            if process is None:
                node = launch.nodes[0] if launch.nodes else None
                base = f"{instance.name}/0/{instance.index}"
                entries.append(_Entry(base=base, argv=launch.argv, node=node, gpus=None, launch=launch))
            else:
                # Attached to a worker (placement.per: worker): keyed and placed like that worker's process.
                mode, index, rank = process.endpoint_mode, process.endpoint_index, _node_rank(recording, process)
                entries.append(_process_entry(f"{mode}-{instance.name}/{index}/{rank}", launch.argv, launch, process))
            continue
        if launch.origin in ("worker", "service"):
            raise LaunchPlanError(f"step {step!r} matches no {launch.origin} of the job's topology")
        indexed = _INDEXED_STEP.fullmatch(step)
        component, worker = (indexed.group("name"), indexed.group("index")) if indexed else (step, "0")
        nodes = list(dict.fromkeys(launch.nodes)) or [None]
        for rank, node in enumerate(nodes):
            entries.append(
                _Entry(base=f"{component}/{int(worker)}/{rank}", argv=launch.argv, node=node, gpus=None, launch=launch)
            )
    return entries


def _assign_keys(entries: Sequence[_Entry]) -> None:
    """The 3-part key, plus a 4th part (``dp<r>``, ``e<k>``, ``dp<r>-e<k>``) where one slot runs several processes."""
    slots: dict[str, list[_Entry]] = defaultdict(list)
    for entry in entries:
        slots[entry.base].append(entry)
    for base, group in slots.items():
        dp_varies = len({entry.dp_rank for entry in group}) > 1
        engine_varies = len({entry.engine_id for entry in group}) > 1
        for entry in group:
            parts: list[str] = []
            if len(group) > 1 and dp_varies and entry.dp_rank is not None:
                parts.append(f"dp{entry.dp_rank}")
            if len(group) > 1 and engine_varies:
                parts.append(f"e{entry.engine_id}")
            entry.key = f"{base}/{'-'.join(parts)}" if parts else base
    counts: dict[str, int] = defaultdict(int)
    for entry in entries:
        counts[entry.key] += 1
    duplicates = sorted(key for key, count in counts.items() if count > 1)
    if duplicates:
        raise LaunchPlanError(f"several processes share the key {', '.join(duplicates)}")


def _env(entry: _Entry) -> dict[str, str]:
    return dict(entry.launch.env)


def build_launch_plan(recording: Recording, *, srtctl_version: str) -> dict[str, Any]:
    """The launch plan of a recorded job, as the dict written to ``launch_plan.yaml``."""
    tokens = _Tokens(recording)
    entries = _entries(recording)
    _assign_keys(entries)

    allocated = _allocated_kinds(recording.processes)
    fixed = _fixed_kinds()
    nodes = set(recording.node_of_ip.values())

    def kind_of(entry: _Entry, port: int) -> str | None:
        return _unique(_allocated_kinds(entry.own), port) or _unique(allocated, port) or _unique(fixed, port)

    def serves(entry: _Entry, ref: PortRef) -> bool:
        return ref.serves and entry.launch.origin not in _CLIENT_ORIGINS

    servers: dict[tuple[str, int], list[tuple[str, str]]] = defaultdict(list)
    for entry in entries:
        entry.refs = scan_ports(entry.argv, _env(entry))
        if entry.node is not None:
            for ref in entry.refs:
                if serves(entry, ref):
                    servers[(entry.node, ref.port)].append((entry.key, ref.source))
    by_key = {entry.key: entry for entry in entries}

    def node_of_host(host: str, own_node: str | None) -> str | None:
        if host in _LOOPBACK_HOSTS:
            return own_node
        if host in nodes:
            return host
        return recording.node_of_ip.get(host)

    def describe(entry: _Entry, ref: PortRef) -> str:
        kind = kind_of(entry, ref.port)
        if serves(entry, ref):
            return f"{ref.port} (serves, {kind})" if kind else f"{ref.port} (serves)"
        if ref.host is None:
            # A client's port: its host is given separately, so there is nothing to point at.
            return f"{ref.port} ({kind})" if kind else str(ref.port)
        text = f"{tokens(ref.host)}:{ref.port}"
        target_node = node_of_host(ref.host, entry.node)
        if target_node is not None:
            others = [(key, source) for key, source in servers.get((target_node, ref.port), []) if key != entry.key]
            if len({key for key, _ in others}) == 1:
                target = others[0][0]
                source = min((source for _, source in others), key=_natural_key)
                text += f" -> {target} {source}"
                kind = kind_of(by_key[target], ref.port)
        return f"{text} ({kind})" if kind else text

    processes: dict[str, Any] = {}
    for entry in sorted(entries, key=lambda item: _natural_key(item.key)):
        launch = entry.launch
        env = _env(entry)
        ports = {ref.source: describe(entry, ref) for ref in entry.refs}
        processes[entry.key] = {
            "command": [tokens(item) for item in normalize_command(entry.argv)],
            "env": {name: tokens(env[name]) for name in sorted(env)},
            "gpus": entry.gpus,
            "node": entry.node,
            "paths": {
                "container": tokens(launch.container) if launch.container else None,
                "image": tokens(launch.image) if launch.image else None,
                "mounts": sorted({tokens(mount) for mount in launch.mounts}),
            },
            "ports": {source: ports[source] for source in sorted(ports, key=_natural_key)},
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "srtctl": srtctl_version,
        "job": {"name": recording.name, "total_nodes": recording.total_nodes},
        "processes": processes,
    }


# ---------------------------------------------------------------------------
# YAML.
# ---------------------------------------------------------------------------


# libyaml escapes supplementary Unicode in literal blocks, changing the plan on disk.
class _PlanDumper(yaml.SafeDumper):
    """Safe YAML with multi-line strings (scripts) as literal blocks and no anchors (each entry stands alone)."""

    def ignore_aliases(self, data: Any) -> bool:
        return True


def _represent_str(dumper: _PlanDumper, data: str) -> yaml.ScalarNode:
    style = "|" if "\n" in data else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=style)


_PlanDumper.add_representer(str, _represent_str)


def dump_launch_plan(plan: Mapping[str, Any]) -> str:
    """``launch_plan.yaml`` text: keys in the plan's own order, one line per value."""
    return yaml.dump(
        dict(plan),
        Dumper=_PlanDumper,
        sort_keys=False,
        default_flow_style=False,
        width=float("inf"),
        allow_unicode=True,
    )


def srtctl_version() -> str:
    """``<version> (<commit>)``, as ``srtctl --version`` names this build."""
    from srtctl.version import package_version, source_commit

    commit = source_commit()
    return f"{package_version()} ({commit})" if commit else package_version()


# ---------------------------------------------------------------------------
# Recording: run the orchestrator on the planned allocation with srun faked.
# ---------------------------------------------------------------------------


def node_ip(index: int) -> str:
    """The address node ``index`` is recorded with (198.18.0.0/15, the benchmarking range)."""
    return f"198.18.{index // 250}.{index % 250 + 1}"


@contextlib.contextmanager
def _quiet(errors: list[str]) -> Generator[None]:
    """Keep the orchestrator off the caller's stdout and log; keep its errors for a failure message.

    Its stdout is dropped (``render`` prints only the script path there), log records
    below ERROR are dropped and ERROR records are kept in ``errors``. The SIGINT and
    SIGTERM handlers the orchestrator installs are restored afterwards.
    """

    class _Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            errors.append(record.getMessage())

    root = logging.getLogger()
    handlers, disabled = root.handlers[:], logging.root.manager.disable
    signals = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    root.handlers = [_Keep(logging.ERROR)]
    logging.disable(logging.WARNING)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        logging.disable(disabled)
        root.handlers = handlers
        for sig, handler in signals.items():
            if handler is not None:
                signal.signal(sig, handler)


@contextlib.contextmanager
def _job_start(srtctl_source: Path, environment: Mapping[str, str]) -> Generator[None]:
    """The orchestrator's process state at job start, as the sbatch script sets it up.

    The script exports the recipe's environment and ``SRTCTL_SOURCE_DIR``, then runs
    the orchestrator from the srtctl source directory, so relative recipe paths and
    the cluster's ``srtslurm.yaml`` resolve the same way here.
    """
    prior_cwd = Path.cwd()
    with patch.dict(os.environ, {**environment, "SRTCTL_SOURCE_DIR": str(srtctl_source)}):
        if srtctl_source.is_dir():
            os.chdir(srtctl_source)
        try:
            yield
        finally:
            os.chdir(prior_cwd)


@contextlib.contextmanager
def _no_real_slurm(escaped: list[str]) -> Generator[None]:
    """Refuse to start a Slurm command the mock did not replace, and keep its name in ``escaped``.

    The mock replaces ``start_srun_process`` in the modules it knows. A launch from
    any other module reaches ``subprocess.Popen``; it is refused here and the
    recording fails, even when the orchestrator catches the error.
    """
    real_popen = subprocess.Popen

    class _Guarded(real_popen):  # type: ignore[valid-type, misc]
        def __init__(self, args: Any, *rest: Any, **kwargs: Any) -> None:
            argv = args.split() if isinstance(args, str) else [str(arg) for arg in args]
            program = Path(argv[0]).name if argv else ""
            if program in _SLURM_COMMANDS:
                escaped.append(program)
                raise LaunchPlanError(f"the recording tried to run a real {program}: {shlex.join(argv)}")
            super().__init__(args, *rest, **kwargs)

    with patch.object(subprocess, "Popen", _Guarded):
        yield


@contextlib.contextmanager
def _as_given_paths() -> Generator[None]:
    """Write model and image paths as given when they do not exist here (``srtctl dry-run`` does the same)."""
    from srtctl.core import runtime

    resolve_model, resolve_image = runtime.resolve_model_path, runtime.resolve_container_image

    def model_path(path: str) -> tuple[Path, bool]:
        try:
            return resolve_model(path)
        except (FileNotFoundError, ValueError):
            return Path(os.path.expandvars(path)), path.startswith("hf:")

    def container_image(image: str) -> Path:
        try:
            return resolve_image(image)
        except (FileNotFoundError, ValueError):
            return Path(os.path.expandvars(image))

    with (
        patch.object(runtime, "resolve_model_path", model_path),
        patch.object(runtime, "resolve_container_image", container_image),
    ):
        yield


@contextlib.contextmanager
def _recording_supervisors(supervisors: dict[str, Supervisor]) -> Generator[None]:
    """Record every sidecar supervisor script a backend builds, with the engine and sidecar commands in it."""
    import srtctl.backends  # noqa: F401 - registers every backend module before the scan below
    from srtctl.backends import sidecar as sidecar_module

    original = sidecar_module.build_sidecar_launch_command

    def build(**kwargs: Any) -> list[str]:
        argv = original(**kwargs)
        sidecar = kwargs.get("sidecar")
        supervisors[argv[-1]] = Supervisor(
            engine=tuple(kwargs["engine"]),
            sidecar=tuple(sidecar) if sidecar is not None else None,
            # global_zero starts the sidecar in the step's first task only (the leader node);
            # all and local_zero start one on every node.
            rank_zero_only=kwargs.get("sidecar_ranks", "all") == "global_zero",
        )
        return argv

    modules = [
        module
        for name, module in list(sys.modules.items())
        if name.startswith("srtctl.") and getattr(module, "build_sidecar_launch_command", None) is original
    ]
    with contextlib.ExitStack() as stack:
        for module in modules:
            stack.enter_context(patch.object(module, "build_sidecar_launch_command", build))
        yield


def _launch(call: Mapping[str, Any], origin_of: Mapping[str, str]) -> Launch:
    env = {str(k): str(v) for k, v in (call.get("srun_export_env") or {}).items()}
    # The bash wrapper exports env_to_set and then unsets env_to_unset; a launch without it does neither.
    if call.get("use_bash_wrapper", True):
        env.update({str(k): str(v) for k, v in (call.get("env_to_set") or {}).items()})
        for name in call.get("env_to_unset") or ():
            env.pop(name, None)
    image = call.get("container_image")
    mounts = (
        tuple(f"{host}:{str(target).split(':', 1)[0]}" for host, target in (call.get("container_mounts") or {}).items())
        if image
        else ()
    )
    return Launch(
        step=call.get("step_name"),
        origin=origin_of.get(call.get("launched_from", ""), "other"),
        argv=tuple(str(item) for item in call["command"]),
        nodes=tuple(call.get("nodelist") or ()),
        env=env,
        image=str(image) if image else None,
        container=call.get("container_name"),
        mounts=mounts,
    )


def _worker_steps(orchestrator: SweepOrchestrator) -> dict[str, tuple[Process, ...]]:
    """Worker step name -> processes, named the way the worker stage names its launches."""
    from srtctl.cli.mixins.worker_stage import worker_step_name

    steps: dict[str, tuple[Process, ...]] = {}
    for (mode, index, _engine), processes in orchestrator.worker_endpoint_groups().items():
        if orchestrator.config.backend_for_role(mode).get_srun_config().launch_per_endpoint:
            steps[worker_step_name(mode, index, processes[0].node)] = tuple(processes)
        else:
            for process in processes:
                name = worker_step_name(mode, index, process.node, 0, process.engine_id, process.dp_rank)
                steps[name] = (process,)
    return steps


def _service_steps(orchestrator: SweepOrchestrator) -> dict[str, ServiceInstance]:
    """Service step name -> instance, named the way the service stage names its launches."""
    from srtctl.cli.mixins.service_stage import service_step_name
    from srtctl.services.implicit import effective_services
    from srtctl.services.registry import get_service_kind

    steps: dict[str, ServiceInstance] = {}
    for entry in effective_services(orchestrator.config):
        service = entry.service
        if service.external:
            continue
        telemetry = get_service_kind(service.type).telemetry
        placed = orchestrator.service_instances(service)
        for index, (node, process) in enumerate(placed):
            steps[service_step_name(service, node, len(placed), process)] = ServiceInstance(
                name=service.name, index=index, process=process, telemetry=telemetry
            )
    return steps


def _record(config_path: Path, *, srtctl_source: Path, serve_only: bool) -> Recording:
    from srtctl.cli.mixins.benchmark_stage import BenchmarkStageMixin
    from srtctl.cli.mixins.service_stage import ServiceStageMixin
    from srtctl.cli.mixins.telemetry_stage import TelemetryStageMixin
    from srtctl.cli.mixins.worker_stage import WorkerStageMixin
    from srtctl.cli.submit import render_placement
    from srtctl.core.config import load_config
    from srtctl.core.slurm import resolve_container_name
    from srtctl.mock import MockOptions, run_mock_sweep

    origin_of = {
        WorkerStageMixin.__module__: "worker",
        ServiceStageMixin.__module__: "service",
        TelemetryStageMixin.__module__: "telemetry",
        BenchmarkStageMixin.__module__: "benchmark",
    }
    package_dir = Path(__file__).resolve().parent
    checkout = package_dir.parent.parent

    calls: list[dict[str, Any]] = []
    escaped: list[str] = []
    orchestrators: list[SweepOrchestrator] = []
    supervisors: dict[str, Supervisor] = {}
    errors: list[str] = []

    def on_srun(call: dict[str, Any]) -> None:
        # Named at launch time: the name depends on the environment the orchestrator runs in.
        call["container_name"] = resolve_container_name(
            call.get("container_image"),
            reuse_container=bool(call.get("reuse_container")),
            srun_options=call.get("srun_options"),
            srun_export_env=call.get("srun_export_env"),
            job_id=PLAN_JOB_ID,
        ).name
        calls.append(call)

    with _RECORD_LOCK, _quiet(errors), _no_real_slurm(escaped), _as_given_paths():
        config = load_config(config_path)
        placement = render_placement(config)
        if placement["heterogeneous"]:
            raise LaunchPlanError("a heterogeneous job has no launch plan in schema 1")
        total_nodes = int(placement["total_nodes"])
        nodelist = tuple(f"node{i}" for i in range(total_nodes))
        node_ips = {node: node_ip(i) for i, node in enumerate(nodelist)}
        environment = {key: str(value) for key, value in config.dynamo.get_wheel_environment().items()}
        environment.update({key: str(value) for key, value in config.environment.items()})
        with (
            tempfile.TemporaryDirectory(prefix="srtctl-launch-plan-") as tmp,
            _job_start(srtctl_source, environment),
            _recording_supervisors(supervisors),
            # Power telemetry waits for its readiness files, which no process writes here.
            patch("srtctl.core.power.session.PowerTelemetrySession.start_and_wait_for_readiness", return_value=True),
        ):
            output_dir = Path(tmp).resolve() / "output"
            exit_code = run_mock_sweep(
                config_path=config_path,
                output_dir=output_dir,
                job_id=PLAN_JOB_ID,
                options=MockOptions(
                    child_duration_s=0.0,
                    phase_pause_s=0.0,
                    nodelist=nodelist,
                    hostname_ips=node_ips,
                    on_srun=on_srun,
                    end_manual_hold=True,
                    serve_only=serve_only,
                    on_orchestrator=orchestrators.append,
                ),
            )
            if escaped:
                raise LaunchPlanError(f"the recording tried to run a real {escaped[0]}; the mock does not cover it")
            if exit_code != 0:
                detail = f": {errors[-1]}" if errors else ""
                raise LaunchPlanError(f"the orchestrator exited with code {exit_code} under the mock{detail}")
            orchestrator = orchestrators[0]
            path_tokens = {
                str(package_dir): "<srtctl>/src/srtctl",
                str(srtctl_source): "<srtctl>",
                str(output_dir / "logs"): "<logs>",
            }
            if (checkout / "src" / "srtctl") == package_dir:
                path_tokens.setdefault(str(checkout), "<srtctl>")
            return Recording(
                name=config.name,
                total_nodes=total_nodes,
                launches=tuple(_launch(call, origin_of) for call in calls),
                workers=_worker_steps(orchestrator),
                endpoint_nodes={(e.mode, e.index): tuple(e.nodes) for e in orchestrator.endpoints},
                services=_service_steps(orchestrator),
                processes=tuple(orchestrator.backend_processes),
                supervisors=supervisors,
                node_of_ip={ip: node for node, ip in node_ips.items()},
                path_tokens=path_tokens,
            )


def generate_launch_plan(config_path: Path, *, srtctl_source: Path, serve_only: bool = False) -> dict[str, Any]:
    """Record ``config_path``'s launch on its planned allocation and build its launch plan.

    ``srtctl_source`` is the directory the job's sbatch script runs the orchestrator
    from (``srtctl_root`` in srtslurm.yaml, else this checkout).
    """
    recording = _record(config_path.resolve(), srtctl_source=srtctl_source.resolve(), serve_only=serve_only)
    return build_launch_plan(recording, srtctl_version=srtctl_version())


def write_launch_plan(config_path: Path, plan_path: Path, *, srtctl_source: Path, serve_only: bool = False) -> Path:
    """Generate the launch plan of ``config_path`` and write it to ``plan_path``."""
    plan_path.write_text(
        dump_launch_plan(generate_launch_plan(config_path, srtctl_source=srtctl_source, serve_only=serve_only))
    )
    return plan_path
