# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""srtslurm.yaml ``port_bases`` moves the first port of a port kind for the whole job.

The validation tests pin what a cluster may set. The list tests keep
``CONFIGURABLE_PORT_KINDS`` honest: a kind may be listed only while nothing reads
its base constant, and every kind is either listed or left out for a stated reason.
The launch tests run every example recipe through the mock orchestrator with all
listed kinds moved at once: every place that carries one of those ports has to
move with it, and nothing else may change.
"""

from __future__ import annotations

import ast
import functools
import re
from collections import defaultdict
from pathlib import Path

import pytest
import yaml

from srtctl import ports
from srtctl.core import config as config_module
from srtctl.core.config import cluster_port_bases
from srtctl.core.schema import ClusterConfig
from srtctl.core.topology import NodePortAllocator
from srtctl.ports import (
    CONFIGURABLE_PORT_KINDS,
    DP_RPC_PORTS,
    FRONTEND_REPLICA_PORTS,
    KV_EVENTS_PORTS,
    SIDECAR_GRPC_PORTS,
    SYS_PORTS,
    PortKind,
    validate_port_bases,
)
from tests.launch_snapshots import REPO_ROOT, example_recipes, render_launch_plan, snapshot_path

MOVED = {"port_bases": {"kv_events": 3100}}

# Why a kind is not in CONFIGURABLE_PORT_KINDS. A new PortKind must be added to one of the two.
NOT_CONFIGURABLE = {
    SYS_PORTS.name: "a recipe validator recomputes the system ports from the default base",
    DP_RPC_PORTS.name: "a vLLM DP worker whose topology allocates no RPC port falls back to the constant",
    SIDECAR_GRPC_PORTS.name: "dynamo.sidecar_port sets it",
    FRONTEND_REPLICA_PORTS.name: "the frontend topology allocates it, from FRONTEND_INTERNAL_PORT",
}


class TestValidatePortBases:
    def test_nothing_set_changes_nothing(self):
        assert validate_port_bases({}) == {}

    def test_a_base_is_returned_for_the_allocator(self):
        bases = validate_port_bases({"kv_events": 3100})
        assert NodePortAllocator(bases=bases).next(KV_EVENTS_PORTS) == 3100

    @pytest.mark.parametrize("kind", CONFIGURABLE_PORT_KINDS, ids=lambda kind: kind.name)
    def test_every_listed_kind_is_accepted(self, kind: PortKind):
        assert validate_port_bases({kind.name: 40000}) == {kind.name: 40000}

    @pytest.mark.parametrize("name", ["kv-events", "etcd", *NOT_CONFIGURABLE])
    def test_a_kind_that_is_not_configurable_is_rejected(self, name):
        with pytest.raises(ValueError, match=rf"port_bases\.{name}: not a configurable port kind.*kv_events"):
            validate_port_bases({name: 3100})

    @pytest.mark.parametrize("port", [0, 80, 1023, 65536, 70000])
    def test_a_port_outside_the_allowed_range_is_rejected(self, port):
        with pytest.raises(ValueError, match=rf"port_bases\.kv_events: {port} is outside 1024-65535"):
            validate_port_bases({"kv_events": port})

    @pytest.mark.parametrize(
        ("name", "port", "owner"),
        [
            ("kv_events", ports.NATS_PORT, "NATS_PORT"),
            ("nixl", SYS_PORTS.base, "DYN_SYSTEM_PORT_BASE"),
            ("kv_events", ports.NIXL_PORTS.base, "VLLM_NIXL_PORT_BASE"),
        ],
    )
    def test_a_port_srtctl_assigns_to_something_else_is_rejected(self, name, port, owner):
        """A fixed port, or the first port of another kind, listed or not."""
        with pytest.raises(ValueError, match=rf"port_bases\.{name}: {port} is {owner} in srtctl\.ports"):
            validate_port_bases({name: port})

    @pytest.mark.parametrize("kind", CONFIGURABLE_PORT_KINDS, ids=lambda kind: kind.name)
    def test_a_kind_may_keep_its_own_default(self, kind: PortKind):
        """Also when another constant has the same value (29500 is the vLLM master port too)."""
        assert validate_port_bases({kind.name: kind.base}) == {kind.name: kind.base}

    def test_two_kinds_cannot_share_a_first_port(self):
        with pytest.raises(ValueError, match="two kinds share a first port"):
            validate_port_bases({"kv_events": 40000, "nixl": 40000})

    def test_only_an_exact_match_is_caught(self):
        """One below another kind's first port passes: the check does not look at how far a block grows."""
        near_miss = ports.NIXL_PORTS.base - 1
        assert validate_port_bases({"kv_events": near_miss}) == {"kv_events": near_miss}


def _all_kinds() -> dict[str, PortKind]:
    return {value.name: value for value in vars(ports).values() if isinstance(value, PortKind)}


def _base_constant(kind: PortKind) -> str:
    """Name of the constant ``kind`` takes its base from, read from its ``PortKind(...)`` call in ports.py."""
    for node in ast.walk(ast.parse(Path(ports.__file__).read_text())):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "PortKind":
            name, base = node.args[0], node.args[1]
            if isinstance(name, ast.Constant) and name.value == kind.name and isinstance(base, ast.Name):
                return base.id
    raise AssertionError(f"no PortKind({kind.name!r}, <constant>) in ports.py")


@functools.cache
def _files_by_name() -> dict[str, list[str]]:
    """Every name read or attribute used in the source files other than ports.py -> the files that use it.

    One pass over the source for all kinds. Caches only the names, not the syntax trees, to keep memory low.
    """
    source = Path(ports.__file__).parent
    files: defaultdict[str, list[str]] = defaultdict(list)
    for path in sorted(source.rglob("*.py")):
        if path.name == "ports.py":
            continue
        names: set[str] = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                names.add(node.id)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
        for name in names:
            files[name].append(path.relative_to(source).as_posix())
    return dict(files)


def _readers(constant: str) -> list[str]:
    """Source files other than ports.py whose code uses ``constant`` (comments and imports do not count)."""
    return _files_by_name().get(constant, [])


class TestConfigurableKinds:
    @pytest.mark.parametrize("kind", CONFIGURABLE_PORT_KINDS, ids=lambda kind: kind.name)
    def test_nothing_reads_the_base_constant_of_a_listed_kind(self, kind: PortKind):
        """A moved base reaches every consumer only while they all read the allocated port."""
        assert _readers(_base_constant(kind)) == []

    def test_the_reader_check_finds_a_kind_that_does_not_qualify(self):
        assert "backends/vllm.py" in _readers(_base_constant(DP_RPC_PORTS))

    def test_every_kind_is_listed_or_left_out_for_a_reason(self):
        listed = {kind.name for kind in CONFIGURABLE_PORT_KINDS}
        assert listed.isdisjoint(NOT_CONFIGURABLE)
        assert listed | set(NOT_CONFIGURABLE) == set(_all_kinds())


class TestClusterSetting:
    def test_the_cluster_schema_accepts_port_bases(self):
        assert ClusterConfig.Schema().load(MOVED).port_bases == {"kv_events": 3100}

    def test_it_is_read_from_srtslurm_yaml(self, tmp_path: Path, monkeypatch):
        cluster_file = tmp_path / "srtslurm.yaml"
        cluster_file.write_text(yaml.safe_dump(MOVED))
        monkeypatch.setenv("SRTSLURM_CONFIG", str(cluster_file))
        assert cluster_port_bases() == {"kv_events": 3100}

    def test_a_cluster_without_the_setting_gets_no_overrides(self, tmp_path: Path, monkeypatch):
        cluster_file = tmp_path / "srtslurm.yaml"
        cluster_file.write_text(yaml.safe_dump({"network_interface": "eth0"}))
        monkeypatch.setenv("SRTSLURM_CONFIG", str(cluster_file))
        assert cluster_port_bases() == {}

    def test_a_bad_value_stops_the_run_instead_of_being_ignored(self, tmp_path: Path, monkeypatch):
        cluster_file = tmp_path / "srtslurm.yaml"
        cluster_file.write_text(yaml.safe_dump({"port_bases": {"kv_events": 80}}))
        monkeypatch.setenv("SRTSLURM_CONFIG", str(cluster_file))
        with pytest.raises(ValueError, match="80 is outside 1024-65535"):
            cluster_port_bases()


# Every listed kind moved to a block of its own above anything srtctl assigns by default. A block
# holds 40 allocations of the kind (8 for TokenSpeed, whose ports sit 1024 apart).
_WIDTHS = {
    kind.name: kind.stride * 8 if kind is ports.TOKENSPEED_PORTS else max(600, kind.stride * 40)
    for kind in CONFIGURABLE_PORT_KINDS
}
_NEW_BASES: dict[str, int] = {}
_next_base = 40000
for _kind in CONFIGURABLE_PORT_KINDS:
    _NEW_BASES[_kind.name] = _next_base
    _next_base += _WIDTHS[_kind.name]
assert _next_base <= 65536
_PORT = re.compile(r"(?<![0-9A-Za-z])(\d{4,5})(?![0-9A-Za-z])")

# Listed kinds whose ports no example recipe puts into a launch plan; the list tests still cover them.
UNSEEN_IN_EXAMPLES = {ports.KVBM_ZMQ_PORTS.name}


def _kind_of(port: int) -> PortKind | None:
    """The moved kind whose block holds ``port``."""
    for kind in CONFIGURABLE_PORT_KINDS:
        base = _NEW_BASES[kind.name]
        if base <= port < base + _WIDTHS[kind.name]:
            return kind
    return None


def _moved_back(plan: str) -> tuple[str, set[str]]:
    """``plan`` with every moved port put back on its default, and the names of the kinds found in it."""
    seen: set[str] = set()

    def restore(match: re.Match[str]) -> str:
        port = int(match.group(1))
        kind = _kind_of(port)
        if kind is None:
            return match.group(1)
        seen.add(kind.name)
        return str(port - _NEW_BASES[kind.name] + kind.base)

    return _PORT.sub(restore, plan), seen


@functools.cache
def _moved_plan(recipe: Path) -> str:
    """An example's launch plan with every listed kind moved; rendered once for the tests below."""
    # Power off: any srtslurm.yaml turns the power telemetry default on, which the no-cluster default lacks.
    return render_launch_plan(recipe, cluster_config={"port_bases": _NEW_BASES, "default_telemetry": False})


@pytest.mark.parametrize("recipe", example_recipes(), ids=lambda path: path.relative_to(REPO_ROOT).as_posix())
def test_every_consumer_follows_a_moved_base(recipe: Path):
    """With every listed kind moved, an example's launch plan differs from the default one only in those ports."""
    moved = _moved_plan(recipe)
    restored, seen = _moved_back(moved)

    default = snapshot_path(recipe).read_text()
    if restored != default:
        # A snapshot that depends on the checkout's path: compare with a fresh default render.
        default = render_launch_plan(recipe)
    assert restored == default

    # A consumer that still read a default would leave the kind's first default port in the plan.
    numbers = set(_PORT.findall(moved))
    for name in seen:
        assert str(_all_kinds()[name].base) not in numbers, f"{name}: the default port is still in the launch plan"


def test_the_examples_exercise_the_listed_kinds():
    """The launch test above means something only for kinds whose ports show up in some example's plan."""
    seen: set[str] = set()
    for recipe in example_recipes():
        seen |= _moved_back(_moved_plan(recipe))[1]
    assert seen == {kind.name for kind in CONFIGURABLE_PORT_KINDS} - UNSEEN_IN_EXAMPLES


def test_vllm_publisher_and_dynamo_subscriber_move_together(tmp_path: Path, monkeypatch):
    """vLLM inside the Dynamo worker (``python3 -m dynamo.vllm``) with ``kv_events: true``.

    The engine binds the publisher on the port the Dynamo worker subscribes to.
    """
    original_load = config_module.load_config

    def load_with_kv_events(path):
        recipe = yaml.safe_load(Path(path).read_text())
        recipe["roles"]["agg"].update(kv_events=True, sidecar=False)
        patched = tmp_path / "recipe.yaml"
        patched.write_text(yaml.safe_dump(recipe))
        return original_load(patched)

    monkeypatch.setattr(config_module, "load_config", load_with_kv_events)
    path = REPO_ROOT / "examples/vllm/dynamo-agg.yaml"

    default = render_launch_plan(path)
    moved = render_launch_plan(path, cluster_config=MOVED | {"default_telemetry": False})

    assert "python3 -m dynamo.vllm" in default
    for plan, first in ((default, KV_EVENTS_PORTS.base), (moved, 3100)):
        for port in (first, first + 1):
            assert f'"endpoint": "tcp://*:{port}"' in plan
            assert f"DYN_VLLM_KV_EVENT_PORT: {port}" in plan
    assert f":{KV_EVENTS_PORTS.base}" not in moved
    changed = [(a, b) for a, b in zip(default.splitlines(), moved.splitlines(), strict=True) if a != b]
    for before, after in changed:
        assert re.sub(r"\b30(\d\d)\b", r"31\1", before) == after
