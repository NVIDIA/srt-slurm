# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""srtslurm.yaml ``port_bases`` moves the first port of a port kind for the whole job.

The validation tests pin what a cluster may set. The launch tests run example
recipes through the mock orchestrator with the setting on and check that every
place that carries the KV-events port (the engine's publisher endpoint and the
Dynamo worker's ``DYN_VLLM_KV_EVENT_PORT``) moved together, and nothing else moved.
"""

from __future__ import annotations

import ast
import re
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
    HTTP_PORTS,
    KV_EVENTS_PORTS,
    SYS_PORTS,
    PortKind,
    validate_port_bases,
)
from tests.launch_snapshots import REPO_ROOT, render_launch_plan, snapshot_path

MOVED = {"port_bases": {"kv_events": 3100}}


class TestValidatePortBases:
    def test_nothing_set_changes_nothing(self):
        assert validate_port_bases({}) == {}

    def test_a_base_is_returned_for_the_allocator(self):
        bases = validate_port_bases({"kv_events": 3100})
        assert NodePortAllocator(bases=bases).next(KV_EVENTS_PORTS) == 3100

    @pytest.mark.parametrize("name", ["kv-events", "http", SYS_PORTS.name, "etcd"])
    def test_a_kind_that_is_not_configurable_is_rejected(self, name):
        with pytest.raises(ValueError, match=rf"port_bases\.{name}: not a configurable port kind.*kv_events"):
            validate_port_bases({name: 3100})

    @pytest.mark.parametrize("port", [0, 80, 1023, 65536, 70000])
    def test_a_port_outside_the_allowed_range_is_rejected(self, port):
        with pytest.raises(ValueError, match=rf"port_bases\.kv_events: {port} is outside 1024-65535"):
            validate_port_bases({"kv_events": port})


def _base_constant(kind: PortKind) -> str:
    """Name of the constant ``kind`` takes its base from, read from its ``PortKind(...)`` call in ports.py."""
    for node in ast.walk(ast.parse(Path(ports.__file__).read_text())):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "PortKind":
            name, base = node.args[0], node.args[1]
            if isinstance(name, ast.Constant) and name.value == kind.name and isinstance(base, ast.Name):
                return base.id
    raise AssertionError(f"no PortKind({kind.name!r}, <constant>) in ports.py")


def _readers(constant: str) -> list[str]:
    """Source files other than ports.py that mention ``constant``."""
    source = Path(ports.__file__).parent
    return sorted(
        path.relative_to(source).as_posix()
        for path in source.rglob("*.py")
        if path.name != "ports.py" and re.search(rf"\b{constant}\b", path.read_text())
    )


@pytest.mark.parametrize("kind", CONFIGURABLE_PORT_KINDS, ids=lambda kind: kind.name)
def test_nothing_reads_the_base_constant_of_a_configurable_kind(kind: PortKind):
    """A moved base reaches every consumer only while they all read the allocated port."""
    assert _readers(_base_constant(kind)) == []


def test_the_reader_check_finds_a_kind_that_does_not_qualify():
    assert "cli/mixins/benchmark_stage.py" in _readers(_base_constant(HTTP_PORTS))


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


def _moved_lines(default: str, moved: str) -> list[tuple[str, str]]:
    return [(a, b) for a, b in zip(default.splitlines(), moved.splitlines(), strict=True) if a != b]


@pytest.mark.parametrize(
    ("recipe", "carriers"),
    [
        # SGLang inside the Dynamo worker: one publisher endpoint per worker.
        (
            "examples/features/dynamo-fault-tolerance.yaml",
            ['"endpoint": "tcp://*:3100"', '"endpoint": "tcp://*:3101"'],
        ),
        # vLLM next to a Dynamo sidecar: the engine's endpoint and the sidecar's subscriber port.
        (
            "examples/vllm/dynamo-sidecar-agg.yaml",
            ['"endpoint": "tcp://127.0.0.1:3100"', "DYN_VLLM_KV_EVENT_PORT: 3100"],
        ),
    ],
)
def test_port_bases_moves_only_the_kv_events_port(recipe: str, carriers: list[str]):
    path = REPO_ROOT / recipe
    default = snapshot_path(path).read_text()
    moved = render_launch_plan(path, cluster_config=MOVED)

    for carrier in carriers:
        assert carrier in moved
    changed = _moved_lines(default, moved)
    assert changed
    for before, after in changed:
        assert re.sub(r"\b30(\d\d)\b", r"31\1", before) == after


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
    moved = render_launch_plan(path, cluster_config=MOVED)

    assert "python3 -m dynamo.vllm" in default
    for plan, first in ((default, KV_EVENTS_PORTS.base), (moved, 3100)):
        for port in (first, first + 1):
            assert f'"endpoint": "tcp://*:{port}"' in plan
            assert f"DYN_VLLM_KV_EVENT_PORT: {port}" in plan
    assert f":{KV_EVENTS_PORTS.base}" not in moved
    for before, after in _moved_lines(default, moved):
        assert re.sub(r"\b30(\d\d)\b", r"31\1", before) == after
