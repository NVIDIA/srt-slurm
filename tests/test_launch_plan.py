# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``launch_plan.yaml``: what ``srtctl render`` lists for each process, and the rules it follows.

Every example's plan is committed under ``tests/snapshots/launch_plan/``. A failure there
means what a recipe launches changed; if intended, run ``make snapshots`` and commit the
result. The rule tests build plans from hand-made recordings (``docs/launch-plan.md``).
"""

from __future__ import annotations

import contextlib
import difflib
import logging
import os
import re
import signal
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import pytest
import yaml

from srtctl.core.topology import Process
from srtctl.launch_plan import (
    PLAN_JOB_ID,
    Launch,
    LaunchPlanError,
    Recording,
    ServiceInstance,
    Supervisor,
    _launch,
    _names_port,
    _recording_supervisors,
    build_launch_plan,
    dump_launch_plan,
    generate_launch_plan,
    node_ip,
    normalize_command,
    scan_ports,
)
from tests.launch_snapshots import (
    PLAN_SNAPSHOT_DIR,
    REPO_ROOT,
    clean_checkout,
    example_recipes,
    plan_snapshot_path,
    render_launch_plan_yaml,
)

RECIPES = example_recipes()

# ---------------------------------------------------------------------------
# Example plans.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda p: p.relative_to(REPO_ROOT).as_posix())
def test_example_launch_plan_matches_snapshot(recipe: Path) -> None:
    golden = plan_snapshot_path(recipe)
    actual = render_launch_plan_yaml(recipe)
    if actual is None:
        assert not golden.exists(), f"{recipe.name} is heterogeneous and has no plan; run `make snapshots`"
        return
    assert str(REPO_ROOT) not in actual, "a checkout path leaked into the plan; it must be a token"
    assert golden.exists(), f"No launch plan for {recipe.name}; run `make snapshots` and commit {golden.name}"
    expected = golden.read_text()
    if actual != expected:
        diff = "".join(
            difflib.unified_diff(
                expected.splitlines(keepends=True), actual.splitlines(keepends=True), "snapshot", "actual", n=2
            )
        )
        pytest.fail(
            f"launch_plan.yaml for {recipe.relative_to(REPO_ROOT)} changed. If intended, run `make snapshots` "
            f"and commit the result.\n{diff[:6000]}"
        )


def test_no_orphan_launch_plan_snapshots() -> None:
    expected = {plan_snapshot_path(r) for r in RECIPES}
    orphans = sorted(p.name for p in PLAN_SNAPSHOT_DIR.glob("*.yaml") if p not in expected)
    assert not orphans, f"Launch plans without a recipe: {orphans}; run `make snapshots`"


# ---------------------------------------------------------------------------
# Commands.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv,command",
    [
        (
            ["python3", "-m", "dynamo.sglang", "--port", "6100", "--host=0.0.0.0", "--tp", "1"],
            ["python3 -m dynamo.sglang", "--host 0.0.0.0", "--port 6100", "--tp 1"],
        ),
        # A flag takes every token up to the next flag; a repeated flag keeps its order.
        (["prog", "--b", "2", "--a", "x", "y", "--b", "1"], ["prog", "--a x y", "--b 2", "--b 1"]),
        # Wrappers, positional arguments and short flags stay in the head.
        (
            ["numactl", "-N", "0", "bash", "bench.sh", "http://h:8000", "-tp", "1", "--z"],
            ["numactl -N 0 bash bench.sh http://h:8000 -tp 1", "--z"],
        ),
        # Only the first `=` splits; a short flag after a flag joins its group.
        (["prog", "--env=A=B", "-v"], ["prog", "--env A=B -v"]),
        # A bare `--` is a flag like any other.
        (["prog", "--x", "1", "--", "a", "b"], ["prog", "-- a b", "--x 1"]),
        (["--x", "1"], ["--x 1"]),
        ([], []),
    ],
)
def test_normalize_command(argv: list[str], command: list[str]) -> None:
    assert normalize_command(argv) == command


# ---------------------------------------------------------------------------
# Ports.
# ---------------------------------------------------------------------------


def _ports(argv: Sequence[str] = ("prog",), env: dict[str, str] | None = None) -> dict[str, tuple[int, str | None]]:
    return {ref.source: (ref.port, ref.host) for ref in scan_ports(argv, env or {})}


@pytest.mark.parametrize(
    "name,is_port",
    [
        ("--port", True),
        ("--nccl-port", True),
        ("DYN_SYSTEM_PORT", True),
        ("kvPort", True),
        ("HTTPPort", True),
        ("port", True),
        ("NCCL_GRAPH_MIXING_SUPPORT", False),
        ("--transport", False),
        ("ports", False),
        ("--portal", False),
    ],
)
def test_a_port_name_has_the_word_port(name: str, is_port: bool) -> None:
    assert _names_port(name) is is_port


def test_a_port_name_takes_a_whole_number_in_range() -> None:
    env = {"DYN_SYSTEM_PORT": "7500", "MASTER_PORT": "70000", "SOME_PORT": "0", "NCCL_GRAPH_MIXING_SUPPORT": "1"}
    assert _ports(env=env) == {"env:DYN_SYSTEM_PORT": (7500, None)}


def test_addresses_in_values() -> None:
    env = {
        "ETCD_ENDPOINTS": "http://10.0.0.1:2379",
        "NATS_SERVER": "nats://node3:4222",
        "ZMQ": "tcp://*:3000",
        "ANY_V6": "[::]:9000",
        "BARE": ":9256",
        "LIST": "10.0.0.1:7500,10.0.0.2:7501",
        # Not addresses: a host has no `_`, and a port is not followed by a word character or `.`.
        "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512,expandable_segments:True",
        "RATIO": "x:0.5",
        "SIZE": "a:8b",
    }
    assert _ports(env=env) == {
        "env:ETCD_ENDPOINTS": (2379, "10.0.0.1"),
        "env:NATS_SERVER": (4222, "node3"),
        "env:ZMQ": (3000, "*"),
        "env:ANY_V6": (9000, "[::]"),
        "env:BARE": (9256, None),
        "env:LIST[0]": (7500, "10.0.0.1"),
        "env:LIST[1]": (7501, "10.0.0.2"),
    }


def test_flag_ports_and_the_unread_head() -> None:
    argv = [
        "bash",
        "bench.sh",
        "localhost:99",
        "--port",
        "8000",
        "--worker-urls",
        "http://a:1",
        "http://b:2",
        "--peer",
        "10.0.0.1:5000",
        "--peer=10.0.0.2:5001",
    ]
    assert _ports(argv) == {
        "flag:--port": (8000, None),
        "flag:--worker-urls[0]": (1, "a"),
        "flag:--worker-urls[1]": (2, "b"),
        # A repeated flag is one source.
        "flag:--peer[0]": (5000, "10.0.0.1"),
        "flag:--peer[1]": (5001, "10.0.0.2"),
    }


def test_json_values_are_read_leaf_by_leaf() -> None:
    config = '{"publisher": "zmq", "endpoint": "tcp://*:5557", "kv_port": 7000, "port_list": [1, 2], "on": true}'
    assert _ports(["prog", "--kv-events-config", config]) == {
        "flag:--kv-events-config.endpoint": (5557, "*"),
        "flag:--kv-events-config.kv_port": (7000, None),
        "flag:--kv-events-config.port_list.0": (1, None),
        "flag:--kv-events-config.port_list.1": (2, None),
    }
    # Text that only looks like JSON is read as text.
    assert _ports(["prog", "--x", "{not json} 10.0.0.1:80"]) == {"flag:--x": (80, "10.0.0.1")}


def test_documented_patterns_are_the_code() -> None:
    from srtctl import launch_plan

    doc = (REPO_ROOT / "docs" / "launch-plan.md").read_text()
    block = next(b for b in re.findall(r"```python\n(.*?)```", doc, re.DOTALL) if "ADDRESS = " in b)
    documented: dict[str, Any] = {}
    exec(block, documented)  # noqa: S102 - the block is this repository's own documentation
    assert documented["ADDRESS"].pattern == launch_plan._ADDRESS.pattern
    for name in ("--nccl-port", "kvPort", "HTTPPort", "NCCL_GRAPH_MIXING_SUPPORT", "--transport", "a.port_b"):
        assert documented["names_port"](name) is _names_port(name), name


# ---------------------------------------------------------------------------
# Plans from hand-made recordings.
# ---------------------------------------------------------------------------


def _process(mode: str, index: int, node: str, gpus: Sequence[int] = (0,), **fields: Any) -> Process:
    fields.setdefault("sys_port", 7500)
    fields.setdefault("http_port", 6100)
    return Process(node=node, gpu_indices=frozenset(gpus), endpoint_mode=mode, endpoint_index=index, **fields)  # type: ignore[arg-type]


def _launch_of(step: str | None, argv: Sequence[str], *nodes: str, origin: str = "other", **fields: Any) -> Launch:
    return Launch(step=step, origin=origin, argv=tuple(argv), nodes=nodes, **fields)


def _recording(
    launches: Sequence[Launch],
    *,
    workers: dict[str, tuple[Process, ...]] | None = None,
    services: dict[str, ServiceInstance] | None = None,
    supervisors: dict[str, Supervisor] | None = None,
    path_tokens: dict[str, str] | None = None,
    nodes: int = 2,
) -> Recording:
    workers = workers or {}
    processes = [p for group in workers.values() for p in group]
    endpoint_nodes: dict[tuple[str, int], list[str]] = {}
    for process in processes:
        on = endpoint_nodes.setdefault((process.endpoint_mode, process.endpoint_index), [])
        if process.node not in on:
            on.append(process.node)
    return Recording(
        name="job",
        total_nodes=nodes,
        launches=tuple(launches),
        workers=workers,
        endpoint_nodes={key: tuple(sorted(on)) for key, on in endpoint_nodes.items()},
        services=services or {},
        processes=tuple(processes),
        supervisors=supervisors or {},
        node_of_ip={node_ip(i): f"node{i}" for i in range(nodes)},
        path_tokens=path_tokens or {},
    )


def _processes(recording: Recording) -> dict[str, Any]:
    plan = build_launch_plan(recording, srtctl_version="9.9.9 (abc)")
    assert plan["schema_version"] == 1 and plan["srtctl"] == "9.9.9 (abc)"
    assert plan["job"] == {"name": "job", "total_nodes": recording.total_nodes}
    return plan["processes"]


def test_worker_rank_is_the_node_position_and_dp_ranks_get_a_fourth_part() -> None:
    # vLLM per-rank DP stores the DP rank in Process.node_rank; the key uses the node's position.
    ranks = [_process("agg", 0, f"node{dp // 2}", (dp % 2,), node_rank=dp, dp_rank=dp) for dp in range(4)]
    launches = [_launch_of(f"agg_0_dp{dp}", ["vllm", "serve"], ranks[dp].node, origin="worker") for dp in range(4)]
    workers = {f"agg_0_dp{dp}": (ranks[dp],) for dp in range(4)}
    plan = _processes(_recording(launches, workers=workers))
    assert list(plan) == ["agg/0/0/dp0", "agg/0/0/dp1", "agg/0/1/dp2", "agg/0/1/dp3"]
    assert plan["agg/0/1/dp3"]["node"] == "node1"
    assert plan["agg/0/1/dp3"]["gpus"] == [1]


@pytest.mark.parametrize(
    "dp_ranks,keys",
    [
        ((None, None), ["agg/0/0/e0", "agg/0/0/e1"]),
        ((0, 1), ["agg/0/0/dp0-e0", "agg/0/0/dp1-e1"]),
    ],
)
def test_shadow_engines_get_an_engine_part(dp_ranks: tuple[int | None, ...], keys: list[str]) -> None:
    engines = [_process("agg", 0, "node0", engine_id=e, dp_rank=dp_ranks[e], http_port=6100 + e) for e in (0, 1)]
    launches = [_launch_of(f"agg_0_e{e}", ["vllm", "serve"], "node0", origin="worker") for e in (0, 1)]
    plan = _processes(_recording(launches, workers={f"agg_0_e{e}": (engines[e],) for e in (0, 1)}))
    assert list(plan) == keys


def test_one_launch_on_several_nodes_lists_each_process() -> None:
    leader, follower = _process("decode", 0, "node0", (0, 1)), _process("decode", 0, "node1", (0, 1), node_rank=1)
    launch = _launch_of("decode_0", ["trtllm-llmapi-launch", "serve"], "node0", "node1", origin="worker")
    plan = _processes(_recording([launch], workers={"decode_0": (leader, follower)}))
    assert {key: (entry["node"], entry["gpus"]) for key, entry in plan.items()} == {
        "decode/0/0": ("node0", [0, 1]),
        "decode/0/1": ("node1", [0, 1]),
    }


@pytest.mark.parametrize(
    "sidecar,rank_zero_only,keys",
    [
        (("sidecar", "--grpc", "2"), True, ["prefill-sidecar/0/0", "prefill/0/0", "prefill/0/1"]),
        (
            ("sidecar", "--grpc", "2"),
            False,
            ["prefill-sidecar/0/0", "prefill-sidecar/0/1", "prefill/0/0", "prefill/0/1"],
        ),
        (None, False, ["prefill/0/0", "prefill/0/1"]),
    ],
)
def test_a_sidecar_supervisor_is_split_into_engine_and_sidecar(
    sidecar: tuple[str, ...] | None, rank_zero_only: bool, keys: list[str]
) -> None:
    supervisors = {"<script>": Supervisor(("engine", "--port", "1"), sidecar, rank_zero_only)}
    processes = (_process("prefill", 0, "node0"), _process("prefill", 0, "node1", node_rank=1))
    launch = _launch_of("prefill_0", ["numa.sh", "bash", "-lc", "<script>"], "node0", "node1", origin="worker")
    plan = _processes(_recording([launch], workers={"prefill_0": processes}, supervisors=supervisors))
    assert sorted(plan) == keys
    assert plan["prefill/0/1"]["command"] == ["numa.sh engine", "--port 1"]
    if sidecar is not None:
        # The sidecar runs in the engine's task: same node, GPUs, env and paths.
        assert plan["prefill-sidecar/0/0"]["command"] == ["numa.sh sidecar", "--grpc 2"]
        assert plan["prefill-sidecar/0/0"]["gpus"] == plan["prefill/0/0"]["gpus"]


@pytest.mark.parametrize("sidecar_ranks,rank_zero_only", [("all", False), ("local_zero", False), ("global_zero", True)])
def test_a_recorded_supervisor_knows_where_its_sidecar_starts(
    sidecar_ranks: Literal["all", "global_zero", "local_zero"], rank_zero_only: bool
) -> None:
    from srtctl.backends import sidecar as sidecar_module

    supervisors: dict[str, Supervisor] = {}
    with _recording_supervisors(supervisors):
        argv = sidecar_module.build_sidecar_launch_command(
            engine=["engine"],
            sidecar=["sidecar"],
            grpc_port=19000,
            engine_name="engine",
            startup_timeout=60,
            sidecar_ranks=sidecar_ranks,
        )
    assert supervisors[argv[-1]] == Supervisor(("engine",), ("sidecar",), rank_zero_only)


def test_service_keys() -> None:
    worker = _process("agg", 1, "node1", (2, 3))
    services = {
        "lmcache_node0": ServiceInstance("lmcache", 0, None, telemetry=False),
        "lmcache_node1": ServiceInstance("lmcache", 1, None, telemetry=False),
        "gms_agg_1": ServiceInstance("gms", 0, worker, telemetry=False),
        "dcgm_node0": ServiceInstance("dcgm-exporter", 0, None, telemetry=True),
    }
    launches = [
        _launch_of("lmcache_node0", ["lmcache"], "node0", origin="service"),
        _launch_of("lmcache_node1", ["lmcache"], "node1", origin="service"),
        _launch_of("gms_agg_1", ["gms"], "node1", origin="service"),
        _launch_of("dcgm_node0", ["dcgm"], "node0", origin="service"),
    ]
    plan = _processes(_recording(launches, workers={"agg_1": (worker,)}, services=services))
    assert {key: (entry["node"], entry["gpus"]) for key, entry in plan.items()} == {
        "agg-gms/1/0": ("node1", [2, 3]),
        "lmcache/0/0": ("node0", None),
        "lmcache/0/1": ("node1", None),
    }


def test_other_launches_are_keyed_by_step_name() -> None:
    worker = _process("agg", 0, "node0")
    launches = [
        _launch_of("agg_0", ["engine"], "node0", origin="worker"),
        _launch_of("frontend_1", ["frontend"], "node1"),
        _launch_of("benchmark", ["bench"], "node0"),
        _launch_of("train", ["torchrun"], "node0", "node1", "node0"),
        # Left out: unnamed steps, the telemetry stage, a worker relaunch, a repeated step name.
        _launch_of(None, ["setup"], "node0"),
        _launch_of("tachometer", ["scrape"], "node0", origin="telemetry"),
        _launch_of("agg_0_r1", ["engine", "--again"], "node0", origin="worker"),
        _launch_of("benchmark", ["bench", "--again"], "node1"),
    ]
    plan = _processes(_recording(launches, workers={"agg_0": (worker,)}))
    assert {key: entry["node"] for key, entry in plan.items()} == {
        "agg/0/0": "node0",
        "benchmark/0/0": "node0",
        "frontend/1/0": "node1",
        "train/0/0": "node0",
        "train/0/1": "node1",
    }
    assert plan["agg/0/0"]["command"] == ["engine"]


def test_keys_sort_naturally() -> None:
    launches = [_launch_of(f"frontend_{i}", ["frontend"], "node0") for i in (10, 2, 1)]
    assert list(_processes(_recording(launches))) == ["frontend/1/0", "frontend/2/0", "frontend/10/0"]


@pytest.mark.parametrize(
    "launch",
    [
        _launch_of("agg_9", ["engine"], "node0", origin="worker"),
        _launch_of("ghost_node0", ["svc"], "node0", origin="service"),
    ],
    ids=["worker", "service"],
)
def test_a_launch_outside_the_topology_is_an_error(launch: Launch) -> None:
    with pytest.raises(LaunchPlanError, match="matches no"):
        build_launch_plan(_recording([launch]), srtctl_version="x")


def test_two_processes_with_one_key_are_an_error() -> None:
    services = {"x_node0": ServiceInstance("x", 0, None, telemetry=False)}
    launches = [_launch_of("x_0", ["a"], "node0"), _launch_of("x_node0", ["b"], "node0", origin="service")]
    with pytest.raises(LaunchPlanError, match="x/0/0"):
        build_launch_plan(_recording(launches, services=services), srtctl_version="x")


def test_ports_serve_reach_and_point_at_their_server() -> None:
    head = node_ip(0)
    launches = [
        _launch_of(
            "etcd",
            ["etcd", "--listen-client-urls", "http://0.0.0.0:2379", "--advertise-client-urls", f"http://{head}:2379"],
            "node0",
        ),
        _launch_of("frontend_0", ["frontend", "--http-port", "8000"], "node0", env={"ETCD": f"http://{head}:2379"}),
        _launch_of("benchmark", ["bench", "--url", "http://localhost:8000", "--other", f"{head}:5555"], "node0"),
        # Two listeners on one port of node1: an address there has no single server.
        _launch_of("a", ["a", "--port", "9999"], "node1"),
        _launch_of("b", ["b", "--port", "9999"], "node1"),
        _launch_of("c", ["c", "--to", "node1:9999"], "node0"),
    ]
    plan = _processes(_recording(launches))
    assert plan["etcd/0/0"]["ports"] == {
        "flag:--advertise-client-urls": "<ip:node0>:2379 (etcd_client)",
        "flag:--listen-client-urls": "2379 (serves, etcd_client)",
    }
    assert plan["frontend/0/0"]["ports"] == {
        "env:ETCD": "<ip:node0>:2379 -> etcd/0/0 flag:--listen-client-urls (etcd_client)",
        "flag:--http-port": "8000 (serves, frontend_public)",
    }
    assert plan["benchmark/0/0"]["ports"] == {
        "flag:--other": "<ip:node0>:5555",
        "flag:--url": "localhost:8000 -> frontend/0/0 flag:--http-port (frontend_public)",
    }
    assert plan["c/0/0"]["ports"] == {"flag:--to": "node1:9999"}


def test_the_benchmark_client_serves_no_port() -> None:
    # The client gets the frontend's and etcd's ports without a host; they are not ports it serves.
    head = node_ip(0)
    launches = [
        _launch_of("etcd", ["etcd", "--listen-client-urls", "http://0.0.0.0:2379"], "node0"),
        _launch_of("frontend_0", ["frontend", "--http-port", "8000"], "node0"),
        _launch_of(
            "benchmark",
            ["bench", "--url", "http://localhost:8000"],
            "node0",
            origin="benchmark",
            env={"SRT_FRONTEND_PORT": "8000", "SRT_SERVICE_ETCD_PORT": "2379", "SEED_PORT": "12345"},
        ),
        _launch_of("router", ["router", "--to", f"{head}:8000"], "node1", env={"ETCD": f"http://{head}:2379"}),
    ]
    plan = _processes(_recording(launches))
    assert plan["benchmark/0/0"]["ports"] == {
        "env:SEED_PORT": "12345",
        "env:SRT_FRONTEND_PORT": "8000 (frontend_public)",
        "env:SRT_SERVICE_ETCD_PORT": "2379 (etcd_client)",
        "flag:--url": "localhost:8000 -> frontend/0/0 flag:--http-port (frontend_public)",
    }
    # Each address on node0 has a single server, so it gets its arrow.
    assert plan["router/0/0"]["ports"] == {
        "env:ETCD": "<ip:node0>:2379 -> etcd/0/0 flag:--listen-client-urls (etcd_client)",
        "flag:--to": "<ip:node0>:8000 -> frontend/0/0 flag:--http-port (frontend_public)",
    }


def test_port_kinds() -> None:
    # 7000 is prefill's http port and decode's nccl port: only the process's own allocation tells them apart.
    prefill = _process("prefill", 0, "node0", http_port=7000, bootstrap_port=7200)
    decode = _process("decode", 0, "node1", http_port=7100, nccl_port=7000)
    launches = [
        _launch_of("prefill_0", ["engine", "--port", "7000", "--bootstrap-port", "7200"], "node0", origin="worker"),
        _launch_of("decode_0", ["engine", "--port", "7100", "--nccl-port", "7000"], "node1", origin="worker"),
        _launch_of(
            "router",
            ["router", "--prefill", f"http://{node_ip(0)}:7000", "--bootstrap", f"{node_ip(0)}:7200"],
            "node1",
            env={"SHARED_PORT": "29000", "MINE_PORT": "12345", "DWDP": f"{node_ip(1)}:29600"},
        ),
    ]
    workers = {"prefill_0": (prefill,), "decode_0": (decode,)}
    plan = _processes(_recording(launches, workers=workers))
    assert plan["prefill/0/0"]["ports"]["flag:--port"] == "7000 (serves, http)"
    assert plan["decode/0/0"]["ports"]["flag:--nccl-port"] == "7000 (serves, nccl)"
    assert plan["router/0/0"]["ports"] == {
        # An arrow takes its kind from the process it points at.
        "flag:--prefill": "<ip:node0>:7000 -> prefill/0/0 flag:--port (http)",
        "flag:--bootstrap": "<ip:node0>:7200 -> prefill/0/0 flag:--bootstrap-port (bootstrap)",
        # No server in the plan: the kind comes from the fixed ports.
        "env:DWDP": "<ip:node1>:29600 (dwdp_master)",
        # 29000 is both SGLANG_ROUTER_METRICS_PORT and SMG_METRICS_PORT.
        "env:SHARED_PORT": "29000 (serves)",
        "env:MINE_PORT": "12345 (serves)",
    }


def test_values_are_written_as_tokens() -> None:
    nodes = 11
    path_tokens = {"/src/srt": "<srtctl>", "/site/srtctl": "<srtctl>/src/srtctl", "/out/logs": "<logs>"}
    launch = _launch_of(
        "x",
        [
            "python3",
            "/site/srtctl/run.py",
            "--log",
            "/out/logs/a.log",
            "--sibling",
            "/src/srt-other/y",
            "--job",
            f"job-{PLAN_JOB_ID}",
            "--shm",
            "moe_shared_" + "0f" * 16,
        ],
        "node0",
        env={"FAR": f"{node_ip(10)}:1", "NEAR": f"{node_ip(1)}:2", "CONFIGS": "/src/srt/configs"},
        image="/src/srt/img.sqsh",
        container=f"srtctl_abc_{PLAN_JOB_ID}:no_exec",
        mounts=("/out/logs:/logs", "/src/srt/configs:/configs"),
    )
    entry = _processes(_recording([launch], path_tokens=path_tokens, nodes=nodes))["x/0/0"]
    assert entry["command"] == [
        "python3 <srtctl>/src/srtctl/run.py",
        "--job job-<job_id>",
        "--log <logs>/a.log",
        "--shm moe_shared_<random>",
        # A path is replaced only as a whole name.
        "--sibling /src/srt-other/y",
    ]
    assert entry["env"] == {"CONFIGS": "<srtctl>/configs", "FAR": "<ip:node10>:1", "NEAR": "<ip:node1>:2"}
    assert entry["paths"] == {
        "container": "srtctl_abc_<job_id>:no_exec",
        "image": "<srtctl>/img.sqsh",
        "mounts": ["<logs>:/logs", "<srtctl>/configs:/configs"],
    }


def test_launch_env_and_mounts() -> None:
    call: dict[str, Any] = {
        "command": ["engine"],
        "step_name": "agg_0",
        "nodelist": ["node0"],
        "srun_export_env": {"A": "1", "GONE": "x"},
        "env_to_set": {"B": 2, "C": "3"},
        "env_to_unset": ["GONE", "C"],
        "container_image": "/img.sqsh",
        "container_mounts": {Path("/host/logs"): Path("/logs"), Path("/host/ro"): "/ro:ro"},
        "launched_from": "srtctl.cli.mixins.worker_stage",
    }
    launch = _launch(call, {"srtctl.cli.mixins.worker_stage": "worker"})
    assert launch.origin == "worker"
    assert dict(launch.env) == {"A": "1", "B": "2"}
    assert sorted(launch.mounts) == ["/host/logs:/logs", "/host/ro:/ro"]
    # Without the bash wrapper nothing is exported or unset inside the task: srun --export is all.
    bare = _launch({**call, "use_bash_wrapper": False, "container_image": None}, {})
    assert (bare.origin, dict(bare.env), bare.mounts, bare.image) == ("other", {"A": "1", "GONE": "x"}, (), None)


def test_dump_keeps_order_and_writes_scripts_as_blocks() -> None:
    gpus = [0, 1]
    plan = {
        "schema_version": 1,
        "processes": {"b": {"gpus": gpus, "command": ["bash -lc set -e\necho hi"]}, "a": {"gpus": gpus}},
    }
    text = dump_launch_plan(plan)
    assert "&" not in text and "*" not in text, "entries share no anchors"
    assert text.index("b:") < text.index("a:")
    assert "- |-\n" in text
    assert yaml.safe_load(text) == plan
    long = "x" * 500
    assert f"- {long}\n" in dump_launch_plan({"command": [long]})


# ---------------------------------------------------------------------------
# Recording a recipe.
# ---------------------------------------------------------------------------

RECIPE = {
    "schema": 2,
    "name": "plan-me",
    "model": {"path": "/models/test-model", "container": "/containers/test.sqsh", "precision": "fp8"},
    "resources": {"gpu_type": "h100", "gpus_per_node": 8},
    "engine": "sglang",
    "roles": {"prefill": {"nodes": 1, "workers": 1}, "decode": {"nodes": 1, "workers": 1}},
    "benchmark": {"type": "sa-bench", "isl": 128, "osl": 128, "concurrencies": [4]},
}


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "srt-slurm"
    path.mkdir()
    return path


def _write_recipe(tmp_path: Path, **changes: Any) -> Path:
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump({**RECIPE, **changes}))
    return path


def test_recording_leaves_the_process_as_it_found_it(tmp_path: Path, source: Path) -> None:
    root = logging.getLogger()
    before = (
        Path.cwd(),
        dict(os.environ),
        list(root.handlers),
        logging.root.manager.disable,
        signal.getsignal(signal.SIGINT),
        signal.getsignal(signal.SIGTERM),
    )
    with clean_checkout():
        plan = generate_launch_plan(_write_recipe(tmp_path), srtctl_source=source)
    after = (
        Path.cwd(),
        dict(os.environ),
        list(root.handlers),
        logging.root.manager.disable,
        signal.getsignal(signal.SIGINT),
        signal.getsignal(signal.SIGTERM),
    )
    assert after == before
    assert {"prefill/0/0", "decode/0/0", "frontend/0/0", "benchmark/0/0"} <= set(plan["processes"])
    assert plan["job"] == {"name": "plan-me", "total_nodes": 2}
    image = plan["processes"]["prefill/0/0"]["paths"]["image"]
    assert image == "/containers/test.sqsh", "an image path that does not exist here is written as given"


def test_serve_only_has_no_benchmark(tmp_path: Path, source: Path) -> None:
    with clean_checkout():
        plan = generate_launch_plan(_write_recipe(tmp_path), srtctl_source=source, serve_only=True)
    assert "benchmark/0/0" not in plan["processes"]
    assert "frontend/0/0" in plan["processes"]


def test_a_heterogeneous_job_has_no_plan(tmp_path: Path, source: Path) -> None:
    recipe = _write_recipe(tmp_path, resources={**RECIPE["resources"], "het_jobs": True})
    with clean_checkout(), pytest.raises(LaunchPlanError, match="heterogeneous"):
        generate_launch_plan(recipe, srtctl_source=source)


def test_a_failing_job_reports_its_last_error(tmp_path: Path, source: Path) -> None:
    def fail(self: Any) -> int:
        logging.getLogger("srtctl.cli.do_sweep").error("frontend never became healthy")
        return 1

    with (
        clean_checkout(),
        patch("srtctl.cli.do_sweep.SweepOrchestrator.run", fail),
        pytest.raises(LaunchPlanError, match="exited with code 1 under the mock: frontend never became healthy"),
    ):
        generate_launch_plan(_write_recipe(tmp_path), srtctl_source=source)


def test_a_launch_the_mock_misses_never_reaches_slurm(tmp_path: Path, source: Path) -> None:
    from srtctl.core import slurm

    real_start_srun = slurm.start_srun_process  # captured before the mock replaces it

    def run(self: Any) -> int:
        # An orchestrator that swallows the error still fails the recording.
        with contextlib.suppress(LaunchPlanError):
            real_start_srun(["python3", "-m", "engine"], nodelist=["node0"])
        return 0

    with (
        clean_checkout(),
        patch("srtctl.cli.do_sweep.SweepOrchestrator.run", run),
        pytest.raises(LaunchPlanError, match="tried to run a real srun"),
    ):
        generate_launch_plan(_write_recipe(tmp_path), srtctl_source=source)


def test_recording_runs_other_programs() -> None:
    import subprocess

    from srtctl.launch_plan import _no_real_slurm

    escaped: list[str] = []
    with _no_real_slurm(escaped):
        assert subprocess.run(["python3", "-c", "pass"], check=False).returncode == 0
        with pytest.raises(LaunchPlanError):
            subprocess.Popen(["/usr/bin/sbatch", "job.sh"])
    assert escaped == ["sbatch"]


def test_paths_that_do_not_exist_here_are_written_as_given_whether_or_not_they_must() -> None:
    from srtctl.core import runtime
    from srtctl.launch_plan import _as_given_paths

    image = "/containers/not-here/test.sqsh"
    with _as_given_paths():
        # slurm and docker require the image file; host, which runs no images, does not.
        assert runtime.resolve_container_image(image) == Path(image)
        assert runtime.resolve_container_image(image, must_exist=False) == Path(image)
    with pytest.raises(FileNotFoundError):
        runtime.resolve_container_image(image)
