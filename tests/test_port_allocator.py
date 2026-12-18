# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every port a worker binds comes from NodePortAllocator, and no two listeners collide.

The unit tests pin the allocator's contract; the corpus test builds the process
topology of every topology example under ``examples/`` and asserts that no two
processes on a node share a port and that job-global kinds never repeat. Router
replicas that share a dedicated frontend node are checked against everything else
launched on that node.
"""

import copy
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml

import srtctl.ports
from srtctl.backends.sglang import SGLangBackend
from srtctl.core.config import resolve_config_with_defaults
from srtctl.core.schema import SrtConfig
from srtctl.core.topology import NodePortAllocator, Process
from srtctl.launch_plan import generate_launch_plan
from srtctl.ports import (
    BOOTSTRAP_PORTS,
    DIST_INIT_PORTS,
    FRONTEND_INTERNAL_PORT,
    FRONTEND_PUBLIC_PORT,
    HTTP_PORTS,
    KV_EVENTS_PORTS,
    LLM_D_DP_RANK_PORTS,
    MORIIO_HANDSHAKE_PORTS,
    MORIIO_NOTIFY_PORTS,
    NCCL_PORTS,
    NIXL_PORTS,
    PROXY_PORTS,
    SIDECAR_GRPC_PORTS,
    SMG_METRICS_PORT,
    SYS_PORTS,
    TOKENSPEED_METRICS_PORTS,
    TOKENSPEED_PORTS,
    TOKENSPEED_ZMQ_PORTS,
    TRTLLM_DIST_INIT_PORTS,
    VLLM_SCAN_PORTS,
    PortKind,
)
from srtctl.services.exporters import DCGM_EXPORTER_PORT, NODE_EXPORTER_PORT, PROCESS_EXPORTER_PORT
from tests.launch_snapshots import _CHECKOUT_DIRS, clean_checkout

TOPOLOGY_EXAMPLE_DIRS = (
    "examples/atom",
    "examples/sglang",
    "examples/tilert",
    "examples/tokenspeed",
    "examples/vllm",
    "examples/trtllm",
    "examples/mocker",
)


class TestNodePortAllocator:
    def test_per_node_kinds_restart_on_every_node(self):
        allocator = NodePortAllocator()
        assert allocator.next(HTTP_PORTS, "node0") == HTTP_PORTS.base
        assert allocator.next(HTTP_PORTS, "node0") == HTTP_PORTS.base + HTTP_PORTS.stride
        assert allocator.next(HTTP_PORTS, "node1") == HTTP_PORTS.base
        assert allocator.next(BOOTSTRAP_PORTS, "node1") == BOOTSTRAP_PORTS.base

    def test_global_kinds_never_repeat_across_nodes(self):
        allocator = NodePortAllocator()
        assert [allocator.next(SYS_PORTS) for _ in range(3)] == [SYS_PORTS.base + i for i in range(3)]
        assert allocator.next(VLLM_SCAN_PORTS) == VLLM_SCAN_PORTS.base
        assert allocator.next(VLLM_SCAN_PORTS) == VLLM_SCAN_PORTS.base + VLLM_SCAN_PORTS.stride

    def test_a_block_reserves_size_slots(self):
        allocator = NodePortAllocator()
        assert allocator.next(NIXL_PORTS, size=4) == NIXL_PORTS.base
        assert allocator.next(NIXL_PORTS) == NIXL_PORTS.base + 4
        assert allocator.next(KV_EVENTS_PORTS, size=2) == KV_EVENTS_PORTS.base
        assert allocator.next(KV_EVENTS_PORTS) == KV_EVENTS_PORTS.base + 2

    def test_per_node_kinds_need_a_node(self):
        with pytest.raises(ValueError, match="allocated per node"):
            NodePortAllocator().next(HTTP_PORTS)

    def test_bases_override_a_kind_by_name(self):
        allocator = NodePortAllocator(bases={SIDECAR_GRPC_PORTS.name: 60000, SYS_PORTS.name: 9000})
        assert allocator.next(SIDECAR_GRPC_PORTS) == 60000
        assert allocator.next(SYS_PORTS) == 9000
        assert allocator.next(NCCL_PORTS) == NCCL_PORTS.base

    def test_range_exhaustion_is_an_error(self):
        allocator = NodePortAllocator(bases={"tiny": 65535})
        tiny = PortKind("tiny", 65535)
        assert allocator.next(tiny) == 65535
        with pytest.raises(ValueError, match="exhausted"):
            allocator.next(tiny)

    def test_every_kind_has_its_own_range(self):
        kinds = [
            SYS_PORTS,
            HTTP_PORTS,
            BOOTSTRAP_PORTS,
            KV_EVENTS_PORTS,
            NIXL_PORTS,
            NCCL_PORTS,
            DIST_INIT_PORTS,
            VLLM_SCAN_PORTS,
            MORIIO_HANDSHAKE_PORTS,
            MORIIO_NOTIFY_PORTS,
            TRTLLM_DIST_INIT_PORTS,
            TOKENSPEED_PORTS,
            TOKENSPEED_ZMQ_PORTS,
            TOKENSPEED_METRICS_PORTS,
            SIDECAR_GRPC_PORTS,
            PROXY_PORTS,
            LLM_D_DP_RANK_PORTS,
        ]
        assert len({kind.name for kind in kinds}) == len(kinds)
        assert len({kind.base for kind in kinds}) == len(kinds)


def _example_processes(config: SrtConfig) -> list[Process]:
    """The process topology srtctl would launch for a recipe, on synthetic nodes."""
    nodes = [f"node-{index}" for index in range(config.total_nodes)]
    endpoints = config.allocate_worker_endpoints(nodes)
    return config.worker_processes(
        endpoints,
        port_allocator=NodePortAllocator(bases={SIDECAR_GRPC_PORTS.name: config.dynamo.sidecar_port}),
    )


def _example_recipes() -> list[Path]:
    return sorted(path for example_dir in TOPOLOGY_EXAMPLE_DIRS for path in Path(example_dir).rglob("*.yaml"))


@pytest.mark.parametrize("recipe", _example_recipes(), ids=lambda path: str(path))
def test_example_topologies_bind_no_port_twice(recipe: Path):
    """Across every process of a recipe, nothing on one node shares a port and global kinds never repeat."""
    config = SrtConfig.from_yaml(recipe)
    processes = _example_processes(config)
    assert processes, recipe

    # Listeners each process binds on its own node. dist_init_port is shared by
    # the processes of one endpoint on purpose, and nixl_port by its DP ranks, so
    # they are checked per endpoint below rather than per process.
    per_node: Counter[tuple[str, str, int]] = Counter()
    for process in processes:
        ports = {
            "sys": process.sys_port,
            "http": process.http_port or None,
            "bootstrap": process.bootstrap_port,
            "kv_events": process.kv_events_port,
            "kvbm_zmq": process.kvbm_zmq_port,
            "sidecar_grpc": process.sidecar_grpc_port,
            "proxy": process.proxy_port,
            "nccl": process.nccl_port,
            "vllm_scan": process.vllm_scan_port,
            "moriio_handshake": process.moriio_handshake_port,
            "moriio_notify": process.moriio_notify_port,
            "trtllm_dist_init": process.trtllm_dist_init_port,
            "tokenspeed": process.tokenspeed_port,
            "tokenspeed_metrics": process.tokenspeed_metrics_port,
        }
        for kind, port in ports.items():
            if port is not None:
                per_node[(process.node, kind, port)] += 1
    duplicates = {key: count for key, count in per_node.items() if count > 1}
    assert not duplicates, f"{recipe}: ports bound twice on one node: {duplicates}"

    # Global kinds: one value per process across the whole job.
    for kind in (
        "sys_port",
        "kv_events_port",
        "nccl_port",
        "vllm_scan_port",
        "moriio_handshake_port",
        "moriio_notify_port",
        "trtllm_dist_init_port",
    ):
        values = [getattr(process, kind) for process in processes if getattr(process, kind) is not None]
        assert len(values) == len(set(values)), f"{recipe}: {kind} repeats across the job"

    # Per-endpoint kinds: one value per endpoint, distinct across endpoints.
    per_endpoint_nixl = {(p.endpoint_mode, p.endpoint_index, p.engine_id): p.nixl_port for p in processes}
    nixl_values = [port for port in per_endpoint_nixl.values() if port is not None]
    assert len(nixl_values) == len(set(nixl_values)), f"{recipe}: nixl_port repeats across endpoints"
    dist_init_by_leader = Counter(
        (p.node, p.dist_init_port)
        for p in processes
        if p.is_leader and p.dist_init_port is not None and p.engine_id == 0
    )
    assert all(count == 1 for count in dist_init_by_leader.values()), f"{recipe}: dist_init_port repeats on a node"
    # SMG binds all ZMQ handshakes on one frontend node, even for remote endpoints.
    zmq_by_endpoint = {(p.endpoint_mode, p.endpoint_index): p.tokenspeed_zmq_port for p in processes}
    zmq_ports = [port for port in zmq_by_endpoint.values() if port is not None]
    assert len(zmq_ports) == len(set(zmq_ports)), f"{recipe}: TokenSpeed handshakes repeat on the gateway"
    if zmq_ports:
        # The synthetic allocation starts at node-0, the required SMG head placement.
        # Compare across port kinds and include the router's own listeners.
        gateway_node = "node-0"
        gateway_ports = {FRONTEND_PUBLIC_PORT, SMG_METRICS_PORT}
        gateway_ports.update(port for node, _kind, port in per_node if node == gateway_node)
        gateway_ports.update(port for node, port in dist_init_by_leader if node == gateway_node)
        collisions = set(zmq_ports).intersection(gateway_ports)
        assert not collisions, f"{recipe}: gateway ZMQ ports collide with head-node listeners: {collisions}"


@pytest.mark.parametrize(
    "dp_args",
    [
        {"attn-dp-size": 2},
        {"attention_data_parallel_size": 2},
        # Deprecated spelling (sgl-project/sglang#41818) that older SGLang builds accept.
        {"dp-size": 2, "enable-dp-attention": True},
        # DP replicas publish per replica rank instead.
        {"tensor-parallel-size": 1, "dp-size": 2},
    ],
)
@pytest.mark.parametrize("sidecar", [False, True])
def test_sglang_dp_workers_sharing_a_node_get_disjoint_kv_events_blocks(dp_args: dict, sidecar: bool):
    """SGLang binds kv_events_port + DP rank, so 2-rank workers on one node need 2-port blocks.

    Two attention-DP prefill workers packed on one node used to get 5200 and 5201; worker 0's DP1
    publisher then bound 5201 too and failed with "Address already in use".
    """
    args = {"tensor-parallel-size": 2, **dp_args}
    data = {
        "schema": 2,
        "engine": "sglang",
        "name": "sglang-dp-kv-events",
        "model": {"path": "hf:Qwen/Qwen3-0.6B", "container": "lmsysorg/sglang:latest", "precision": "bf16"},
        "resources": {"gpu_type": "gb300", "gpus_per_node": 4},
        "dynamo": {"sidecar": sidecar},
        "roles": {
            "prefill": {"nodes": 1, "workers": 2, "gpus": 2, "kv_events": True, "args": args},
            "decode": {"nodes": 1, "workers": 1, "gpus": 2, "kv_events": True, "args": args},
        },
    }
    config = SrtConfig.Schema().load(resolve_config_with_defaults(data, None))
    processes = _example_processes(config)
    prefill_nodes = {p.node for p in processes if p.endpoint_mode == "prefill"}
    assert len(prefill_nodes) == 1, "both prefill workers should share a node for this test"

    bound: Counter[tuple[str, int]] = Counter()
    for process in processes:
        backend = config.backend_for_role(process.endpoint_mode)
        assert isinstance(backend, SGLangBackend)
        ranks = backend.num_dp_ranks(process.endpoint_mode)
        assert ranks == 2
        for rank in range(ranks):
            bound[(process.node, process.kv_events_port + rank)] += 1
    duplicates = {key: count for key, count in bound.items() if count > 1}
    assert not duplicates, f"KV-event ports bound twice on one node: {duplicates}"


DEDICATED_FRONTENDS_EXAMPLE = Path("examples/mocker/dynamo-dedicated-frontends.yaml")


def _merged(recipe: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(recipe)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merged(merged[key], value)
        else:
            merged[key] = value
    return merged


def _served_port(value: object) -> int | None:
    """The port of a launch-plan ``ports`` entry the process serves (``"2379 (serves, etcd_client)"``)."""
    match = re.match(r"(\d+) \(serves", str(value))
    return int(match.group(1)) if match else None


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"roles": {"agg": {"nodes": 1, "workers": 1}}},
        {
            "frontend": {"num_additional_frontends": 41},
            "services": [{"name": "etcd", "type": "etcd"}, {"name": "nats", "type": "nats"}],
            "benchmark": {"placement": {"node": "dedicated"}},
        },
    ],
    ids=["as-shipped", "one-worker-node", "42-replicas-beside-etcd-nats-and-client"],
)
def test_dedicated_frontend_replicas_bind_no_port_another_listener_on_their_node_uses(
    overrides: dict[str, Any], tmp_path: Path
):
    """Replicas sharing the dedicated node take distinct ports that nothing else on it serves.

    The launch plan lists every process srtctl starts with the ports it serves; nginx (its
    listen port is in nginx.conf) and listeners started on their default port (NATS, the
    exporters) are added from their constants, as is every other port srtctl assigns by default.
    """
    recipe = _merged(yaml.safe_load(DEDICATED_FRONTENDS_EXAMPLE.read_text()), overrides)
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe))
    source = tmp_path / "srt-slurm"
    for name in _CHECKOUT_DIRS:
        (source / name).mkdir(parents=True)
    with clean_checkout():
        processes = generate_launch_plan(recipe_path, srtctl_source=source)["processes"]

    replicas = {key: process for key, process in processes.items() if key.startswith("frontend/")}
    assert len(replicas) == recipe["frontend"]["num_additional_frontends"] + 1
    (node,) = {process["node"] for process in replicas.values()}
    assert processes["nginx/0/0"]["node"] == node
    replica_ports = [_served_port(process["ports"]["flag:--http-port"]) for process in replicas.values()]
    assert len(set(replica_ports)) == len(replica_ports), f"replicas share a port: {replica_ports}"

    others = {
        port
        for key, process in processes.items()
        if process["node"] == node and not key.startswith("frontend/")
        for value in (process.get("ports") or {}).values()
        if (port := _served_port(value)) is not None
    }
    assert others, "the dedicated node should run more than the frontends"
    defaults = {
        value
        for name, value in vars(srtctl.ports).items()
        if name.endswith(("_PORT", "_PORT_BASE")) and isinstance(value, int) and value != FRONTEND_INTERNAL_PORT
    }
    others |= defaults | {FRONTEND_PUBLIC_PORT, DCGM_EXPORTER_PORT, NODE_EXPORTER_PORT, PROCESS_EXPORTER_PORT}
    collisions = set(replica_ports) & others
    assert not collisions, f"replica ports collide with other listeners on {node}: {sorted(collisions)}"
