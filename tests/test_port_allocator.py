# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every port a worker binds comes from NodePortAllocator, and no two listeners collide.

The unit tests pin the allocator's contract; the corpus test builds the process
topology of every topology example under ``examples/`` and asserts that no two
processes on a node share a port and that job-global kinds never repeat.
"""

from collections import Counter
from pathlib import Path

import pytest

from srtctl.backends.sglang import SGLangBackend
from srtctl.core.config import resolve_config_with_defaults
from srtctl.core.schema import SrtConfig
from srtctl.core.topology import NodePortAllocator, Process
from srtctl.ports import (
    BOOTSTRAP_PORTS,
    DIST_INIT_PORTS,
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


def _mooncake_example_recipes() -> list[Path]:
    """Every single-job example that declares a Mooncake service."""
    not_a_job = {"examples/features/override.yaml", "examples/features/sweep.yaml"}
    return sorted(
        path
        for path in Path("examples").rglob("*.yaml")
        if path.as_posix() not in not_a_job and "type: mooncake-" in path.read_text()
    )


@pytest.mark.parametrize("recipe", _mooncake_example_recipes(), ids=lambda path: str(path))
def test_mooncake_service_ports_outside_allocator_blocks(recipe: Path):
    """The ports a recipe gives its Mooncake services stay out of every worker port block and port."""
    from srtctl.ports import port_kind_ranges
    from srtctl.services import get_service_kind
    from srtctl.services.implicit import effective_services

    config = SrtConfig.from_yaml(recipe)
    worker_ports = {
        value
        for process in _example_processes(config)
        for key, value in vars(process).items()
        if key.endswith("_port") and isinstance(value, int)
    }
    for entry in effective_services(config):
        for key, port in get_service_kind(entry.service.type).option_ports(entry.service).items():
            assert port not in worker_ports, f"{recipe}: services[{entry.service.name}].options.{key}"
            blocks = [kind.name for kind, block in port_kind_ranges() if port in block]
            assert not blocks, f"{recipe}: services[{entry.service.name}].options.{key}={port} in {blocks}"
