# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for endpoint allocation logic."""

from pathlib import Path

import pytest

from srtctl.core.topology import (
    NodePortAllocator,
    allocate_endpoints,
    allocate_endpoints_het,
    endpoints_to_processes,
)
from srtctl.ports import (
    DYN_SYSTEM_PORT_BASE,
    KV_EVENTS_PORT_BASE,
    SGLANG_BOOTSTRAP_PORT_BASE,
    SGLANG_HTTP_PORT_BASE,
    SGLANG_HTTP_PORT_STRIDE,
    VLLM_NIXL_PORT_BASE,
)


class TestAllocateEndpoints:
    """Tests for allocate_endpoints function."""

    def test_multiple_endpoints_per_node(self):
        """Test multiple endpoints sharing a single node."""
        # 2 prefill endpoints, 2 GPUs each, 4 GPUs per node -> both on node0
        # 2 decode endpoints, 2 GPUs each, 4 GPUs per node -> both on node1
        endpoints = allocate_endpoints(
            num_prefill=2,
            num_decode=2,
            num_agg=0,
            gpus_per_prefill=2,
            gpus_per_decode=2,
            gpus_per_agg=8,
            gpus_per_node=4,
            available_nodes=("node0", "node1"),
        )

        assert len(endpoints) == 4

        # Check prefill endpoints - both should be on the SAME node
        prefill_eps = [e for e in endpoints if e.mode == "prefill"]
        assert len(prefill_eps) == 2
        assert prefill_eps[0].nodes[0] == prefill_eps[1].nodes[0] == "node0"
        assert prefill_eps[0].total_gpus == 2
        assert prefill_eps[1].total_gpus == 2
        # They should have different GPU indices
        assert prefill_eps[0].gpu_indices != prefill_eps[1].gpu_indices
        assert prefill_eps[0].gpu_indices == frozenset({0, 1})
        assert prefill_eps[1].gpu_indices == frozenset({2, 3})

        # Check decode endpoints - both should be on the SAME node (node1)
        decode_eps = [e for e in endpoints if e.mode == "decode"]
        assert len(decode_eps) == 2
        assert decode_eps[0].nodes[0] == decode_eps[1].nodes[0] == "node1"
        assert decode_eps[0].gpu_indices == frozenset({0, 1})
        assert decode_eps[1].gpu_indices == frozenset({2, 3})

    def test_full_node_endpoints(self):
        """Test endpoints that use full nodes."""
        endpoints = allocate_endpoints(
            num_prefill=2,
            num_decode=2,
            num_agg=0,
            gpus_per_prefill=4,
            gpus_per_decode=4,
            gpus_per_agg=8,
            gpus_per_node=4,
            available_nodes=("node0", "node1", "node2", "node3"),
        )

        assert len(endpoints) == 4

        # Each endpoint should use a full node
        for ep in endpoints:
            assert ep.total_gpus == 4
            assert len(ep.nodes) == 1

    def test_multi_node_endpoints(self):
        """Test endpoints that span multiple nodes."""
        # 1 prefill worker, 8 GPUs, 4 GPUs per node -> spans 2 nodes
        endpoints = allocate_endpoints(
            num_prefill=1,
            num_decode=1,
            num_agg=0,
            gpus_per_prefill=8,
            gpus_per_decode=8,
            gpus_per_agg=8,
            gpus_per_node=4,
            available_nodes=("node0", "node1", "node2", "node3"),
        )

        assert len(endpoints) == 2

        # Each endpoint should span 2 nodes
        for ep in endpoints:
            assert len(ep.nodes) == 2
            assert ep.total_gpus == 8
            assert ep.gpu_indices == frozenset(range(4))

    def test_multi_node_worker_leaves_gpus_idle_evenly(self):
        """6 GPUs on 4-GPU nodes use 3+3, not 4+2 (nnodes needs an even split)."""
        endpoints = allocate_endpoints(
            num_prefill=2,
            num_decode=1,
            num_agg=0,
            gpus_per_prefill=6,
            gpus_per_decode=8,
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=("n0", "n1", "n2", "n3", "n4", "n5"),
        )

        prefill = [e for e in endpoints if e.mode == "prefill"]
        decode = [e for e in endpoints if e.mode == "decode"]

        assert [ep.nodes for ep in prefill] == [("n0", "n1"), ("n2", "n3")]
        for ep in prefill:
            assert ep.gpu_indices == frozenset({0, 1, 2})
            assert ep.total_gpus == 6
        assert decode[0].nodes == ("n4", "n5")
        assert decode[0].gpu_indices == frozenset(range(4))
        assert decode[0].total_gpus == 8

        processes = endpoints_to_processes(prefill)
        assert len(processes) == 4
        assert all(p.gpu_indices == frozenset({0, 1, 2}) for p in processes)

    def test_multi_node_worker_rejects_uneven_gpu_split(self):
        """A GPU count that cannot split evenly across spanned nodes is rejected."""
        with pytest.raises(ValueError, match="not an even split"):
            allocate_endpoints(
                num_prefill=1,
                num_decode=0,
                num_agg=0,
                gpus_per_prefill=5,
                gpus_per_decode=1,
                gpus_per_agg=0,
                gpus_per_node=4,
                available_nodes=("n0", "n1"),
            )

    def test_insufficient_gpus(self):
        """Test that we raise an error when there are insufficient GPUs."""
        # This should raise an IndexError when trying to access nodes that don't exist
        with pytest.raises((ValueError, IndexError)):
            allocate_endpoints(
                num_prefill=2,
                num_decode=2,
                num_agg=0,
                gpus_per_prefill=8,
                gpus_per_decode=8,
                gpus_per_agg=8,
                gpus_per_node=4,
                available_nodes=("node0", "node1"),  # Only 8 GPUs total, need 32
            )

    def test_single_endpoint_single_gpu(self):
        """Test edge case: single endpoint with single GPU."""
        endpoints = allocate_endpoints(
            num_prefill=1,
            num_decode=0,
            num_agg=0,
            gpus_per_prefill=1,
            gpus_per_decode=1,
            gpus_per_agg=8,
            gpus_per_node=4,
            available_nodes=("node0",),
        )

        assert len(endpoints) == 1
        assert endpoints[0].mode == "prefill"
        assert endpoints[0].total_gpus == 1

    def test_aggregated_mode(self):
        """Test aggregated mode (no disaggregation)."""
        endpoints = allocate_endpoints(
            num_prefill=0,
            num_decode=0,
            num_agg=2,
            gpus_per_prefill=4,
            gpus_per_decode=4,
            gpus_per_agg=4,
            gpus_per_node=4,
            available_nodes=("node0", "node1"),
        )

        assert len(endpoints) == 2
        for ep in endpoints:
            assert ep.mode == "agg"
            assert ep.total_gpus == 4

    def test_spread_workers_partial_node(self):
        """spread_workers=True forces each partial-node worker onto its own node."""
        endpoints = allocate_endpoints(
            num_prefill=1,
            num_decode=2,
            num_agg=0,
            gpus_per_prefill=1,
            gpus_per_decode=2,
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=("node0", "node1", "node2"),
            spread_workers=True,
        )

        decode_eps = [e for e in endpoints if e.mode == "decode"]
        assert len(decode_eps) == 2
        # Without spread_workers both decode workers would land on node1.
        assert decode_eps[0].nodes == ("node1",)
        assert decode_eps[1].nodes == ("node2",)
        assert decode_eps[0].gpu_indices == frozenset({0, 1})
        assert decode_eps[1].gpu_indices == frozenset({0, 1})

    def test_spread_workers_default_packs(self):
        """spread_workers=False (default) packs partial-node workers onto the same node."""
        endpoints = allocate_endpoints(
            num_prefill=0,
            num_decode=2,
            num_agg=0,
            gpus_per_prefill=0,
            gpus_per_decode=2,
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=("node0", "node1"),
        )

        decode_eps = [e for e in endpoints if e.mode == "decode"]
        assert decode_eps[0].nodes == ("node0",)
        assert decode_eps[1].nodes == ("node0",)

    def test_spread_workers_colocated_decode_shares_the_prefill_nodes(self):
        """spread_workers with a colocated decode (no node left past the spread prefill workers) used to index past
        the node list; each decode worker now goes on a prefill node in turn, on that node's highest free GPUs."""
        endpoints = allocate_endpoints(
            num_prefill=2,
            num_decode=4,
            num_agg=0,
            gpus_per_prefill=1,
            gpus_per_decode=1,
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=("node0", "node1"),
            spread_workers=True,
        )

        placed = [(e.mode, e.index, e.nodes, sorted(e.gpu_indices)) for e in endpoints]
        assert placed == [
            ("prefill", 0, ("node0",), [0]),
            ("prefill", 1, ("node1",), [0]),
            ("decode", 0, ("node0",), [3]),
            ("decode", 1, ("node1",), [3]),
            ("decode", 2, ("node0",), [2]),
            ("decode", 3, ("node1",), [2]),
        ]

    def test_spread_workers_colocated_decode_takes_the_other_half_of_the_node(self):
        """A TP2 decode beside a TP1 prefill gets the node's top two GPUs (the other socket on a 2+2 node)."""
        endpoints = allocate_endpoints(
            num_prefill=1,
            num_decode=1,
            num_agg=0,
            gpus_per_prefill=1,
            gpus_per_decode=2,
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=("node0",),
            spread_workers=True,
        )

        decode_eps = [e for e in endpoints if e.mode == "decode"]
        assert [(e.nodes, e.gpu_indices) for e in decode_eps] == [(("node0",), frozenset({2, 3}))]

    def test_spread_workers_colocated_decode_that_does_not_fit_raises(self):
        """Each node keeps its own free GPUs: three TP2 decode workers do not fit beside two TP1 prefill workers on
        two 4-GPU nodes, even though 2 + 6 GPUs equal the total."""
        with pytest.raises(ValueError, match="Not enough free GPUs: decode worker 2 needs 2 GPU"):
            allocate_endpoints(
                num_prefill=2,
                num_decode=3,
                num_agg=0,
                gpus_per_prefill=1,
                gpus_per_decode=2,
                gpus_per_agg=0,
                gpus_per_node=4,
                available_nodes=("node0", "node1"),
                spread_workers=True,
            )

    def test_prefill_decode_never_share_node_partial_allocation(self):
        """Test that prefill and decode workers are never colocated on the same node.

        This tests the bug fix for the case where:
        - 3 prefill workers with 2 GPUs each on 4-GPU nodes
        - prefill 0: node0 (GPUs 0,1)
        - prefill 1: node0 (GPUs 2,3) - node full, advance
        - prefill 2: node1 (GPUs 0,1) - partial allocation

        Without the fix, decode workers would start at node1, sharing with prefill 2.
        With the fix, decode workers should start at node2.
        """
        endpoints = allocate_endpoints(
            num_prefill=3,
            num_decode=1,
            num_agg=0,
            gpus_per_prefill=2,
            gpus_per_decode=32,  # 8 nodes * 4 GPUs/node
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=tuple(f"node{i}" for i in range(11)),  # Plenty of nodes
        )

        # Get prefill and decode endpoints
        prefill_eps = [e for e in endpoints if e.mode == "prefill"]
        decode_eps = [e for e in endpoints if e.mode == "decode"]

        assert len(prefill_eps) == 3
        assert len(decode_eps) == 1

        # Collect all nodes used by prefill workers
        prefill_nodes = set()
        for ep in prefill_eps:
            prefill_nodes.update(ep.nodes)

        # Collect all nodes used by decode workers
        decode_nodes = set()
        for ep in decode_eps:
            decode_nodes.update(ep.nodes)

        # Critical assertion: prefill and decode nodes must not overlap
        overlap = prefill_nodes & decode_nodes
        assert len(overlap) == 0, f"Prefill and decode workers share nodes: {overlap}"

        # Verify expected allocation
        assert prefill_eps[0].nodes == ("node0",)
        assert prefill_eps[0].gpu_indices == frozenset({0, 1})
        assert prefill_eps[1].nodes == ("node0",)
        assert prefill_eps[1].gpu_indices == frozenset({2, 3})
        assert prefill_eps[2].nodes == ("node1",)
        assert prefill_eps[2].gpu_indices == frozenset({0, 1})

        # Decode should start at node2, not node1
        assert decode_eps[0].nodes[0] == "node2"

    def test_prefill_decode_never_share_node_single_partial_prefill(self):
        """Test prefill/decode separation when only one prefill worker uses partial node."""
        endpoints = allocate_endpoints(
            num_prefill=1,
            num_decode=1,
            num_agg=0,
            gpus_per_prefill=2,
            gpus_per_decode=4,
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=("node0", "node1"),
        )

        prefill_eps = [e for e in endpoints if e.mode == "prefill"]
        decode_eps = [e for e in endpoints if e.mode == "decode"]

        # Prefill on node0 (GPUs 0,1), decode should be on node1 (not sharing node0)
        assert prefill_eps[0].nodes == ("node0",)
        assert prefill_eps[0].gpu_indices == frozenset({0, 1})

        assert decode_eps[0].nodes == ("node1",)
        assert decode_eps[0].gpu_indices == frozenset({0, 1, 2, 3})

    @pytest.mark.parametrize("gpus_per_decode,decode_nodes", [(4, ("node1",)), (8, ("node1", "node2"))])
    def test_colocated_whole_node_decode_starts_on_a_fresh_node(self, gpus_per_decode, decode_nodes):
        """With prefill/decode colocation, a decode worker that takes whole nodes skips the partly used prefill
        node instead of taking its GPUs 0-3 on top of the prefill."""
        endpoints = allocate_endpoints(
            num_prefill=1,
            num_decode=1,
            num_agg=0,
            gpus_per_prefill=2,
            gpus_per_decode=gpus_per_decode,
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=("node0", "node1", "node2"),
            allow_prefill_decode_colocation=True,
        )

        placed = [(e.mode, e.nodes, e.gpu_indices) for e in endpoints]
        assert placed == [
            ("prefill", ("node0",), frozenset({0, 1})),
            ("decode", decode_nodes, frozenset({0, 1, 2, 3})),
        ]


class TestEndpointsToProcesses:
    """Tests for endpoints_to_processes function."""

    def test_process_construction(self):
        """Test that endpoints_to_processes creates correct process mappings."""
        endpoints = allocate_endpoints(
            num_prefill=1,
            num_decode=1,
            num_agg=0,
            gpus_per_prefill=2,
            gpus_per_decode=2,
            gpus_per_agg=8,
            gpus_per_node=4,
            available_nodes=("node0",),
        )

        processes = endpoints_to_processes(endpoints, base_sys_port=8081)

        # SGLang creates one process per node
        assert len(processes) == 2

        # Check all sys_ports are unique
        ports = [p.sys_port for p in processes]
        assert len(ports) == len(set(ports)), "All processes should have unique sys_ports"

        # Check http_ports are unique per node (both on node0, so should differ)
        http_ports = [p.http_port for p in processes]
        assert len(http_ports) == len(set(http_ports)), "Processes on same node should have unique http_ports"

    def test_multi_node_process_construction(self):
        """Test process construction for multi-node endpoints."""
        endpoints = allocate_endpoints(
            num_prefill=1,
            num_decode=0,
            num_agg=0,
            gpus_per_prefill=8,
            gpus_per_decode=4,
            gpus_per_agg=8,
            gpus_per_node=4,
            available_nodes=("node0", "node1"),
        )

        processes = endpoints_to_processes(endpoints, base_sys_port=8081)

        # Multi-node endpoint should create one process per node
        assert len(processes) == 2
        nodes = [p.node for p in processes]
        assert "node0" in nodes
        assert "node1" in nodes

        # Only leader gets http_port, child gets 0
        leader = next(p for p in processes if p.is_leader)
        assert leader.http_port == SGLANG_HTTP_PORT_BASE
        assert leader.bootstrap_port == SGLANG_BOOTSTRAP_PORT_BASE  # prefill gets bootstrap port

        child = next(p for p in processes if not p.is_leader)
        assert child.http_port == 0
        # All processes in prefill endpoint share the same bootstrap port
        assert child.bootstrap_port == leader.bootstrap_port

    def test_cuda_visible_devices(self):
        """Test that CUDA_VISIBLE_DEVICES is set correctly for each process."""
        endpoints = allocate_endpoints(
            num_prefill=2,
            num_decode=0,
            num_agg=0,
            gpus_per_prefill=2,
            gpus_per_decode=2,
            gpus_per_agg=8,
            gpus_per_node=4,
            available_nodes=("node0",),
        )

        processes = endpoints_to_processes(endpoints, base_sys_port=8081)

        # Each process should have correct GPU indices
        for p in processes:
            assert len(p.gpu_indices) == 2
            # Check cuda_visible_devices is formatted correctly
            assert "," in p.cuda_visible_devices or p.cuda_visible_devices.isdigit()

    def test_kv_events_port_allocation(self):
        """Test that kv_events_port is allocated for all nodes (not just leaders)."""
        endpoints = allocate_endpoints(
            num_prefill=2,
            num_decode=2,
            num_agg=0,
            gpus_per_prefill=2,
            gpus_per_decode=2,
            gpus_per_agg=8,
            gpus_per_node=4,
            available_nodes=("node0", "node1"),
        )

        processes = endpoints_to_processes(endpoints, base_sys_port=8081)

        # All processes should have kv_events_port (each node publishes independently)
        kv_ports = [p.kv_events_port for p in processes]
        assert all(port is not None for port in kv_ports), "All processes should have kv_events_port"
        assert len(kv_ports) == len(set(kv_ports)), "All kv_events_ports should be globally unique"

        # Ports should be sequential starting from the centralized default
        # With 2 prefill + 2 decode workers, each on single node = 4 processes = 4 ports
        assert sorted(kv_ports) == [
            KV_EVENTS_PORT_BASE,
            KV_EVENTS_PORT_BASE + 1,
            KV_EVENTS_PORT_BASE + 2,
            KV_EVENTS_PORT_BASE + 3,
        ]

    def test_kv_events_port_same_node_unique(self):
        """Test kv_events_port is unique even when workers share a node."""
        # 2 prefill workers on same node
        endpoints = allocate_endpoints(
            num_prefill=2,
            num_decode=0,
            num_agg=0,
            gpus_per_prefill=2,
            gpus_per_decode=2,
            gpus_per_agg=8,
            gpus_per_node=4,
            available_nodes=("node0",),
        )

        processes = endpoints_to_processes(endpoints, base_sys_port=8081)

        # Both on node0, both should have unique ports
        assert len(processes) == 2
        assert processes[0].node == processes[1].node == "node0"
        assert processes[0].kv_events_port != processes[1].kv_events_port
        assert processes[0].kv_events_port == KV_EVENTS_PORT_BASE
        assert processes[1].kv_events_port == KV_EVENTS_PORT_BASE + 1

    def test_kv_events_block_per_publisher(self):
        """A process with N KV-event publishers reserves N ports, so DP workers on one node do not overlap."""
        endpoints = allocate_endpoints(
            num_prefill=2,
            num_decode=1,
            num_agg=0,
            gpus_per_prefill=2,
            gpus_per_decode=2,
            gpus_per_agg=8,
            gpus_per_node=4,
            available_nodes=("node0", "node1"),
        )

        processes = endpoints_to_processes(
            endpoints, base_sys_port=8081, kv_events_port_sizes={"prefill": 2, "decode": 2}
        )

        ports = {(p.endpoint_mode, p.endpoint_index): (p.node, p.kv_events_port) for p in processes}
        assert ports == {
            ("prefill", 0): ("node0", KV_EVENTS_PORT_BASE),
            ("prefill", 1): ("node0", KV_EVENTS_PORT_BASE + 2),
            ("decode", 0): ("node1", KV_EVENTS_PORT_BASE + 4),
        }

    def test_nixl_port_allocation(self):
        """Test NIXL ports are allocated globally unique from the default."""
        from srtctl.core.topology import Endpoint

        endpoints = [
            Endpoint(
                mode="prefill",
                index=0,
                nodes=("node0",),
                gpu_indices=frozenset(range(8)),
                gpus_per_node=8,
            ),
            Endpoint(
                mode="decode",
                index=0,
                nodes=("node1",),
                gpu_indices=frozenset(range(8)),
                gpus_per_node=8,
            ),
        ]

        processes = endpoints_to_processes(endpoints)

        # Each process should have a unique NIXL port
        nixl_ports = [p.nixl_port for p in processes]
        assert all(port is not None for port in nixl_ports), "All processes should have nixl_port"
        assert len(nixl_ports) == len(set(nixl_ports))  # All unique
        assert min(nixl_ports) == VLLM_NIXL_PORT_BASE  # Starts at base
        assert nixl_ports == [VLLM_NIXL_PORT_BASE, VLLM_NIXL_PORT_BASE + 1]  # Sequential


class TestDefaultPorts:
    """Tests for centralized default port values."""

    def test_allocator_uses_centralized_defaults(self):
        from srtctl.ports import BOOTSTRAP_PORTS, HTTP_PORTS, KV_EVENTS_PORTS, NIXL_PORTS

        allocator = NodePortAllocator()
        assert allocator.next(HTTP_PORTS, "node0") == SGLANG_HTTP_PORT_BASE
        assert allocator.next(BOOTSTRAP_PORTS, "node0") == SGLANG_BOOTSTRAP_PORT_BASE
        assert allocator.next(KV_EVENTS_PORTS) == KV_EVENTS_PORT_BASE
        assert allocator.next(NIXL_PORTS) == VLLM_NIXL_PORT_BASE

    def test_http_ports_use_centralized_stride(self):
        from srtctl.ports import HTTP_PORTS

        allocator = NodePortAllocator()
        assert allocator.next(HTTP_PORTS, "node0") == SGLANG_HTTP_PORT_BASE
        assert allocator.next(HTTP_PORTS, "node0") == SGLANG_HTTP_PORT_BASE + SGLANG_HTTP_PORT_STRIDE
        assert allocator.next(HTTP_PORTS, "node1") == SGLANG_HTTP_PORT_BASE

    def test_endpoints_to_processes_uses_default_sys_port(self):
        endpoints = allocate_endpoints(
            num_prefill=1,
            num_decode=1,
            num_agg=0,
            gpus_per_prefill=2,
            gpus_per_decode=2,
            gpus_per_agg=8,
            gpus_per_node=4,
            available_nodes=("node0",),
        )

        processes = endpoints_to_processes(endpoints)

        assert [p.sys_port for p in processes] == [DYN_SYSTEM_PORT_BASE, DYN_SYSTEM_PORT_BASE + 1]


class TestAllocateEndpointsHet:
    """Per-side heterogeneous-job allocation."""

    def test_prefill_and_decode_isolated_to_own_pools(self):
        """Prefill workers only land on prefill_nodes; decode only on decode_nodes."""
        # Asymmetric: 12 prefill nodes + 10 decode nodes (the 48+40 case)
        prefill_nodes = tuple(f"p-{i:02d}" for i in range(12))
        decode_nodes = tuple(f"d-{i:02d}" for i in range(10))

        endpoints = allocate_endpoints_het(
            num_prefill=12,
            gpus_per_prefill=4,
            prefill_nodes=prefill_nodes,
            num_decode=10,
            gpus_per_decode=4,
            decode_nodes=decode_nodes,
            gpus_per_node=4,
        )

        prefill_eps = [e for e in endpoints if e.mode == "prefill"]
        decode_eps = [e for e in endpoints if e.mode == "decode"]
        assert len(prefill_eps) == 12
        assert len(decode_eps) == 10

        # Side isolation: no prefill endpoint lands on a decode node, and vice versa.
        for ep in prefill_eps:
            for node in ep.nodes:
                assert node in prefill_nodes, f"prefill ep on decode node {node}"
        for ep in decode_eps:
            for node in ep.nodes:
                assert node in decode_nodes, f"decode ep on prefill node {node}"

    def test_het_group_tagged_on_endpoints(self):
        prefill_nodes = ("p0", "p1")
        decode_nodes = ("d0", "d1")
        endpoints = allocate_endpoints_het(
            num_prefill=2,
            gpus_per_prefill=4,
            prefill_nodes=prefill_nodes,
            num_decode=2,
            gpus_per_decode=4,
            decode_nodes=decode_nodes,
            gpus_per_node=4,
        )
        for ep in endpoints:
            if ep.mode == "prefill":
                assert ep.het_group == 0
            elif ep.mode == "decode":
                assert ep.het_group == 1

    def test_het_group_propagates_to_processes(self):
        endpoints = allocate_endpoints_het(
            num_prefill=1,
            gpus_per_prefill=4,
            prefill_nodes=("p0",),
            num_decode=1,
            gpus_per_decode=4,
            decode_nodes=("d0",),
            gpus_per_node=4,
        )
        processes = endpoints_to_processes(endpoints)
        for proc in processes:
            if proc.endpoint_mode == "prefill":
                assert proc.het_group == 0
            elif proc.endpoint_mode == "decode":
                assert proc.het_group == 1

    def test_multi_node_prefill_worker_stays_in_prefill_pool(self):
        # Single prefill worker with TP8 (2 nodes) — confirm it pulls from prefill_nodes only.
        prefill_nodes = ("p0", "p1", "p2", "p3")
        decode_nodes = ("d0", "d1")
        endpoints = allocate_endpoints_het(
            num_prefill=1,
            gpus_per_prefill=8,
            prefill_nodes=prefill_nodes,
            num_decode=2,
            gpus_per_decode=4,
            decode_nodes=decode_nodes,
            gpus_per_node=4,
        )
        prefill_ep = next(e for e in endpoints if e.mode == "prefill")
        assert len(prefill_ep.nodes) == 2
        for node in prefill_ep.nodes:
            assert node in prefill_nodes


@pytest.mark.parametrize("gpu_count, expected_counts", [(6, [4, 2]), (5, [4, 1]), (12, [4, 4, 4]), (32, [4] * 8)])
def test_multinode_exact_gpu_count(gpu_count: int, expected_counts: list[int]) -> None:
    from srtctl.backends.trtllm import TRTLLMBackend

    nodes = len(expected_counts)
    endpoints = TRTLLMBackend().allocate_endpoints(
        num_prefill=1,
        num_decode=1,
        num_agg=0,
        gpus_per_prefill=gpu_count,
        gpus_per_decode=4,
        gpus_per_agg=0,
        gpus_per_node=4,
        available_nodes=tuple(f"node{i}" for i in range(nodes + 1)),
    )
    prefill, decode = endpoints
    assert prefill.total_gpus == gpu_count
    assert decode.nodes == (f"node{nodes}",)
    processes = endpoints_to_processes(endpoints)
    assert [len(p.gpu_indices) for p in processes if p.endpoint_mode == "prefill"] == expected_counts


@pytest.mark.parametrize("gpu_count", [0, -1])
def test_trtllm_rejects_nonpositive_worker_gpu_count(gpu_count: int) -> None:
    from srtctl.backends.trtllm import TRTLLMBackend

    with pytest.raises(ValueError, match="GPUs per worker must be positive"):
        TRTLLMBackend().allocate_endpoints(
            num_prefill=1,
            num_decode=0,
            num_agg=0,
            gpus_per_prefill=gpu_count,
            gpus_per_decode=0,
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=("node0",),
        )


def test_trtllm_partial_workers_stay_on_single_nodes() -> None:
    from srtctl.backends.trtllm import TRTLLMBackend

    endpoints = TRTLLMBackend().allocate_endpoints(
        num_prefill=2,
        num_decode=0,
        num_agg=0,
        gpus_per_prefill=3,
        gpus_per_decode=0,
        gpus_per_agg=0,
        gpus_per_node=4,
        available_nodes=("node0", "node1"),
    )
    assert [ep.nodes for ep in endpoints] == [("node0",), ("node1",)]
    assert [ep.total_gpus for ep in endpoints] == [3, 3]
    assert [(p.node, sorted(p.gpu_indices)) for p in endpoints_to_processes(endpoints)] == [
        ("node0", [0, 1, 2]),
        ("node1", [0, 1, 2]),
    ]


def test_two_dep6_workers_reject_insufficient_nodes() -> None:
    from srtctl.backends.trtllm import TRTLLMBackend

    with pytest.raises(ValueError, match="Not enough nodes for GPU allocation"):
        TRTLLMBackend().allocate_endpoints(
            num_prefill=2,
            num_decode=0,
            num_agg=0,
            gpus_per_prefill=6,
            gpus_per_decode=0,
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=("node0", "node1"),
        )


def test_two_dep6_workers_spread_across_four_nodes() -> None:
    from srtctl.backends.trtllm import TRTLLMBackend

    endpoints = TRTLLMBackend().allocate_endpoints(
        num_prefill=2,
        num_decode=0,
        num_agg=0,
        gpus_per_prefill=6,
        gpus_per_decode=0,
        gpus_per_agg=0,
        gpus_per_node=4,
        available_nodes=("node0", "node1", "node2", "node3"),
        spread_workers=True,
    )
    assert [ep.nodes for ep in endpoints] == [("node0", "node1"), ("node2", "node3")]
    assert [ep.total_gpus for ep in endpoints] == [6, 6]
    assert [(p.node, sorted(p.gpu_indices)) for p in endpoints_to_processes(endpoints)] == [
        ("node0", [0, 1, 2, 3]),
        ("node1", [0, 1]),
        ("node2", [0, 1, 2, 3]),
        ("node3", [0, 1]),
    ]


@pytest.mark.parametrize("heterogeneous", [False, True])
def test_two_dep6_workers_share_three_nodes(heterogeneous: bool) -> None:
    from srtctl.backends.trtllm import TRTLLMBackend

    if heterogeneous:
        endpoints = allocate_endpoints_het(
            num_prefill=2,
            gpus_per_prefill=6,
            prefill_nodes=("node0", "node1", "node2"),
            num_decode=1,
            gpus_per_decode=4,
            decode_nodes=("node3",),
            gpus_per_node=4,
            pack_multinode_workers=True,
        )
    else:
        endpoints = TRTLLMBackend().allocate_endpoints(
            num_prefill=2,
            num_decode=1,
            num_agg=0,
            gpus_per_prefill=6,
            gpus_per_decode=4,
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=("node0", "node1", "node2", "node3"),
        )
    assert [e.total_gpus for e in endpoints] == [6, 6, 4]
    processes = endpoints_to_processes(endpoints)
    assert [(p.node, sorted(p.gpu_indices)) for p in processes] == [
        ("node0", [0, 1, 2, 3]),
        ("node1", [0, 1]),
        ("node2", [0, 1, 2, 3]),
        ("node1", [2, 3]),
        ("node3", [0, 1, 2, 3]),
    ]
    slots = [(p.node, gpu) for p in processes for gpu in p.gpu_indices]
    assert len(slots) == len(set(slots)) == 16
    if heterogeneous:
        assert [e.het_group for e in endpoints] == [0, 0, 1]


def test_dep6_recipe_preserves_gpu_demand(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from srtctl.core.config import load_config
    from srtctl.core.resource_snapshot import _backend_gpus_by_node

    recipe = tmp_path / "dep6.yaml"
    recipe.write_text("""schema: 2
name: dep6
model:
  path: /model
  container: /container.sqsh
  precision: fp8
resources:
  gpu_type: gb200
  gpus_per_node: 4
engine: trtllm
frontend:
  type: trtllm_serve
  enable_multiple_frontends: false
roles:
  prefill:
    nodes: 3
    workers: 2
    gpus: 6
    args:
      tensor_parallel_size: 6
      moe_expert_parallel_size: 6
      enable_attention_dp: true
  decode:
    nodes: 1
    workers: 1
    gpus: 4
    args:
      tensor_parallel_size: 4
      moe_expert_parallel_size: 4
""")
    config = load_config(recipe)
    runtime = SimpleNamespace(nodes=SimpleNamespace(het=False, worker=("A", "B", "C", "D")))
    assert config.total_nodes == 4
    assert _backend_gpus_by_node(config, runtime) == {"A": 4, "B": 4, "C": 4, "D": 4}


class TestExplicitGpuIndices:
    """``roles.<role>.gpu_indices`` places a partial-node worker on named GPUs."""

    def test_agg_worker_takes_the_named_gpus(self) -> None:
        endpoints = allocate_endpoints(
            num_prefill=0,
            num_decode=0,
            num_agg=1,
            gpus_per_prefill=0,
            gpus_per_decode=0,
            gpus_per_agg=2,
            gpus_per_node=4,
            available_nodes=("node0", "node1"),
            gpu_indices_by_mode={"agg": (frozenset({0, 2}),)},
        )
        assert [(e.nodes, e.gpu_indices) for e in endpoints] == [(("node0",), frozenset({0, 2}))]
        processes = endpoints_to_processes(endpoints)
        assert [p.cuda_visible_devices for p in processes] == ["0,2"]

    def test_one_worker_per_node_even_when_packing_would_fit(self) -> None:
        """Two 2-GPU workers normally share a 4-GPU node; with explicit GPUs each takes a node."""
        endpoints = allocate_endpoints(
            num_prefill=0,
            num_decode=2,
            num_agg=0,
            gpus_per_prefill=0,
            gpus_per_decode=2,
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=("node0", "node1"),
            gpu_indices_by_mode={"decode": (frozenset({0, 2}),)},
        )
        assert [e.nodes for e in endpoints] == [("node0",), ("node1",)]
        assert all(e.gpu_indices == frozenset({0, 2}) for e in endpoints)

    def test_trtllm_packing_path_honors_the_set(self) -> None:
        """The MPI packer (pack_multinode_workers) also yields to an explicit set."""
        endpoints = allocate_endpoints(
            num_prefill=1,
            num_decode=1,
            num_agg=0,
            gpus_per_prefill=2,
            gpus_per_decode=2,
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=("node0", "node1"),
            pack_multinode_workers=True,
            gpu_indices_by_mode={"decode": (frozenset({1, 3}),)},
        )
        prefill, decode = endpoints
        assert prefill.gpu_indices == frozenset({0, 1})
        assert decode.nodes == ("node1",)
        assert decode.gpu_indices == frozenset({1, 3})

    def test_unaffected_modes_keep_the_default_packing(self) -> None:
        endpoints = allocate_endpoints(
            num_prefill=2,
            num_decode=0,
            num_agg=0,
            gpus_per_prefill=2,
            gpus_per_decode=0,
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=("node0",),
            gpu_indices_by_mode={"decode": (frozenset({0, 2}),)},
        )
        assert [e.gpu_indices for e in endpoints] == [frozenset({0, 1}), frozenset({2, 3})]

    def test_het_allocation_passes_the_set_through(self) -> None:
        endpoints = allocate_endpoints_het(
            num_prefill=1,
            gpus_per_prefill=2,
            prefill_nodes=("p0",),
            num_decode=1,
            gpus_per_decode=2,
            decode_nodes=("d0",),
            gpus_per_node=4,
            gpu_indices_by_mode={"prefill": (frozenset({0, 2}),), "decode": (frozenset({1, 3}),)},
        )
        assert [(e.mode, e.gpu_indices) for e in endpoints] == [
            ("prefill", frozenset({0, 2})),
            ("decode", frozenset({1, 3})),
        ]

    def test_set_size_must_match_the_worker(self) -> None:
        with pytest.raises(ValueError, match="need 2 GPUs each"):
            allocate_endpoints(
                num_prefill=0,
                num_decode=0,
                num_agg=1,
                gpus_per_prefill=0,
                gpus_per_decode=0,
                gpus_per_agg=2,
                gpus_per_node=4,
                available_nodes=("node0",),
                gpu_indices_by_mode={"agg": (frozenset({0}),)},
            )

    def test_set_must_fit_the_node(self) -> None:
        with pytest.raises(ValueError, match="do not fit a 4-GPU node"):
            allocate_endpoints(
                num_prefill=0,
                num_decode=0,
                num_agg=1,
                gpus_per_prefill=0,
                gpus_per_decode=0,
                gpus_per_agg=2,
                gpus_per_node=4,
                available_nodes=("node0",),
                gpu_indices_by_mode={"agg": (frozenset({0, 4}),)},
            )

    def test_two_slots_fill_a_node_then_move_on(self) -> None:
        """Two per-node slots: workers 0 and 1 share node0, workers 2 and 3 share node1."""
        endpoints = allocate_endpoints(
            num_prefill=0,
            num_decode=4,
            num_agg=0,
            gpus_per_prefill=0,
            gpus_per_decode=2,
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=("node0", "node1"),
            gpu_indices_by_mode={"decode": (frozenset({0, 2}), frozenset({1, 3}))},
        )
        assert [(e.nodes, e.gpu_indices) for e in endpoints] == [
            (("node0",), frozenset({0, 2})),
            (("node0",), frozenset({1, 3})),
            (("node1",), frozenset({0, 2})),
            (("node1",), frozenset({1, 3})),
        ]
        assert [p.cuda_visible_devices for p in endpoints_to_processes(endpoints)] == ["0,2", "1,3", "0,2", "1,3"]

    def test_odd_worker_count_leaves_the_last_slot_free(self) -> None:
        endpoints = allocate_endpoints(
            num_prefill=0,
            num_decode=3,
            num_agg=0,
            gpus_per_prefill=0,
            gpus_per_decode=2,
            gpus_per_agg=0,
            gpus_per_node=4,
            available_nodes=("node0", "node1"),
            gpu_indices_by_mode={"decode": (frozenset({0, 2}), frozenset({1, 3}))},
        )
        assert [e.nodes for e in endpoints] == [("node0",), ("node0",), ("node1",)]
        assert endpoints[2].gpu_indices == frozenset({0, 2})

    def test_slots_must_not_overlap(self) -> None:
        with pytest.raises(ValueError, match="overlap on GPUs \\[2\\]"):
            allocate_endpoints(
                num_prefill=0,
                num_decode=2,
                num_agg=0,
                gpus_per_prefill=0,
                gpus_per_decode=2,
                gpus_per_agg=0,
                gpus_per_node=4,
                available_nodes=("node0",),
                gpu_indices_by_mode={"decode": (frozenset({0, 2}), frozenset({2, 3}))},
            )

    def test_not_enough_nodes_for_the_layout(self) -> None:
        with pytest.raises(ValueError, match="needs 2 node\\(s\\) for 3 worker\\(s\\) at 2 per node"):
            allocate_endpoints(
                num_prefill=0,
                num_decode=3,
                num_agg=0,
                gpus_per_prefill=0,
                gpus_per_decode=2,
                gpus_per_agg=0,
                gpus_per_node=4,
                available_nodes=("node0",),
                gpu_indices_by_mode={"decode": (frozenset({0, 2}), frozenset({1, 3}))},
            )
