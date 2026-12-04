# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DP rank placement includes every model-parallel dimension."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from srtctl.backends import VLLMBackend
from srtctl.core.schema import RoleConfig
from srtctl.core.topology import Endpoint


@pytest.mark.parametrize("frontend", ["llm-d", "sglang-router", "dynamo"])
@pytest.mark.parametrize("node_count", [1, 2])
@pytest.mark.parametrize("tp,pp,pcp", [(1, 1, 2), (2, 1, 2), (1, 2, 2)])
def test_dp_ranks_own_complete_model_parallel_groups(frontend, node_count, tp, pp, pcp):
    replica_size = tp * pp * pcp
    backend = VLLMBackend(
        dp_launch_mode="per_gpu",
        roles={
            "agg": RoleConfig(
                args={
                    "data-parallel-size": 2 * node_count,
                    "tensor-parallel-size": tp,
                    "pipeline-parallel-size": pp,
                    "prefill-context-parallel-size": pcp,
                    "data-parallel-external-lb": True,
                }
            )
        },
    )
    endpoint = Endpoint("agg", 0, tuple(f"node{i}" for i in range(node_count)), frozenset(range(2 * replica_size)))
    processes = backend.endpoints_to_processes([endpoint], frontend_type=frontend)

    assert len(processes) == 2 * node_count
    assert [p.dp_rank for p in processes] == list(range(2 * node_count))
    for node in endpoint.nodes:
        ranks = [p for p in processes if p.node == node]
        assert [p.gpu_indices for p in ranks] == [
            frozenset(range(replica_size)),
            frozenset(range(replica_size, 2 * replica_size)),
        ]
    if frontend != "dynamo":
        assert all(p.http_port > 0 for p in processes)
        assert len({(p.node, p.http_port) for p in processes}) == len(processes)
        runtime = MagicMock(
            model_path=Path("/model"), is_hf_model=False, worker_model_arg="/model", frontend_port=8000
        )
        with patch("srtctl.core.slurm.get_hostname_ip", return_value="127.0.0.1"):
            for process in processes:
                command = backend.build_worker_command(
                    process=process, endpoint_processes=processes, runtime=runtime, frontend_type=frontend
                )
                assert command[command.index("--data-parallel-rank") + 1] == str(process.dp_rank)
                assert command[command.index("--prefill-context-parallel-size") + 1] == str(pcp)
                assert "--headless" not in command


@pytest.mark.parametrize(
    "dp,pcp,gpu_count,node_count,error", [(2, 4, 2, 1, "require 8 GPUs"), (3, 2, 3, 2, "not divisible")]
)
def test_per_rank_launch_rejects_invalid_pcp_allocation(dp, pcp, gpu_count, node_count, error):
    backend = VLLMBackend(
        roles={
            "agg": RoleConfig(
                args={
                    "data-parallel-size": dp,
                    "prefill-context-parallel-size": pcp,
                    "data-parallel-external-lb": True,
                }
            )
        }
    )
    nodes = tuple(f"node{i}" for i in range(node_count))
    # The second case has the correct total world size but cannot fit a rank on each node.
    endpoint = Endpoint("agg", 0, nodes, frozenset(range(gpu_count)))
    with pytest.raises(ValueError, match=error):
        backend.endpoints_to_processes([endpoint], frontend_type="llm-d")


def _internal_dp_commands(backend, endpoints, frontend="smg"):
    processes = backend.endpoints_to_processes(endpoints, frontend_type=frontend)
    runtime = MagicMock(model_path=Path("/model"), is_hf_model=False, worker_model_arg="/model", frontend_port=8000)
    with patch("srtctl.core.slurm.get_hostname_ip", return_value="127.0.0.1"):
        return processes, [
            backend.build_worker_command(
                process=process,
                endpoint_processes=[p for p in processes if p.endpoint_index == process.endpoint_index],
                runtime=runtime,
                frontend_type=frontend,
            )
            for process in processes
        ]


def test_multi_node_internal_dp_pools_sharing_a_leader_get_distinct_rpc_ports():
    """vLLM's DP RPC port is fixed (29550) and used once a pool has remote engines; two pools led from one node
    would both bind it."""
    backend = VLLMBackend(roles={"agg": RoleConfig(args={"data-parallel-size": 8, "enable-expert-parallel": True})})
    endpoints = [
        Endpoint("agg", 0, ("node0", "node1"), frozenset(range(4))),
        Endpoint("agg", 1, ("node0", "node1"), frozenset(range(4, 8))),
    ]
    processes, commands = _internal_dp_commands(backend, endpoints)
    assert len(processes) == 4
    assert len({process.dp_rpc_port for process in processes}) == 2
    assert all(process.dp_rpc_port is not None for process in processes)
    for process, command in zip(processes, commands, strict=True):
        assert command[command.index("--data-parallel-rpc-port") + 1] == str(process.dp_rpc_port)
        # The DP address follows --master-addr in vLLM; srtctl does not repeat it.
        assert "--data-parallel-address" not in command
        assert command[command.index("--master-addr") + 1] == "127.0.0.1"
        assert command[command.index("--data-parallel-size") + 1] == "8"


def test_single_node_internal_dp_pools_keep_vllm_defaults():
    """A pool on one node hands its engines IPC addresses; vLLM does not open the DP RPC port."""
    backend = VLLMBackend(roles={"agg": RoleConfig(args={"data-parallel-size": 4})})
    endpoints = [
        Endpoint("agg", 0, ("node0",), frozenset(range(4))),
        Endpoint("agg", 1, ("node0",), frozenset(range(4, 8))),
    ]
    processes, commands = _internal_dp_commands(backend, endpoints)
    assert all(process.dp_rpc_port is None for process in processes)
    for command in commands:
        assert "--data-parallel-rpc-port" not in command
        assert "--data-parallel-address" not in command


def test_recipe_dp_rpc_settings_are_kept():
    backend = VLLMBackend(
        roles={
            "agg": RoleConfig(
                args={"data-parallel-size": 8, "data-parallel-rpc-port": 31000, "data-parallel-address": "10.0.0.9"}
            )
        },
    )
    _, commands = _internal_dp_commands(backend, [Endpoint("agg", 0, ("node0", "node1"), frozenset(range(4)))])
    for command in commands:
        assert command.count("--data-parallel-rpc-port") == 1
        assert command[command.index("--data-parallel-rpc-port") + 1] == "31000"
        assert command[command.index("--data-parallel-address") + 1] == "10.0.0.9"
