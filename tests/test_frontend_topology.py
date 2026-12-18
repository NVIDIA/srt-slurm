# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for frontend topology logic (nginx + multiple frontends)."""

import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from marshmallow import ValidationError

from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.cli.mixins.frontend_stage import FrontendTopology
from srtctl.core.runtime import Nodes, RuntimeContext
from srtctl.core.schema import (
    FrontendConfig,
    PlacementConfig,
    ResourceConfig,
    RoleConfig,
    SrtConfig,
)


def make_config(
    *,
    enable_multiple_frontends: bool = True,
    num_additional_frontends: int | None = None,
    frontend_type: str = "dynamo",
    nginx_raise_ulimit: bool = False,
    nginx_session_affinity: bool = False,
    nginx_session_affinity_header: str = "X-Dynamo-Session-ID",
    nginx_session_affinity_parent_header: str | None = None,
    **frontend: Any,
) -> SrtConfig:
    """Create a minimal SrtConfig for testing; ``frontend`` sets further ``FrontendConfig`` fields."""
    return SrtConfig(
        name="test-config",
        model={"path": "test-model", "container": "test.sqsh", "precision": "fp16"},
        resources=ResourceConfig(gpu_type="a100", gpus_per_node=8),
        roles={"prefill": RoleConfig(nodes=1), "decode": RoleConfig(nodes=1)},
        frontend=FrontendConfig(
            type=frontend_type,
            enable_multiple_frontends=enable_multiple_frontends,
            num_additional_frontends=num_additional_frontends,
            nginx_raise_ulimit=nginx_raise_ulimit,
            nginx_session_affinity=nginx_session_affinity,
            nginx_session_affinity_header=nginx_session_affinity_header,
            nginx_session_affinity_parent_header=nginx_session_affinity_parent_header,
            **frontend,
        ),
    )


def make_runtime(nodes: list[str], *, head: str | None = None, log_dir: Path = Path("/tmp/logs")) -> RuntimeContext:
    """Create a minimal RuntimeContext for testing; ``head`` names a dedicated frontend node outside ``nodes``."""
    head = head or nodes[0]
    return RuntimeContext(
        job_id="12345",
        run_name="test-run",
        nodes=Nodes(head=head, bench=head, infra=head, worker=tuple(nodes)),
        head_node_ip="10.0.0.1",
        infra_node_ip="10.0.0.1",
        log_dir=log_dir,
        model_path=Path("/models/test-model"),
        container_image=Path("/path/to/container.sqsh"),
        gpus_per_node=8,
        network_interface=None,
        container_mounts={},
        environment={},
    )


class TestFrontendTopologyDataclass:
    """Tests for the FrontendTopology dataclass."""

    def test_uses_nginx_true(self):
        topology = FrontendTopology(
            nginx_node="node0",
            frontend_nodes=["node1"],
            frontend_port=8180,
            public_port=8000,
        )
        assert topology.uses_nginx is True

    def test_uses_nginx_false(self):
        topology = FrontendTopology(
            nginx_node=None,
            frontend_nodes=["node0"],
            frontend_port=8000,
            public_port=8000,
        )
        assert topology.uses_nginx is False


class TestComputeFrontendTopology:
    """Tests for _compute_frontend_topology method."""

    def test_single_node_no_nginx(self):
        """Single node: no nginx, 1 frontend on head at port 8000."""
        config = make_config(enable_multiple_frontends=True)
        runtime = make_runtime(["node0"])

        orchestrator = SweepOrchestrator(config=config, runtime=runtime)
        topology = orchestrator._compute_frontend_topology()

        assert topology.nginx_node is None
        assert topology.frontend_nodes == ["node0"]
        assert topology.frontend_port == 8000
        assert topology.public_port == 8000
        assert topology.uses_nginx is False

    def test_multi_node_frontends_disabled(self):
        """Multi-node with enable_multiple_frontends=False: no nginx, 1 frontend on head."""
        config = make_config(enable_multiple_frontends=False)
        runtime = make_runtime(["node0", "node1", "node2"])

        orchestrator = SweepOrchestrator(config=config, runtime=runtime)
        topology = orchestrator._compute_frontend_topology()

        assert topology.nginx_node is None
        assert topology.frontend_nodes == ["node0"]
        assert topology.frontend_port == 8000
        assert topology.public_port == 8000
        assert topology.uses_nginx is False

    def test_two_nodes_with_nginx(self):
        """2 nodes + enable_multiple_frontends: nginx on head, 1 frontend on node1."""
        config = make_config(enable_multiple_frontends=True)
        runtime = make_runtime(["node0", "node1"])

        orchestrator = SweepOrchestrator(config=config, runtime=runtime)
        topology = orchestrator._compute_frontend_topology()

        assert topology.nginx_node == "node0"
        assert topology.frontend_nodes == ["node1"]
        assert topology.frontend_port == 8180  # Behind nginx
        assert topology.public_port == 8000
        assert topology.uses_nginx is True

    def test_three_nodes_with_nginx(self):
        """3 nodes + enable_multiple_frontends: nginx on head, frontends on node1 and node2."""
        config = make_config(enable_multiple_frontends=True)
        runtime = make_runtime(["node0", "node1", "node2"])

        orchestrator = SweepOrchestrator(config=config, runtime=runtime)
        topology = orchestrator._compute_frontend_topology()

        assert topology.nginx_node == "node0"
        assert topology.frontend_nodes == ["node1", "node2"]
        assert topology.frontend_port == 8180
        assert topology.public_port == 8000
        assert topology.uses_nginx is True

    def test_many_nodes_with_nginx(self):
        """Many nodes: nginx on head, frontends on remaining nodes."""
        config = make_config(enable_multiple_frontends=True, num_additional_frontends=9)
        runtime = make_runtime(["node0", "node1", "node2", "node3", "node4", "node5"])

        orchestrator = SweepOrchestrator(config=config, runtime=runtime)
        topology = orchestrator._compute_frontend_topology()

        assert topology.nginx_node == "node0"
        assert topology.frontend_nodes == ["node1", "node2", "node3", "node4", "node5"]
        assert len(topology.frontend_nodes) == 5

    def test_frontend_count_limited_by_config(self):
        """Frontend count limited by num_additional_frontends config."""
        config = make_config(enable_multiple_frontends=True, num_additional_frontends=1)
        runtime = make_runtime(["node0", "node1", "node2", "node3", "node4"])

        orchestrator = SweepOrchestrator(config=config, runtime=runtime)
        topology = orchestrator._compute_frontend_topology()

        # num_additional_frontends=1 means max 2 frontends total (1 + 1 additional)
        assert topology.nginx_node == "node0"
        assert topology.frontend_nodes == ["node1", "node2"]
        assert len(topology.frontend_nodes) == 2

    def test_frontend_count_limited_by_available_nodes(self):
        """Frontend count limited by available nodes when fewer than config allows."""
        config = make_config(enable_multiple_frontends=True, num_additional_frontends=100)
        runtime = make_runtime(["node0", "node1", "node2"])

        orchestrator = SweepOrchestrator(config=config, runtime=runtime)
        topology = orchestrator._compute_frontend_topology()

        # Only 2 nodes available for frontends (node1, node2)
        assert topology.frontend_nodes == ["node1", "node2"]
        assert len(topology.frontend_nodes) == 2


class TestNginxConfigGeneration:
    """Tests for nginx config generation."""

    def test_nginx_config_single_frontend(self):
        """Nginx config with single frontend backend."""
        config = make_config(enable_multiple_frontends=True)
        runtime = make_runtime(["node0", "node1"])

        orchestrator = SweepOrchestrator(config=config, runtime=runtime)
        topology = FrontendTopology(
            nginx_node="node0",
            frontend_nodes=["node1"],
            frontend_port=8180,
            public_port=8000,
        )

        with patch.object(orchestrator, "runtime", runtime):
            with patch("srtctl.cli.mixins.frontend_stage.get_hostname_ip", side_effect=lambda x: f"10.0.0.{x[-1]}"):
                nginx_config = orchestrator._generate_nginx_config(topology)

        assert "server 10.0.0.1:8180" in nginx_config
        assert "listen 8000" in nginx_config
        assert "worker_rlimit_nofile" not in nginx_config
        assert "hash $frontend_hash_key consistent" not in nginx_config

    def test_nginx_config_session_affinity(self):
        """Session affinity hashes session IDs and keeps anonymous traffic distributed."""
        config = make_config(enable_multiple_frontends=True, nginx_session_affinity=True)
        runtime = make_runtime(["node0", "node1"])
        topology = FrontendTopology(
            nginx_node="node0",
            frontend_nodes=["node1"],
            frontend_port=8180,
            public_port=8000,
        )

        orchestrator = SweepOrchestrator(config=config, runtime=runtime)
        with patch("srtctl.cli.mixins.frontend_stage.get_hostname_ip", return_value="10.0.0.1"):
            nginx_config = orchestrator._generate_nginx_config(topology)

        assert "map $http_x_dynamo_session_id $frontend_hash_key" in nginx_config
        assert '"" $request_id' in nginx_config
        assert "hash $frontend_hash_key consistent" in nginx_config

    def test_nginx_config_session_affinity_parent_header_coalesce(self):
        """Parent header takes precedence over session header, falling back to session ID then request ID."""
        config = make_config(
            enable_multiple_frontends=True,
            nginx_session_affinity=True,
            nginx_session_affinity_header="X-Dynamo-Session-ID",
            nginx_session_affinity_parent_header="X-Dynamo-Parent-Session-ID",
        )
        runtime = make_runtime(["node0", "node1"])
        topology = FrontendTopology(
            nginx_node="node0",
            frontend_nodes=["node1"],
            frontend_port=8180,
            public_port=8000,
        )

        orchestrator = SweepOrchestrator(config=config, runtime=runtime)
        with patch("srtctl.cli.mixins.frontend_stage.get_hostname_ip", return_value="10.0.0.1"):
            nginx_config = orchestrator._generate_nginx_config(topology)

        assert "map $http_x_dynamo_session_id $frontend_session_or_req" in nginx_config
        assert '"" $request_id' in nginx_config
        assert "map $http_x_dynamo_parent_session_id $frontend_hash_key" in nginx_config
        assert '"" $frontend_session_or_req' in nginx_config
        assert "hash $frontend_hash_key consistent" in nginx_config

    def test_nginx_config_session_affinity_same_parent_and_session_header_collapses(self):
        """Identical parent and session header names emit the single-map form."""
        config = make_config(
            enable_multiple_frontends=True,
            nginx_session_affinity=True,
            nginx_session_affinity_header="X-Dynamo-Session-ID",
            nginx_session_affinity_parent_header="x-dynamo-session-id",
        )
        runtime = make_runtime(["node0", "node1"])
        topology = FrontendTopology(
            nginx_node="node0",
            frontend_nodes=["node1"],
            frontend_port=8180,
            public_port=8000,
        )

        orchestrator = SweepOrchestrator(config=config, runtime=runtime)
        with patch("srtctl.cli.mixins.frontend_stage.get_hostname_ip", return_value="10.0.0.1"):
            nginx_config = orchestrator._generate_nginx_config(topology)

        assert "map $http_x_dynamo_session_id $frontend_hash_key" in nginx_config
        assert "$frontend_session_or_req" not in nginx_config

    def test_nginx_config_raises_nofile_when_enabled(self):
        """worker_rlimit_nofile appears only when nginx_raise_ulimit is set."""
        config = make_config(enable_multiple_frontends=True, nginx_raise_ulimit=True)
        runtime = make_runtime(["node0", "node1"])

        orchestrator = SweepOrchestrator(config=config, runtime=runtime)
        topology = FrontendTopology(
            nginx_node="node0",
            frontend_nodes=["node1"],
            frontend_port=8180,
            public_port=8000,
        )

        with patch.object(orchestrator, "runtime", runtime):
            with patch("srtctl.cli.mixins.frontend_stage.get_hostname_ip", side_effect=lambda x: f"10.0.0.{x[-1]}"):
                nginx_config = orchestrator._generate_nginx_config(topology)

        assert "worker_rlimit_nofile 1048576" in nginx_config

    def test_nginx_config_multiple_frontends(self):
        """Nginx config with multiple frontend backends."""
        config = make_config(enable_multiple_frontends=True)
        runtime = make_runtime(["node0", "node1", "node2", "node3"])

        orchestrator = SweepOrchestrator(config=config, runtime=runtime)
        topology = FrontendTopology(
            nginx_node="node0",
            frontend_nodes=["node1", "node2", "node3"],
            frontend_port=8180,
            public_port=8000,
        )

        with patch("srtctl.cli.mixins.frontend_stage.get_hostname_ip", side_effect=lambda x: f"10.0.0.{x[-1]}"):
            nginx_config = orchestrator._generate_nginx_config(topology)

        # All three frontends should be in the upstream
        assert "server 10.0.0.1:8180" in nginx_config
        assert "server 10.0.0.2:8180" in nginx_config
        assert "server 10.0.0.3:8180" in nginx_config
        assert "listen 8000" in nginx_config


class TestStartFrontendIntegration:
    """Integration tests for start_frontend method."""

    @patch("srtctl.frontends.dynamo.start_srun_process")
    @patch("srtctl.cli.mixins.frontend_stage.start_srun_process")
    def test_single_node_starts_one_dynamo_frontend(self, mock_mixin_srun, mock_dynamo_srun):
        """Single node starts one dynamo frontend, no nginx."""
        mock_mixin_srun.return_value = MagicMock()
        mock_dynamo_srun.return_value = MagicMock()

        config = make_config(enable_multiple_frontends=True, frontend_type="dynamo")
        runtime = make_runtime(["node0"])
        orchestrator = SweepOrchestrator(config=config, runtime=runtime)

        registry = MagicMock()
        processes = orchestrator.start_frontend(registry)

        assert len(processes) == 1
        assert processes[0].name == "frontend_0"
        assert processes[0].node == "node0"

    @patch("srtctl.frontends.sglang.start_srun_process")
    @patch("srtctl.cli.mixins.frontend_stage.start_srun_process")
    def test_single_node_starts_one_sglang_router(self, mock_mixin_srun, mock_sglang_srun):
        """Single node starts one sglang router, no nginx."""
        mock_mixin_srun.return_value = MagicMock()
        mock_sglang_srun.return_value = MagicMock()

        config = make_config(enable_multiple_frontends=True, frontend_type="sglang-router")
        runtime = make_runtime(["node0"])
        orchestrator = SweepOrchestrator(config=config, runtime=runtime)
        orchestrator._backend_processes = []  # No workers for this test

        registry = MagicMock()
        processes = orchestrator.start_frontend(registry)

        assert len(processes) == 1
        assert processes[0].name == "sglang_router_0"
        assert processes[0].node == "node0"

    @patch("srtctl.frontends.dynamo.start_srun_process")
    @patch("srtctl.cli.mixins.frontend_stage.start_srun_process")
    def test_multi_node_starts_nginx_and_frontends(self, mock_mixin_srun, mock_dynamo_srun, tmp_path):
        """Multi-node starts nginx on head + frontends on other nodes."""
        mock_mixin_srun.return_value = MagicMock()
        mock_dynamo_srun.return_value = MagicMock()

        config = make_config(enable_multiple_frontends=True, frontend_type="dynamo")
        runtime = make_runtime(["node0", "node1", "node2"])
        # Use tmp_path for log_dir so nginx config can be written
        runtime = RuntimeContext(
            job_id=runtime.job_id,
            run_name=runtime.run_name,
            nodes=runtime.nodes,
            head_node_ip=runtime.head_node_ip,
            infra_node_ip=runtime.infra_node_ip,
            log_dir=tmp_path,
            model_path=runtime.model_path,
            container_image=runtime.container_image,
            gpus_per_node=runtime.gpus_per_node,
            network_interface=runtime.network_interface,
            container_mounts=runtime.container_mounts,
            environment=runtime.environment,
        )
        orchestrator = SweepOrchestrator(config=config, runtime=runtime)

        registry = MagicMock()
        processes = orchestrator.start_frontend(registry)

        # Should have: 1 nginx + 2 frontends = 3 processes
        assert len(processes) == 3
        names = [p.name for p in processes]
        assert "nginx" in names
        assert "frontend_0" in names
        assert "frontend_1" in names

        # Verify nginx is on head node
        nginx_proc = next(p for p in processes if p.name == "nginx")
        assert nginx_proc.node == "node0"

        # Verify frontends are on other nodes
        frontend_procs = [p for p in processes if p.name.startswith("frontend_")]
        assert {p.node for p in frontend_procs} == {"node1", "node2"}

        # Verify nginx config was written
        assert (tmp_path / "nginx.conf").exists()

        # Default: no shell ulimit before nginx (restricted clusters)
        nginx_cmd = mock_mixin_srun.call_args_list[0].kwargs["command"]
        assert nginx_cmd[0] == "bash" and nginx_cmd[1] == "-c"
        assert "ulimit" not in nginx_cmd[2]

    @patch("srtctl.frontends.dynamo.start_srun_process")
    @patch("srtctl.cli.mixins.frontend_stage.start_srun_process")
    def test_multi_node_nginx_ulimit_when_opt_in(self, mock_mixin_srun, mock_dynamo_srun, tmp_path):
        mock_mixin_srun.return_value = MagicMock()
        mock_dynamo_srun.return_value = MagicMock()

        config = make_config(
            enable_multiple_frontends=True,
            frontend_type="dynamo",
            nginx_raise_ulimit=True,
        )
        runtime = make_runtime(["node0", "node1", "node2"])
        runtime = RuntimeContext(
            job_id=runtime.job_id,
            run_name=runtime.run_name,
            nodes=runtime.nodes,
            head_node_ip=runtime.head_node_ip,
            infra_node_ip=runtime.infra_node_ip,
            log_dir=tmp_path,
            model_path=runtime.model_path,
            container_image=runtime.container_image,
            gpus_per_node=runtime.gpus_per_node,
            network_interface=runtime.network_interface,
            container_mounts=runtime.container_mounts,
            environment=runtime.environment,
        )
        orchestrator = SweepOrchestrator(config=config, runtime=runtime)

        orchestrator.start_frontend(MagicMock())

        nginx_cmd = mock_mixin_srun.call_args_list[0].kwargs["command"]
        assert "ulimit -n 1048576" in nginx_cmd[2]

    @patch("srtctl.frontends.sglang.start_srun_process")
    @patch("srtctl.cli.mixins.frontend_stage.start_srun_process")
    def test_multi_node_sglang_with_nginx(self, mock_mixin_srun, mock_sglang_srun, tmp_path):
        """Multi-node with sglang router starts nginx + routers."""
        mock_mixin_srun.return_value = MagicMock()
        mock_sglang_srun.return_value = MagicMock()

        config = make_config(enable_multiple_frontends=True, frontend_type="sglang-router")
        runtime = make_runtime(["node0", "node1", "node2"])
        # Use tmp_path for log_dir so nginx config can be written
        runtime = RuntimeContext(
            job_id=runtime.job_id,
            run_name=runtime.run_name,
            nodes=runtime.nodes,
            head_node_ip=runtime.head_node_ip,
            infra_node_ip=runtime.infra_node_ip,
            log_dir=tmp_path,
            model_path=runtime.model_path,
            container_image=runtime.container_image,
            gpus_per_node=runtime.gpus_per_node,
            network_interface=runtime.network_interface,
            container_mounts=runtime.container_mounts,
            environment=runtime.environment,
        )
        orchestrator = SweepOrchestrator(config=config, runtime=runtime)
        orchestrator._backend_processes = []

        registry = MagicMock()
        processes = orchestrator.start_frontend(registry)

        # Should have: 1 nginx + 2 routers = 3 processes
        assert len(processes) == 3
        names = [p.name for p in processes]
        assert "nginx" in names
        assert "sglang_router_0" in names
        assert "sglang_router_1" in names

    @patch("srtctl.frontends.dynamo.start_srun_process")
    @patch("srtctl.cli.mixins.frontend_stage.start_srun_process")
    def test_frontends_disabled_single_frontend_only(self, mock_mixin_srun, mock_dynamo_srun):
        """enable_multiple_frontends=False: only one frontend, no nginx."""
        mock_mixin_srun.return_value = MagicMock()
        mock_dynamo_srun.return_value = MagicMock()

        config = make_config(enable_multiple_frontends=False, frontend_type="dynamo")
        runtime = make_runtime(["node0", "node1", "node2", "node3"])
        orchestrator = SweepOrchestrator(config=config, runtime=runtime)

        registry = MagicMock()
        processes = orchestrator.start_frontend(registry)

        # Only one frontend, no nginx
        assert len(processes) == 1
        assert processes[0].name == "frontend_0"
        assert processes[0].node == "node0"


DEDICATED = PlacementConfig(node="dedicated")


class TestDedicatedFrontendNode:
    """``placement.node: dedicated`` with multiple frontends: nginx and every replica on the dedicated node."""

    def topology(self, config: SrtConfig, workers: tuple[str, ...] = ("node0", "node1")) -> FrontendTopology:
        runtime = make_runtime(list(workers), head="fe0")
        return SweepOrchestrator(config=config, runtime=runtime)._compute_frontend_topology()

    def test_nginx_and_replicas_share_the_dedicated_node(self):
        topology = self.topology(make_config(num_additional_frontends=1, placement=DEDICATED))
        assert topology.nginx_node == "fe0"
        assert topology.frontend_nodes == ["fe0", "fe0"]
        assert topology.public_port == 8000
        assert topology.frontend_ports == [8180, 8181]

    def test_num_additional_frontends_sets_the_replica_count(self):
        topology = self.topology(make_config(num_additional_frontends=9, placement=DEDICATED))
        assert topology.frontend_nodes == ["fe0"] * 10
        assert topology.frontend_ports == list(range(8180, 8190))

    def test_unset_count_starts_two_replicas_and_warns(self, caplog):
        with caplog.at_level(logging.WARNING, logger="srtctl.core.schema"):
            config = make_config(placement=DEDICATED)
        assert "frontend.num_additional_frontends is not set: starting 2 router replicas" in caplog.text
        assert self.topology(config).frontend_nodes == ["fe0", "fe0"]

    @pytest.mark.parametrize("placement", [DEDICATED, PlacementConfig()], ids=["explicit", "worker-nodes"])
    def test_no_count_warning_when_set_or_spread_over_worker_nodes(self, caplog, placement):
        additional = 1 if placement.dedicated else None
        with caplog.at_level(logging.WARNING, logger="srtctl.core.schema"):
            make_config(num_additional_frontends=additional, placement=placement)
        assert "num_additional_frontends" not in caplog.text

    def test_negative_count_is_rejected(self):
        with pytest.raises(ValidationError, match="num_additional_frontends must be 0 or more"):
            make_config(num_additional_frontends=-1)

    def test_replica_ports_stop_short_of_other_default_ports(self):
        assert len(self.topology(make_config(num_additional_frontends=84, placement=DEDICATED)).frontend_ports) == 85
        with pytest.raises(ValidationError, match=r"ports 8180-8265, which include 8265 \(RAY_DASHBOARD_PORT\)"):
            make_config(num_additional_frontends=85, placement=DEDICATED)

    @pytest.mark.parametrize("additional", [1, 0])
    def test_kserve_grpc_server_on_shared_replicas_warns(self, caplog, additional):
        with caplog.at_level(logging.WARNING, logger="srtctl.frontends.dynamo"):
            make_config(num_additional_frontends=additional, placement=DEDICATED, args={"kserve-grpc-server": True})
        assert ("--grpc-metrics-port" in caplog.text) == (additional > 0)

    def test_one_worker_node_still_gets_nginx_and_replicas(self):
        topology = self.topology(make_config(num_additional_frontends=1, placement=DEDICATED), ("node0",))
        assert topology.nginx_node == "fe0"
        assert topology.frontend_nodes == ["fe0", "fe0"]
        assert topology.frontend_ports == [8180, 8181]

    def test_dynamo_direct_replicas_share_the_dedicated_node(self):
        config = make_config(frontend_type="dynamo-direct", num_additional_frontends=1, placement=DEDICATED)
        assert self.topology(config).frontend_nodes == ["fe0", "fe0"]

    @pytest.mark.parametrize("frontend_type", ["sglang-router", "sgl-router"])
    def test_other_routers_keep_one_replica_per_worker_node(self, frontend_type):
        topology = self.topology(make_config(frontend_type=frontend_type, placement=DEDICATED))
        assert topology.nginx_node == "fe0"
        assert topology.frontend_nodes == ["node0", "node1"]
        assert topology.frontend_ports == [8180, 8180]

    def test_client_load_balancing_keeps_one_replica_per_worker_node(self):
        topology = self.topology(make_config(placement=DEDICATED, load_balancer="client"))
        assert topology.nginx_node is None
        assert topology.frontend_nodes == ["node0", "node1"]

    @pytest.mark.parametrize(
        ("frontend_type", "multiple", "workers"),
        [("dynamo", False, ("node0", "node1")), ("sglang-router", True, ("node0",))],
        ids=["disabled", "router-one-worker-node"],
    )
    def test_single_frontend_stays_on_the_dedicated_node(self, frontend_type, multiple, workers):
        config = make_config(
            frontend_type=frontend_type,
            enable_multiple_frontends=multiple,
            num_additional_frontends=1,
            placement=DEDICATED,
        )
        topology = self.topology(config, workers)
        assert topology.nginx_node is None
        assert topology.frontend_nodes == ["fe0"]
        assert topology.frontend_ports == [8000]

    def test_nginx_proxies_each_replica_port(self):
        config = make_config(num_additional_frontends=1, placement=DEDICATED)
        orchestrator = SweepOrchestrator(config=config, runtime=make_runtime(["node0", "node1"], head="fe0"))
        topology = orchestrator._compute_frontend_topology()
        with patch("srtctl.cli.mixins.frontend_stage.get_hostname_ip", return_value="10.0.0.9"):
            nginx_config = orchestrator._generate_nginx_config(topology)
        assert "server 10.0.0.9:8180;" in nginx_config
        assert "server 10.0.0.9:8181;" in nginx_config
        assert "listen 8000;" in nginx_config

    @patch("srtctl.frontends.dynamo.start_srun_process")
    @patch("srtctl.cli.mixins.frontend_stage.start_srun_process")
    def test_start_frontend_launches_everything_on_the_dedicated_node(
        self, mock_mixin_srun, mock_dynamo_srun, tmp_path
    ):
        mock_mixin_srun.return_value = MagicMock()
        mock_dynamo_srun.return_value = MagicMock()
        config = make_config(num_additional_frontends=2, placement=DEDICATED, numa_bind=[0, 1])
        runtime = make_runtime(["node0", "node1"], head="fe0", log_dir=tmp_path)
        processes = SweepOrchestrator(config=config, runtime=runtime).start_frontend(MagicMock())

        assert [(p.name, p.node) for p in processes] == [
            ("nginx", "fe0"),
            ("frontend_0", "fe0"),
            ("frontend_1", "fe0"),
            ("frontend_2", "fe0"),
        ]
        commands = [call.kwargs["command"] for call in mock_dynamo_srun.call_args_list]
        for command, port, numa in zip(commands, [8180, 8181, 8182], [0, 1, 0], strict=True):
            assert command[:3] == [
                "numactl",
                f"--cpunodebind={numa}",
                f"--membind={numa}",
            ]
            assert command[3:7] == [
                "python3",
                "-m",
                "dynamo.frontend",
                f"--http-port={port}",
            ]

    @patch("srtctl.frontends.dynamo.start_srun_process")
    @patch("srtctl.cli.mixins.frontend_stage.start_srun_process")
    def test_tree_affinity_without_nginx_warns(self, mock_mixin_srun, mock_dynamo_srun, tmp_path, caplog):
        mock_mixin_srun.return_value = MagicMock()
        mock_dynamo_srun.return_value = MagicMock()
        config = make_config(
            nginx_session_affinity_parent_header="X-Dynamo-Parent-Session-ID", nginx_tree_affinity=True
        )
        runtime = make_runtime(["node0"], log_dir=tmp_path)
        with caplog.at_level(logging.WARNING, logger="srtctl.cli.mixins.frontend_stage"):
            processes = SweepOrchestrator(config=config, runtime=runtime).start_frontend(MagicMock())
        assert [p.name for p in processes] == ["frontend_0"]
        assert "frontend.nginx_tree_affinity has no effect" in caplog.text


class TestFrontendPorts:
    """``FrontendTopology.frontend_ports``: one port per frontend, computed once by the topology."""

    def test_defaults_to_frontend_port_on_each_node(self):
        topology = FrontendTopology(
            nginx_node="node0", frontend_nodes=["node1", "node2"], frontend_port=8180, public_port=8000
        )
        assert topology.frontend_ports == [8180, 8180]

    def test_frontends_sharing_a_node_need_ports(self):
        with pytest.raises(ValueError, match="share a node need frontend_ports"):
            FrontendTopology(nginx_node="fe0", frontend_nodes=["fe0", "fe0"], frontend_port=8180, public_port=8000)

    def test_one_port_per_frontend(self):
        with pytest.raises(ValueError, match="one port per entry"):
            FrontendTopology(
                nginx_node="fe0",
                frontend_nodes=["fe0", "fe0"],
                frontend_port=8180,
                public_port=8000,
                frontend_ports=[8180],
            )


class TestNginxOptions:
    """Tree affinity, listen backlog and request buffering in the generated nginx.conf."""

    def render(self, **frontend: Any) -> str:
        config = make_config(**frontend)
        orchestrator = SweepOrchestrator(config=config, runtime=make_runtime(["node0", "node1", "node2"]))
        topology = FrontendTopology(
            nginx_node="node0", frontend_nodes=["node1", "node2"], frontend_port=8180, public_port=8000
        )
        with patch("srtctl.cli.mixins.frontend_stage.get_hostname_ip", side_effect=lambda x: f"10.0.0.{x[-1]}"):
            return orchestrator._generate_nginx_config(topology)

    def test_defaults_add_nothing(self):
        nginx_config = self.render()
        for directive in ("backlog=", "proxy_request_buffering", "client_body_buffer_size", "$tree_session_id"):
            assert directive not in nginx_config
        assert "listen 8000; # Public-facing port" in nginx_config

    def test_listen_backlog(self):
        assert "listen 8000 backlog=16384; # Public-facing port" in self.render(nginx_listen_backlog=16384)

    def test_request_buffering_off(self):
        nginx_config = self.render(nginx_request_buffering=False)
        assert "proxy_request_buffering off;\n            client_body_buffer_size 4m;" in nginx_config

    def test_tree_affinity_forwards_the_parent_as_the_session(self):
        nginx_config = self.render(
            nginx_session_affinity=True,
            nginx_session_affinity_parent_header="X-Dynamo-Parent-Session-ID",
            nginx_tree_affinity=True,
        )
        assert (
            "map $http_x_dynamo_parent_session_id $tree_session_id {\n"
            "        default $http_x_dynamo_parent_session_id;\n"
            '        "" $http_x_dynamo_session_id;\n'
            "    }"
        ) in nginx_config
        assert "proxy_set_header X-Dynamo-Session-ID $tree_session_id;" in nginx_config
        # A subagent's end-of-session hint would name its parent's session: dropped when a parent is named.
        assert (
            "map $http_x_dynamo_parent_session_id $tree_session_final {\n"
            '        default "";\n'
            '        "" $http_x_dynamo_session_final;\n'
            "    }"
        ) in nginx_config
        assert "proxy_set_header X-Dynamo-Session-Final $tree_session_final;" in nginx_config
        # Hashing still reads the client's own headers: parent first, then session, then request ID.
        assert "map $http_x_dynamo_parent_session_id $frontend_hash_key" in nginx_config
        assert "hash $frontend_hash_key consistent" in nginx_config

    def test_tree_affinity_without_hashing(self):
        nginx_config = self.render(
            nginx_session_affinity_header="X-Session",
            nginx_session_affinity_parent_header="X-Parent",
            nginx_tree_affinity=True,
        )
        assert "map $http_x_parent $tree_session_id" in nginx_config
        assert "proxy_set_header X-Session $tree_session_id;" in nginx_config
        assert "hash $frontend_hash_key consistent" not in nginx_config
        # Dynamo's end-of-session hint is only rewritten with Dynamo's own session header.
        assert "Session-Final" not in nginx_config
