# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for benchmark runners."""

import pytest

from srtctl.benchmarks import get_runner, list_benchmarks
from srtctl.benchmarks.base import SCRIPTS_DIR
from srtctl.core.schema import PlacementConfig


class TestBenchmarkRegistry:
    """Test benchmark runner registry."""

    def test_list_benchmarks(self):
        """All expected benchmarks are registered."""
        benchmarks = list_benchmarks()
        assert "custom" in benchmarks
        assert "sa-bench" in benchmarks
        assert "sglang-bench" in benchmarks
        assert "mmlu" in benchmarks
        assert "gpqa" in benchmarks
        assert "gsm8k" in benchmarks
        assert "longbenchv2" in benchmarks
        assert "router" in benchmarks

    def test_get_runner_valid(self):
        """Can get runner for valid benchmark type."""
        runner = get_runner("sa-bench")
        assert runner.name == "SA-Bench"
        assert "sa-bench" in runner.script_path

    def test_get_runner_invalid(self):
        """Raises ValueError for unknown benchmark type."""
        with pytest.raises(ValueError, match="Unknown benchmark type"):
            get_runner("nonexistent-benchmark")


class TestSABenchRunner:
    """Test SA-Bench runner."""

    def test_environment_reaches_benchmark_client(self):
        from unittest.mock import MagicMock

        from srtctl.core.config import load_config

        config = load_config("examples/trtllm/dynamo-sidecar-disagg.yaml")
        assert get_runner("sa-bench").get_environment(config, MagicMock()) == {
            "HF_HUB_CACHE": "/hf/hub",
            "HF_HUB_OFFLINE": "1",
        }

    def test_validate_config_missing_isl(self):
        """Validates that isl is required."""
        from srtctl.benchmarks.sa_bench import SABenchRunner
        from srtctl.core.schema import (
            BenchmarkConfig,
            ModelConfig,
            ResourceConfig,
            SrtConfig,
        )

        runner = SABenchRunner()
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(type="sa-bench", osl=1024, concurrencies="4x8"),
        )
        errors = runner.validate_config(config)
        assert any("isl" in e for e in errors)

    def test_validate_config_valid(self):
        """Valid config passes validation."""
        from srtctl.benchmarks.sa_bench import SABenchRunner
        from srtctl.core.schema import (
            BenchmarkConfig,
            ModelConfig,
            ResourceConfig,
            SrtConfig,
        )

        runner = SABenchRunner()
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(type="sa-bench", isl=1024, osl=1024, concurrencies="4x8"),
        )
        errors = runner.validate_config(config)
        assert errors == []

    def test_validate_custom_dataset_requires_path(self):
        """Custom dataset requires dataset_path."""
        from srtctl.benchmarks.sa_bench import SABenchRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = SABenchRunner()
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(type="sa-bench", dataset_name="custom", concurrencies="4x8"),
        )
        errors = runner.validate_config(config)
        assert any("dataset_path" in e for e in errors)
        assert not any("isl" in e for e in errors)

    def test_validate_custom_dataset_valid(self):
        """Custom dataset with path passes validation (isl/osl not required)."""
        from srtctl.benchmarks.sa_bench import SABenchRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = SABenchRunner()
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(
                type="sa-bench", dataset_name="custom", dataset_path="/data/bench.jsonl", concurrencies="4x8"
            ),
        )
        errors = runner.validate_config(config)
        assert errors == []

    def test_build_command_custom_dataset(self):
        """build_command passes dataset_path through as container path."""
        from unittest.mock import MagicMock

        from srtctl.benchmarks.sa_bench import SABenchRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = SABenchRunner()
        runtime = MagicMock()
        runtime.frontend_port = 8000
        runtime.model_path = "/model"
        runtime.is_hf_model = False
        runtime.worker_model_arg = "/model"

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(
                type="sa-bench",
                dataset_name="custom",
                dataset_path="/glm5_datasets/bench.jsonl",
                concurrencies="4x8",
            ),
        )
        cmd = runner.build_command(config, runtime)
        assert "custom" in cmd
        assert "/glm5_datasets/bench.jsonl" in cmd

    def test_build_command_default_dataset_random(self):
        """Default dataset and HTTP lifecycle preserve legacy behavior."""
        from unittest.mock import MagicMock

        from srtctl.benchmarks.sa_bench import SABenchRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = SABenchRunner()
        runtime = MagicMock()
        runtime.frontend_port = 8000
        runtime.model_path = "/model"
        runtime.is_hf_model = False
        runtime.worker_model_arg = "/model"

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(type="sa-bench", isl=1024, osl=128, concurrencies="4x8"),
        )
        cmd = runner.build_command(config, runtime)
        assert "random" in cmd
        assert cmd[-2] == ""  # empty dataset path
        assert cmd[-1] == "false"  # per-request HTTP sessions by default

    def test_build_command_custom_endpoint(self):
        """build_command passes the API path through to bench.sh."""
        from unittest.mock import MagicMock

        from srtctl.benchmarks.sa_bench import SABenchRunner

        runner = SABenchRunner()
        runtime = MagicMock(frontend_port=8000, worker_model_arg="/model")

        cmd = runner.build_command(self._endpoint_config("/v1/chat/completions"), runtime)

        assert cmd[-2:] == ["", "/v1/chat/completions"]

    def test_build_command_cache_precedes_custom_endpoint(self):
        """The cache and endpoint occupy distinct trailing bench.sh arguments."""
        from dataclasses import replace
        from unittest.mock import MagicMock

        from srtctl.benchmarks.sa_bench import DATASET_CACHE_MOUNT, SABenchRunner

        runner = SABenchRunner()
        runtime = MagicMock(frontend_port=8000, worker_model_arg="/model")
        config = self._endpoint_config("/v1/chat/completions")
        config = replace(config, benchmark=replace(config.benchmark, dataset_cache_dir="/lustre/cache"))

        cmd = runner.build_command(config, runtime)

        assert cmd[-2:] == [DATASET_CACHE_MOUNT, "/v1/chat/completions"]

    def _endpoint_config(self, endpoint):
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        return SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(
                type="sa-bench",
                isl=8192,
                osl=1024,
                concurrencies="2560",
                endpoint=endpoint,
            ),
        )

    @pytest.mark.parametrize("endpoint", ["/v1/completions", "/v1/chat/completions"])
    def test_validate_config_accepts_both_api_paths(self, endpoint):
        """The dynamo adapter serves both APIs, so neither needs extra config."""
        from srtctl.benchmarks.sa_bench import SABenchRunner

        assert SABenchRunner().validate_config(self._endpoint_config(endpoint)) == []

    def test_validate_config_rejects_relative_endpoint(self):
        """bench.sh appends the path to the frontend URL, so it must be absolute."""
        from srtctl.benchmarks.sa_bench import SABenchRunner

        errors = SABenchRunner().validate_config(self._endpoint_config("v1/chat/completions"))

        assert any("absolute path" in error for error in errors)

    def test_build_command_enables_http_connection_reuse(self):
        """Explicit opt-in is appended without shifting existing arguments."""
        from unittest.mock import MagicMock

        from srtctl.benchmarks.sa_bench import SABenchRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = SABenchRunner()
        runtime = MagicMock(frontend_port=8000, worker_model_arg="/model")
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(
                type="sa-bench",
                isl=1024,
                osl=128,
                concurrencies="4x8",
                dataset_path="/data/bench.jsonl",
                reuse_http_connections=True,
            ),
        )

        cmd = runner.build_command(config, runtime)

        assert cmd[-2] == "/data/bench.jsonl"
        assert cmd[-1] == "true"

    def test_build_command_passes_container_cache_path(self):
        """bench.sh receives the mount point, never the host path."""
        from unittest.mock import MagicMock

        from srtctl.benchmarks.sa_bench import DATASET_CACHE_MOUNT, SABenchRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = SABenchRunner()
        runtime = MagicMock(frontend_port=8000, worker_model_arg="/model")
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(
                type="sa-bench",
                isl=1024,
                osl=128,
                concurrencies="4x8",
                dataset_cache_dir="/lustre/shared/sa-bench-cache",
            ),
        )

        cmd = runner.build_command(config, runtime)

        assert cmd[-1] == DATASET_CACHE_MOUNT
        assert "/lustre/shared/sa-bench-cache" not in cmd

    def test_get_container_mounts_adds_cache_dir(self, tmp_path):
        """The host cache dir is created and mounted at the fixed container path."""
        from pathlib import Path
        from unittest.mock import MagicMock

        from srtctl.benchmarks.sa_bench import DATASET_CACHE_MOUNT, SABenchRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = SABenchRunner()
        runtime = MagicMock(container_mounts={Path("/logs"): Path("/logs")})
        host_cache = tmp_path / "sa-bench-cache"
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(
                type="sa-bench", isl=1024, osl=128, concurrencies="4x8", dataset_cache_dir=str(host_cache)
            ),
        )

        mounts = runner.get_container_mounts(config, runtime)

        assert host_cache.is_dir()
        assert mounts[host_cache.resolve()] == Path(DATASET_CACHE_MOUNT)
        assert mounts[Path("/logs")] == Path("/logs")

    def test_get_container_mounts_unchanged_without_cache_dir(self):
        """Mounts are untouched when the feature is not configured."""
        from pathlib import Path
        from unittest.mock import MagicMock

        from srtctl.benchmarks.sa_bench import SABenchRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = SABenchRunner()
        runtime = MagicMock(container_mounts={Path("/logs"): Path("/logs")})
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(type="sa-bench", isl=1024, osl=128, concurrencies="4x8"),
        )

        assert runner.get_container_mounts(config, runtime) == {Path("/logs"): Path("/logs")}

    def test_dataset_cache_dir_schema_default(self):
        """The YAML field stays opt-in when omitted."""
        from srtctl.core.schema import BenchmarkConfig

        assert BenchmarkConfig().dataset_cache_dir is None

    def test_http_connection_reuse_schema_default_and_roundtrip(self):
        """The YAML field is typed and remains opt-in when omitted."""
        from srtctl.core.schema import BenchmarkConfig, SrtConfig

        assert BenchmarkConfig().reuse_http_connections is False

        raw = {
            "name": "test",
            "model": {"path": "/model", "container": "/image", "precision": "fp4"},
            "resources": {"gpu_type": "h100"},
            "benchmark": {
                "type": "sa-bench",
                "isl": 1024,
                "osl": 128,
                "concurrencies": [4, 8],
            },
        }

        default_config = SrtConfig.Schema().load(raw)
        default_dump = SrtConfig.Schema().dump(default_config)

        assert default_config.benchmark.reuse_http_connections is False
        assert default_dump["benchmark"]["reuse_http_connections"] is False

        raw["benchmark"]["reuse_http_connections"] = True
        config = SrtConfig.Schema().load(raw)
        dumped = SrtConfig.Schema().dump(config)

        assert config.benchmark.reuse_http_connections is True
        assert dumped["benchmark"]["reuse_http_connections"] is True


class TestCustomBenchmarkRunner:
    """Test custom benchmark runner."""

    @staticmethod
    def _benchmark_stage(
        frontend_type,
        processes,
        *,
        benchmark_type="custom",
        backend_type="sglang",
        publish_metrics=True,
        publish_events_and_metrics=None,
        prefill_environment=None,
        aggregated_environment=None,
        environment=None,
        dynamo_sidecar=False,
        trtllm_config=None,
        engine_args=None,
        backend=None,
    ):
        from types import SimpleNamespace

        from srtctl.backends import TRTLLMBackend
        from srtctl.cli.mixins.benchmark_stage import BenchmarkStageMixin
        from srtctl.core.schema import FrontendConfig

        class Stage(BenchmarkStageMixin):
            @property
            def backend_processes(self):
                return processes

        # Mirrors TRTLLMBackend.get_config_for_mode: the engine yaml section for
        # a worker mode ("agg" maps to the "aggregated" section).
        engine_sections = trtllm_config or {}

        def get_config_for_mode(mode):
            return dict(engine_sections.get("aggregated" if mode == "agg" else mode, {}))

        mode_environments = {"prefill": prefill_environment or {}, "agg": aggregated_environment or {}}

        def get_environment_for_mode(mode):
            return dict(mode_environments.get(mode, {}))

        if backend is not None:
            backend_type = backend.type
        elif backend_type == "trtllm":
            from srtctl.core.schema import RoleConfig

            backend = TRTLLMBackend(
                publish_metrics=publish_metrics,
                publish_events_and_metrics=publish_events_and_metrics,
                roles={
                    role: RoleConfig(env=mode_environments.get(role, {}), args=engine_sections.get(mode) or {})
                    for role, mode in (("prefill", "prefill"), ("decode", "decode"), ("agg", "aggregated"))
                    if role in mode_environments or mode in engine_sections
                },
            )
        elif engine_args is not None:
            from srtctl.backends import SGLangBackend
            from srtctl.core.schema import RoleConfig

            backend = SGLangBackend(roles={role: RoleConfig(args=args) for role, args in engine_args.items()})
        else:
            backend = SimpleNamespace(
                type=backend_type,
                prometheus_metrics_path="/metrics",
                is_grpc_mode=lambda mode: False,
                publish_metrics=publish_metrics,
                publish_events_and_metrics=publish_events_and_metrics,
                prefill_environment=prefill_environment or {},
                aggregated_environment=aggregated_environment or {},
                get_config_for_mode=get_config_for_mode,
                get_environment_for_mode=get_environment_for_mode,
                owns_dp_ranks=lambda process: False,
            )

        stage = Stage()
        stage.config = SimpleNamespace(
            benchmark=SimpleNamespace(
                type=benchmark_type, aiperf_package=None, placement=PlacementConfig(), target_service=None
            ),
            backend=backend,
            backend_type=backend_type,
            dynamo=SimpleNamespace(sidecar=dynamo_sidecar),
            frontend=FrontendConfig(type=frontend_type),
            profiling=SimpleNamespace(enabled=False),
            topology=SimpleNamespace(num_agg=sum(p.endpoint_mode == "agg" and p.is_leader for p in processes)),
            telemetry=SimpleNamespace(enabled=False),
        )
        stage.runtime = SimpleNamespace(
            environment=environment or {},
            frontend_port=8000,
            head_node_ip="ip-head-node",
            benchmark_target_host=None,
            network_interface="ibp1s0",
            nodes=SimpleNamespace(head="head-node"),
        )
        return stage

    def test_validate_config_requires_command(self):
        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = CustomBenchmarkRunner()
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(type="custom"),
        )
        errors = runner.validate_config(config)
        assert errors == ["benchmark.command is required for benchmark.type=custom"]

    def test_build_command_uses_custom_container_and_env(self):
        from unittest.mock import MagicMock

        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = CustomBenchmarkRunner()
        runtime = MagicMock()
        runtime.container_image = "/default-image"

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(
                type="custom",
                command="python /bench/run.py --foo bar",
                container_image="nvcr.io/nvidia/python:3.11",
                env={"FOO": "bar"},
            ),
        )

        assert runner.build_command(config, runtime) == ["bash", "-lc", "python /bench/run.py --foo bar"]
        assert runner.get_container_image(config, runtime) == "nvcr.io/nvidia/python:3.11"
        assert runner.get_environment(config, runtime) == {"FOO": "bar"}

    @staticmethod
    def _two_node_disagg_processes():
        from srtctl.core.topology import Process

        # Decode nodes sort before prefill nodes, so a sorted URL list would reorder roles.
        return [
            Process("node-p0", frozenset(range(4)), 7500, 6100, "prefill", 0, node_rank=0),
            Process("node-p1", frozenset(range(4)), 7501, 0, "prefill", 0, node_rank=1),
            Process("node-d0", frozenset(range(4)), 7504, 6100, "decode", 0, node_rank=0),
            Process("node-d1", frozenset(range(4)), 7505, 0, "decode", 0, node_rank=1),
        ]

    def _custom_env(self, engine_args, **kwargs):
        from unittest.mock import patch

        from srtctl.benchmarks.custom import CustomBenchmarkRunner

        stage = self._benchmark_stage("dynamo", self._two_node_disagg_processes(), engine_args=engine_args, **kwargs)
        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            return stage._get_benchmark_env(CustomBenchmarkRunner())

    @pytest.mark.parametrize(
        "dp_args",
        [
            {"dp-size": 8},
            {"dp_size": 8},
            {"data-parallel-size": 8},
            {"dp-size": 8, "enable-dp-attention": True},
            {"attn-dp-size": 8},
            {"attention_data_parallel_size": 8},
        ],
    )
    def test_sglang_attention_dp_custom_metrics_scrape_followers_in_topology_order(self, dp_args):
        env = self._custom_env({"prefill": dp_args, "decode": dp_args})

        # Routing still targets logical leaders; only metrics include follower ranks.
        assert env["SRT_PREFILL_ENDPOINTS"] == "ip-node-p0:7500"
        assert env["SRT_DECODE_ENDPOINTS"] == "ip-node-d0:7504"
        assert env["AIPERF_SERVER_METRICS_URLS"] == (
            "http://ip-node-p0:7500/metrics,http://ip-node-p1:7501/metrics,"
            "http://ip-node-d0:7504/metrics,http://ip-node-d1:7505/metrics"
        )

    def test_sglang_attention_dp_followers_are_scraped_per_role(self):
        env = self._custom_env({"prefill": {"tp-size": 8}, "decode": {"dp-size": 8}})

        assert env["AIPERF_SERVER_METRICS_URLS"] == (
            "http://ip-node-p0:7500/metrics,http://ip-node-d0:7504/metrics,http://ip-node-d1:7505/metrics"
        )

    def test_sglang_pure_tp_custom_metrics_keep_logical_leaders(self):
        env = self._custom_env({"prefill": {"tp-size": 8}, "decode": {"tp-size": 8}})

        assert env["AIPERF_SERVER_METRICS_URLS"] == "http://ip-node-p0:7500/metrics,http://ip-node-d0:7504/metrics"

    @pytest.mark.parametrize(
        "dp_launch_mode,decode,nodes,owners",
        [
            # DEP8 on two 4-GPU nodes: each node's worker serves and counts DP ranks 0-3 or 4-7.
            ("per_node", {"data-parallel-size": 8}, 2, [0, 1]),
            ("per_gpu", {"data-parallel-size": 8}, 2, list(range(8))),
            # A TP4 replica exactly fills a node.
            ("per_node", {"tensor-parallel-size": 4, "data-parallel-size": 2}, 2, [0, 1]),
            # Replicas spanning nodes, by TP, PP or PCP: the follower nodes run headless.
            ("per_node", {"tensor-parallel-size": 8, "data-parallel-size": 2}, 4, [0]),
            ("per_node", {"tensor-parallel-size": 2, "pipeline-parallel-size": 4, "data-parallel-size": 2}, 4, [0]),
            (
                "per_node",
                {"tensor-parallel-size": 4, "prefill-context-parallel-size": 2, "data-parallel-size": 2},
                4,
                [0],
            ),
            # No data parallelism: one TP8 engine.
            ("per_node", {"tensor-parallel-size": 8}, 2, [0]),
            ("per_gpu", {"tensor-parallel-size": 8}, 2, [0]),
        ],
        ids=["dep8-per-node", "dep8-per-gpu", "tp4-dp2", "tp8-dp2", "pp4-dp2", "pcp2-dp2", "tp8", "tp8-per-gpu"],
    )
    def test_vllm_custom_metrics_scrape_followers_that_own_dp_ranks(self, dp_launch_mode, decode, nodes, owners):
        from unittest.mock import patch

        from srtctl.backends import VLLMBackend
        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.core.schema import RoleConfig
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            dp_launch_mode=dp_launch_mode,
            roles={"prefill": RoleConfig(args={"tensor-parallel-size": 4}), "decode": RoleConfig(args=decode)},
        )
        endpoints = [
            Endpoint("prefill", 0, ("node-p0",), frozenset(range(4))),
            Endpoint("decode", 0, tuple(f"node-d{i}" for i in range(nodes)), frozenset(range(4))),
        ]
        processes = backend.endpoints_to_processes(endpoints, frontend_type="dynamo")
        stage = self._benchmark_stage("dynamo", processes, backend=backend)
        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage._get_benchmark_env(CustomBenchmarkRunner())

        decode_processes = [p for p in processes if p.endpoint_mode == "decode"]
        # Routing still targets logical leaders; only metrics include follower ranks.
        assert env["SRT_DECODE_ENDPOINTS"] == f"ip-node-d0:{decode_processes[0].sys_port}"
        assert env["AIPERF_SERVER_METRICS_URLS"].split(",") == [
            f"http://ip-{p.node}:{p.sys_port}/metrics" for p in [processes[0], *(decode_processes[i] for i in owners)]
        ]

    @pytest.mark.parametrize("dp_launch_mode", ["per_node", "per_gpu"])
    def test_vllm_engine_without_data_parallelism_owns_no_dp_ranks(self, dp_launch_mode):
        from srtctl.backends import VLLMBackend
        from srtctl.core.schema import RoleConfig
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            dp_launch_mode=dp_launch_mode, roles={"agg": RoleConfig(args={"tensor-parallel-size": 4})}
        )
        [process] = backend.endpoints_to_processes(
            [Endpoint("agg", 0, ("node0",), frozenset(range(4)))], frontend_type="dynamo"
        )

        assert not backend.owns_dp_ranks(process)

    def test_disaggregated_worker_endpoints_use_logical_leaders(self):
        from unittest.mock import patch

        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.core.topology import Process

        processes = [
            Process("node-a", frozenset(range(4)), 7500, 6100, "prefill", 0, node_rank=0),
            Process("node-b", frozenset(range(4)), 7501, 0, "prefill", 0, node_rank=1),
            Process("node-c", frozenset(range(4)), 7502, 6100, "prefill", 1, node_rank=0),
            Process("node-d", frozenset(range(4)), 7503, 0, "prefill", 1, node_rank=1),
            Process("node-e", frozenset(range(4)), 7504, 6100, "decode", 0, node_rank=0),
            Process("node-f", frozenset(range(4)), 7505, 0, "decode", 0, node_rank=1),
        ]
        stage = self._benchmark_stage("dynamo", processes)

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage._get_benchmark_env(CustomBenchmarkRunner())

        assert env["SRT_PREFILL_IPS"] == "ip-node-a,ip-node-c"
        assert env["SRT_PREFILL_ENDPOINTS"] == "ip-node-a:7500,ip-node-c:7502"
        assert env["SRT_DECODE_IPS"] == "ip-node-e"
        assert env["SRT_DECODE_ENDPOINTS"] == "ip-node-e:7504"
        assert "SRT_AGG_IPS" not in env
        assert env["AIPERF_SERVER_METRICS_URLS"] == (
            "http://ip-node-a:7500/metrics,http://ip-node-c:7502/metrics,http://ip-node-e:7504/metrics"
        )

    def test_tilert_custom_metrics_include_decode(self):
        from unittest.mock import patch

        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.core.topology import Process

        processes = [
            Process("node-a", frozenset(range(8)), 7500, 6100, "prefill", 0),
            Process("node-b", frozenset(range(4)), 7501, 6100, "decode", 0),
            Process("node-b", frozenset(range(4, 8)), 7502, 6132, "decode", 1),
        ]
        stage = self._benchmark_stage("tilert-router", processes, backend_type="tilert")

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage._get_benchmark_env(CustomBenchmarkRunner())

        assert env["AIPERF_SERVER_METRICS_URLS"] == (
            "http://ip-node-a:6100/metrics,http://ip-node-b:6100/metrics,http://ip-node-b:6132/metrics"
        )
        assert env["SRT_PREFILL_ENDPOINTS"] == "ip-node-a:6100"
        assert env["SRT_DECODE_ENDPOINTS"] == "ip-node-b:6100,ip-node-b:6132"

    def test_vllm_router_custom_metrics_retain_nonleader_node_local_dp_pools(self):
        from unittest.mock import patch

        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.core.topology import Process

        processes = [
            Process("node-a", frozenset(range(8)), 7500, 6100, "decode", 0, node_rank=0),
            Process("node-b", frozenset(range(8)), 7501, 6100, "decode", 0, node_rank=1),
        ]
        stage = self._benchmark_stage("vllm-router", processes, backend_type="vllm")

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage._get_benchmark_env(CustomBenchmarkRunner())

        assert env["AIPERF_SERVER_METRICS_URLS"] == "http://ip-node-a:6100/metrics,http://ip-node-b:6100/metrics"
        assert env["SRT_DECODE_ENDPOINTS"] == "ip-node-a:6100,ip-node-b:6100"

    def test_sidecar_worker_endpoints_use_native_sglang_http_ports(self):
        from unittest.mock import patch

        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.core.topology import Process

        # Sidecar topologies give SGLang followers an HTTP port for their health server's /metrics.
        processes = [
            Process("node-a", frozenset(range(4)), 7500, 6100, "prefill", 0, node_rank=0),
            Process("node-b", frozenset(range(4)), 7501, 6100, "prefill", 0, node_rank=1),
            Process("node-c", frozenset(range(4)), 7502, 6100, "decode", 0, node_rank=0),
            Process("node-d", frozenset(range(4)), 7503, 6100, "decode", 0, node_rank=1),
        ]
        tp8 = {"tensor-parallel-size": 8}
        stage = self._benchmark_stage(
            "dynamo", processes, dynamo_sidecar=True, engine_args={"prefill": tp8, "decode": tp8}
        )

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage._get_benchmark_env(CustomBenchmarkRunner())

        assert env["SRT_PREFILL_ENDPOINTS"] == "ip-node-a:6100"
        assert env["SRT_DECODE_ENDPOINTS"] == "ip-node-c:6100"
        # Pure-TP followers own no DP ranks, so custom runners advertise logical leaders only.
        assert env["AIPERF_SERVER_METRICS_URLS"] == ("http://ip-node-a:6100/metrics,http://ip-node-c:6100/metrics")

    def test_sidecar_sglang_attention_dp_custom_metrics_scrape_followers_in_topology_order(self):
        from unittest.mock import patch

        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.core.topology import Process

        processes = [
            Process("node-p0", frozenset(range(4)), 7500, 6100, "prefill", 0, node_rank=0),
            Process("node-p1", frozenset(range(4)), 7501, 6100, "prefill", 0, node_rank=1),
            Process("node-d0", frozenset(range(4)), 7502, 6100, "decode", 0, node_rank=0),
            Process("node-d1", frozenset(range(4)), 7503, 6100, "decode", 0, node_rank=1),
            Process("node-d2", frozenset(range(4)), 7504, 6100, "decode", 0, node_rank=2),
            Process("node-d3", frozenset(range(4)), 7505, 6100, "decode", 0, node_rank=3),
        ]
        stage = self._benchmark_stage(
            "dynamo",
            processes,
            dynamo_sidecar=True,
            engine_args={
                "prefill": {"tensor-parallel-size": 8},
                "decode": {"tensor-parallel-size": 16, "attn-dp-size": 16},
            },
        )

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage._get_benchmark_env(CustomBenchmarkRunner())

        assert env["SRT_PREFILL_ENDPOINTS"] == "ip-node-p0:6100"
        assert env["SRT_DECODE_ENDPOINTS"] == "ip-node-d0:6100"
        assert env["AIPERF_SERVER_METRICS_URLS"] == (
            "http://ip-node-p0:6100/metrics,"
            "http://ip-node-d0:6100/metrics,"
            "http://ip-node-d1:6100/metrics,"
            "http://ip-node-d2:6100/metrics,"
            "http://ip-node-d3:6100/metrics"
        )

    def test_sidecar_vllm_hybrid_dp_custom_metrics_scrape_dp_followers_only(self):
        from unittest.mock import patch

        from srtctl.backends import VLLMBackend
        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.core.schema import RoleConfig
        from srtctl.core.topology import Endpoint

        backend = VLLMBackend(
            roles={
                "prefill": RoleConfig(args={"tensor-parallel-size": 8}),
                "decode": RoleConfig(args={"data-parallel-size": 8, "enable-expert-parallel": True}),
            }
        )
        endpoints = [
            Endpoint("prefill", 0, ("node-p0", "node-p1"), frozenset(range(4))),
            Endpoint("decode", 0, ("node-d0", "node-d1"), frozenset(range(4))),
        ]
        processes = backend.endpoints_to_processes(endpoints, frontend_type="dynamo", dynamo_sidecar=True)
        stage = self._benchmark_stage("dynamo", processes, backend=backend, dynamo_sidecar=True)

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage._get_benchmark_env(CustomBenchmarkRunner())

        prefill_leader = processes[0]
        decode_processes = [p for p in processes if p.endpoint_mode == "decode"]
        assert env["SRT_PREFILL_ENDPOINTS"] == f"ip-node-p0:{prefill_leader.http_port}"
        assert env["SRT_DECODE_ENDPOINTS"] == f"ip-node-d0:{decode_processes[0].http_port}"
        assert env["AIPERF_SERVER_METRICS_URLS"] == ",".join(
            f"http://ip-{p.node}:{p.http_port}/metrics" for p in [prefill_leader, *decode_processes]
        )

    def test_aggregated_worker_endpoint_uses_http_port_without_dynamo(self):
        from unittest.mock import patch

        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.core.topology import Process

        processes = [
            Process("node-a", frozenset(range(4)), 7500, 6100, "agg", 0, node_rank=0),
            Process("node-b", frozenset(range(4)), 7501, 0, "agg", 0, node_rank=1),
        ]
        stage = self._benchmark_stage("sglang-router", processes)

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage._get_benchmark_env(CustomBenchmarkRunner())

        assert env["SRT_AGG_IPS"] == "ip-node-a"
        assert env["SRT_AGG_ENDPOINTS"] == "ip-node-a:6100"
        assert "SRT_PREFILL_ENDPOINTS" not in env
        assert "SRT_DECODE_ENDPOINTS" not in env
        assert env["AIPERF_SERVER_METRICS_URLS"] == "http://ip-node-a:6100/metrics"

        # Direct sglang: the one aggregate worker is the public endpoint on the frontend port.
        direct = self._benchmark_stage("sglang", processes)
        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = direct._get_benchmark_env(CustomBenchmarkRunner())
        port = direct.runtime.frontend_port
        assert env["SRT_AGG_ENDPOINTS"] == f"ip-node-a:{port}"
        assert env["AIPERF_SERVER_METRICS_URLS"] == f"http://ip-node-a:{port}/metrics"

    def test_trtllm_serve_custom_endpoints_use_prometheus_path(self):
        """Custom benchmarks against trtllm-serve advertise worker leaders'
        OpenAI ports at /prometheus/metrics — the plain /metrics route there
        is JSON iteration stats, not Prometheus exposition text."""
        from unittest.mock import patch

        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.core.topology import Process

        processes = [
            Process("node-a", frozenset(range(4)), 7500, 6100, "prefill", 0, node_rank=0),
            Process("node-b", frozenset(range(4)), 7501, 0, "prefill", 0, node_rank=1),
            Process("node-c", frozenset(range(4)), 7502, 6100, "decode", 0, node_rank=0),
        ]
        stage = self._benchmark_stage("trtllm_serve", processes, backend_type="trtllm")

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage._get_benchmark_env(CustomBenchmarkRunner())

        assert env["AIPERF_SERVER_METRICS_URLS"] == (
            "http://ip-node-a:6100/prometheus/metrics,http://ip-node-c:6100/prometheus/metrics"
        )

    def test_static_router_custom_endpoints_use_the_trtllm_prometheus_path(self):
        """A router in front of trtllm-serve workers (smg) advertises each worker's
        own port at the engine's Prometheus route, not the router's /metrics."""
        from unittest.mock import patch

        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.core.topology import Process

        processes = [
            Process("node-a", frozenset(range(8)), 7500, 6100, "agg", 0, node_rank=0),
            Process("node-b", frozenset(range(8)), 7501, 0, "agg", 0, node_rank=1),
        ]
        stage = self._benchmark_stage("smg", processes, backend_type="trtllm")

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage._get_benchmark_env(CustomBenchmarkRunner())

        assert env["SRT_AGG_ENDPOINTS"] == "ip-node-a:6100"
        assert env["AIPERF_SERVER_METRICS_URLS"] == "http://ip-node-a:6100/prometheus/metrics"

    @pytest.mark.parametrize("publish_metrics", [False, True])
    @pytest.mark.parametrize("publish_events_and_metrics", [None, False, True])
    def test_trtllm_serve_physical_endpoints_use_worker_http_ports(self, publish_metrics, publish_events_and_metrics):
        """Built-in AIPerf path: trtllm-serve never binds the DYN_SYSTEM_PORT
        sys-ports, so the physical-process URLs use leader http_ports at
        /prometheus/metrics. The route exists only when the worker's engine
        config carries return_perf_metrics (which expand_trtllm_serve_defaults
        sets on every trtllm_serve recipe), so the gate is that key -- not
        publish_events_and_metrics, a dynamo.trtllm flag trtllm-serve never sees."""
        from unittest.mock import patch

        from srtctl.core.topology import Process

        processes = [
            Process("node-a", frozenset(range(4)), 7500, 6100, "prefill", 0, node_rank=0),
            Process("node-b", frozenset(range(4)), 7501, 0, "prefill", 0, node_rank=1),
            Process("node-c", frozenset(range(4)), 7502, 6100, "decode", 0, node_rank=0),
        ]
        engine = {"prefill": {"return_perf_metrics": True}, "decode": {"return_perf_metrics": True}}
        publishing = {
            "publish_metrics": publish_metrics,
            "publish_events_and_metrics": publish_events_and_metrics,
        }
        stage = self._benchmark_stage(
            "trtllm_serve", processes, backend_type="trtllm", trtllm_config=engine, **publishing
        )
        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage._get_aiperf_server_metrics_env()
        assert env["AIPERF_SERVER_METRICS_URLS"] == (
            "http://ip-node-a:6100/prometheus/metrics,http://ip-node-c:6100/prometheus/metrics"
        )

        # A mode that opted out (return_perf_metrics: false) mounts no route:
        # only the other mode's leader is advertised -- no dead URLs.
        engine_partial = {"prefill": {"return_perf_metrics": True}, "decode": {"return_perf_metrics": False}}
        stage_partial = self._benchmark_stage(
            "trtllm_serve", processes, backend_type="trtllm", trtllm_config=engine_partial, **publishing
        )
        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage_partial._get_aiperf_server_metrics_env()
        assert env["AIPERF_SERVER_METRICS_URLS"] == "http://ip-node-a:6100/prometheus/metrics"

        # No engine config at all (nothing set the default): nothing to poll, and
        # Neither Dynamo publishing option may replace the trtllm-serve gate.
        stage_off = self._benchmark_stage("trtllm_serve", processes, backend_type="trtllm", **publishing)
        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            assert stage_off._get_aiperf_server_metrics_env() == {}

    def test_observability_does_not_reach_the_benchmark_client(self):
        """``observability`` configures what the servers emit, not the client.

        The ``/metrics`` surface the knob turns on is captured by scraping those
        endpoints directly, so switching it on must leave the benchmark
        environment byte-identical -- no client-side flags, for any runner.
        """
        from types import SimpleNamespace
        from unittest.mock import patch

        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.core.topology import Process

        processes = [Process("node-a", frozenset(range(4)), 7500, 6100, "agg", 0, node_rank=0)]
        off = self._benchmark_stage("sglang", processes)
        on = self._benchmark_stage("sglang", processes)
        on.config.observability = SimpleNamespace(enabled=True)

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env_off = off._get_benchmark_env(CustomBenchmarkRunner())
            env_on = on._get_benchmark_env(CustomBenchmarkRunner())

        assert env_on == env_off
        assert "AIPERF_EXTRA_ARGS" not in env_on

    def test_direct_vllm_aggregated_worker_endpoint_uses_frontend_port(self):
        from unittest.mock import patch

        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.core.topology import Process

        processes = [
            Process("node-a", frozenset(range(4)), 7500, 6100, "agg", 0, node_rank=0),
            Process("node-b", frozenset(range(4)), 7501, 0, "agg", 0, node_rank=1),
        ]
        stage = self._benchmark_stage("vllm", processes)

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage._get_benchmark_env(CustomBenchmarkRunner())

        assert env["SRT_AGG_IPS"] == "ip-node-a"
        assert env["SRT_AGG_ENDPOINTS"] == "ip-node-a:8000"
        assert env["AIPERF_SERVER_METRICS_URLS"] == "http://ip-node-a:8000/metrics"

    def test_worker_endpoint_order_keeps_colocated_logical_workers_aligned(self):
        from unittest.mock import patch

        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.core.topology import Process

        processes = [
            Process("node-a", frozenset({0, 1}), 7500, 6100, "decode", 0),
            Process("node-a", frozenset({2, 3}), 7501, 6132, "decode", 1),
        ]
        stage = self._benchmark_stage("dynamo", processes)

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: "10.0.0.1",
        ):
            env = stage._get_benchmark_env(CustomBenchmarkRunner())

        assert env["SRT_DECODE_IPS"] == "10.0.0.1,10.0.0.1"
        assert env["SRT_DECODE_ENDPOINTS"] == "10.0.0.1:7500,10.0.0.1:7501"

    def test_builtin_aiperf_retains_physical_process_metrics(self):
        from unittest.mock import patch

        from srtctl.benchmarks.trace_replay import TraceReplayRunner
        from srtctl.core.topology import Process

        processes = [
            Process("node-a", frozenset(range(4)), 7500, 6100, "prefill", 0, node_rank=0),
            Process("node-b", frozenset(range(4)), 7501, 0, "prefill", 0, node_rank=1),
            Process("node-c", frozenset(range(4)), 7502, 6100, "decode", 0, node_rank=0),
        ]
        stage = self._benchmark_stage("dynamo", processes, benchmark_type="trace-replay")

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage._get_benchmark_env(TraceReplayRunner())

        assert env["AIPERF_SERVER_METRICS_URLS"] == (
            "http://ip-node-a:7500/metrics,http://ip-node-b:7501/metrics,http://ip-node-c:7502/metrics"
        )

    def test_builtin_aiperf_omits_dead_trtllm_worker_urls(self):
        """An explicit opt-out of both publishing options omits engine URLs."""
        from unittest.mock import patch

        from srtctl.benchmarks.trace_replay import TraceReplayRunner
        from srtctl.core.topology import Process

        processes = [
            Process("node-a", frozenset(range(4)), 7500, 6100, "prefill", 0, node_rank=0),
            Process("node-b", frozenset(range(4)), 7501, 0, "decode", 0, node_rank=0),
        ]
        stage = self._benchmark_stage(
            "dynamo",
            processes,
            benchmark_type="trace-replay",
            backend_type="trtllm",
            publish_metrics=False,
            publish_events_and_metrics=False,
        )

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage._get_benchmark_env(TraceReplayRunner())

        assert "AIPERF_SERVER_METRICS_URLS" not in env

    @pytest.mark.parametrize("benchmark_type", ["trace-replay", "custom"])
    @pytest.mark.parametrize("mode", ["prefill", "decode", "agg"])
    @pytest.mark.parametrize(
        ("publishing", "expected_enabled"),
        [
            ({}, True),
            ({"publish_metrics": False, "publish_events_and_metrics": None}, False),
            ({"publish_metrics": True, "publish_events_and_metrics": None}, True),
            ({"publish_metrics": False, "publish_events_and_metrics": False}, False),
            ({"publish_metrics": True, "publish_events_and_metrics": False}, True),
            ({"publish_metrics": False, "publish_events_and_metrics": True}, True),
            ({"publish_metrics": True, "publish_events_and_metrics": True}, True),
        ],
    )
    def test_dynamo_trtllm_metric_urls_follow_publishing_policy(
        self, benchmark_type, mode, publishing, expected_enabled
    ):
        """Both URL paths honor metrics-only, opt-out, and the legacy combined flag."""
        from unittest.mock import patch

        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.benchmarks.trace_replay import TraceReplayRunner
        from srtctl.core.topology import Process

        processes = [
            Process("node-a", frozenset(range(4)), 7500, 6100, mode, 0, node_rank=0),
            Process("node-b", frozenset(range(4)), 7501, 0, mode, 0, node_rank=1),
        ]
        stage = self._benchmark_stage(
            "dynamo",
            processes,
            benchmark_type=benchmark_type,
            backend_type="trtllm",
            **publishing,
        )
        runner = CustomBenchmarkRunner() if benchmark_type == "custom" else TraceReplayRunner()

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage._get_benchmark_env(runner)

        if expected_enabled:
            expected = "http://ip-node-a:7500/metrics"
            if benchmark_type != "custom":
                expected += ",http://ip-node-b:7501/metrics"
            assert env["AIPERF_SERVER_METRICS_URLS"] == expected
        else:
            assert "AIPERF_SERVER_METRICS_URLS" not in env
        if benchmark_type == "custom":
            # Disabling metric URLs must not remove routable worker topology.
            assert env[f"SRT_{mode.upper()}_ENDPOINTS"] == "ip-node-a:7500"

    @pytest.mark.parametrize("benchmark_type", ["trace-replay", "custom"])
    def test_dead_trtllm_worker_urls_still_advertise_kvbm(self, benchmark_type):
        """KVBM serves its own /metrics independently of the publish flag,
        so its endpoints survive the dead-worker-URL omission."""
        from unittest.mock import patch

        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.benchmarks.trace_replay import TraceReplayRunner
        from srtctl.core.topology import Process

        processes = [
            Process("node-a", frozenset(range(4)), 7500, 6100, "prefill", 0, node_rank=0),
            Process("node-b", frozenset(range(4)), 7501, 0, "decode", 0, node_rank=0),
        ]
        stage = self._benchmark_stage(
            "dynamo",
            processes,
            benchmark_type=benchmark_type,
            backend_type="trtllm",
            publish_metrics=False,
            publish_events_and_metrics=False,
            prefill_environment={"DYN_KVBM_METRICS_PORT": "9345"},
        )

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            runner = CustomBenchmarkRunner() if benchmark_type == "custom" else TraceReplayRunner()
            env = stage._get_benchmark_env(runner)

        assert env["AIPERF_SERVER_METRICS_URLS"] == "http://ip-node-a:9345/metrics"

    @pytest.mark.parametrize("benchmark_type", ["trace-replay", "custom"])
    @pytest.mark.parametrize("publish_metrics", [False, True])
    @pytest.mark.parametrize("publish_events_and_metrics", [None, False, True])
    def test_sidecar_metric_urls_ignore_standalone_publishing_option(
        self, benchmark_type, publish_metrics, publish_events_and_metrics
    ):
        """The standalone dynamo.trtllm flag does not change sidecar URLs.

        Built-in runners advertise the rank-zero sidecar's runtime endpoint only with the
        legacy combined flag. Custom runners always get one live URL per logical worker for
        drain detection: TRT-LLM's OpenEngine gRPC server serves no Prometheus endpoint of
        its own, so that is the sidecar's runtime endpoint.
        """
        from unittest.mock import patch

        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.benchmarks.trace_replay import TraceReplayRunner
        from srtctl.core.topology import Process

        processes = [
            Process("node-a", frozenset(range(4)), 7500, 6100, "agg", 0, node_rank=0),
            Process("node-b", frozenset(range(4)), 7501, 0, "agg", 0, node_rank=1),
        ]
        stage = self._benchmark_stage(
            "dynamo",
            processes,
            benchmark_type=benchmark_type,
            backend_type="trtllm",
            dynamo_sidecar=True,
            publish_metrics=publish_metrics,
            publish_events_and_metrics=publish_events_and_metrics,
        )
        runner = CustomBenchmarkRunner() if benchmark_type == "custom" else TraceReplayRunner()

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            env = stage._get_benchmark_env(runner)

        if benchmark_type == "custom" or publish_events_and_metrics:
            assert env["AIPERF_SERVER_METRICS_URLS"] == "http://ip-node-a:7500/metrics"
        else:
            assert "AIPERF_SERVER_METRICS_URLS" not in env

    @pytest.mark.parametrize("benchmark_type", ["trace-replay", "custom"])
    def test_explicit_server_metrics_urls_env_wins(self, benchmark_type):
        """An operator-supplied AIPERF_SERVER_METRICS_URLS in the recipe
        environment is respected verbatim, never clobbered by injection."""
        from unittest.mock import patch

        from srtctl.benchmarks.custom import CustomBenchmarkRunner
        from srtctl.benchmarks.trace_replay import TraceReplayRunner
        from srtctl.core.topology import Process

        processes = [
            Process("node-a", frozenset(range(4)), 7500, 6100, "prefill", 0, node_rank=0),
        ]
        stage = self._benchmark_stage(
            "dynamo",
            processes,
            benchmark_type=benchmark_type,
            backend_type="trtllm",
            publish_metrics=False,
            publish_events_and_metrics=False,
            environment={"AIPERF_SERVER_METRICS_URLS": "http://curated:9999/metrics"},
        )

        with patch(
            "srtctl.cli.mixins.benchmark_stage.get_hostname_ip",
            side_effect=lambda node, interface: f"ip-{node}",
        ):
            runner = CustomBenchmarkRunner() if benchmark_type == "custom" else TraceReplayRunner()
            env = stage._get_benchmark_env(runner)

        assert env["AIPERF_SERVER_METRICS_URLS"] == "http://curated:9999/metrics"


class TestSGLangBenchRunner:
    """Test SGLang-Bench runner."""

    def test_validate_config_valid(self):
        from srtctl.benchmarks.sglang_bench import SGLangBenchRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = SGLangBenchRunner()
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(type="sglang-bench", isl=1024, osl=1024, concurrencies="4x8", req_rate="inf"),
        )
        errors = runner.validate_config(config)
        assert errors == []

    def test_validate_config_missing_fields(self):
        from srtctl.benchmarks.sglang_bench import SGLangBenchRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = SGLangBenchRunner()
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(type="sglang-bench"),
        )
        errors = runner.validate_config(config)
        assert any("benchmark.isl is required" in e for e in errors)
        assert any("benchmark.osl is required" in e for e in errors)
        assert any("benchmark.concurrencies is required" in e for e in errors)

    def test_validate_config_rejects_zero_values(self):
        from srtctl.benchmarks.sglang_bench import SGLangBenchRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = SGLangBenchRunner()
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(type="sglang-bench", isl=0, osl=1, concurrencies=[0], req_rate=0),
        )
        errors = runner.validate_config(config)
        assert any("benchmark.isl must be a positive integer" in e for e in errors)
        assert any("benchmark.concurrencies values must be positive integers" in e for e in errors)
        assert any(
            "benchmark.req_rate must be a positive integer" in e or "benchmark.req_rate must be a positive number" in e
            for e in errors
        )

    def test_build_command(self):
        from unittest.mock import MagicMock

        from srtctl.benchmarks.sglang_bench import SGLangBenchRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = SGLangBenchRunner()
        runtime = MagicMock()
        runtime.frontend_port = 8000
        runtime.benchmark_endpoint = "http://localhost:8000"

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(type="sglang-bench", isl=1024, osl=128, concurrencies=[1, 2]),
        )

        cmd = runner.build_command(config, runtime)
        assert cmd == [
            "bash",
            "/srtctl-benchmarks/sglang-bench/bench.sh",
            "http://localhost:8000",
            "1024",
            "128",
            "1x2",
            "inf",
        ]


class TestMooncakeRouterRunner:
    """Test Mooncake Router benchmark runner."""

    def test_build_command_includes_tokenizer_path(self):
        """Build command passes tokenizer path to aiperf.

        This fixes a bug where aiperf couldn't load the tokenizer because it was
        using the served model name (e.g., "Qwen/Qwen3-32B") to find the tokenizer,
        but that's not a valid HuggingFace ID or local path. The fix passes
        --tokenizer /model explicitly since the model is mounted there.
        """
        from unittest.mock import MagicMock

        from srtctl.benchmarks.mooncake_router import MooncakeRouterRunner

        runner = MooncakeRouterRunner()

        config = MagicMock()
        config.benchmark = MagicMock()
        config.benchmark.mooncake_workload = "conversation"
        config.benchmark.ttft_threshold_ms = 2000
        config.benchmark.itl_threshold_ms = 25
        config.served_model_name = "Qwen/Qwen3-32B"

        runtime = MagicMock()
        runtime.frontend_port = 8000
        runtime.is_hf_model = False  # Local model mounted at /model
        runtime.worker_model_arg = "/model"

        cmd = runner.build_command(config, runtime)

        # Command: bash, script, endpoint, model_name, workload, ttft, itl, tokenizer_path
        assert cmd[7] == "/model"  # tokenizer path


class TestTraceReplayRunner:
    """Test Trace Replay benchmark runner."""

    def test_in_registry(self):
        """trace-replay is registered in benchmark list."""
        benchmarks = list_benchmarks()
        assert "trace-replay" in benchmarks

    def test_get_runner(self):
        """Can get runner for trace-replay."""
        runner = get_runner("trace-replay")
        assert runner.name == "Trace-Replay-Bench"
        assert "trace-replay" in runner.script_path

    def test_validate_missing_trace_file(self):
        """Validates that trace_file is required."""
        from srtctl.benchmarks.trace_replay import TraceReplayRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = TraceReplayRunner()
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="gb200"),
            benchmark=BenchmarkConfig(type="trace-replay", concurrencies=[4, 8]),
        )
        errors = runner.validate_config(config)
        assert any("trace_file" in e for e in errors)

    def test_validate_missing_concurrencies(self):
        """Validates that concurrencies is required."""
        from srtctl.benchmarks.trace_replay import TraceReplayRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = TraceReplayRunner()
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="gb200"),
            benchmark=BenchmarkConfig(type="trace-replay", trace_file="/traces/dataset.jsonl"),
        )
        errors = runner.validate_config(config)
        assert any("concurrencies" in e for e in errors)

    def test_validate_valid(self):
        """Valid config passes validation."""
        from srtctl.benchmarks.trace_replay import TraceReplayRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = TraceReplayRunner()
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="gb200"),
            benchmark=BenchmarkConfig(
                type="trace-replay",
                trace_file="/traces/dataset.jsonl",
                concurrencies=[4, 8],
            ),
        )
        errors = runner.validate_config(config)
        assert errors == []

    def test_build_command(self):
        """Build command includes all expected arguments."""
        from unittest.mock import MagicMock

        from srtctl.benchmarks.trace_replay import TraceReplayRunner

        runner = TraceReplayRunner()
        runtime = MagicMock()
        runtime.frontend_port = 8000
        runtime.benchmark_endpoint = "http://localhost:8000"
        runtime.is_hf_model = False
        runtime.worker_model_arg = "/model"

        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model/kimi-k25", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="gb200"),
            benchmark=BenchmarkConfig(
                type="trace-replay",
                trace_file="/traces/dataset.jsonl",
                concurrencies=[4, 8],
                ttft_threshold_ms=3000,
                itl_threshold_ms=7,
            ),
        )

        cmd = runner.build_command(config, runtime)

        assert cmd[0] == "bash"
        assert "trace-replay" in cmd[1]
        assert cmd[2] == "http://localhost:8000"  # endpoint
        assert cmd[3] == "kimi-k25"  # model name (from path)
        assert cmd[4] == "/traces/dataset.jsonl"  # trace file
        assert cmd[5] == "4,8"  # concurrencies
        assert cmd[6] == "3000"  # ttft threshold
        assert cmd[7] == "7"  # itl threshold
        assert cmd[8] == "/model"  # tokenizer path (local model)

    def test_build_command_default_thresholds(self):
        """Build command uses default thresholds when not specified."""
        from unittest.mock import MagicMock

        from srtctl.benchmarks.trace_replay import TraceReplayRunner

        runner = TraceReplayRunner()
        runtime = MagicMock()
        runtime.frontend_port = 8000
        runtime.is_hf_model = False
        runtime.worker_model_arg = "/model"

        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model/test", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="gb200"),
            benchmark=BenchmarkConfig(
                type="trace-replay",
                trace_file="/traces/dataset.jsonl",
                concurrencies=[1],
            ),
        )

        cmd = runner.build_command(config, runtime)
        assert cmd[6] == "2000"  # default ttft
        assert cmd[7] == "25"  # default itl

    def test_build_command_with_aiperf_args(self):
        """aiperf_args are passed through as CLI flags."""
        from unittest.mock import MagicMock

        from srtctl.benchmarks.trace_replay import TraceReplayRunner

        runner = TraceReplayRunner()
        runtime = MagicMock()
        runtime.frontend_port = 8000
        runtime.is_hf_model = False
        runtime.worker_model_arg = "/model"

        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model/kimi", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="gb200"),
            benchmark=BenchmarkConfig(
                type="trace-replay",
                trace_file="/traces/dataset.jsonl",
                concurrencies=[4],
                aiperf_args={
                    "benchmark-duration": 600,
                    "workers-max": 200,
                    "request-timeout-seconds": 1200,
                    "profile-export-level": "raw",
                },
            ),
        )

        cmd = runner.build_command(config, runtime)

        # Positional args come first (9 of them)
        assert cmd[8] == "/model"  # tokenizer path

        # aiperf_args appended after positional args
        extra = cmd[9:]
        assert "--benchmark-duration" in extra
        assert extra[extra.index("--benchmark-duration") + 1] == "600"
        assert "--workers-max" in extra
        assert extra[extra.index("--workers-max") + 1] == "200"
        assert "--request-timeout-seconds" in extra
        assert "--profile-export-level" in extra
        assert extra[extra.index("--profile-export-level") + 1] == "raw"

    def test_build_command_aiperf_args_bool(self):
        """Boolean aiperf_args are passed as flags without values."""
        from unittest.mock import MagicMock

        from srtctl.benchmarks.trace_replay import TraceReplayRunner

        runner = TraceReplayRunner()
        runtime = MagicMock()
        runtime.frontend_port = 8000
        runtime.is_hf_model = False
        runtime.worker_model_arg = "/model"

        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model/test", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="gb200"),
            benchmark=BenchmarkConfig(
                type="trace-replay",
                trace_file="/traces/dataset.jsonl",
                concurrencies=[1],
                aiperf_args={"export-http-trace": True, "disabled-flag": False},
            ),
        )

        cmd = runner.build_command(config, runtime)
        extra = cmd[9:]
        assert "--export-http-trace" in extra
        assert "--disabled-flag" not in extra

    def test_config_roundtrip(self):
        """Config with trace-replay loads correctly from YAML."""
        import tempfile
        from pathlib import Path

        import yaml

        from srtctl.core.schema import SrtConfig

        config_data = {
            "schema": 2,
            "name": "trace-test",
            "model": {"path": "/model", "container": "/image", "precision": "fp4"},
            "resources": {"gpu_type": "gb200"},
            "benchmark": {
                "type": "trace-replay",
                "trace_file": "/traces/dataset.jsonl",
                "concurrencies": [4, 8],
                "ttft_threshold_ms": 3000,
                "itl_threshold_ms": 7,
            },
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            tmp_path = Path(f.name)

        config = SrtConfig.from_yaml(tmp_path)
        assert config.benchmark.type == "trace-replay"
        assert config.benchmark.trace_file == "/traces/dataset.jsonl"
        assert config.benchmark.concurrencies == [4, 8]
        assert config.benchmark.ttft_threshold_ms == 3000
        assert config.benchmark.itl_threshold_ms == 7


class TestAgentPerfRunner:
    """Test AgentPerf benchmark runner."""

    def _config(self, **benchmark_kwargs):
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        return SrtConfig(
            name="test",
            model=ModelConfig(path="/model/dsv4", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="gb300"),
            benchmark=BenchmarkConfig(type="agentperf", **benchmark_kwargs),
        )

    def test_in_registry(self):
        """agentperf is registered in benchmark list."""
        assert "agentperf" in list_benchmarks()

    def test_get_runner(self):
        """Can get runner for agentperf."""
        runner = get_runner("agentperf")
        assert runner.name == "AgentPerf"
        assert "agentperf" in runner.script_path

    def test_validate_missing_client_dir(self):
        """Validates that agentperf_client_dir is required."""
        runner = get_runner("agentperf")
        errors = runner.validate_config(self._config(agentperf_config="/workload/agentperf.yaml", concurrency=1010))
        assert any("agentperf_client_dir" in e for e in errors)

    def test_validate_missing_config(self):
        """Validates that agentperf_config is required."""
        runner = get_runner("agentperf")
        errors = runner.validate_config(self._config(agentperf_client_dir="/agentperf-client", concurrency=1010))
        assert any("agentperf_config" in e for e in errors)

    def test_validate_missing_concurrency(self):
        """Validates that a concurrency is required."""
        runner = get_runner("agentperf")
        errors = runner.validate_config(
            self._config(agentperf_client_dir="/agentperf-client", agentperf_config="/workload/agentperf.yaml")
        )
        assert any("concurrency" in e for e in errors)

    def test_validate_rejects_empty_concurrencies(self):
        """An empty concurrencies list must not silently defer to the workload YAML."""
        runner = get_runner("agentperf")
        errors = runner.validate_config(
            self._config(
                agentperf_client_dir="/agentperf-client",
                agentperf_config="/workload/agentperf.yaml",
                concurrencies=[],
            )
        )
        assert any("at least one concurrency" in e for e in errors)

    def test_validate_rejects_nonpositive_concurrency(self):
        """Zero or negative concurrencies are rejected."""
        runner = get_runner("agentperf")
        errors = runner.validate_config(
            self._config(
                agentperf_client_dir="/agentperf-client",
                agentperf_config="/workload/agentperf.yaml",
                concurrencies=[0, 8],
            )
        )
        assert any("positive" in e for e in errors)

    def test_validate_valid(self):
        """Valid config passes validation."""
        runner = get_runner("agentperf")
        errors = runner.validate_config(
            self._config(
                agentperf_client_dir="/agentperf-client",
                agentperf_config="/workload/agentperf.yaml",
                concurrencies=[64, 1010],
            )
        )
        assert errors == []

    def test_build_command(self):
        """Build command carries endpoint, model, client dir, config and concurrencies."""
        from unittest.mock import MagicMock

        runner = get_runner("agentperf")
        runtime = MagicMock()
        runtime.frontend_port = 8000
        runtime.benchmark_endpoint = "http://localhost:8000"
        config = self._config(
            agentperf_client_dir="/agentperf-client",
            agentperf_config="/workload/agentperf.yaml",
            concurrencies=[64, 1010],
        )
        cmd = runner.build_command(config, runtime)
        assert cmd[0] == "bash"
        assert cmd[1] == "/srtctl-benchmarks/agentperf/bench.sh"
        assert cmd[2] == "http://localhost:8000"
        # served_model_name derives the basename; the client must use the name
        # the frontend actually serves.
        assert cmd[3] == "dsv4"
        assert cmd[4] == "/agentperf-client"
        assert cmd[5] == "/workload/agentperf.yaml"
        assert cmd[6] == "64,1010"

    def test_build_command_single_concurrency(self):
        """benchmark.concurrency (singular) wins over concurrencies."""
        from unittest.mock import MagicMock

        runner = get_runner("agentperf")
        runtime = MagicMock()
        runtime.frontend_port = 8000
        runtime.benchmark_endpoint = "http://localhost:8000"
        config = self._config(
            agentperf_client_dir="/agentperf-client",
            agentperf_config="/workload/agentperf.yaml",
            concurrency=1010,
        )
        cmd = runner.build_command(config, runtime)
        assert cmd[6] == "1010"

    def test_script_exists(self):
        """agentperf bench.sh and rollup.py ship with the package."""
        assert (SCRIPTS_DIR / "agentperf" / "bench.sh").exists()
        assert (SCRIPTS_DIR / "agentperf" / "rollup.py").exists()

    def test_environment_passthrough(self):
        """benchmark.env reaches the client environment."""
        from unittest.mock import MagicMock

        runner = get_runner("agentperf")
        config = self._config(
            agentperf_client_dir="/agentperf-client",
            agentperf_config="/workload/agentperf.yaml",
            concurrency=8,
            env={"AGENTPERF_EXTRA_ARGS": "--seed 100 --no-eval"},
        )
        env = runner.get_environment(config, MagicMock())
        assert env["AGENTPERF_EXTRA_ARGS"] == "--seed 100 --no-eval"


class TestLMEvalRunner:
    """Test LM-Eval runner."""

    def test_registry_includes_lm_eval(self):
        """lm-eval is in the benchmark registry."""
        assert "lm-eval" in list_benchmarks()

    def test_get_runner(self):
        """Can get lm-eval runner."""
        runner = get_runner("lm-eval")
        assert runner.name == "lm-eval"

    def test_script_path(self):
        """Script path points to lm-eval bench.sh."""
        runner = get_runner("lm-eval")
        assert "lm-eval/bench.sh" in runner.script_path

    def test_local_script_dir(self):
        """Local script dir points to lm-eval scripts."""
        runner = get_runner("lm-eval")
        assert runner.local_script_dir.endswith("lm-eval")

    def test_validate_config_always_valid(self):
        """lm-eval accepts any config."""
        from srtctl.benchmarks.lm_eval import LMEvalRunner
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        runner = LMEvalRunner()
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(type="sa-bench"),
        )
        assert runner.validate_config(config) == []

    def test_build_command(self):
        """build_command returns correct bash command."""
        from unittest.mock import MagicMock

        from srtctl.benchmarks.lm_eval import LMEvalRunner

        runner = LMEvalRunner()
        runtime = MagicMock()
        runtime.frontend_port = 8000
        runtime.benchmark_endpoint = "http://localhost:8000"

        config = MagicMock()
        cmd = runner.build_command(config, runtime)
        assert cmd == [
            "bash",
            "/srtctl-benchmarks/lm-eval/bench.sh",
            "http://localhost:8000",
            "/infmax-workspace",
        ]


class TestGSM8KRunner:
    """Test the unified GSM8K runner (backend auto-detect)."""

    def _sglang_config(self, **benchmark_kwargs):
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig

        # Default backend is SGLangBackend.
        return SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="gb200"),
            benchmark=BenchmarkConfig(type="gsm8k", **benchmark_kwargs),
        )

    def _vllm_config(self, served_model_name="Qwen3.5-397B-A17B-NVFP4", **benchmark_kwargs):
        from srtctl.backends.vllm import VLLMBackend
        from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, SrtConfig, RoleConfig

        return SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="gb200"),
            engine=VLLMBackend(),
            roles={"decode": RoleConfig(args={"served-model-name": served_model_name})},
            benchmark=BenchmarkConfig(type="gsm8k", **benchmark_kwargs),
        )

    def test_registered(self):
        """gsm8k resolves to the unified runner."""
        runner = get_runner("gsm8k")
        assert runner.name == "GSM8K"

    def test_sglang_backend_uses_sglang_harness(self):
        """Non-vLLM backends run the sglang harness."""
        from unittest.mock import MagicMock

        runner = get_runner("gsm8k")
        runtime = MagicMock()
        runtime.frontend_port = 8000
        runtime.benchmark_endpoint = "http://localhost:8000"

        cmd = runner.build_command(self._sglang_config(), runtime)
        assert cmd == [
            "bash",
            "/srtctl-benchmarks/gsm8k/sglang-bench.sh",
            "http://localhost:8000",
            "1319",
            "16384",
            "512",
            "5",
            "",
            "",
            "",
        ]

    def test_vllm_backend_uses_vllm_eval(self):
        """vLLM backend runs the vendored vLLM eval and sends the served model name."""
        from unittest.mock import MagicMock

        runner = get_runner("gsm8k")
        runtime = MagicMock()
        runtime.frontend_port = 8000
        runtime.benchmark_host = "localhost"
        runtime.benchmark_port = 8000

        cmd = runner.build_command(self._vllm_config(), runtime)
        assert cmd == [
            "bash",
            "/srtctl-benchmarks/gsm8k/vllm-bench.sh",
            "http://localhost",
            "8000",
            "Qwen3.5-397B-A17B-NVFP4",
            "1319",
            "256",
            "5",
            "0.0",
            "1",
        ]

    def test_vllm_backend_overrides_and_repeat(self):
        """Config fields override defaults and repeat is passed through on the vLLM path."""
        from unittest.mock import MagicMock

        runner = get_runner("gsm8k")
        runtime = MagicMock()
        runtime.frontend_port = 9001
        runtime.benchmark_host = "localhost"
        runtime.benchmark_port = 9001

        cmd = runner.build_command(
            self._vllm_config(num_examples=100, max_tokens=2048, num_shots=8, temperature=0.6, repeat=5),
            runtime,
        )
        assert cmd == [
            "bash",
            "/srtctl-benchmarks/gsm8k/vllm-bench.sh",
            "http://localhost",
            "9001",
            "Qwen3.5-397B-A17B-NVFP4",
            "100",
            "2048",
            "8",
            "0.6",
            "5",
        ]

    def test_validate_config_rejects_nonpositive(self):
        """Non-positive numeric knobs are rejected."""
        runner = get_runner("gsm8k")
        errors = runner.validate_config(self._vllm_config(num_examples=0, repeat=-1, num_shots=-1))
        assert any("benchmark.num_examples must be > 0" in e for e in errors)
        assert any("benchmark.repeat must be > 0" in e for e in errors)
        assert any("benchmark.num_shots must be >= 0" in e for e in errors)


class TestScriptsExist:
    """Test that benchmark scripts exist."""

    def test_scripts_dir_exists(self):
        """Scripts directory exists."""
        assert SCRIPTS_DIR.exists()

    def test_sa_bench_script_exists(self):
        """SA-Bench script exists."""
        script = SCRIPTS_DIR / "sa-bench" / "bench.sh"
        assert script.exists()

    @pytest.mark.parametrize(
        ("mode", "expected"),
        [(None, ["false", "false"]), ("false", ["false", "false"]), ("true", ["true", "true"])],
    )
    def test_sa_bench_http_reuse_flag_reaches_warmup_and_formal(self, mode, expected):
        """The optional shell argument controls both benchmark processes."""
        import subprocess

        script = SCRIPTS_DIR / "sa-bench" / "bench.sh"
        args = [
            "http://localhost:8000",
            "1",
            "1",
            "2",
            "inf",
            "/model",
            "model",
            "false",
            "1",
            "0",
            "0",
            "0.8",
            "1",
            "1",
            "",
            "false",
            "random",
            "",
        ]
        if mode is not None:
            args.append(mode)

        result = subprocess.run(
            [
                "bash",
                "-c",
                r"""
script=$1
shift
python3() {
    if [ "${1:-}" != "-u" ]; then
        return 0
    fi
    local reuse=false arg
    for arg in "$@"; do
        if [ "$arg" = "--reuse-http-connections" ]; then
            reuse=true
        fi
    done
    printf 'BENCHMARK_CALL reuse=%s\n' "$reuse"
}
curl() { return 0; }
mkdir() { return 0; }
source "$script" "$@"
""",
                "_",
                str(script),
                *args,
            ],
            capture_output=True,
            text=True,
            check=False,
        )

        assert result.returncode == 0, result.stderr
        calls = [
            line.removeprefix("BENCHMARK_CALL reuse=")
            for line in result.stdout.splitlines()
            if line.startswith("BENCHMARK_CALL reuse=")
        ]
        assert calls == expected

    def test_mmlu_script_exists(self):
        """MMLU script exists."""
        script = SCRIPTS_DIR / "mmlu" / "bench.sh"
        assert script.exists()

    def test_gsm8k_scripts_exist(self):
        """Both gsm8k harness wrappers and the bundled vLLM eval script exist."""
        assert (SCRIPTS_DIR / "gsm8k" / "sglang-bench.sh").exists()
        assert (SCRIPTS_DIR / "gsm8k" / "vllm-bench.sh").exists()
        assert (SCRIPTS_DIR / "gsm8k" / "gsm8k_eval.py").exists()


class TestCustomDatasetLoader:
    """Test benchmark_dataset.py custom JSONL loader."""

    def test_trtllm_format(self, tmp_path):
        """Loads TRT-LLM OpenAI-style JSONL."""
        import sys

        scripts_dir = str(SCRIPTS_DIR / "sa-bench")
        sys.path.insert(0, scripts_dir)
        try:
            from benchmark_dataset import sample_custom_requests
        finally:
            sys.path.pop(0)

        dataset_file = tmp_path / "data.jsonl"
        dataset_file.write_text(
            '{"input": {"messages": [{"role": "user", "content": "Hello world"}], "max_tokens": 64}}\n'
            '{"input": {"messages": [{"role": "user", "content": "How are you?"}], "max_tokens": 128}}\n'
        )

        results = sample_custom_requests(str(dataset_file), num_requests=10)
        assert len(results) == 2
        assert all(len(r) == 4 for r in results)
        assert results[0][3] is None

    def test_flat_format(self, tmp_path):
        """Loads flat prompt/output_len JSONL."""
        import sys

        scripts_dir = str(SCRIPTS_DIR / "sa-bench")
        sys.path.insert(0, scripts_dir)
        try:
            from benchmark_dataset import sample_custom_requests
        finally:
            sys.path.pop(0)

        dataset_file = tmp_path / "data.jsonl"
        dataset_file.write_text(
            '{"prompt": "Summarize this article", "expected_output_len": 256}\n'
            '{"prompt": "Translate to French", "max_tokens": 100}\n'
        )

        results = sample_custom_requests(str(dataset_file), num_requests=10)
        assert len(results) == 2
        output_lens = {r[2] for r in results}
        assert 256 in output_lens
        assert 100 in output_lens

    def test_num_requests_limit(self, tmp_path):
        """Respects num_requests cap."""
        import sys

        scripts_dir = str(SCRIPTS_DIR / "sa-bench")
        sys.path.insert(0, scripts_dir)
        try:
            from benchmark_dataset import sample_custom_requests
        finally:
            sys.path.pop(0)

        lines = [f'{{"prompt": "request {i}", "expected_output_len": 64}}\n' for i in range(50)]
        dataset_file = tmp_path / "data.jsonl"
        dataset_file.write_text("".join(lines))

        results = sample_custom_requests(str(dataset_file), num_requests=5)
        assert len(results) == 5

    def test_precomputed_token_lengths(self, tmp_path):
        """Uses precomputed num_tokens when available in TRT-LLM format."""
        import sys

        scripts_dir = str(SCRIPTS_DIR / "sa-bench")
        sys.path.insert(0, scripts_dir)
        try:
            from benchmark_dataset import sample_custom_requests
        finally:
            sys.path.pop(0)

        dataset_file = tmp_path / "data.jsonl"
        dataset_file.write_text(
            '{"input": {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64, "num_tokens": 42}}\n'
        )

        results = sample_custom_requests(str(dataset_file), num_requests=10)
        assert len(results) == 1
        assert results[0][1] == 42

    def test_prompt_len_estimated_when_missing(self, tmp_path):
        """Estimates prompt_len from text length when not provided."""
        import sys

        scripts_dir = str(SCRIPTS_DIR / "sa-bench")
        sys.path.insert(0, scripts_dir)
        try:
            from benchmark_dataset import sample_custom_requests
        finally:
            sys.path.pop(0)

        dataset_file = tmp_path / "data.jsonl"
        dataset_file.write_text('{"prompt": "abcdefghijklmnop", "expected_output_len": 64}\n')

        results = sample_custom_requests(str(dataset_file), num_requests=10)
        assert len(results) == 1
        assert results[0][1] == 4  # len("abcdefghijklmnop") // 4

    def test_config_roundtrip_custom_dataset(self):
        """Config with custom dataset loads correctly from YAML."""
        import tempfile
        from pathlib import Path

        import yaml

        from srtctl.core.schema import SrtConfig

        config_data = {
            "schema": 2,
            "name": "custom-dataset-test",
            "model": {"path": "/model", "container": "/image", "precision": "fp4"},
            "resources": {"gpu_type": "h100"},
            "benchmark": {
                "type": "sa-bench",
                "dataset_name": "custom",
                "dataset_path": "/data/my_dataset.jsonl",
                "concurrencies": [4, 8],
            },
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            tmp_path = Path(f.name)

        config = SrtConfig.from_yaml(tmp_path)
        assert config.benchmark.dataset_name == "custom"
        assert config.benchmark.dataset_path == "/data/my_dataset.jsonl"
        assert config.benchmark.concurrencies == [4, 8]


class TestRunPostEval:
    """Test SweepOrchestrator._run_post_eval method."""

    @staticmethod
    def _make_orchestrator():
        """Create a SweepOrchestrator with mocked config/runtime."""
        from pathlib import Path

        from srtctl.cli.do_sweep import SweepOrchestrator
        from srtctl.core.runtime import Nodes, RuntimeContext
        from srtctl.services.config import ServiceConfig
        from srtctl.core.schema import (
            BenchmarkConfig,
            FrontendConfig,
            HealthCheckConfig,
            ModelConfig,
            ObservabilityConfig,
            ResourceConfig,
            RoleConfig,
            SrtConfig,
            TachometerConfig,
        )

        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model/test-model", container="/image", precision="fp4"),
            # These tests exercise the eval flow, not telemetry; opt out of the
            # default-on Tachometer so run() needs no scraper mocks.
            observability=ObservabilityConfig(tachometer=TachometerConfig(enabled=False)),
            services=[ServiceConfig(name="otel-collector", type="otel-collector", enabled=False)],
            resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
            roles={"prefill": RoleConfig(nodes=1, workers=1), "decode": RoleConfig(nodes=2, workers=2)},
            benchmark=BenchmarkConfig(type="sa-bench", isl=1024, osl=1024, concurrencies="128x256x512"),
            health_check=HealthCheckConfig(max_attempts=3, interval_seconds=1),
            frontend=FrontendConfig(type="dynamo"),
        )
        runtime = RuntimeContext(
            job_id="12345",
            run_name="test-run",
            nodes=Nodes(head="node0", bench="node0", infra="node0", worker=("node0", "node1", "node2")),
            head_node_ip="10.0.0.1",
            infra_node_ip="10.0.0.1",
            log_dir=Path("/tmp/logs"),
            model_path=Path("/model/test-model"),
            container_image=Path("/path/to/container.sqsh"),
            gpus_per_node=8,
            network_interface=None,
            container_mounts={},
            environment={},
        )
        return SweepOrchestrator(config=config, runtime=runtime)

    def test_post_benchmark_port_check_fails(self):
        """Returns 1 when port check fails in post-benchmark mode."""
        import os
        import threading
        from unittest.mock import patch

        orch = self._make_orchestrator()
        stop = threading.Event()
        with patch.dict(os.environ, {"EVAL_ONLY": "false"}, clear=False):
            with patch("srtctl.cli.do_sweep.wait_for_port", return_value=False):
                result = orch._run_post_eval(stop)
        assert result == 1

    def test_eval_only_health_check_fails(self):
        """Returns False when health check fails in eval-only mode."""
        import threading
        from unittest.mock import patch

        orch = self._make_orchestrator()
        stop = threading.Event()
        with patch.object(orch, "_wait_for_service_ready", return_value=False):
            assert orch._wait_for_eval_ready(stop) is False

    def test_readiness_wait_ends_when_a_critical_process_has_exited(self, caplog):
        """A worker that exits with code 0 while loading fails the wait at once, not at the health budget."""
        import threading
        from subprocess import Popen
        from unittest.mock import MagicMock, patch

        from srtctl.core.processes import ManagedProcess, ProcessRegistry

        orch = self._make_orchestrator()
        registry = ProcessRegistry(job_id="12345")
        popen = MagicMock(spec=Popen)
        popen.poll.return_value = 0
        popen.pid = 1
        registry.add_process(ManagedProcess(name="agg_0_node0", popen=popen, critical=True))

        polls = 0

        def never_ready(*args, **kwargs):
            nonlocal polls
            polls += 1
            raise ConnectionError("refused")

        with (
            patch("srtctl.frontends.get_frontend") as get_frontend,
            caplog.at_level("ERROR", logger="srtctl.core.health"),
        ):
            get_frontend.return_value.probe_ready.side_effect = never_ready
            assert orch._wait_for_service_ready(threading.Event(), registry) is False
        assert polls == 0  # the wait ended before the first probe, not after max_attempts of them
        assert "agg_0_node0 exited with code 0 before the server became healthy" in caplog.text
        assert registry.has_failures

    def test_runner_not_available(self):
        """Returns 1 when lm-eval runner is not registered."""
        import os
        import threading
        from unittest.mock import patch

        orch = self._make_orchestrator()
        stop = threading.Event()
        with patch.dict(os.environ, {"EVAL_ONLY": "false"}, clear=False):
            with patch("srtctl.cli.do_sweep.wait_for_port", return_value=True):
                with patch("srtctl.benchmarks.get_runner", side_effect=ValueError("not found")):
                    result = orch._run_post_eval(stop)
        assert result == 1

    def test_successful_eval(self):
        """Returns 0 when eval completes successfully."""
        import os
        import threading
        from unittest.mock import MagicMock, patch

        orch = self._make_orchestrator()
        stop = threading.Event()

        mock_proc = MagicMock()
        mock_proc.poll.side_effect = [None, 0]
        mock_proc.returncode = 0

        with patch.dict(os.environ, {"EVAL_ONLY": "false"}, clear=False):
            with patch("srtctl.cli.do_sweep.wait_for_port", return_value=True):
                with patch("srtctl.cli.do_sweep.start_srun_process", return_value=mock_proc):
                    result = orch._run_post_eval(stop)
        assert result == 0

    def test_eval_only_successful(self):
        """Returns 0 in eval-only mode when health check and eval succeed."""
        import os
        import threading
        from unittest.mock import MagicMock, patch

        orch = self._make_orchestrator()
        stop = threading.Event()

        mock_proc = MagicMock()
        mock_proc.poll.side_effect = [None, 0]
        mock_proc.returncode = 0

        with patch.dict(os.environ, {"EVAL_ONLY": "true"}, clear=False):
            with patch.object(orch, "_wait_for_service_ready", return_value=True):
                with patch("srtctl.cli.do_sweep.start_srun_process", return_value=mock_proc):
                    result = orch._run_post_eval(stop)
        assert result == 0

    @staticmethod
    def _run_eval_with_endpoint_probes(orch, *, eval_only):
        import os
        import threading
        from unittest.mock import MagicMock, patch

        proc = MagicMock()
        proc.poll.return_value = 0
        proc.returncode = 0
        with (
            patch.dict(
                os.environ,
                {"EVAL_ONLY": str(eval_only).lower(), "RUN_EVAL": str(not eval_only).lower()},
                clear=False,
            ),
            patch("srtctl.cli.mixins.benchmark_stage.wait_for_model", return_value=True) as model_ready,
            patch("srtctl.cli.do_sweep.wait_for_port", return_value=True) as port_ready,
            patch("srtctl.cli.do_sweep.start_srun_process", return_value=proc) as launch,
        ):
            if eval_only:
                assert orch._wait_for_eval_ready(threading.Event())
            assert orch._run_post_eval(threading.Event()) == 0
        return model_ready, port_ready, launch.call_args.kwargs

    @pytest.mark.parametrize(
        ("placement", "expected_node"), [("head", "node0"), ("first_decode", "node1"), ("last_decode", "node2")]
    )
    @pytest.mark.parametrize("eval_only", [True, False], ids=["eval-only", "post-benchmark"])
    @pytest.mark.parametrize("custom_command", [False, True], ids=["lm-eval", "custom-command"])
    def test_eval_runs_on_the_frontend_it_probes(self, placement, expected_node, eval_only, custom_command):
        """Local eval URLs reach the same placed frontend as the readiness probe."""
        from dataclasses import replace

        from srtctl.core.schema import PostEvalConfig

        orch = self._make_orchestrator()
        orch.config = replace(
            orch.config,
            frontend=replace(
                orch.config.frontend,
                enable_multiple_frontends=False,
                placement=PlacementConfig(node=placement),
            ),
            post_eval=PostEvalConfig(command=["bash", "/eval.sh", "{endpoint}"])
            if custom_command
            else PostEvalConfig(),
        )
        topology = orch._compute_frontend_topology()
        assert topology.frontend_nodes == [expected_node]
        assert topology.nginx_node is None

        model_ready, port_ready, launch = self._run_eval_with_endpoint_probes(orch, eval_only=eval_only)

        if eval_only:
            model_ready.assert_called_once()
            assert model_ready.call_args.kwargs["host"] == expected_node
            assert model_ready.call_args.kwargs["port"] == topology.public_port
            port_ready.assert_not_called()
        else:
            port_ready.assert_called_once_with(expected_node, topology.public_port, timeout=30)
            model_ready.assert_not_called()
        assert launch["nodelist"] == [expected_node]
        assert launch["step_name"] == "eval"
        assert launch["command"][2] == f"http://localhost:{topology.public_port}"
        assert launch["command"][1] == ("/eval.sh" if custom_command else "/srtctl-benchmarks/lm-eval/bench.sh")

    @pytest.mark.parametrize("image", [None, "/images/eval.sqsh"], ids=["model-container", "post-eval-image"])
    def test_eval_runs_in_the_post_eval_image(self, image):
        """post_eval.container_image replaces model.container for the eval step only."""
        from dataclasses import replace

        from srtctl.core.schema import PostEvalConfig

        orch = self._make_orchestrator()
        orch.config = replace(orch.config, post_eval=PostEvalConfig(container_image=image))

        _, _, launch = self._run_eval_with_endpoint_probes(orch, eval_only=True)

        assert launch["container_image"] == (image or str(orch.runtime.container_image))

    def test_eval_uses_the_frontend_heterogeneous_component(self):
        """A frontend on the decode side launches eval in the decode Slurm component."""
        from dataclasses import replace

        orch = self._make_orchestrator()
        orch.config = replace(
            orch.config,
            frontend=replace(
                orch.config.frontend,
                enable_multiple_frontends=False,
                placement=PlacementConfig(node="first_decode"),
            ),
        )
        orch.runtime = replace(
            orch.runtime,
            nodes=replace(
                orch.runtime.nodes,
                het=True,
                prefill_group=("node0",),
                decode_group=("node1", "node2"),
            ),
        )

        model_ready, _, launch = self._run_eval_with_endpoint_probes(orch, eval_only=True)

        assert model_ready.call_args.kwargs["host"] == "node1"
        assert launch["nodelist"] == ["node1"]
        assert launch["het_group"] == 1

    def test_eval_runs_on_the_direct_worker_public_endpoint(self):
        """Direct serving uses the aggregate worker's node even when the job head differs."""
        from dataclasses import replace

        from srtctl.backends import VLLMBackend
        from srtctl.core.schema import FrontendConfig, RoleConfig

        orch = self._make_orchestrator()
        orch.config = replace(
            orch.config,
            engine=VLLMBackend(),
            roles={"agg": RoleConfig(nodes=1, workers=1, gpus=8)},
            frontend=FrontendConfig(type="vllm", enable_multiple_frontends=False),
        )
        orch.runtime = replace(orch.runtime, nodes=replace(orch.runtime.nodes, worker=("node1",)))

        model_ready, _, launch = self._run_eval_with_endpoint_probes(orch, eval_only=True)

        assert model_ready.call_args.kwargs["host"] == "node1"
        assert launch["nodelist"] == ["node1"]
        assert launch["command"][2] == "http://localhost:8000"

    def test_env_var_passthrough(self):
        """Eval env vars are passed through to srun."""
        import os
        import threading
        from unittest.mock import MagicMock, patch

        orch = self._make_orchestrator()
        stop = threading.Event()

        mock_proc = MagicMock()
        mock_proc.poll.return_value = 0
        mock_proc.returncode = 0

        env_vars = {
            "EVAL_ONLY": "false",
            "RUN_EVAL": "true",
            "FRAMEWORK": "sglang",
            "PRECISION": "fp4",
            "MODEL": "test-model",
        }

        captured_kwargs = {}

        def capture_srun(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_proc

        with patch.dict(os.environ, env_vars, clear=False):
            with patch("srtctl.cli.do_sweep.wait_for_port", return_value=True):
                with patch("srtctl.cli.do_sweep.start_srun_process", side_effect=capture_srun):
                    orch._run_post_eval(stop)

        env_to_set = captured_kwargs["env_to_set"]
        assert env_to_set["RUN_EVAL"] == "true"
        assert env_to_set["FRAMEWORK"] == "sglang"
        assert env_to_set["PRECISION"] == "fp4"
        assert env_to_set["MODEL"] == "test-model"
        assert env_to_set["MODEL_NAME"] == "test-model"

    def test_eval_conc_from_env(self):
        """EVAL_CONC from env takes priority over benchmark concurrencies."""
        import os
        import threading
        from unittest.mock import MagicMock, patch

        orch = self._make_orchestrator()
        stop = threading.Event()

        mock_proc = MagicMock()
        mock_proc.poll.return_value = 0
        mock_proc.returncode = 0

        captured_kwargs = {}

        def capture_srun(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_proc

        with patch.dict(os.environ, {"EVAL_ONLY": "false", "EVAL_CONC": "64"}, clear=False):
            with patch("srtctl.cli.do_sweep.wait_for_port", return_value=True):
                with patch("srtctl.cli.do_sweep.start_srun_process", side_effect=capture_srun):
                    orch._run_post_eval(stop)

        assert captured_kwargs["env_to_set"]["EVAL_CONC"] == "64"

    def test_eval_conc_fallback_to_max_concurrency(self):
        """EVAL_CONC falls back to max of benchmark concurrencies."""
        import os
        import threading
        from unittest.mock import MagicMock, patch

        orch = self._make_orchestrator()
        stop = threading.Event()

        mock_proc = MagicMock()
        mock_proc.poll.return_value = 0
        mock_proc.returncode = 0

        captured_kwargs = {}

        def capture_srun(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_proc

        env = {"EVAL_ONLY": "false"}
        # Remove EVAL_CONC if present
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("EVAL_CONC", None)
            with patch("srtctl.cli.do_sweep.wait_for_port", return_value=True):
                with patch("srtctl.cli.do_sweep.start_srun_process", side_effect=capture_srun):
                    orch._run_post_eval(stop)

        # concurrencies="128x256x512", max is 512
        assert captured_kwargs["env_to_set"]["EVAL_CONC"] == "512"

    def test_stop_event_terminates_eval(self):
        """Stop event terminates the eval process."""
        import os
        import threading
        from unittest.mock import MagicMock, patch

        orch = self._make_orchestrator()
        stop = threading.Event()
        stop.set()

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None

        with patch.dict(os.environ, {"EVAL_ONLY": "false"}, clear=False):
            with patch("srtctl.cli.do_sweep.wait_for_port", return_value=True):
                with patch("srtctl.cli.do_sweep.start_srun_process", return_value=mock_proc):
                    result = orch._run_post_eval(stop)

        assert result == 1
        mock_proc.terminate.assert_called_once()


class TestSweepRunEvalIntegration:
    """Test eval-related branches in SweepOrchestrator.run()."""

    @staticmethod
    def _make_orchestrator():
        return TestRunPostEval._make_orchestrator()

    def test_run_eval_only_mode(self):
        """EVAL_ONLY=true skips benchmark and runs _run_post_eval."""
        import os
        from unittest.mock import MagicMock, patch

        orch = self._make_orchestrator()

        with patch.dict(os.environ, {"EVAL_ONLY": "true"}, clear=False):
            with patch.object(orch, "start_head_infrastructure") as mock_head:
                mock_head.return_value = MagicMock()
                with patch.object(orch, "start_all_workers", return_value={}):
                    with patch.object(orch, "start_frontend", return_value=[]):
                        with (
                            patch.object(orch, "_wait_for_eval_ready", return_value=True),
                            patch.object(orch, "_run_post_eval", return_value=0) as mock_eval,
                        ):
                            with patch.object(orch, "run_benchmark") as mock_bench:
                                with patch.object(orch, "run_postprocess"):
                                    with patch("srtctl.cli.do_sweep.StatusReporter") as mock_reporter_cls:
                                        mock_reporter_cls.from_config.return_value = MagicMock()
                                        exit_code = orch.run()

        mock_eval.assert_called_once()
        mock_bench.assert_not_called()
        assert exit_code == 0

    def test_run_with_post_benchmark_eval(self):
        """RUN_EVAL=true runs benchmark then _run_post_eval."""
        import os
        from unittest.mock import MagicMock, patch

        orch = self._make_orchestrator()

        with patch.dict(os.environ, {"EVAL_ONLY": "false", "RUN_EVAL": "true"}, clear=False):
            with patch.object(orch, "start_head_infrastructure") as mock_head:
                mock_head.return_value = MagicMock()
                with patch.object(orch, "start_all_workers", return_value={}):
                    with patch.object(orch, "start_frontend", return_value=[]):
                        with patch.object(orch, "run_benchmark", return_value=0) as mock_bench:
                            with patch.object(orch, "_run_post_eval", return_value=0) as mock_eval:
                                with patch.object(orch, "run_postprocess"):
                                    with patch("srtctl.cli.do_sweep.StatusReporter") as mock_reporter_cls:
                                        mock_reporter_cls.from_config.return_value = MagicMock()
                                        exit_code = orch.run()

        mock_bench.assert_called_once()
        mock_eval.assert_called_once()
        assert exit_code == 0

    def test_run_eval_only_failure(self):
        """EVAL_ONLY=true with eval failure returns non-zero exit code."""
        import os
        from unittest.mock import MagicMock, patch

        orch = self._make_orchestrator()

        with patch.dict(os.environ, {"EVAL_ONLY": "true"}, clear=False):
            with patch.object(orch, "start_head_infrastructure") as mock_head:
                mock_head.return_value = MagicMock()
                with patch.object(orch, "start_all_workers", return_value={}):
                    with patch.object(orch, "start_frontend", return_value=[]):
                        with (
                            patch.object(orch, "_wait_for_eval_ready", return_value=True),
                            patch.object(orch, "_run_post_eval", return_value=1),
                        ):
                            with patch.object(orch, "run_postprocess"):
                                with patch("srtctl.cli.do_sweep.StatusReporter") as mock_reporter_cls:
                                    mock_reporter_cls.from_config.return_value = MagicMock()
                                    exit_code = orch.run()

        assert exit_code == 1

    def test_run_post_benchmark_eval_failure_nonfatal(self):
        """RUN_EVAL=true with eval failure still returns benchmark exit code 0."""
        import os
        from unittest.mock import MagicMock, patch

        orch = self._make_orchestrator()

        with patch.dict(os.environ, {"EVAL_ONLY": "false", "RUN_EVAL": "true"}, clear=False):
            with patch.object(orch, "start_head_infrastructure") as mock_head:
                mock_head.return_value = MagicMock()
                with patch.object(orch, "start_all_workers", return_value={}):
                    with patch.object(orch, "start_frontend", return_value=[]):
                        with patch.object(orch, "run_benchmark", return_value=0):
                            with patch.object(orch, "_run_post_eval", return_value=1):
                                with patch.object(orch, "run_postprocess"):
                                    with patch("srtctl.cli.do_sweep.StatusReporter") as mock_reporter_cls:
                                        mock_reporter_cls.from_config.return_value = MagicMock()
                                        exit_code = orch.run()

        assert exit_code == 0

    def test_run_eval_skipped_when_benchmark_fails(self):
        """RUN_EVAL=true but benchmark fails: eval is skipped."""
        import os
        from unittest.mock import MagicMock, patch

        orch = self._make_orchestrator()

        with patch.dict(os.environ, {"EVAL_ONLY": "false", "RUN_EVAL": "true"}, clear=False):
            with patch.object(orch, "start_head_infrastructure") as mock_head:
                mock_head.return_value = MagicMock()
                with patch.object(orch, "start_all_workers", return_value={}):
                    with patch.object(orch, "start_frontend", return_value=[]):
                        with patch.object(orch, "run_benchmark", return_value=1):
                            with patch.object(orch, "_run_post_eval") as mock_eval:
                                with patch.object(orch, "run_postprocess"):
                                    with patch("srtctl.cli.do_sweep.StatusReporter") as mock_reporter_cls:
                                        mock_reporter_cls.from_config.return_value = MagicMock()
                                        exit_code = orch.run()

        mock_eval.assert_not_called()
        assert exit_code == 1
