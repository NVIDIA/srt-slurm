# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for `srtctl.mock.run_mock_sweep`.

The mock runs the full SweepOrchestrator path with external surfaces
(srun, port waits, model health checks, status HTTP) swapped for local
fakes. These tests assert that the real orchestrator code runs to completion
and produces the expected artifact set that external harnesses observe.
"""

from __future__ import annotations

import json
import logging
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.mock import MockOptions, run_mock_sweep

MINIMAL_CONFIG = {
    "schema": 2,
    "name": "mock-smoke",
    "model": {
        "path": "hf:fake/mock-model",
        "container": "nvcr.io/fake:latest",
        "precision": "fp8",
    },
    "resources": {"gpu_type": "h100", "gpus_per_node": 8},
    "roles": {"agg": {"nodes": 1, "workers": 1}},
    "benchmark": {"type": "custom", "command": "echo fake-benchmark"},
}

TRTLLM_AGGREGATE_CONFIG = {
    "schema": 2,
    "name": "mock-trtllm-aggregate-sa-bench",
    "model": {
        "path": "hf:fake/mock-model",
        "container": "nvcr.io/fake:latest",
        "precision": "fp8",
    },
    "resources": {"gpu_type": "gb300", "gpus_per_node": 4},
    "frontend": {
        "type": "trtllm_serve",
        "enable_multiple_frontends": False,
    },
    "engine": "trtllm",
    "roles": {
        "agg": {
            "nodes": 2,
            "workers": 1,
            "gpus": 8,
            "args": {
                "tensor_parallel_size": 8,
                "moe_expert_parallel_size": 8,
                "pipeline_parallel_size": 1,
            },
        },
    },
    "benchmark": {
        "type": "sa-bench",
        "dataset_name": "random",
        "isl": 128,
        "osl": 32,
        "concurrencies": [1],
        "req_rate": "inf",
        "random_range_ratio": 0.8,
        "num_prompts_mult": 5,
        "num_warmup_mult": 1,
    },
}


def _write_config(tmp_path: Path) -> Path:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.dump(MINIMAL_CONFIG))
    return cfg


@pytest.mark.parametrize(
    ("load_balancer", "worker_count", "last_replica_ready"),
    [("client", 4, True), ("client", 4, False), ("client", 1, True), ("nginx", 4, True)],
)
def test_frontend_load_balancing_and_benchmark_targets(
    tmp_path: Path, load_balancer: str, worker_count: int, last_replica_ready: bool
) -> None:
    config = deepcopy(MINIMAL_CONFIG)
    config["roles"]["agg"] = {"nodes": worker_count, "workers": worker_count}
    config["frontend"] = {"load_balancer": load_balancer, "num_additional_frontends": 1}
    config["health_check"] = {"max_attempts": 3, "interval_seconds": 2}
    if load_balancer == "client":
        config["benchmark"]["env"] = {
            "AIPERF_SERVER_URL": "$SRT_FRONTEND_URLS",
            "BRACED_ALIAS": "${SRT_FRONTEND_URLS}",
            "LITERAL": "$OTHER_VARIABLE",
        }
    config_path = tmp_path / "recipe.yaml"
    config_path.write_text(yaml.safe_dump(config))

    launches = []
    probes = []
    wait_for_service_ready = SweepOrchestrator._wait_for_service_ready

    def probe(*, host, port, timeout, **kwargs):
        probes.append((host, port, timeout))
        return host != "node2" or last_replica_ready

    def check_readiness(orchestrator, stop_event, registry=None):
        with (
            patch("srtctl.cli.mixins.benchmark_stage.wait_for_model", side_effect=probe),
            patch("srtctl.cli.mixins.benchmark_stage.time") as clock,
        ):
            # The first readiness probe uses up the shared time budget.
            clock.monotonic.side_effect = [0.0, 6.01, 6.02]
            return wait_for_service_ready(orchestrator, stop_event, registry)

    nodes = tuple(f"node{i}" for i in range(worker_count))
    ips = {node: f"10.0.0.{i + 1}" for i, node in enumerate(nodes)}
    output_dir = tmp_path / "output"
    with patch.object(SweepOrchestrator, "_wait_for_service_ready", check_readiness):
        exit_code = run_mock_sweep(
            config_path=config_path,
            output_dir=output_dir,
            job_id="42042",
            options=MockOptions(
                child_duration_s=0,
                phase_pause_s=0,
                nodelist=nodes,
                hostname_ips=ips,
                on_srun=launches.append,
            ),
        )

    use_nginx = load_balancer == "nginx"
    router_nodes = ["node1", "node2"] if worker_count > 1 else ["node0"]
    api_nodes = ["node0"] if use_nginx else router_nodes
    frontend_port = 8180 if use_nginx else 8000
    frontend_calls = [call for call in launches if call.get("step_name", "").startswith("frontend_")]
    assert [call["nodelist"][0] for call in frontend_calls] == router_nodes
    assert all(f"--http-port={frontend_port}" in call["command"] for call in frontend_calls)
    assert any(call.get("step_name") == "nginx" for call in launches) is use_nginx
    assert (output_dir / "logs" / "nginx.conf").exists() is use_nginx
    assert probes == [(node, 8000, 6.0 if i == 0 else 2.0) for i, node in enumerate(api_nodes)]

    benchmark_calls = [call for call in launches if call.get("step_name") == "benchmark"]
    if not last_replica_ready:
        assert exit_code == 1
        assert not benchmark_calls
        assert not (output_dir / "logs" / "server_ready.json").exists()
        return

    assert exit_code == 0
    (benchmark_call,) = benchmark_calls
    env = benchmark_call["env_to_set"]
    assert env["SRT_FRONTEND_HOST"] == ips[api_nodes[0]]
    assert env["SRT_FRONTEND_PORT"] == "8000"
    if use_nginx:
        assert "SRT_FRONTEND_URLS" not in env
    else:
        urls = ",".join(f"http://{ips[node]}:8000" for node in api_nodes)
        assert env["SRT_FRONTEND_URLS"] == env["AIPERF_SERVER_URL"] == env["BRACED_ALIAS"] == urls
        assert env["LITERAL"] == "$OTHER_VARIABLE"


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize(
    ("cluster_budget", "recipe_budget", "expected"),
    [(None, None, 1800.0), (540, None, 5400.0), (540, 90, 900.0)],
)
def test_container_reuse_reaches_every_containerized_stage(
    tmp_path: Path, monkeypatch, reuse: bool, cluster_budget, recipe_budget, expected
) -> None:
    cluster = tmp_path / "srtslurm.yaml"
    if cluster_budget is not None:
        cluster.write_text(
            yaml.safe_dump({"default_health_check": {"max_attempts": cluster_budget, "interval_seconds": 10}})
        )
    monkeypatch.setenv("SRTSLURM_CONFIG", str(cluster))
    config = deepcopy(MINIMAL_CONFIG)
    if recipe_budget is not None:
        config["health_check"] = {"max_attempts": recipe_budget, "interval_seconds": 10}
    if reuse:
        config["reuse_container"] = True
    config["dynamo"] = {"install": False}
    config["observability"] = {"tachometer": {"enabled": False}}
    config["services"] = [{"name": "donor", "command": ["sleep", "600"], "start": "before_workers"}]
    path = tmp_path / "container-reuse.yaml"
    path.write_text(yaml.safe_dump(config))
    launches = []

    assert (
        run_mock_sweep(
            config_path=path,
            output_dir=tmp_path / "output",
            job_id="42042",
            options=MockOptions(child_duration_s=0, phase_pause_s=0, on_srun=launches.append),
        )
        == 0
    )

    containerized = [call for call in launches if call.get("container_image")]
    assert containerized
    assert all(call.get("reuse_container", False) is reuse for call in containerized)
    assert all(call.get("container_prepare_timeout_seconds") == expected for call in containerized)
    assert any(call.get("step_name", "").startswith("agg_") for call in containerized)
    assert any(call.get("step_name") == "service_donor" for call in containerized)
    assert any("frontend" in str(call.get("output", "")) for call in containerized)
    assert any(str(call.get("output", "")).endswith("benchmark.out") for call in containerized)


@pytest.mark.parametrize("engine", ["sglang", "trtllm"])
@pytest.mark.parametrize("install", [False, True])
def test_container_connections_and_preparation_follow_each_worker_role(
    tmp_path: Path, monkeypatch, caplog, engine, install
) -> None:
    from srtctl.core.slurm import resolve_container_name

    monkeypatch.setenv("SRTSLURM_CONFIG", str(tmp_path / "absent-srtslurm.yaml"))
    caplog.set_level(logging.INFO)
    config = deepcopy(MINIMAL_CONFIG)
    config.update(
        engine=engine,
        frontend={"type": "dynamo"},
        dynamo={"install": install},
        reuse_container=True,
        roles={
            "prefill": {
                "nodes": 2,
                "workers": 1,
                "container": "nvcr.io/fake:prefill",
                "srun_options": {"container-name": "prefill-custom"},
            },
            "decode": {"nodes": 2, "workers": 1, "container": "nvcr.io/fake:decode"},
        },
        observability={"tachometer": {"enabled": False}},
    )
    path = tmp_path / "container-roles.yaml"
    path.write_text(yaml.safe_dump(config))
    launches = []
    assert (
        run_mock_sweep(
            config_path=path,
            output_dir=tmp_path / "output",
            job_id="42042",
            options=MockOptions(
                child_duration_s=0,
                phase_pause_s=0,
                nodelist=("node-01", "node-02", "node-03", "node-04"),
                on_srun=launches.append,
            ),
        )
        == 0
    )

    for role in ("prefill", "decode"):
        workers = [call for call in launches if call.get("step_name", "").startswith(f"{role}_")]
        assert workers
        nodes = {node for call in workers for node in call["nodelist"]}
        assert len(nodes) == 2
        for call in workers:
            assert set(call["container_prepare_nodes"]) == nodes
            assert call["container_image"] == f"nvcr.io/fake:{role}"
            assert call["srun_export_env"] == ({"ENROOT_REMAP_ROOT": "yes"} if install else None)
            resolved = resolve_container_name(
                call["container_image"],
                reuse_container=True,
                srun_options=call["srun_options"],
                srun_export_env=call["srun_export_env"],
                job_id="42042",
            )
            assert f"--container-image={call['container_image']} --container-name={resolved.name}" in caplog.text


@pytest.mark.parametrize("critical", [True, False])
def test_mock_worker_restart_preserves_role_launch_settings_and_records_exhaustion(
    tmp_path: Path, critical: bool
) -> None:
    config = deepcopy(MINIMAL_CONFIG)
    config["engine"] = "sglang"
    config["roles"]["agg"].update(
        critical=critical,
        env={"ROLE_SETTING": "kept"},
        srun_options={"mem": "4G"},
        restart={"policy": "on-failure", "max_restarts": 1, "backoff_seconds": 0},
    )
    config_path = tmp_path / "restart.yaml"
    config_path.write_text(yaml.safe_dump(config))
    output_dir = tmp_path / "outputs" / "42042"
    launches = []

    def kill_and_reconcile(self, registry, stop_event, reporter, supervisor=None):
        reconcile = monitor.call_args.kwargs["reconcile"]
        original = registry.get_process("agg_0_mock-node-01")
        assert original is not None and original.supervised
        original.popen.kill()
        reconcile()
        assert not registry.check_failures()
        reconcile()
        replacement = registry.get_process("agg_0_mock-node-01_r1")
        assert replacement is not None and replacement.supervised
        assert replacement.critical is critical
        assert registry.get_process(original.name) is None

        worker_launches = [launch for launch in launches if launch.get("step_name", "").startswith("agg_")]
        assert len(worker_launches) == 2
        first, second = worker_launches
        for key in (
            "command",
            "nodelist",
            "env_to_set",
            "srun_options",
            "output",
            "container_image",
            "container_mounts",
        ):
            assert second[key] == first[key]
        assert second["env_to_set"]["ROLE_SETTING"] == "kept"
        assert second["srun_options"]["mem"] == "4G"

        replacement.popen.kill()
        reconcile()
        assert not replacement.supervised
        assert registry.check_failures() is critical
        return int(critical)

    with (
        patch("srtctl.cli.do_sweep.start_process_monitor") as monitor,
        patch.object(SweepOrchestrator, "run_benchmark", kill_and_reconcile),
    ):
        exit_code = run_mock_sweep(
            config_path=config_path,
            output_dir=output_dir,
            job_id="42042",
            options=MockOptions(child_duration_s=600, phase_pause_s=0, on_srun=launches.append),
        )

    assert exit_code == int(critical)
    restarts = json.loads((output_dir / "logs" / "worker_restarts.json").read_text())
    assert restarts["total_restarts"] == 1
    assert [event["outcome"] for event in restarts["events"]] == ["relaunched", "exhausted"]
    lockfile = yaml.safe_load((output_dir / "recipe.lock.yaml").read_text())
    assert lockfile["lock"]["worker_restarts"] == restarts


@pytest.mark.parametrize("critical", [True, False])
@pytest.mark.parametrize("fail_rank", [0, 1])
def test_mock_failed_relaunch_after_a_clean_exit_tracks_and_stops_partial_workers(
    tmp_path: Path, critical: bool, fail_rank: int
) -> None:
    config = deepcopy(MINIMAL_CONFIG)
    config["engine"] = "sglang"
    config["roles"]["agg"].update(
        nodes=2,
        gpus=16,
        critical=critical,
        restart={"policy": "always", "max_restarts": 1, "backoff_seconds": 0},
    )
    config_path = tmp_path / "restart.yaml"
    config_path.write_text(yaml.safe_dump(config))
    output_dir = tmp_path / "outputs" / "42042"

    def fail_and_reconcile(self, registry, stop_event, reporter, supervisor=None):
        reconcile = monitor.call_args.kwargs["reconcile"]
        for node in ("mock-node-01", "mock-node-02"):
            original = registry.get_process(f"agg_0_{node}")
            assert original is not None and original.supervised
            original.popen._finalize()
            assert original.exit_code == 0
        reconcile()
        assert not registry.check_failures()
        start_worker = self.start_worker

        def failing_start(process, processes, *, attempt=0):
            if process.node_rank == fail_rank:
                if fail_rank:
                    assert registry.get_process("agg_0_mock-node-01_r1") is not None
                raise RuntimeError("srun launch failed")
            return start_worker(process, processes, attempt=attempt)

        with patch.object(self, "start_worker", failing_start):
            reconcile()
        partial = registry.get_process("agg_0_mock-node-01_r1")
        if fail_rank:
            assert partial is not None and not partial.is_running
        else:
            assert partial is None
        assert registry.check_failures() is critical
        return int(critical)

    with (
        patch("srtctl.cli.do_sweep.start_process_monitor") as monitor,
        patch.object(SweepOrchestrator, "run_benchmark", fail_and_reconcile),
    ):
        assert run_mock_sweep(
            config_path=config_path,
            output_dir=output_dir,
            job_id="42042",
            options=MockOptions(nodelist=("mock-node-01", "mock-node-02"), child_duration_s=600, phase_pause_s=0),
        ) == int(critical)
    restarts = json.loads((output_dir / "logs" / "worker_restarts.json").read_text())
    assert restarts["events"][-1]["outcome"] == "launch_failed"
    lockfile = yaml.safe_load((output_dir / "recipe.lock.yaml").read_text())
    assert lockfile["lock"]["worker_restarts"] == restarts


@pytest.mark.parametrize("frontend_type", ["sglang", "vllm", "trtllm_serve"])
def test_mock_direct_replacement_becomes_ready_on_its_public_port(tmp_path: Path, frontend_type: str) -> None:
    config = deepcopy(MINIMAL_CONFIG)
    config["engine"] = "trtllm" if frontend_type == "trtllm_serve" else frontend_type
    config["frontend"] = {"type": frontend_type, "enable_multiple_frontends": False}
    config["roles"]["agg"]["restart"] = {"policy": "on-failure", "backoff_seconds": 0}
    config_path = tmp_path / "restart.yaml"
    config_path.write_text(yaml.safe_dump(config))
    output_dir = tmp_path / "outputs" / "42042"

    def restart_and_probe(self, registry, stop_event, reporter, supervisor=None):
        reconcile = monitor.call_args.kwargs["reconcile"]
        reconcile.__self__.probe_interval = 0
        original = registry.get_process("agg_0_mock-node-01")
        assert original is not None
        original.popen.kill()
        reconcile()
        reconcile()
        reconcile()
        probe.assert_called_once_with("127.0.0.1", self.runtime.frontend_port, "/health", 200, request_timeout=2.0)
        assert self.backend_processes[0].http_port != self.runtime.frontend_port
        assert not registry.check_failures()
        return 0

    with (
        patch("srtctl.cli.do_sweep.start_process_monitor") as monitor,
        patch("srtctl.core.supervisor.probe_http", return_value=True) as probe,
        patch.object(SweepOrchestrator, "run_benchmark", restart_and_probe),
    ):
        assert (
            run_mock_sweep(
                config_path=config_path,
                output_dir=output_dir,
                job_id="42042",
                options=MockOptions(child_duration_s=600, phase_pause_s=0),
            )
            == 0
        )
    restarts = json.loads((output_dir / "logs" / "worker_restarts.json").read_text())
    assert restarts["events"][-1]["outcome"] == "ready"


def test_mock_weight_cache_daemons_survive_an_engine_relaunch(tmp_path: Path) -> None:
    recipe = Path(__file__).resolve().parent.parent / "examples/features/sglang-weight-cache.yaml"
    config = yaml.safe_load(recipe.read_text())
    config["model"].update(path="hf:fake/mock-model", container="nvcr.io/fake:latest")
    config_path = tmp_path / "weight-cache.yaml"
    config_path.write_text(yaml.safe_dump(config))
    output_dir = tmp_path / "outputs" / "42042"
    launches = []

    def restart_engine(self, registry, stop_event, reporter, supervisor=None):
        reconcile = monitor.call_args.kwargs["reconcile"]
        supervisor = reconcile.__self__
        clock = [0.0]
        supervisor._clock = lambda: clock[0]
        supervisor.probe_interval = 0
        daemon_names = [f"service_weight-cache_agg_{i}_mock-node-01" for i in range(2)]
        daemons = [registry.get_process(name) for name in daemon_names]
        assert all(proc is not None and proc.is_running and proc.critical for proc in daemons)
        daemon_launches = [call for call in launches if call.get("step_name", "").startswith("service_weight-cache_")]
        workers = [call for call in launches if call.get("step_name", "").startswith("agg_")]
        assert len(daemon_launches) == len(workers) == 2
        for daemon, worker in zip(daemon_launches, workers, strict=True):
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE",
                "SGLANG_WEIGHT_CACHE_READY_TEMPLATE",
            ):
                assert daemon["env_to_set"][key] == worker["env_to_set"][key]
            assert "{device_uuid}" in daemon["env_to_set"]["SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE"]
            assert worker["command"][-2:] == ["--weight-cache-mode", "client"]

        original = registry.get_process("agg_0_mock-node-01")
        untouched = registry.get_process("agg_1_mock-node-01")
        assert original is not None and untouched is not None
        original.popen.kill()
        reconcile()
        clock[0] = 5.0
        reconcile()
        reconcile()

        replacement = registry.get_process("agg_0_mock-node-01_r1")
        assert replacement is not None and replacement.is_running and replacement.supervised
        assert registry.get_process(untouched.name) is untouched and untouched.is_running
        for name, daemon in zip(daemon_names, daemons, strict=True):
            assert registry.get_process(name) is daemon and daemon.is_running
        assert len([call for call in launches if call.get("step_name", "").startswith("service_weight-cache_")]) == 2
        for key in ("nodelist", "env_to_set", "container_mounts", "command", "output"):
            assert launches[-1][key] == workers[0][key]
        probe.assert_called_once_with(
            "127.0.0.1", self.backend_processes[0].http_port, "/health", 200, request_timeout=2.0
        )
        assert not registry.check_failures()
        return 0

    with (
        patch("srtctl.cli.do_sweep.start_process_monitor") as monitor,
        patch("srtctl.core.supervisor.probe_http", return_value=True) as probe,
        patch.object(SweepOrchestrator, "run_benchmark", restart_engine),
    ):
        assert (
            run_mock_sweep(
                config_path=config_path,
                output_dir=output_dir,
                job_id="42042",
                options=MockOptions(child_duration_s=600, phase_pause_s=0, on_srun=launches.append),
            )
            == 0
        )
    restarts = json.loads((output_dir / "logs" / "worker_restarts.json").read_text())
    assert restarts["events"][-1]["outcome"] == "ready"
    lockfile = yaml.safe_load((output_dir / "recipe.lock.yaml").read_text())
    assert lockfile["lock"]["worker_restarts"] == restarts


def test_run_mock_sweep_produces_expected_artifacts(tmp_path: Path) -> None:
    cfg = _write_config(tmp_path)
    output_dir = tmp_path / "outputs" / "42042"

    exit_code = run_mock_sweep(
        config_path=cfg,
        output_dir=output_dir,
        job_id="42042",
        options=MockOptions(child_duration_s=0.15, phase_pause_s=0.05),
    )

    assert exit_code == 0
    # Core artifacts the mock promises.
    assert (output_dir / "status.json").is_file()
    assert (output_dir / "status_events.jsonl").is_file()
    assert (output_dir / "result.json").is_file()
    assert (output_dir / "recipe.lock.yaml").is_file(), "lockfile written by real postprocess stage"
    # Per-component logs emitted by the real orchestrator, via fake srun.
    assert (output_dir / "logs" / "service_etcd.out").is_file(), "etcd is a service now"
    assert not (output_dir / "logs" / "service_nats.out").exists(), "tcp request plane: no NATS service runs"
    assert any((output_dir / "logs").glob("*_agg_w0.out")), "worker log written"
    assert any((output_dir / "logs").glob("*_frontend_*.out")), "frontend log written"
    assert (output_dir / "logs" / "benchmark.out").is_file()


@pytest.mark.parametrize("benchmark_exit_code", [0, 7])
def test_mock_sweep_postprocesses_and_propagates_exit_code(tmp_path: Path, benchmark_exit_code: int) -> None:
    cfg = _write_config(tmp_path)
    output_dir = tmp_path / "outputs" / "42046"

    # Inject the benchmark outcome while exercising the real cleanup/postprocess path.
    with patch.object(SweepOrchestrator, "run_benchmark", return_value=benchmark_exit_code):
        exit_code = run_mock_sweep(
            config_path=cfg,
            output_dir=output_dir,
            job_id="42046",
            options=MockOptions(child_duration_s=0.05, phase_pause_s=0.01),
        )

    assert exit_code == benchmark_exit_code
    assert (output_dir / "recipe.lock.yaml").is_file(), "post-processing still runs"
    # Guard against reintroducing dashboard artifacts into automatic post-processing.
    assert not list((output_dir / "logs").glob("perf_dashboard*"))


def test_mock_sweep_writes_failure_file_on_benchmark_failure(tmp_path: Path) -> None:
    cfg = _write_config(tmp_path)
    output_dir = tmp_path / "outputs" / "42047"

    with patch.object(SweepOrchestrator, "_run_benchmark_script", return_value=7):
        exit_code = run_mock_sweep(
            config_path=cfg,
            output_dir=output_dir,
            job_id="42047",
            options=MockOptions(child_duration_s=0.05, phase_pause_s=0.01),
        )

    assert exit_code == 7
    first = json.loads((output_dir / "logs" / "failures.jsonl").read_text().splitlines()[0])
    assert first["code"] == "benchmark_failed"


def test_run_mock_sweep_drives_full_status_timeline(tmp_path: Path) -> None:
    cfg = _write_config(tmp_path)
    output_dir = tmp_path / "outputs" / "42043"

    exit_code = run_mock_sweep(
        config_path=cfg,
        output_dir=output_dir,
        job_id="42043",
        options=MockOptions(child_duration_s=0.1, phase_pause_s=0.05),
    )
    assert exit_code == 0

    events_path = output_dir / "status_events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]

    # Walk through every orchestrator phase we expect.
    stages = [event.get("stage") for event in events]
    assert "starting" in stages
    assert "head_infrastructure" in stages
    assert "workers" in stages
    assert "frontend" in stages
    assert "benchmark" in stages
    assert "cleanup" in stages

    terminal = events[-1]
    assert terminal["status"] in ("completed", "failed")
    assert terminal["status"] == "completed"


def test_run_mock_sweep_result_json_is_parseable_with_fake_metrics(tmp_path: Path) -> None:
    cfg = _write_config(tmp_path)
    output_dir = tmp_path / "outputs" / "42044"

    run_mock_sweep(
        config_path=cfg,
        output_dir=output_dir,
        job_id="42044",
        options=MockOptions(child_duration_s=0.05, phase_pause_s=0.01),
    )

    result = json.loads((output_dir / "result.json").read_text())
    assert result["job_id"] == "42044"
    assert result["status"] == "completed"
    assert result["exit_code"] == 0
    # Deterministic-ish fake metrics derived from job_id; just confirm shape.
    assert isinstance(result["final_loss"], float)
    assert 0.0 < result["final_loss"] < 1.0
    assert isinstance(result["score"], float)
    assert 0.0 < result["score"] < 1.0
    assert isinstance(result["param_count"], int)


def test_trtllm_aggregate_runs_complete_sa_bench_lifecycle_without_router(tmp_path: Path) -> None:
    config_path = tmp_path / "trtllm-aggregate.yaml"
    config_path.write_text(yaml.safe_dump(TRTLLM_AGGREGATE_CONFIG))
    output_dir = tmp_path / "outputs" / "42045"

    exit_code = run_mock_sweep(
        config_path=config_path,
        output_dir=output_dir,
        job_id="42045",
        options=MockOptions(
            child_duration_s=0.05,
            phase_pause_s=0.01,
            nodelist=("mock-node-01", "mock-node-02"),
        ),
    )

    assert exit_code == 0
    result = json.loads((output_dir / "result.json").read_text())
    assert result["status"] == "completed"
    assert any((output_dir / "logs").glob("*_agg_w0.out"))
    assert (output_dir / "logs" / "benchmark.out").is_file()
    assert not (output_dir / "logs" / "service_etcd.out").exists()
    assert not (output_dir / "logs" / "service_nats.out").exists()
    assert not (output_dir / "logs" / "ser.yaml").exists()
    assert not any((output_dir / "logs").glob("*_frontend_*.out"))


def _pci_bus_power_config(*, required: bool) -> dict:
    """Two 2-GPU workers on an 8-GPU node: the plan depends on how the exporter numbers GPUs."""
    config = deepcopy(MINIMAL_CONFIG)
    config["name"] = "mock-gpu-index-order"
    config["roles"] = {"agg": {"nodes": 1, "workers": 2, "gpus": 2}}
    config["benchmark"] = {"type": "custom", "command": "echo fake-benchmark", "concurrencies": [1]}
    config["telemetry"] = {
        "enabled": True,
        "required": required,
        "startup_timeout_seconds": 0.5,
        "request_timeout_seconds": 0.1,
        "dcgm_exporter": {
            "container_image": "docker://rocm/device-metrics-exporter:v1.5.2",
            "command": "/home/amd/tools/entrypoint.sh",
            "port": 5000,
            "kind": "custom",
            "gpu_labels": {"index": "gpu_id", "identity": "serial_number", "index_order": "pci_bus"},
            "gpu_metrics": {"power": {"metric": "gpu_power_usage", "scope": "amd"}},
        },
    }
    return config


def _run_pci_bus_sweep(tmp_path: Path, *, required: bool, probe) -> tuple[int, Path, list[dict]]:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(_pci_bus_power_config(required=required)))
    output_dir = tmp_path / "outputs" / "42050"
    launches: list[dict] = []
    exit_code = run_mock_sweep(
        config_path=cfg,
        output_dir=output_dir,
        job_id="42050",
        options=MockOptions(
            child_duration_s=0.05, phase_pause_s=0.01, on_srun=launches.append, gpu_index_order_probe=probe
        ),
    )
    return exit_code, output_dir / "logs", launches


def _launched_from(launches: list[dict], module: str) -> list[dict]:
    return [launch for launch in launches if launch["launched_from"] == f"srtctl.cli.mixins.{module}"]


def test_mock_sweep_required_gpu_index_order_failure_stops_before_any_server(tmp_path: Path) -> None:
    exit_code, log_dir, launches = _run_pci_bus_sweep(tmp_path, required=True, probe=lambda node: ("[]\n", 0))

    assert exit_code == 1
    first = json.loads((log_dir / "failures.jsonl").read_text().splitlines()[0])
    assert first["code"] == "telemetry_required_failed"
    assert first["error"] == "gpu_index_order: mock-node-01: no KFD GPU nodes reported"
    assert first["cause"]["producer"] == "gpu_index_order"
    probes = _launched_from(launches, "telemetry_stage")
    assert [launch["step_name"] for launch in probes] == ["power_gpu_index_order_mock-node-01"]
    assert _launched_from(launches, "worker_stage") == []
    assert not (log_dir / "power").exists()


def test_mock_sweep_best_effort_gpu_index_order_failure_still_samples_but_cannot_publish(tmp_path: Path) -> None:
    exit_code, log_dir, launches = _run_pci_bus_sweep(tmp_path, required=False, probe=lambda node: ("", 1))

    assert exit_code == 0
    assert _launched_from(launches, "worker_stage"), "workers start after a best-effort probe failure"
    exporters = [launch for launch in _launched_from(launches, "telemetry_stage") if not launch.get("step_name")]
    assert [launch["container_image"] for launch in exporters] == ["docker://rocm/device-metrics-exporter:v1.5.2"]
    manifest = json.loads((log_dir / "power" / "manifest.json").read_text())
    assert manifest["gpu_index_order"] == {
        "order": "pci_bus",
        "nodes": {},
        "errors": {"mock-node-01": "GPU index order probe exited 1"},
    }
    assert "gpu_index_order_unknown" in manifest["reason_codes"]
    assert manifest["publication_valid"] is False


def test_mock_sweep_signal_during_the_gpu_index_order_probe_leaves_no_power_dir(tmp_path: Path) -> None:
    """The signal handler cleans up and exits; the probe runs before any power session exists."""

    def interrupted(node: str) -> tuple[str, int]:
        raise SystemExit(1)

    with pytest.raises(SystemExit):
        _run_pci_bus_sweep(tmp_path, required=True, probe=interrupted)

    log_dir = tmp_path / "outputs" / "42050" / "logs"
    assert not (log_dir / "power").exists()
    assert not any(log_dir.glob("*_agg_w*.out")), "no worker started"
