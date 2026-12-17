# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage events the in-job coordinator writes to ``logs/events.jsonl``."""

import json
import signal
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml

from srtctl.cli import do_sweep
from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.core.event_log import EventLog
from srtctl.core.failure_log import FailureLog
from srtctl.core.processes import ManagedProcess, ProcessRegistry
from srtctl.core.runtime import Nodes, RuntimeContext
from srtctl.core.schema import BenchmarkConfig, ModelConfig, ResourceConfig, RoleConfig, SrtConfig
from srtctl.mock import MockOptions, run_mock_sweep

MOCK_RECIPE = {
    "schema": 2,
    "name": "runtime-events",
    "model": {"path": "hf:fake/mock-model", "container": "nvcr.io/fake:latest", "precision": "fp8"},
    "resources": {"gpu_type": "h100", "gpus_per_node": 8},
    "roles": {"agg": {"nodes": 1, "workers": 1}},
    "benchmark": {"type": "custom", "command": "echo fake-benchmark"},
}


def _mock_sweep(tmp_path: Path, recipe_fields: dict | None = None) -> tuple[int, Path]:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.dump({**MOCK_RECIPE, **(recipe_fields or {})}))
    output_dir = tmp_path / "outputs" / "4242"
    exit_code = run_mock_sweep(
        config_path=recipe,
        output_dir=output_dir,
        job_id="4242",
        options=MockOptions(child_duration_s=0.05, phase_pause_s=0.01),
    )
    return exit_code, output_dir / "logs"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _events(log_dir: Path) -> list[dict]:
    return _jsonl(log_dir / "events.jsonl")


def _stages(log_dir: Path) -> list[tuple[str, str, str | None]]:
    return [(event["stage"], event["phase"], event.get("outcome")) for event in _events(log_dir)]


def _finished(log_dir: Path, stage: str) -> dict:
    (finish,) = [e for e in _events(log_dir) if e["stage"] == stage and e["phase"] == "finished"]
    return finish


def _orchestrator(tmp_path: Path, benchmark: BenchmarkConfig | None = None, registry: ProcessRegistry | None = None):
    config = SrtConfig(
        name="runtime-events",
        model=ModelConfig(path="/models/test", container="test.sqsh", precision="fp8"),
        resources=ResourceConfig(gpu_type="gb200", gpus_per_node=4),
        roles={"prefill": RoleConfig(nodes=1), "decode": RoleConfig(nodes=1)},
        benchmark=benchmark or BenchmarkConfig(type="custom", command="echo load", concurrencies=[1]),
    )
    runtime = RuntimeContext(
        job_id="12345",
        run_name="test-run",
        nodes=Nodes(head="node0", bench="node0", infra="node0", worker=("node1", "node2")),
        head_node_ip="10.0.0.1",
        infra_node_ip="10.0.0.1",
        log_dir=tmp_path,
        model_path=Path("/models/test"),
        container_image=Path("/img.sqsh"),
        gpus_per_node=4,
        network_interface=None,
        container_mounts={},
        environment={},
    )
    failures = FailureLog(tmp_path, slurm_job_id="12345", restart_count=0)
    failures.registry = registry or ProcessRegistry("12345")
    return SweepOrchestrator(config=config, runtime=runtime, failures=failures, events=EventLog(failures))


def _failed_registry() -> ProcessRegistry:
    registry = ProcessRegistry("12345")
    registry.add_process(ManagedProcess(name="decode_0", popen=SimpleNamespace(pid=1, poll=lambda: 1), log_file=None))
    registry.record_failure("decode_0")
    return registry


def _run_benchmark(orch: SweepOrchestrator, *, healthy: bool = True, script_exit: int = 0, stop: bool = False) -> int:
    stop_event = threading.Event()
    if stop:
        stop_event.set()
    with (
        patch.object(orch, "_wait_for_service_ready", return_value=healthy),
        patch.object(orch, "_public_api_node", return_value="node0"),
        patch.object(orch, "start_tachometer", return_value=[]),
        patch.object(orch, "_run_benchmark_script", return_value=script_exit),
    ):
        return orch.run_benchmark(orch.failures.registry, stop_event)


def test_successful_run_emits_stages_in_order(tmp_path):
    exit_code, log_dir = _mock_sweep(tmp_path)

    assert exit_code == 0
    stages = _stages(log_dir)
    names = [stage for stage, _, _ in stages]
    assert names[0] == "head_infrastructure"
    assert names.index("workers") < names.index("frontend") < names.index("readiness")
    assert stages[-6:-2] == [
        ("readiness", "started", None),
        ("readiness", "finished", "success"),
        ("benchmark", "started", None),
        ("benchmark", "finished", "success"),
    ]
    assert all(outcome == "success" for _, phase, outcome in stages if phase == "finished")
    last = _events(log_dir)[-1]
    assert (last["stage"], last["phase"], last["exit_code"]) == ("cleanup", "finished", 0)


def test_preflight_services_and_model_only_when_they_have_work(tmp_path):
    bare, host_setup = tmp_path / "bare", tmp_path / "host_setup"
    bare.mkdir()
    host_setup.mkdir()
    no_before_workers_services = [{"name": "otel-collector", "type": "otel-collector", "enabled": False}]
    local_model = {**MOCK_RECIPE["model"], "path": str(tmp_path)}

    _, log_dir = _mock_sweep(bare, {"model": local_model, "services": no_before_workers_services})
    assert [stage for stage, phase, _ in _stages(log_dir) if phase == "started"] == [
        "head_infrastructure",
        "workers",
        "frontend",
        "services",
        "readiness",
        "benchmark",
        "cleanup",
    ]

    with patch.object(SweepOrchestrator, "_run_host_commands", return_value=[]):
        _, log_dir = _mock_sweep(host_setup, {"host_setup": {"commands": ["true"]}})
    stages = _stages(log_dir)
    assert stages[:2] == [("preflight", "started", None), ("preflight", "finished", "success")]
    assert [stage for stage, _, _ in stages].count("services") == 4
    assert ("model", "finished", "success") in stages


def test_raised_failure_finishes_its_stage_with_the_code(tmp_path):
    with patch.object(SweepOrchestrator, "_run_host_commands", return_value=["node0"]):
        exit_code, log_dir = _mock_sweep(tmp_path, {"host_setup": {"commands": ["true"]}})

    assert exit_code == 1
    events = _events(log_dir)
    (finish,) = [e for e in events if e["stage"] == "preflight" and e["phase"] == "finished"]
    assert (finish["outcome"], finish["code"]) == ("failed", "infra_service_failed")
    assert len(_jsonl(log_dir / "failures.jsonl")) == 1
    assert (events[-1]["stage"], events[-1]["outcome"], events[-1]["exit_code"]) == ("cleanup", "success", 1)


def test_required_telemetry_block_has_no_failed_stage(tmp_path):
    with patch.object(SweepOrchestrator, "power_telemetry_blocks_benchmark", return_value=True):
        exit_code, log_dir = _mock_sweep(tmp_path)

    assert exit_code == 1
    events = _events(log_dir)
    assert not [e for e in events if e.get("outcome") == "failed"]
    assert (events[-1]["stage"], events[-1]["exit_code"]) == ("cleanup", 1)
    assert [r["code"] for r in _jsonl(log_dir / "failures.jsonl")] == ["telemetry_required_failed"]


def test_finalizer_flip_leaves_cleanup_success(tmp_path):
    with patch.object(SweepOrchestrator, "finalize_power_telemetry", return_value=1):
        exit_code, log_dir = _mock_sweep(tmp_path)

    assert exit_code == 1
    last = _events(log_dir)[-1]
    assert (last["stage"], last["phase"], last["outcome"], last["exit_code"]) == ("cleanup", "finished", "success", 1)


def test_cleanup_exception_marks_cleanup_failed_without_code(tmp_path):
    with (
        patch.object(SweepOrchestrator, "run_postprocess", side_effect=RuntimeError("upload broke")),
        pytest.raises(RuntimeError, match="upload broke"),
    ):
        _mock_sweep(tmp_path)

    log_dir = tmp_path / "outputs" / "4242" / "logs"
    last = _events(log_dir)[-1]
    assert (last["stage"], last["phase"], last["outcome"], last["exit_code"]) == ("cleanup", "finished", "failed", 1)
    assert "code" not in last
    assert not (log_dir / "failures.jsonl").exists()


def test_sigterm_during_cleanup_reports_exit_code_1(tmp_path, restore_signal_handlers):
    with (
        patch.object(SweepOrchestrator, "run_postprocess", lambda self, *a, **kw: signal.raise_signal(signal.SIGTERM)),
        pytest.raises(SystemExit),
    ):
        _mock_sweep(tmp_path)

    last = _events(tmp_path / "outputs" / "4242" / "logs")[-1]
    assert (last["stage"], last["phase"], last["outcome"], last["exit_code"]) == ("cleanup", "finished", "failed", 1)


def test_readiness_timeout_finish_carries_the_code(tmp_path):
    assert _run_benchmark(_orchestrator(tmp_path), healthy=False) == 1

    finish = _finished(tmp_path, "readiness")
    assert (finish["outcome"], finish["code"]) == ("failed", "health_check_timeout")
    assert "benchmark" not in {e["stage"] for e in _events(tmp_path)}


def test_benchmark_failure_finish_carries_the_code(tmp_path):
    assert _run_benchmark(_orchestrator(tmp_path), script_exit=7) == 7

    assert _finished(tmp_path, "readiness")["outcome"] == "success"
    finish = _finished(tmp_path, "benchmark")
    assert (finish["outcome"], finish["code"], finish["error"]) == (
        "failed",
        "benchmark_failed",
        "Benchmark failed with exit code 7",
    )


def test_worker_death_mid_benchmark_copies_worker_failed(tmp_path):
    assert _run_benchmark(_orchestrator(tmp_path, registry=_failed_registry()), script_exit=1) == 1

    assert _finished(tmp_path, "benchmark")["code"] == "worker_failed"


@pytest.mark.parametrize(
    "get_runner",
    [
        patch("srtctl.benchmarks.get_runner", side_effect=ValueError("Unknown benchmark type: nope")),
        patch("srtctl.benchmarks.get_runner", return_value=MagicMock(**{"validate_config.return_value": ["a"]})),
    ],
    ids=["lookup", "validation"],
)
def test_runner_validation_error_fails_benchmark_with_recipe_invalid(tmp_path, get_runner):
    with get_runner:
        assert _run_benchmark(_orchestrator(tmp_path)) == 1

    finish = _finished(tmp_path, "benchmark")
    assert (finish["outcome"], finish["code"]) == ("failed", "recipe_invalid")


@pytest.mark.parametrize(("exit_code", "outcome"), [(0, "success"), (2, "failed")])
def test_terminal_service_run_is_a_benchmark_stage(tmp_path, exit_code, outcome):
    orch = _orchestrator(tmp_path, BenchmarkConfig(type="manual"))
    orch.terminal_processes["client"] = [SimpleNamespace(name="client", is_running=False, exit_code=exit_code)]

    assert _run_benchmark(orch) == exit_code

    assert _finished(tmp_path, "benchmark")["outcome"] == outcome


def test_worker_death_during_terminal_service_copies_worker_failed(tmp_path):
    orch = _orchestrator(tmp_path, BenchmarkConfig(type="manual"), registry=_failed_registry())
    orch.terminal_processes["client"] = [SimpleNamespace(name="client", is_running=True, exit_code=None)]

    assert _run_benchmark(orch) == 1

    finish = _finished(tmp_path, "benchmark")
    assert (finish["outcome"], finish["code"]) == ("failed", "worker_failed")


@pytest.mark.parametrize("serve_only", [True, False], ids=["serve_only", "manual"])
def test_serve_only_has_no_benchmark_stage(tmp_path, serve_only):
    orch = _orchestrator(tmp_path, BenchmarkConfig(type="manual"))
    orch.serve_only = serve_only

    assert _run_benchmark(orch, stop=True) == 0

    assert _stages(tmp_path) == [("readiness", "started", None), ("readiness", "finished", "success")]


def test_eval_only_runs_readiness_then_eval_without_nesting(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_ONLY", "true")

    exit_code, log_dir = _mock_sweep(tmp_path)

    assert exit_code == 0
    stages = _stages(log_dir)
    assert stages[-6:-2] == [
        ("readiness", "started", None),
        ("readiness", "finished", "success"),
        ("eval", "started", None),
        ("eval", "finished", "success"),
    ]
    assert "benchmark" not in {stage for stage, _, _ in stages}


def test_eval_only_eval_failure_finish_carries_the_code(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_ONLY", "true")

    with patch.object(SweepOrchestrator, "_run_post_eval", return_value=1):
        exit_code, log_dir = _mock_sweep(tmp_path)

    assert exit_code == 1
    assert _finished(log_dir, "readiness")["outcome"] == "success"
    finish = _finished(log_dir, "eval")
    assert (finish["outcome"], finish["code"]) == ("failed", "benchmark_failed")


def test_eval_only_readiness_failure_skips_eval(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_ONLY", "true")

    with patch.object(SweepOrchestrator, "_wait_for_service_ready", return_value=False):
        exit_code, log_dir = _mock_sweep(tmp_path)

    assert exit_code == 1
    finish = _finished(log_dir, "readiness")
    assert (finish["outcome"], finish["code"]) == ("failed", "health_check_timeout")
    assert "eval" not in {e["stage"] for e in _events(log_dir)}


def test_run_eval_failure_is_a_failed_eval_without_code(tmp_path, monkeypatch):
    monkeypatch.setenv("RUN_EVAL", "true")
    real_post_eval = SweepOrchestrator._run_post_eval

    def eval_server_down(self, stop_event):
        with patch("srtctl.cli.do_sweep.wait_for_port", return_value=False):
            return real_post_eval(self, stop_event)

    with patch.object(SweepOrchestrator, "_run_post_eval", eval_server_down):
        exit_code, log_dir = _mock_sweep(tmp_path)

    assert exit_code == 0
    finish = _finished(log_dir, "eval")
    assert finish["outcome"] == "failed"
    assert "code" not in finish
    assert _finished(log_dir, "benchmark")["outcome"] == "success"


def test_sigterm_during_readiness_fails_the_stage_and_still_writes_cleanup(tmp_path, restore_signal_handlers):
    with (
        patch.object(
            SweepOrchestrator,
            "_wait_for_service_ready",
            lambda self, stop, registry: signal.raise_signal(signal.SIGTERM),
        ),
        pytest.raises(SystemExit),
    ):
        _mock_sweep(tmp_path)

    log_dir = tmp_path / "outputs" / "4242" / "logs"
    finish = _finished(log_dir, "readiness")
    assert (finish["outcome"], finish["code"]) == ("failed", "terminated")
    last = _events(log_dir)[-1]
    assert (last["stage"], last["phase"]) == ("cleanup", "finished")
    assert last["exit_code"] == 1


def test_sigterm_during_run_eval_reports_exit_code_1(tmp_path, monkeypatch, restore_signal_handlers):
    monkeypatch.setenv("RUN_EVAL", "true")
    with (
        patch.object(SweepOrchestrator, "_run_post_eval", lambda self, stop: signal.raise_signal(signal.SIGTERM) or 0),
        pytest.raises(SystemExit),
    ):
        _mock_sweep(tmp_path)

    log_dir = tmp_path / "outputs" / "4242" / "logs"
    assert _finished(log_dir, "eval")["outcome"] == "failed"
    last = _events(log_dir)[-1]
    assert (last["stage"], last["phase"]) == ("cleanup", "finished")
    assert last["exit_code"] == 1


def test_main_rotates_events_before_the_attempt(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "events.jsonl").write_text("previous attempt\n")
    monkeypatch.setenv("SLURM_JOB_ID", "777")
    monkeypatch.setenv("SRTCTL_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["do_sweep", str(tmp_path / "missing.yaml")])

    with patch.object(do_sweep, "setup_logging"), pytest.raises(SystemExit):
        do_sweep.main()

    assert (log_dir / "events.1.jsonl").read_text() == "previous attempt\n"
