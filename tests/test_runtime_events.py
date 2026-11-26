# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage events the in-job coordinator writes to ``logs/events.jsonl``."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from srtctl.cli import do_sweep
from srtctl.cli.do_sweep import SweepOrchestrator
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


def test_successful_run_emits_stages_in_order(tmp_path):
    exit_code, log_dir = _mock_sweep(tmp_path)

    assert exit_code == 0
    stages = _stages(log_dir)
    names = [stage for stage, _, _ in stages]
    assert names[0] == "head_infrastructure"
    assert names.index("workers") < names.index("frontend") < names.index("cleanup")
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
    assert (last["stage"], last["phase"], last["outcome"], last["exit_code"]) == ("cleanup", "finished", "failed", 0)
    assert "code" not in last
    assert not (log_dir / "failures.jsonl").exists()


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
