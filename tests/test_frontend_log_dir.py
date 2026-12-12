# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""frontend.log_dir: the Dynamo frontend logs to node-local disk and the log is copied back at teardown."""

from __future__ import annotations

import subprocess
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.core.runtime import Nodes, RuntimeContext
from srtctl.core.schema import ResourceConfig, RoleConfig, SrtConfig
from srtctl.mock import MockOptions, run_mock_sweep

JOB_ID = "42042"
RECIPE = {
    "schema": 2,
    "name": "frontend-log-dir",
    "model": {"path": "hf:fake/mock-model", "container": "nvcr.io/fake:latest", "precision": "fp8"},
    "resources": {"gpu_type": "h100", "gpus_per_node": 8},
    "roles": {"agg": {"nodes": 1, "workers": 1}},
    "dynamo": {"install": False},
    "observability": {"tachometer": {"enabled": False}},
    "benchmark": {"type": "custom", "command": "echo fake-benchmark"},
}


def _mock_sweep(tmp_path: Path, frontend: dict) -> tuple[int, list[dict], Path]:
    recipe = deepcopy(RECIPE)
    recipe["frontend"] = frontend
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe))
    launches: list[dict] = []
    output_dir = tmp_path / "output"
    exit_code = run_mock_sweep(
        config_path=path,
        output_dir=output_dir,
        job_id=JOB_ID,
        options=MockOptions(child_duration_s=0, phase_pause_s=0, nodelist=("node-01",), on_srun=launches.append),
    )
    return exit_code, launches, output_dir / "logs"


def _index(launches: list[dict], predicate) -> int:
    matches = [i for i, call in enumerate(launches) if predicate(call)]
    assert len(matches) == 1, matches
    return matches[0]


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("SRTSLURM_CONFIG", str(tmp_path / "absent-srtslurm.yaml"))
    monkeypatch.delenv("SRTCTL_OUTPUT_SUFFIX", raising=False)


def test_default_launch_writes_the_frontend_log_into_log_dir(tmp_path):
    exit_code, launches, log_dir = _mock_sweep(tmp_path, {"type": "dynamo"})

    assert exit_code == 0
    frontend = launches[_index(launches, lambda call: call.get("step_name") == "frontend_0")]
    assert frontend["output"] == str(log_dir / "node-01_frontend_0.out")
    assert not any("frontend_log" in str(call.get("output", "")) for call in launches)


@pytest.mark.parametrize("suffix", ["", "_b"])
def test_node_local_log_dir_is_created_used_and_copied_back(tmp_path, monkeypatch, suffix):
    if suffix:
        monkeypatch.setenv("SRTCTL_OUTPUT_SUFFIX", suffix)
    node_local = tmp_path / "node-local"
    job_dir = node_local / f"{JOB_ID}{suffix}"
    # The mock does not run host commands, so stand in for the mkdir step the test asserts below.
    job_dir.mkdir(parents=True)
    exit_code, launches, log_dir = _mock_sweep(tmp_path, {"type": "dynamo", "log_dir": str(node_local)})

    assert exit_code == 0
    mkdir = _index(launches, lambda call: call.get("output") == str(log_dir / "host_frontend_log_dir_node-01.out"))
    frontend = _index(launches, lambda call: call.get("step_name") == "frontend_0")
    copy = _index(launches, lambda call: call.get("output") == str(log_dir / "host_frontend_log_copy_node-01.out"))
    assert mkdir < frontend < copy

    assert launches[mkdir]["container_image"] is None
    assert launches[mkdir]["nodelist"] == ["node-01"]
    assert launches[mkdir]["command"] == ["bash", "-c", f"mkdir -p {job_dir}"]
    assert launches[frontend]["output"] == str(job_dir / "node-01_frontend_0.out")
    assert launches[copy]["container_image"] is None
    assert launches[copy]["nodelist"] == ["node-01"]
    assert f"{job_dir}/*" in launches[copy]["command"][2]


def _orchestrator(tmp_path: Path) -> SweepOrchestrator:
    config = SrtConfig(
        name="frontend-log-dir",
        model={"path": "/models/test", "container": "test.sqsh", "precision": "fp8"},
        resources=ResourceConfig(gpu_type="gb200", gpus_per_node=4),
        roles={"agg": RoleConfig(nodes=1)},
    )
    runtime = RuntimeContext(
        job_id="12345",
        run_name="test-run",
        nodes=Nodes(head="node0", bench="node0", infra="node0", worker=("node0",)),
        head_node_ip="10.0.0.1",
        infra_node_ip="10.0.0.1",
        log_dir=tmp_path / "logs",
        model_path=Path("/models/test"),
        container_image=Path("/img.sqsh"),
        gpus_per_node=4,
        network_interface=None,
        frontend_log_dir=tmp_path / "node-local" / "12345",
    )
    runtime.log_dir.mkdir()
    orchestrator = SweepOrchestrator(config=config, runtime=runtime)
    orchestrator._frontend_log_nodes = ["node0"]
    return orchestrator


def _run_on_this_host(*, command, output, **_kwargs):
    with open(output, "w") as log:
        return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)


def test_copy_back_moves_each_log_into_log_dir_and_removes_the_local_copy(tmp_path):
    orchestrator = _orchestrator(tmp_path)
    local_dir = orchestrator.runtime.frontend_log_dir
    assert local_dir is not None
    local_dir.mkdir(parents=True)
    (local_dir / "node0_frontend_0.out").write_text("frontend log line\n")

    with patch("srtctl.cli.do_sweep.start_srun_process", side_effect=_run_on_this_host):
        orchestrator._collect_frontend_logs()

    assert (orchestrator.runtime.log_dir / "node0_frontend_0.out").read_text() == "frontend log line\n"
    assert not local_dir.exists()


def test_copy_back_with_nothing_to_copy_is_not_a_failure(tmp_path, caplog):
    orchestrator = _orchestrator(tmp_path)

    with patch("srtctl.cli.do_sweep.start_srun_process", side_effect=_run_on_this_host):
        orchestrator._collect_frontend_logs()

    assert "could not copy" not in caplog.text
    assert not any(p.name.endswith("_frontend_0.out") for p in orchestrator.runtime.log_dir.iterdir())


def test_copy_back_never_raises(tmp_path, caplog):
    orchestrator = _orchestrator(tmp_path)

    with patch("srtctl.cli.do_sweep.start_srun_process", side_effect=OSError("srun missing")):
        orchestrator._collect_frontend_logs()

    assert "copy-back raised" in caplog.text
