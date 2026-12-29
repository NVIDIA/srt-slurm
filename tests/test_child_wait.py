# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The benchmark and post-eval stages wake up when their child exits, and still stop on request."""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.core.runtime import Nodes, RuntimeContext
from srtctl.core.schema import SrtConfig
from srtctl.mock import FakePopen

Run = Callable[[FakePopen, threading.Event], int]


@pytest.fixture(params=["benchmark", "eval"])
def run_stage(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Run:
    """Run one stage's wait loop on a given child."""
    monkeypatch.setenv("EVAL_ONLY", "false")
    config = SrtConfig.Schema().load(
        {
            "name": "child-wait",
            "model": {"path": "/model", "container": "/job.sqsh", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "engine": "sglang",
            "roles": {"agg": {"nodes": 1, "workers": 1}},
            "benchmark": {"type": "custom", "command": "echo measured", "stream_output": True},
            "observability": {"enabled": False},
        }
    )
    runtime = RuntimeContext(
        job_id="1",
        run_name="r",
        nodes=Nodes(head="node0", bench="node0", infra="node0", worker=("node0",)),
        head_node_ip="10.0.0.10",
        infra_node_ip="10.0.0.10",
        log_dir=tmp_path,
        model_path=Path("/model"),
        container_image=Path("/job.sqsh"),
        gpus_per_node=8,
        network_interface=None,
        container_mounts={},
        environment={},
    )
    orchestrator = SweepOrchestrator(config=config, runtime=runtime)

    def run(child: FakePopen, stop_event: threading.Event) -> int:
        if request.param == "eval":
            with (
                patch("srtctl.cli.do_sweep.wait_for_port", return_value=True),
                patch("srtctl.cli.do_sweep.start_srun_process", return_value=child),
            ):
                return orchestrator._run_post_eval(stop_event)
        runner = MagicMock()
        runner.build_command.return_value = ["true"]
        runner.get_environment.return_value = {}
        with (
            patch.object(orchestrator, "_get_benchmark_env", return_value={}),
            patch("srtctl.cli.mixins.benchmark_stage.start_srun_process", return_value=child),
        ):
            return orchestrator._run_benchmark_script(runner, tmp_path / "benchmark.out", stop_event)

    return run


def test_the_stage_returns_when_the_child_exits(run_stage: Run) -> None:
    """Not at the next tick of the one-second stop check."""
    start = time.monotonic()  # before the child, whose 0.1 s starts when it is created
    child = FakePopen(cmd=["bench"], output=None, duration_s=0.1)
    assert run_stage(child, threading.Event()) == 0
    assert 0.1 <= time.monotonic() - start < 0.9


def test_a_stop_request_ends_a_running_child(run_stage: Run) -> None:
    child = FakePopen(cmd=["bench"], output=None, duration_s=60)
    stop_event = threading.Event()
    timer = threading.Timer(0.1, stop_event.set)
    timer.start()
    start = time.monotonic()
    try:
        assert run_stage(child, stop_event) == 1
    finally:
        timer.cancel()
    assert time.monotonic() - start < 5
    assert child.returncode == -15


def test_fake_popen_wait_honours_its_timeout() -> None:
    child = FakePopen(cmd=["bench"], output=None, duration_s=0.3)
    with pytest.raises(subprocess.TimeoutExpired):
        child.wait(timeout=0.05)
    assert child.wait(timeout=5) == 0
