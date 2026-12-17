# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for SLURM command construction."""

import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock, patch

import pytest

from srtctl.cli.mixins.worker_stage import WorkerStageMixin, worker_step_name
from srtctl.core import slurm
from srtctl.core.power.contract import CONTAINER_LOG_DIR
from srtctl.core.processes import ManagedProcess, ProcessRegistry
from srtctl.core.runtime import Nodes, RuntimeContext
from srtctl.core.schema import (
    HealthCheckConfig,
    ObservabilityConfig,
    ResourceConfig,
    RestartPolicy,
    RoleConfig,
    Topology,
)
from srtctl.core.slurm import get_slurm_het_nodelists, shared_container_name, start_srun_process


@pytest.fixture(autouse=True)
def _isolated_container_preparation(monkeypatch):
    monkeypatch.setattr(slurm, "_CONTAINER_PREPARE_LOCKS", {})
    monkeypatch.setattr(slurm, "_PREPARED_CONTAINER_NODES", set())
    monkeypatch.setattr(slurm, "_FAILED_CONTAINER_NODES", {})


def _built_bash_command(mock_popen: MagicMock) -> str:
    srun_cmd = mock_popen.call_args.args[0]
    assert srun_cmd[-3:-1] == ["bash", "-c"]
    return srun_cmd[-1]


def _container_names(command: list[str]) -> list[str]:
    names = []
    for index, argument in enumerate(command):
        if argument == "--container-name":
            names.append(command[index + 1])
        elif argument.startswith("--container-name="):
            names.append(argument.partition("=")[2])
    return names


@pytest.mark.parametrize(
    ("container_image", "options"),
    [
        ("/images/model.sqsh", {}),
        ("/images/model.sqsh", {"reuse_container": False}),
        (None, {"reuse_container": True}),
    ],
)
def test_srun_keeps_unnamed_containers_unless_reuse_is_enabled(container_image, options) -> None:
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen") as popen,
        patch("srtctl.core.slurm._prepare_shared_container") as prepare,
    ):
        start_srun_process(["true"], container_image=container_image, **options)
    assert _container_names(popen.call_args.args[0]) == []
    prepare.assert_not_called()


def test_srun_reuses_one_rootfs_per_image_and_job(monkeypatch) -> None:
    monkeypatch.delenv("ENROOT_REMAP_ROOT", raising=False)
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345") as job_id,
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen") as popen,
        patch("srtctl.core.slurm._prepare_shared_container"),
    ):
        for image in ("/images/model.sqsh", "/images/model.sqsh", "/images/client.sqsh"):
            start_srun_process(["true"], container_image=image, reuse_container=True)
        job_id.return_value = "67890"
        start_srun_process(["true"], container_image="/images/model.sqsh", reuse_container=True)

    names = [_container_names(call.args[0]) for call in popen.call_args_list]
    assert all(len(value) == 1 for value in names)
    first, repeated, other_image, other_job = (value[0] for value in names)
    assert first == repeated
    assert len({first, other_image, other_job}) == 3
    assert re.fullmatch(r"srtctl_[0-9a-f]{12}_12345:no_exec", first)
    assert other_job.endswith("_67890:no_exec")


@pytest.mark.parametrize(
    ("ambient", "task_export", "inside_container", "srun_options", "remapped"),
    [
        (None, None, None, {}, False),
        ("yes", None, None, {}, True),
        ("0", None, None, {}, False),
        ("yes", "no", None, {}, False),
        (None, "yes", None, {}, True),
        (None, None, "yes", {}, False),
        ("no", None, None, {"container-remap-root": ""}, True),
        ("yes", "yes", None, {"no-container-remap-root": ""}, False),
    ],
)
def test_srun_container_reuse_separates_effective_root_modes(
    monkeypatch, ambient, task_export, inside_container, srun_options, remapped
) -> None:
    if ambient is None:
        monkeypatch.delenv("ENROOT_REMAP_ROOT", raising=False)
    else:
        monkeypatch.setenv("ENROOT_REMAP_ROOT", ambient)
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen") as popen,
        patch("srtctl.core.slurm._prepare_shared_container"),
    ):
        start_srun_process(
            ["true"],
            container_image="/images/model.sqsh",
            reuse_container=True,
            srun_export_env={"ENROOT_REMAP_ROOT": task_export} if task_export is not None else None,
            env_to_set={"ENROOT_REMAP_ROOT": inside_container} if inside_container is not None else None,
            srun_options=srun_options,
        )
    assert _container_names(popen.call_args.args[0]) == [
        f"{shared_container_name('/images/model.sqsh', remap_root=remapped, job_id='12345')}:no_exec"
    ]
    assert shared_container_name("/images/model.sqsh", remap_root=True, job_id="12345") != shared_container_name(
        "/images/model.sqsh", remap_root=False, job_id="12345"
    )


@pytest.mark.parametrize("reuse", [False, True])
def test_explicit_container_names_take_precedence_without_duplicates(reuse) -> None:
    options = {"container-name": "custom"}
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen") as popen,
        patch("srtctl.core.slurm._prepare_shared_container") as prepare,
    ):
        start_srun_process(["true"], container_image="/images/model.sqsh", reuse_container=reuse, srun_options=options)
    assert _container_names(popen.call_args.args[0]) == ["custom"]
    assert options == {"container-name": "custom"}
    prepare.assert_not_called()


def test_shared_container_prepares_all_worker_nodes_once() -> None:
    mounts = {Path("/models"): Path("/model")}
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen", return_value=MagicMock(returncode=0)) as popen,
    ):
        for node in ("node-a", "node-b"):
            start_srun_process(
                ["python3", "server.py"],
                ntasks=8,
                nodelist=[node],
                container_prepare_nodes=["node-a", "node-b"],
                output="/logs/worker.log",
                het_group=1,
                container_image="/images/model.sqsh",
                container_mounts=mounts,
                reuse_container=True,
                srun_export_env={"ENROOT_REMAP_ROOT": "yes"},
                srun_options={"distribution": "arbitrary", "ntasks-per-node": "8"},
                step_name="worker",
            )

    prepared, first, second = [call.args[0] for call in popen.call_args_list]
    assert prepared[-1] == "true"
    assert "--job-name=worker.container-prepare" in prepared
    assert prepared[prepared.index("--nodes") + 1] == "2"
    assert prepared[prepared.index("--ntasks") + 1] == "2"
    assert prepared[prepared.index("--nodelist") + 1] == "node-a,node-b"
    assert "--ntasks-per-node=1" in prepared
    assert "--distribution=arbitrary" not in prepared
    assert "--export=ALL,ENROOT_REMAP_ROOT=yes" in prepared
    assert "--het-group=1" in prepared
    assert prepared[prepared.index("--container-mounts") + 1] == "/models:/model"
    assert _container_names(prepared) == _container_names(first) == _container_names(second)
    assert first[first.index("--ntasks") + 1] == "8"
    assert "--distribution=arbitrary" in first
    assert second[second.index("--nodelist") + 1] == "node-b"
    popen.return_value.communicate.assert_called_once()
    assert 1770 < popen.return_value.communicate.call_args.kwargs["timeout"] <= 1800


@pytest.mark.parametrize("budget", [45.0, 5400.0])
def test_container_preparation_uses_the_supplied_startup_budget(budget) -> None:
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen", return_value=MagicMock(returncode=0)) as popen,
    ):
        start_srun_process(
            ["server"],
            container_image="/images/model.sqsh",
            reuse_container=True,
            nodelist=["node-a"],
            container_prepare_timeout_seconds=budget,
        )
    timeout = popen.return_value.communicate.call_args.kwargs["timeout"]
    assert budget - 1 < timeout <= budget


@pytest.mark.parametrize("failure", ["exit", "timeout"])
def test_shared_container_preparation_failure_has_context_and_blocks_further_launches(failure) -> None:
    failed = MagicMock(returncode=1, args=["srun", "true"])
    if failure == "timeout":
        failed.communicate.side_effect = [subprocess.TimeoutExpired("srun", 1800), (None, None)]
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen", return_value=failed) as popen,
    ):
        args = dict(
            container_image="/images/model.sqsh",
            reuse_container=True,
            nodelist=["node-a"],
            step_name="worker",
            output="/logs/worker.log",
        )
        with pytest.raises(RuntimeError, match=r"worker.*model.sqsh.*node-a.*worker.log") as raised:
            start_srun_process(["server"], **args)
        assert isinstance(raised.value.__cause__, (subprocess.CalledProcessError, subprocess.TimeoutExpired))
        assert popen.call_count == 1
        with pytest.raises(RuntimeError, match="previous preparation failed"):
            start_srun_process(["server"], **args)
    assert popen.call_count == 1
    assert all(not lock.locked() for lock in slurm._CONTAINER_PREPARE_LOCKS.values())
    assert failed.kill.call_count == (1 if failure == "timeout" else 0)


def test_shared_container_lock_wait_has_a_deadline() -> None:
    name = f"{shared_container_name('/images/model.sqsh', job_id='12345')}:no_exec"
    lock = threading.Lock()
    slurm._CONTAINER_PREPARE_LOCKS[(name, "node-a")] = lock
    with lock, patch("subprocess.Popen") as popen, pytest.raises(RuntimeError, match="timed out waiting"):
        slurm._prepare_shared_container(
            image="/images/model.sqsh",
            name=name,
            nodes=["node-a"],
            output=None,
            mounts=None,
            options=None,
            export_env=None,
            het_group=None,
            step_name="worker",
            timeout_seconds=0.01,
        )
    popen.assert_not_called()


def test_concurrent_shared_container_launches_wait_for_one_preparation() -> None:
    preparing = threading.Event()
    release = threading.Event()
    second_started = threading.Event()
    commands = []

    def launch_process(command, **kwargs):
        commands.append(command)
        proc = MagicMock(returncode=0)
        if command[-1] == "true":

            def wait_for_preparation(**kwargs):
                preparing.set()
                assert release.wait(timeout=5)

            proc.communicate.side_effect = wait_for_preparation
        return proc

    def launch():
        second_started.set()
        start_srun_process(["server"], container_image="/images/model.sqsh", reuse_container=True, nodelist=["node-a"])

    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen", side_effect=launch_process),
        ThreadPoolExecutor(max_workers=2) as executor,
    ):
        first = executor.submit(launch)
        assert preparing.wait(timeout=5)
        second_started.clear()
        second = executor.submit(launch)
        try:
            assert second_started.wait(timeout=5)
            assert len(commands) == 1
        finally:
            release.set()
        first.result(timeout=5)
        second.result(timeout=5)
    assert len(commands) == 3
    assert sum(command[-1] == "true" for command in commands) == 1


@pytest.mark.parametrize("other_image,other_node", [("model", "node-b"), ("other", "node-a")])
def test_independent_container_preparations_run_concurrently(other_image, other_node) -> None:
    simultaneous = threading.Barrier(2)

    def launch_process(command, **kwargs):
        proc = MagicMock(returncode=0)
        if command[-1] == "true":
            proc.communicate.side_effect = lambda **kwargs: simultaneous.wait(timeout=5)
        return proc

    def launch(image, node):
        return start_srun_process(
            ["server"], container_image=f"/images/{image}.sqsh", reuse_container=True, nodelist=[node]
        )

    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen", side_effect=launch_process) as popen,
        ThreadPoolExecutor(max_workers=2) as executor,
    ):
        first = executor.submit(launch, "model", "node-a")
        second = executor.submit(launch, other_image, other_node)
        first.result(timeout=10)
        second.result(timeout=10)
    assert popen.call_count == 4


def test_start_srun_exports_env_before_preamble() -> None:
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen") as mock_popen,
    ):
        mock_popen.return_value = MagicMock()
        start_srun_process(
            ["python3", "-m", "server"],
            env_to_set={"NCCL_DEBUG": "INFO"},
            bash_preamble="echo preamble",
        )

    bash_cmd = _built_bash_command(mock_popen)
    assert bash_cmd.index("export NCCL_DEBUG=INFO") < bash_cmd.index("echo preamble")
    assert bash_cmd.index("echo preamble") < bash_cmd.index("python3 -m server")


def test_cluster_bash_preamble_runs_before_exports_and_local_preamble() -> None:
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch(
            "srtctl.core.slurm._get_cluster_bash_preamble",
            return_value="ulimit -n 1048576",
        ),
        patch("subprocess.Popen") as mock_popen,
    ):
        mock_popen.return_value = MagicMock()
        start_srun_process(
            ["python3", "-m", "server"],
            env_to_set={"NCCL_DEBUG": "INFO"},
            bash_preamble="echo local",
        )

    bash_cmd = _built_bash_command(mock_popen)
    # ulimit must come first so it applies to everything downstream.
    assert bash_cmd.index("ulimit -n 1048576") < bash_cmd.index("export NCCL_DEBUG=INFO")
    assert bash_cmd.index("export NCCL_DEBUG=INFO") < bash_cmd.index("echo local")
    assert bash_cmd.index("echo local") < bash_cmd.index("python3 -m server")


def test_cluster_bash_preamble_applied_when_only_cluster_set() -> None:
    """Cluster preamble alone should land in the bash wrapper even with no local preamble or env."""
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch(
            "srtctl.core.slurm._get_cluster_bash_preamble",
            return_value="ulimit -n 1048576",
        ),
        patch("subprocess.Popen") as mock_popen,
    ):
        mock_popen.return_value = MagicMock()
        start_srun_process(["python3", "-m", "server"])

    bash_cmd = _built_bash_command(mock_popen)
    assert bash_cmd.startswith("ulimit -n 1048576 && exec python3 -m server")


def test_cluster_bash_preamble_warns_when_bash_wrapper_disabled(caplog) -> None:
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch(
            "srtctl.core.slurm._get_cluster_bash_preamble",
            return_value="ulimit -n 1048576",
        ),
        patch("subprocess.Popen") as mock_popen,
        caplog.at_level("WARNING", logger="srtctl.core.slurm"),
    ):
        mock_popen.return_value = MagicMock()
        start_srun_process(["/bin/node_exporter"], use_bash_wrapper=False)

    srun_cmd = mock_popen.call_args.args[0]
    # Distroless path runs the binary directly; preamble cannot apply.
    assert "bash" not in srun_cmd
    assert any("default_bash_preamble" in record.message for record in caplog.records)


def test_srun_output_is_opened_in_append_mode() -> None:
    """Benchmark stage banners are appended into live worker logs.

    With srun's default truncating open it would keep writing at its own offset
    and overwrite them.
    """
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen") as mock_popen,
    ):
        mock_popen.return_value = MagicMock()
        start_srun_process(["python3", "-m", "server"], output="/logs/node01_prefill_w0.out")

    srun_cmd = mock_popen.call_args.args[0]
    assert srun_cmd[srun_cmd.index("--open-mode") + 1] == "append"


def test_srun_without_output_has_no_open_mode() -> None:
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen") as mock_popen,
    ):
        mock_popen.return_value = MagicMock()
        start_srun_process(["python3", "-m", "server"])

    assert "--open-mode" not in mock_popen.call_args.args[0]


def test_srun_options_use_equals_separator() -> None:
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen") as mock_popen,
    ):
        mock_popen.return_value = MagicMock()
        start_srun_process(
            ["python3", "-m", "server"],
            srun_options={"cpu-bind": "none", "export": "ALL", "exclusive": ""},
        )

    srun_cmd = mock_popen.call_args.args[0]
    assert "--cpu-bind=none" in srun_cmd
    assert "--export=ALL" in srun_cmd
    assert "--exclusive" in srun_cmd


def test_container_srun_options_are_left_off_steps_without_a_container() -> None:
    options = {"container-workdir": "/workspace", "no-container-remap-root": "", "cpu-bind": "none"}
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen") as mock_popen,
    ):
        mock_popen.return_value = MagicMock()
        start_srun_process(["true"], srun_options=options)
        host = mock_popen.call_args.args[0]
        start_srun_process(["true"], container_image="/images/model.sqsh", srun_options=options)
        container = mock_popen.call_args.args[0]
        start_srun_process(["true"], srun_options={**options, "container-name": "custom"})
        named = mock_popen.call_args.args[0]

    assert "--cpu-bind=none" in host
    assert not [arg for arg in host if "container-" in arg]
    for srun_cmd in (container, named):
        assert "--container-workdir=/workspace" in srun_cmd
        assert "--no-container-remap-root" in srun_cmd


def test_srun_export_env_renders_export_with_all_prefix() -> None:
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen") as mock_popen,
    ):
        mock_popen.return_value = MagicMock()
        start_srun_process(
            ["python3", "-m", "server"],
            srun_export_env={"ENROOT_REMAP_ROOT": "yes"},
        )
    srun_cmd = mock_popen.call_args.args[0]
    # ALL prefix preserves srun's normal full-env propagation; the var is added on top.
    assert "--export=ALL,ENROOT_REMAP_ROOT=yes" in srun_cmd


def test_srun_export_env_omitted_adds_no_export_flag() -> None:
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen") as mock_popen,
    ):
        mock_popen.return_value = MagicMock()
        start_srun_process(["python3", "-m", "server"])
    srun_cmd = mock_popen.call_args.args[0]
    assert not any(str(arg).startswith("--export") for arg in srun_cmd)


def test_start_srun_unsets_env_after_exports_before_preamble() -> None:
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen") as mock_popen,
    ):
        mock_popen.return_value = MagicMock()
        start_srun_process(
            ["python3", "-m", "server"],
            env_to_set={"VLLM_PORT": "20000"},
            env_to_unset=["VLLM_PORT"],
            bash_preamble="echo preamble",
        )

    bash_cmd = _built_bash_command(mock_popen)
    assert bash_cmd.index("export VLLM_PORT=20000") < bash_cmd.index("unset -- VLLM_PORT")
    assert bash_cmd.index("unset -- VLLM_PORT") < bash_cmd.index("echo preamble")
    assert bash_cmd.index("echo preamble") < bash_cmd.index("python3 -m server")


def test_wrapped_nonfatal_hook_does_not_mask_prior_preamble_failure() -> None:
    bash_cmd = "false && ( false || true ) && echo main"

    result = subprocess.run(["bash", "-c", bash_cmd], capture_output=True, text=True, check=False)

    assert result.returncode != 0
    assert "main" not in result.stdout


def test_worker_stage_wraps_nonfatal_fingerprint_hook(tmp_path: Path) -> None:
    backend = MagicMock()
    backend.build_worker_command.return_value = ["python3", "-m", "worker"]
    backend.get_environment_for_mode.return_value = {}
    backend.get_process_environment.return_value = {}
    backend.type = "vllm"
    backend.failover = None
    backend.mooncake_kv_store = None

    mixin = WorkerStageMixin()
    mixin.config = SimpleNamespace(
        engines_serve_native_grpc=False,
        setup_script="setup.sh",
        frontend=SimpleNamespace(type="sglang"),
        dynamo=SimpleNamespace(install=False, sidecar=False, request_plane="nats", event_plane="zmq"),
        observability=ObservabilityConfig(),
        services=[],
        profiling=SimpleNamespace(enabled=False, is_nsys=False),
        resources=ResourceConfig(),
        topology=Topology(roles={}, gpus_per_node=4),
        health_check=HealthCheckConfig(),
        backend=backend,
        backend_for_role=lambda _mode: backend,
        role_containers={},
        roles={"prefill": RoleConfig(), "decode": RoleConfig(), "agg": RoleConfig()},
    )
    mixin.runtime = SimpleNamespace(
        log_dir=tmp_path,
        head_node_ip="10.0.0.1",
        infra_node_ip="10.0.0.1",
        network_interface=None,
        nodes=SimpleNamespace(infra="infra-node", worker=["node-a"]),
        gpus_per_node=8,
        visible_devices_env="CUDA_VISIBLE_DEVICES",
        environment={},
        reuse_container=False,
        container_prepare_timeout_seconds=1800.0,
        container_image=Path("/container.sqsh"),
        container_mounts={},
        container_log_dir=Path("/logs"),
        srun_options={},
    )
    process = SimpleNamespace(
        endpoint_mode="prefill",
        endpoint_index=0,
        node="node-a",
        sys_port=5000,
        gpu_indices=list(range(8)),
        cuda_visible_devices="0,1,2,3,4,5,6,7",
        het_group=None,
        dp_rank=None,
        trtllm_dist_init_port=29500,
        sidecar_grpc_port=50051,
    )

    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_worker(process, [process])

    bash_preamble = mock_srun.call_args.kwargs["bash_preamble"]
    assert "setup.sh" in bash_preamble
    assert "/configs/patches/${setup_script}" in bash_preamble
    assert bash_preamble.endswith("&& ( fingerprint || true )")
    assert mock_srun.call_args.kwargs["env_to_unset"] is None
    # Named step, so cleanup can SIGTERM the engine through scancel instead of killing srun.
    assert mock_srun.call_args.kwargs["step_name"] == "prefill_0_node-a"


def _remap_worker_mixin(tmp_path: Path, *, frontend_type: str, dynamo_install: bool):
    """Build a WorkerStageMixin with a minimal config for remap-root injection tests."""
    backend = MagicMock()
    backend.type = "sglang"
    backend.build_worker_command.return_value = ["python3", "-m", "worker"]
    backend.get_environment_for_mode.return_value = {}
    backend.get_process_environment.return_value = {}
    backend.failover = None
    backend.mooncake_kv_store = None

    mixin = WorkerStageMixin()
    mixin.config = SimpleNamespace(
        engines_serve_native_grpc=False,
        setup_script=None,
        frontend=SimpleNamespace(type=frontend_type),
        dynamo=SimpleNamespace(
            install=dynamo_install,
            sidecar=False,
            get_install_commands=lambda: "echo install-dynamo",
            request_plane="nats",
            event_plane="zmq",
        ),
        observability=ObservabilityConfig(),
        services=[],
        profiling=SimpleNamespace(enabled=False, is_nsys=False),
        resources=ResourceConfig(),
        topology=Topology(roles={}, gpus_per_node=4),
        health_check=HealthCheckConfig(),
        backend=backend,
        backend_for_role=lambda _mode: backend,
        role_containers={},
        roles={"prefill": RoleConfig(), "decode": RoleConfig(), "agg": RoleConfig()},
    )
    mixin.runtime = SimpleNamespace(
        log_dir=tmp_path,
        head_node_ip="10.0.0.1",
        infra_node_ip="10.0.0.1",
        network_interface=None,
        nodes=SimpleNamespace(infra="infra-node", worker=["node-a"]),
        gpus_per_node=8,
        environment={},
        reuse_container=False,
        container_prepare_timeout_seconds=1800.0,
        container_image=Path("/container.sqsh"),
        container_mounts={},
        container_log_dir=Path("/logs"),
        srun_options={},
    )
    process = SimpleNamespace(
        endpoint_mode="prefill",
        endpoint_index=0,
        node="node-a",
        sys_port=5000,
        gpu_indices=list(range(8)),
        cuda_visible_devices="0,1,2,3,4,5,6,7",
        het_group=None,
        dp_rank=None,
        trtllm_dist_init_port=29500,
        sidecar_grpc_port=50051,
    )
    mixin.runtime.visible_devices_env = "CUDA_VISIBLE_DEVICES"
    return mixin, process


@pytest.mark.parametrize("launch_method", ["start_worker", "start_endpoint_worker"])
def test_worker_config_dump_uses_container_log_mount(tmp_path: Path, launch_method: str) -> None:
    """Backend config dumps must use a path visible inside the worker container."""
    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="sglang", dynamo_install=False)
    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process", return_value=MagicMock()),
    ):
        if launch_method == "start_worker":
            mixin.start_worker(process, [process])
        else:
            mixin.start_endpoint_worker([process])

    assert mixin.backend.build_worker_command.call_args.kwargs["dump_config_path"] == Path("/logs/node-a_config.json")


def test_runtime_container_log_dir_follows_the_log_mount(tmp_path: Path) -> None:
    """The container-side log directory is the log mount, /logs by default."""

    def runtime(mounts: dict[Path, Path]) -> RuntimeContext:
        return RuntimeContext(
            job_id="12345",
            run_name="test-run",
            nodes=Nodes(head="node0", bench="node0", infra="node0", worker=("node1",)),
            head_node_ip="10.0.0.1",
            infra_node_ip="10.0.0.1",
            log_dir=tmp_path,
            model_path=Path("/models/test"),
            container_image=Path("/img.sqsh"),
            gpus_per_node=8,
            network_interface=None,
            container_mounts=mounts,
            environment={},
        )

    assert Path(CONTAINER_LOG_DIR) == Path("/logs")
    assert runtime({tmp_path: Path("/logs")}).container_log_dir == Path("/logs")
    assert runtime({tmp_path: Path("/run/logs")}).container_log_dir == Path("/run/logs")
    assert runtime({}).container_log_dir == Path(CONTAINER_LOG_DIR)


@pytest.mark.parametrize("launch_method", ["start_worker", "start_endpoint_worker"])
def test_worker_container_paths_follow_a_remapped_log_mount(tmp_path: Path, launch_method: str) -> None:
    """Config dump, profiler dir, and fingerprint paths all derive from runtime.container_log_dir."""
    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="sglang", dynamo_install=False)
    mixin.runtime.container_log_dir = Path("/run/logs")
    mixin.config.profiling = SimpleNamespace(
        enabled=True,
        is_nsys=False,
        is_nsys_time=False,
        type="torch",
        get_env_vars=lambda mode, profile_dir: {"SGLANG_TORCH_PROFILER_DIR": f"{profile_dir}/{mode}"},
    )
    with (
        patch(
            "srtctl.cli.mixins.worker_stage.generate_capture_script",
            side_effect=lambda path: f"fingerprint {path}",
        ) as capture,
        patch("srtctl.cli.mixins.worker_stage.start_srun_process", return_value=MagicMock()) as srun,
    ):
        if launch_method == "start_worker":
            mixin.start_worker(process, [process])
        else:
            mixin.start_endpoint_worker([process])

    dump_path = mixin.backend.build_worker_command.call_args.kwargs["dump_config_path"]
    assert dump_path == Path("/run/logs/node-a_config.json")
    assert srun.call_args.kwargs["env_to_set"]["SGLANG_TORCH_PROFILER_DIR"] == "/run/logs/profiles/prefill"
    assert capture.call_args.args[0] == "/run/logs/fingerprint_prefill_w0.json"
    # srtctl still creates the profile directory on the host side of the mount.
    assert (tmp_path / "profiles" / "prefill").is_dir()


def test_worker_stage_injects_remap_root_for_dynamo_install(tmp_path: Path) -> None:
    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=True)
    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_worker(process, [process])

    assert mock_srun.call_args.kwargs["srun_export_env"] == {"ENROOT_REMAP_ROOT": "yes"}


def test_worker_stage_no_remap_root_for_sglang_frontend(tmp_path: Path) -> None:
    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="sglang-router", dynamo_install=False)
    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_worker(process, [process])

    assert mock_srun.call_args.kwargs["srun_export_env"] is None


def test_worker_step_name_suffixes_relaunches_only() -> None:
    assert worker_step_name("decode", 1, "node-b") == "decode_1_node-b"
    assert worker_step_name("decode", 1, "node-b", 0) == "decode_1_node-b"
    assert worker_step_name("decode", 1, "node-b", 2) == "decode_1_node-b_r2"


def test_worker_stage_relaunch_suffixes_the_step_and_reuses_the_log_path(tmp_path: Path) -> None:
    """A supervisor relaunch is the same process spec under a new step name (the old log was rotated away)."""
    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="sglang-router", dynamo_install=False)
    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        managed = mixin.start_worker(process, [process], attempt=2)

    assert mock_srun.call_args.kwargs["step_name"] == "prefill_0_node-a_r2"
    assert mock_srun.call_args.kwargs["output"] == str(tmp_path / "node-a_prefill_w0.out")
    assert managed.name == managed.step_name == "prefill_0_node-a_r2"
    assert managed.log_file == tmp_path / "node-a_prefill_w0.out"


def test_relaunch_endpoint_follows_the_backend_launch_strategy(tmp_path: Path) -> None:
    mixin, leader = _remap_worker_mixin(tmp_path, frontend_type="sglang-router", dynamo_install=False)
    follower = SimpleNamespace(**{**vars(leader), "node": "node-b"})
    mixin.runtime.nodes.worker.append("node-b")
    patches = (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process", return_value=MagicMock()),
    )

    # Per-process launching (SGLang): one step per rank of the endpoint.
    mixin.backend.get_srun_config.return_value = SimpleNamespace(
        launch_per_endpoint=False, mpi=None, oversubscribe=False, cpu_bind=None, kill_on_bad_exit=False
    )
    with patches[0], patches[1] as mock_srun:
        procs = list(mixin.relaunch_endpoint([leader, follower], attempt=1))
    assert [p.name for p in procs] == ["prefill_0_node-a_r1", "prefill_0_node-b_r1"]
    assert [call.kwargs["nodelist"] for call in mock_srun.call_args_list] == [["node-a"], ["node-b"]]

    # Per-endpoint launching (TRT-LLM): one MPI step spanning every node.
    mixin.backend.get_srun_config.return_value = SimpleNamespace(
        launch_per_endpoint=True, mpi="pmix", oversubscribe=False, cpu_bind=None, kill_on_bad_exit=True
    )
    with patches[0], patches[1] as mock_srun:
        procs = list(mixin.relaunch_endpoint([leader, follower], attempt=3))
    assert [p.name for p in procs] == ["prefill_0_node-a_r3"]
    # Multi-node: one host per rank in srt-slurm's order, under --distribution=arbitrary.
    expected_hosts = ["node-a"] * len(leader.gpu_indices) + ["node-b"] * len(follower.gpu_indices)
    assert mock_srun.call_args.kwargs["nodelist"] == expected_hosts
    assert mock_srun.call_args.kwargs["srun_options"]["distribution"] == "arbitrary"
    assert mock_srun.call_args.kwargs["step_name"] == "prefill_0_node-a_r3"


def test_worker_ready_probe_targets_the_port_the_frontend_health_checks(tmp_path: Path) -> None:
    mixin, leader = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=False)
    leader.http_port = 8100
    leader.is_leader = True
    with patch("srtctl.cli.mixins.worker_stage.get_hostname_ip", return_value="10.0.0.7"):
        assert mixin.worker_ready_probe([leader]) == ("10.0.0.7", 5000)  # DYN_SYSTEM_PORT under dynamo
        mixin.config.frontend.type = "sglang-router"
        assert mixin.worker_ready_probe([leader]) == ("10.0.0.7", 8100)  # the engine's own HTTP port
        leader.http_port = 0
        assert mixin.worker_ready_probe([leader]) is None


@pytest.mark.parametrize("frontend_type", ["sglang", "vllm", "trtllm_serve"])
def test_direct_worker_restart_probes_the_public_port(tmp_path: Path, frontend_type: str) -> None:
    mixin, leader = _remap_worker_mixin(tmp_path, frontend_type=frontend_type, dynamo_install=False)
    leader.endpoint_mode = "agg"
    leader.is_leader = True
    leader.http_port = 8100
    mixin.runtime.frontend_port = 8180
    with patch("srtctl.cli.mixins.worker_stage.get_hostname_ip", return_value="10.0.0.7"):
        assert mixin.worker_ready_probe([leader]) == ("10.0.0.7", 8180)


def test_track_workers_supervises_only_roles_with_a_restart_policy(tmp_path: Path) -> None:
    base, prefill = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=False)
    decode = SimpleNamespace(**{**vars(prefill), "endpoint_mode": "decode"})

    class Stage(WorkerStageMixin):
        backend_processes: ClassVar[list] = [prefill, decode]  # shadows the abstract property

    stage = Stage()
    stage.config = base.config
    stage.runtime = base.runtime
    stage.config.roles = {"decode": RoleConfig(restart=RestartPolicy(policy="on-failure"))}
    stage.config.topology = Topology(stage.config.roles, gpus_per_node=8)
    stage.config.health_check = SimpleNamespace(max_attempts=3, interval_seconds=10)

    registry = ProcessRegistry(job_id="1")
    supervisor = stage.build_worker_supervisor(registry, threading.Event())
    assert supervisor.ready_timeout == 30.0  # the same budget as the initial health gate

    worker_procs = {}
    for name in ("prefill_0_node-a", "decode_0_node-a"):
        popen = MagicMock(spec=subprocess.Popen)
        popen.poll.return_value = None
        popen.pid = 1
        worker_procs[name] = ManagedProcess(name=name, popen=popen, step_name=name)
    registry.add_processes(worker_procs)

    stage.track_workers(supervisor, worker_procs)

    assert worker_procs["decode_0_node-a"].supervised is True
    assert worker_procs["prefill_0_node-a"].supervised is False
    assert stage.worker_endpoint_groups() == {("prefill", 0, 0): [prefill], ("decode", 0, 0): [decode]}


def test_sglang_workers_skip_the_post_sigterm_crash_diagnostics_by_default(tmp_path: Path) -> None:
    """SGLang waits 60s for CUDA coredumps after a SIGTERM drain; nothing is collected without opting in."""
    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="sglang-router", dynamo_install=False)
    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_worker(process, [process])
    env = mock_srun.call_args.kwargs["env_to_set"]
    assert env["SGLANG_CUDA_COREDUMP_BEFORE_CRASH"] == "0"
    assert env["SGLANG_PYSPY_DUMP_BEFORE_CRASH"] == "0"


def test_sglang_workers_keep_the_coredump_wait_when_the_recipe_opts_in(tmp_path: Path) -> None:
    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="sglang-router", dynamo_install=False)
    mixin.runtime.environment = {"SGLANG_CUDA_COREDUMP": "1"}
    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_worker(process, [process])
    env = mock_srun.call_args.kwargs["env_to_set"]
    assert "SGLANG_CUDA_COREDUMP_BEFORE_CRASH" not in env
    assert env["SGLANG_CUDA_COREDUMP"] == "1"


def test_worker_stage_no_remap_root_when_dynamo_install_false(tmp_path: Path) -> None:
    # Dynamo frontend but container already has dynamo (install=False) → no install, no remap.
    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=False)
    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_worker(process, [process])

    assert mock_srun.call_args.kwargs["srun_export_env"] is None


# ---- Event-plane propagation (DYN_EVENT_PLANE) ----


def _start_worker_env(tmp_path: Path, *, event_plane: str | None) -> dict[str, str]:
    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=False)
    mixin.config.dynamo.event_plane = event_plane
    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_worker(process, [process])
    return mock_srun.call_args.kwargs["env_to_set"]


def _start_endpoint_worker_env(tmp_path: Path, *, event_plane: str | None) -> dict[str, str]:
    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=False)
    mixin.config.dynamo.event_plane = event_plane
    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_endpoint_worker([process])
    return mock_srun.call_args.kwargs["env_to_set"]


def test_start_worker_event_plane_default_not_injected(tmp_path: Path) -> None:
    env = _start_worker_env(tmp_path, event_plane=None)
    assert "DYN_EVENT_PLANE" not in env


@pytest.mark.parametrize("event_plane", ["zmq", "nats"])
def test_start_worker_event_plane_injected(tmp_path: Path, event_plane: str) -> None:
    env = _start_worker_env(tmp_path, event_plane=event_plane)
    assert env["DYN_EVENT_PLANE"] == event_plane


def test_start_endpoint_worker_event_plane_default_not_injected(tmp_path: Path) -> None:
    env = _start_endpoint_worker_env(tmp_path, event_plane=None)
    assert "DYN_EVENT_PLANE" not in env


def test_start_endpoint_worker_request_plane_injected(tmp_path: Path) -> None:
    env = _start_endpoint_worker_env(tmp_path, event_plane=None)
    assert env["DYN_REQUEST_PLANE"] == "nats"


def test_trtllm_native_kv_events_receive_endpoint_hosts(tmp_path: Path) -> None:
    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=False)
    mixin.config.backend.type = "trtllm"
    mixin.runtime.environment = {"DYN_TRTLLM_PUBLISH_KV_EVENTS": "true"}
    second_process = SimpleNamespace(**{**process.__dict__, "node": "node-b"})

    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_endpoint_worker([process, second_process])

    assert mock_srun.call_args.kwargs["env_to_set"]["DYN_TRTLLM_KV_EVENT_HOSTS"] == "node-a,node-b"


def test_trtllm_native_kv_event_host_override_is_preserved(tmp_path: Path) -> None:
    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=False)
    mixin.config.backend.type = "trtllm"
    mixin.runtime.environment = {
        "DYN_TRTLLM_PUBLISH_KV_EVENTS": "true",
        "DYN_TRTLLM_KV_EVENT_HOSTS": "override-a,override-b",
    }
    second_process = SimpleNamespace(**{**process.__dict__, "node": "node-b"})

    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_endpoint_worker([process, second_process])

    assert mock_srun.call_args.kwargs["env_to_set"]["DYN_TRTLLM_KV_EVENT_HOSTS"] == "override-a,override-b"


@pytest.mark.parametrize("launch_method", ["start_worker", "start_endpoint_worker"])
@pytest.mark.parametrize("mode,expected_mem", [("prefill", "1000M"), ("decode", "2000M"), ("agg", "0")])
def test_role_srun_options_override_recipe_on_worker_steps(
    tmp_path: Path, launch_method: str, mode: str, expected_mem: str
) -> None:
    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="sglang", dynamo_install=False)
    mixin.runtime.srun_options = {"cpu-bind": "none", "mem": "0"}
    mixin.config.roles = {
        "prefill": RoleConfig(srun_options={"mem": "1000M"}),
        "decode": RoleConfig(srun_options={"mem": "2000M"}),
        "agg": RoleConfig(),
    }
    process.endpoint_mode = mode

    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        if launch_method == "start_worker":
            mixin.start_worker(process, [process])
        else:
            mixin.start_endpoint_worker([process])

    options = mock_srun.call_args.kwargs["srun_options"]
    assert (options["cpu-bind"], options["mem"]) == ("none", expected_mem)
    assert mixin.runtime.srun_options == {"cpu-bind": "none", "mem": "0"}


def test_trtllm_sidecar_endpoint_kills_step_on_rank_failure(tmp_path: Path) -> None:
    from srtctl.backends.trtllm import TRTLLMBackend

    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=False)
    mixin.config.backend.type = "trtllm"
    mixin.config.dynamo.sidecar = True
    mixin.config.engines_serve_native_grpc = True
    mixin.backend.get_srun_config.return_value = TRTLLMBackend().get_srun_config()
    mixin.runtime.srun_options = {"exclusive": "", "kill-on-bad-exit": "0"}
    mixin.config.roles["prefill"] = RoleConfig(
        srun_options={"mem": "1000M", "kill-on-bad-exit": "0", "ntasks-per-node": "99"}
    )

    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_endpoint_worker([process])

    assert mock_srun.call_args.kwargs["srun_options"] == {
        "exclusive": "",
        "kill-on-bad-exit": "1",
        "ntasks-per-node": "8",
        "mem": "1000M",
    }


def test_sglang_sidecar_trusts_the_bundled_rust_extension(tmp_path: Path) -> None:
    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=False)
    mixin.config.backend.type = "sglang"
    mixin.config.dynamo.sidecar = True
    mixin.config.engines_serve_native_grpc = True

    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_worker(process, [process])

    assert mock_srun.call_args.kwargs["env_to_set"]["SGLANG_RUST_BUILD_MODE"] == "never"
    # The sidecar speaks sglang.api.v1, which only SGLang's Rust server serves.
    assert mock_srun.call_args.kwargs["env_to_set"]["SGLANG_RUST_SERVER"] == "1"


def test_sglang_sidecar_rust_build_mode_respects_the_recipe(tmp_path: Path) -> None:
    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=False)
    mixin.config.backend.type = "sglang"
    mixin.config.dynamo.sidecar = True
    mixin.config.engines_serve_native_grpc = True
    mixin.runtime.environment = {"SGLANG_RUST_BUILD_MODE": "auto"}

    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_worker(process, [process])

    assert mock_srun.call_args.kwargs["env_to_set"]["SGLANG_RUST_BUILD_MODE"] == "auto"

    mixin_off, process_off = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=False)
    mixin_off.config.backend.type = "sglang"
    mixin_off.config.dynamo.sidecar = False
    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin_off.start_worker(process_off, [process_off])
    assert "SGLANG_RUST_BUILD_MODE" not in mock_srun.call_args.kwargs["env_to_set"]
    assert "SGLANG_RUST_SERVER" not in mock_srun.call_args.kwargs["env_to_set"]


def test_vllm_sidecar_disables_plugins_by_default(tmp_path: Path) -> None:
    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=False)
    mixin.config.backend.type = "vllm"
    mixin.config.dynamo.sidecar = True
    mixin.config.engines_serve_native_grpc = True

    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_worker(process, [process])

    assert mock_srun.call_args.kwargs["env_to_set"]["VLLM_PLUGINS"] == ""


def test_worker_control_plane_uses_routable_infra_ip(tmp_path: Path) -> None:
    for env in (
        _start_worker_env(tmp_path, event_plane=None),
        _start_endpoint_worker_env(tmp_path, event_plane=None),
    ):
        assert env["NATS_SERVER"] == "nats://10.0.0.1:4222"
        assert env["ETCD_ENDPOINTS"] == "http://10.0.0.1:2379"


@pytest.mark.parametrize("event_plane", ["zmq", "nats"])
def test_start_endpoint_worker_event_plane_injected(tmp_path: Path, event_plane: str) -> None:
    env = _start_endpoint_worker_env(tmp_path, event_plane=event_plane)
    assert env["DYN_EVENT_PLANE"] == event_plane


# ---- Heterogeneous-job nodelist parsing ----


def test_get_slurm_het_nodelists_returns_none_without_het_size() -> None:
    with patch.dict("os.environ", {}, clear=False):
        # Make sure SLURM_HET_SIZE is unset
        import os

        os.environ.pop("SLURM_HET_SIZE", None)
        assert get_slurm_het_nodelists() is None


def test_get_slurm_het_nodelists_returns_none_for_size_one() -> None:
    with patch.dict("os.environ", {"SLURM_HET_SIZE": "1"}):
        assert get_slurm_het_nodelists() is None


def test_get_slurm_het_nodelists_expands_two_groups() -> None:
    env = {
        "SLURM_HET_SIZE": "2",
        "SLURM_JOB_NODELIST_HET_GROUP_0": "gb200-[01-03]",
        "SLURM_JOB_NODELIST_HET_GROUP_1": "gb200-[04-05]",
    }

    def mock_run(cmd, **kwargs):
        result = MagicMock()
        # cmd[-1] is the raw nodelist passed to `scontrol show hostnames`
        nodelist_raw = cmd[-1]
        if nodelist_raw == "gb200-[01-03]":
            result.stdout = "gb200-01\ngb200-02\ngb200-03\n"
        elif nodelist_raw == "gb200-[04-05]":
            result.stdout = "gb200-04\ngb200-05\n"
        else:
            raise AssertionError(f"unexpected nodelist {nodelist_raw}")
        result.returncode = 0
        return result

    with patch.dict("os.environ", env), patch("subprocess.run", side_effect=mock_run):
        groups = get_slurm_het_nodelists()
    assert groups == [["gb200-01", "gb200-02", "gb200-03"], ["gb200-04", "gb200-05"]]


def test_start_srun_emits_het_group_flag() -> None:
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen") as mock_popen,
    ):
        mock_popen.return_value = MagicMock()
        start_srun_process(["echo", "hi"], het_group=1)

    srun_cmd = mock_popen.call_args.args[0]
    assert "--het-group=1" in srun_cmd


def test_start_srun_omits_het_group_when_none() -> None:
    with (
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen") as mock_popen,
    ):
        mock_popen.return_value = MagicMock()
        start_srun_process(["echo", "hi"])  # default het_group=None

    srun_cmd = mock_popen.call_args.args[0]
    for arg in srun_cmd:
        assert not str(arg).startswith("--het-group")


def test_worker_stage_unsets_vllm_port_for_multinode_endpoint(tmp_path: Path) -> None:
    backend = MagicMock()
    backend.type = "vllm"
    backend.build_worker_command.return_value = ["python3", "-m", "worker"]
    backend.get_environment_for_mode.return_value = {}
    backend.get_process_environment.return_value = {}
    backend.failover = None
    backend.mooncake_kv_store = None

    mixin = WorkerStageMixin()
    mixin.config = SimpleNamespace(
        engines_serve_native_grpc=False,
        setup_script=None,
        frontend=SimpleNamespace(type="sglang"),
        dynamo=SimpleNamespace(install=False, sidecar=False, request_plane="nats", event_plane=None),
        observability=ObservabilityConfig(),
        services=[],
        profiling=SimpleNamespace(enabled=False, is_nsys=False),
        resources=ResourceConfig(),
        topology=Topology(roles={}, gpus_per_node=4),
        health_check=HealthCheckConfig(),
        backend=backend,
        backend_for_role=lambda _mode: backend,
        role_containers={},
        roles={"prefill": RoleConfig(), "decode": RoleConfig(), "agg": RoleConfig()},
    )
    mixin.runtime = SimpleNamespace(
        log_dir=tmp_path,
        head_node_ip="10.0.0.1",
        infra_node_ip="10.0.0.1",
        network_interface=None,
        nodes=SimpleNamespace(infra="infra-node", worker=["node-a", "node-b"]),
        gpus_per_node=8,
        environment={},
        reuse_container=False,
        container_prepare_timeout_seconds=1800.0,
        container_image=Path("/container.sqsh"),
        container_mounts={},
        container_log_dir=Path("/logs"),
        srun_options={},
    )
    process = SimpleNamespace(
        endpoint_mode="decode",
        endpoint_index=0,
        node="node-a",
        sys_port=5000,
        gpu_indices=list(range(8)),
        cuda_visible_devices="0,1,2,3,4,5,6,7",
        het_group=None,
        dp_rank=None,
        trtllm_dist_init_port=29500,
        sidecar_grpc_port=50051,
    )
    peer_process = SimpleNamespace(node="node-b")

    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_worker(process, [process, peer_process])

    assert mock_srun.call_args.kwargs["env_to_unset"] == ["VLLM_PORT"]


@pytest.mark.parametrize("worker", [0, 1])
@pytest.mark.parametrize("visibility_env", ["CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"])
def test_endpoint_launch_partial_nodes(tmp_path: Path, worker: int, visibility_env: str) -> None:
    import os

    from srtctl.backends.trtllm import TRTLLMBackend

    mixin, _ = _remap_worker_mixin(tmp_path, frontend_type="trtllm_serve", dynamo_install=False)
    mixin.runtime.gpus_per_node = 4
    mixin.runtime.visible_devices_env = visibility_env
    mixin.backend.type = "trtllm"
    mixin.runtime.srun_options = {"cpu-bind": "none", "kill-on-bad-exit": "1"}
    mixin.backend.get_srun_config.return_value = TRTLLMBackend().get_srun_config()
    mixin.backend.build_worker_command.return_value = [
        "bash",
        "-c",
        f'printf "%s|%s|%s" "${visibility_env}" "$MASTER_ADDR" "$MASTER_PORT"',
    ]
    endpoints = TRTLLMBackend().allocate_endpoints(
        num_prefill=2,
        num_decode=0,
        num_agg=0,
        gpus_per_prefill=6,
        gpus_per_decode=0,
        gpus_per_agg=0,
        gpus_per_node=4,
        available_nodes=("node0", "node1", "node2"),
    )
    processes = TRTLLMBackend().endpoints_to_processes([endpoints[worker]])
    with (
        patch.dict("os.environ", {"SLURM_NTASKS_PER_NODE": "4"}),
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="true"),
        patch("srtctl.cli.mixins.worker_stage.get_hostname_ip", return_value="10.0.0.1") as mock_ip,
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen") as mock_popen,
    ):
        mixin.start_endpoint_worker(processes)
    mock_ip.assert_any_call(processes[0].node, mixin.runtime.network_interface)
    command = mock_popen.call_args.args[0]
    assert command[command.index("--ntasks") + 1] == "6"
    assert "--nodes" not in command
    assert "--distribution=arbitrary" in command
    assert "--cpu-bind=none" in command
    assert "--kill-on-bad-exit=1" in command
    expected_hosts = [p.node for p in processes for _ in p.gpu_indices]
    assert command[command.index("--nodelist") + 1] == ",".join(expected_hosts)
    assert "--ntasks-per-node=4" in command
    for process in processes:
        result = subprocess.run(
            ["bash", "-c", command[-1]],
            check=True,
            capture_output=True,
            text=True,
            env={
                **os.environ,
                "SLURMD_NODENAME": process.node,
                "MASTER_ADDR": "wrong-sorted-first-node",
                "MASTER_PORT": "64739",
            },
        )
        assert result.stdout == f"{process.cuda_visible_devices}|10.0.0.1|29500"


@pytest.mark.parametrize("override", [False, True])
def test_trtllm_endpoint_rendezvous_is_unique_and_preserves_overrides(tmp_path: Path, override: bool) -> None:
    from srtctl.backends.trtllm import TRTLLMBackend

    mixin, _ = _remap_worker_mixin(tmp_path, frontend_type="trtllm_serve", dynamo_install=False)
    mixin.backend.type = "trtllm"
    if override:
        mixin.runtime.environment = {"MASTER_ADDR": "custom-host", "MASTER_PORT": "12345"}
    endpoints = TRTLLMBackend().allocate_endpoints(
        num_prefill=2,
        num_decode=0,
        num_agg=0,
        gpus_per_prefill=2,
        gpus_per_decode=0,
        gpus_per_agg=0,
        gpus_per_node=4,
        available_nodes=("node0",),
    )
    processes = TRTLLMBackend().endpoints_to_processes(endpoints)
    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="true"),
        patch("srtctl.cli.mixins.worker_stage.get_hostname_ip", return_value="10.0.0.1"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        for process in processes:
            mixin.start_endpoint_worker([process])
    envs = [call.kwargs["env_to_set"] for call in mock_srun.call_args_list]
    assert [env["MASTER_ADDR"] for env in envs] == ["custom-host" if override else "10.0.0.1"] * 2
    assert [env["MASTER_PORT"] for env in envs] == (["12345"] * 2 if override else ["29500", "29501"])


@pytest.mark.parametrize("gpu_count, nodes, per_node", [(32, 8, 4), (2, 1, 2)])
def test_endpoint_launch_uniform_nodes(tmp_path: Path, gpu_count: int, nodes: int, per_node: int) -> None:
    from srtctl.backends.trtllm import TRTLLMBackend
    from srtctl.core.topology import endpoints_to_processes

    mixin, _ = _remap_worker_mixin(tmp_path, frontend_type="trtllm_serve", dynamo_install=False)
    mixin.runtime.gpus_per_node = 4
    mixin.backend.get_srun_config.return_value = TRTLLMBackend().get_srun_config()
    endpoints = TRTLLMBackend().allocate_endpoints(
        num_prefill=1,
        num_decode=0,
        num_agg=0,
        gpus_per_prefill=gpu_count,
        gpus_per_decode=0,
        gpus_per_agg=0,
        gpus_per_node=4,
        available_nodes=tuple(f"node{i}" for i in range(nodes)),
    )
    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="true"),
        patch("srtctl.cli.mixins.worker_stage.get_hostname_ip", return_value="10.0.0.1"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mixin.start_endpoint_worker(endpoints_to_processes(endpoints))
    kwargs = mock_srun.call_args.kwargs
    assert kwargs["ntasks"] == gpu_count
    assert kwargs["nodes"] == nodes
    # TRT-LLM endpoint steps end when any task exits non-zero (see SrunConfig.kill_on_bad_exit).
    expected_options = {"ntasks-per-node": str(per_node), "kill-on-bad-exit": "1"}
    if nodes > 1:
        # Ranks follow srt-slurm's node order, not Slurm's: one host per task, rank 0 on the leader.
        expected_options["distribution"] = "arbitrary"
        assert kwargs["nodelist"] == [f"node{i}" for i in range(nodes) for _ in range(per_node)]
    else:
        assert kwargs["nodelist"] == ["node0"]
    assert kwargs["srun_options"] == expected_options


def test_uniform_multinode_endpoint_pins_rank_order(tmp_path: Path) -> None:
    """The rendered srun for a 2x4 endpoint: ranks 0-3 on the leader, 4-7 on the second node, no --nodes."""
    from srtctl.backends.trtllm import TRTLLMBackend

    mixin, _ = _remap_worker_mixin(tmp_path, frontend_type="trtllm_serve", dynamo_install=False)
    mixin.runtime.gpus_per_node = 4
    mixin.backend.type = "trtllm"
    mixin.backend.get_srun_config.return_value = TRTLLMBackend().get_srun_config()
    endpoints = TRTLLMBackend().allocate_endpoints(
        num_prefill=1,
        num_decode=0,
        num_agg=0,
        gpus_per_prefill=8,
        gpus_per_decode=0,
        gpus_per_agg=0,
        gpus_per_node=4,
        available_nodes=("nodeA", "nodeB"),
    )
    processes = TRTLLMBackend().endpoints_to_processes(endpoints)
    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="true"),
        patch("srtctl.cli.mixins.worker_stage.get_hostname_ip", return_value="10.0.0.1") as mock_ip,
        patch("srtctl.core.slurm.get_slurm_job_id", return_value="12345"),
        patch("srtctl.core.slurm._get_cluster_bash_preamble", return_value=None),
        patch("subprocess.Popen") as mock_popen,
    ):
        mixin.start_endpoint_worker(processes)
    command = mock_popen.call_args.args[0]
    assert command[command.index("--ntasks") + 1] == "8"
    assert "--ntasks-per-node=4" in command
    assert "--distribution=arbitrary" in command
    assert "--nodes" not in command
    assert command[command.index("--nodelist") + 1] == ",".join(["nodeA"] * 4 + ["nodeB"] * 4)
    # MASTER_ADDR is the leader's IP, and the leader is where rank 0 now provably lands.
    mock_ip.assert_any_call("nodeA", mixin.runtime.network_interface)
    assert "export MASTER_ADDR=10.0.0.1" in command[-1]


def test_multinode_endpoint_warns_when_it_replaces_a_configured_distribution(tmp_path: Path, caplog) -> None:
    from srtctl.backends.trtllm import TRTLLMBackend
    from srtctl.core.topology import endpoints_to_processes

    mixin, _ = _remap_worker_mixin(tmp_path, frontend_type="trtllm_serve", dynamo_install=False)
    mixin.runtime.gpus_per_node = 4
    mixin.runtime.srun_options = {"distribution": "block:block"}
    mixin.backend.get_srun_config.return_value = TRTLLMBackend().get_srun_config()
    endpoints = TRTLLMBackend().allocate_endpoints(
        num_prefill=1,
        num_decode=0,
        num_agg=0,
        gpus_per_prefill=8,
        gpus_per_decode=0,
        gpus_per_agg=0,
        gpus_per_node=4,
        available_nodes=("nodeA", "nodeB"),
    )
    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="true"),
        patch("srtctl.cli.mixins.worker_stage.get_hostname_ip", return_value="10.0.0.1"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
        caplog.at_level("WARNING", logger="srtctl.cli.mixins.worker_stage"),
    ):
        mixin.start_endpoint_worker(endpoints_to_processes(endpoints))
    assert mock_srun.call_args.kwargs["srun_options"]["distribution"] == "arbitrary"
    assert "distribution='block:block' is replaced by 'arbitrary'" in caplog.text


def test_endpoint_rejects_incompatible_local_rank_mapping(tmp_path: Path) -> None:
    from srtctl.backends.trtllm import TRTLLMBackend
    from srtctl.core.topology import endpoints_to_processes

    mixin, _ = _remap_worker_mixin(tmp_path, frontend_type="trtllm_serve", dynamo_install=False)
    mixin.backend.type = "trtllm"
    endpoints = TRTLLMBackend().allocate_endpoints(
        num_prefill=1,
        num_decode=0,
        num_agg=0,
        gpus_per_prefill=7,
        gpus_per_decode=0,
        gpus_per_agg=0,
        gpus_per_node=4,
        available_nodes=("node0", "node1"),
    )
    with (
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
        pytest.raises(ValueError, match="local-rank mapping"),
    ):
        mixin.start_endpoint_worker(endpoints_to_processes(endpoints))
    mock_srun.assert_not_called()


def test_trtllm_endpoint_step_kills_on_bad_exit_without_sidecar(tmp_path: Path) -> None:
    """--kill-on-bad-exit=1 is on for every TRT-LLM endpoint step, not only behind the sidecar.

    One launcher task exiting non-zero then ends the whole step, so srun exits and the
    registry sees the failure, instead of leaving the follower ranks blocked forever.
    """
    from srtctl.backends.trtllm import TRTLLMBackend

    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=False)
    mixin.config.backend.type = "trtllm"
    mixin.config.dynamo.sidecar = False
    mixin.backend.get_srun_config.return_value = TRTLLMBackend().get_srun_config()

    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_endpoint_worker([process])

    assert mock_srun.call_args.kwargs["srun_options"]["kill-on-bad-exit"] == "1"


def test_sglang_worker_step_is_not_killed_on_bad_exit(tmp_path: Path) -> None:
    from srtctl.backends.sglang import SGLangBackend

    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=False)
    mixin.backend.get_srun_config.return_value = SGLangBackend().get_srun_config()

    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as mock_srun,
    ):
        mock_srun.return_value = MagicMock()
        mixin.start_endpoint_worker([process])

    assert "kill-on-bad-exit" not in mock_srun.call_args.kwargs["srun_options"]


@pytest.mark.parametrize("launch_method", ["start_worker", "start_endpoint_worker"])
@pytest.mark.parametrize("role_engine", [False, True])
def test_worker_steps_watch_the_backend_and_recipe_fatal_log_patterns(
    tmp_path: Path, launch_method: str, role_engine: bool
) -> None:
    from srtctl.core.schema import HealthCheckConfig

    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=False)
    backend = mixin.config.backend_for_role("prefill")
    backend.fatal_log_patterns.return_value = (r"^Rank\d+ Task exit code: (?!0$)\d+$",)
    if role_engine:
        mixin.config.backend = None
    mixin.config.health_check = HealthCheckConfig(extra_fatal_log_patterns=["CUDA error: out of memory"])

    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process", return_value=MagicMock()),
    ):
        if launch_method == "start_worker":
            managed = mixin.start_worker(process, [process])
        else:
            managed = mixin.start_endpoint_worker([process])

    backend.fatal_log_patterns.assert_called_with("prefill")
    assert managed.fatal_log_patterns == (r"^Rank\d+ Task exit code: (?!0$)\d+$", "CUDA error: out of memory")


@pytest.mark.parametrize("launch_method", ["start_worker", "start_endpoint_worker"])
def test_health_check_kill_switch_disables_the_worker_log_watch(tmp_path: Path, launch_method: str) -> None:
    from srtctl.core.schema import HealthCheckConfig

    mixin, process = _remap_worker_mixin(tmp_path, frontend_type="dynamo", dynamo_install=False)
    mixin.backend.fatal_log_patterns.return_value = (r"^Rank\d+ Task exit code: (?!0$)\d+$",)
    mixin.config.health_check = HealthCheckConfig(fatal_log_markers=False, extra_fatal_log_patterns=["never used"])

    with (
        patch("srtctl.cli.mixins.worker_stage.generate_capture_script", return_value="fingerprint || true"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process", return_value=MagicMock()),
    ):
        if launch_method == "start_worker":
            managed = mixin.start_worker(process, [process])
        else:
            managed = mixin.start_endpoint_worker([process])

    assert managed.fatal_log_patterns == ()
