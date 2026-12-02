# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``core/launcher.py``: launcher selection, the Docker launcher, and its validation."""

from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from srtctl.contract.failures import FailureCode, SrtFailure
from srtctl.core import launcher as launcher_mod
from srtctl.core.docker import DockerLauncher
from srtctl.core.launcher import LaunchSpec, SlurmLauncher, get_launcher
from srtctl.core.runtime import Nodes, RuntimeContext
from srtctl.core.schema import SrtConfig
from srtctl.core.slurm import get_hostname_ip, start_srun_process
from srtctl.mock import MockOptions, run_mock_sweep

SINGLE_NODE_DISAGG = {
    "schema": 2,
    "name": "docker-disagg",
    "model": {"path": "hf:fake/model", "container": "vllm/vllm-openai:latest", "precision": "bf16"},
    "resources": {"gpu_type": "h100", "gpus_per_node": 8},
    "frontend": {"type": "vllm-router", "enable_multiple_frontends": False},
    "engine": {"type": "vllm", "connector": "nixl"},
    "roles": {
        "prefill": {"nodes": 1, "workers": 1, "gpus": 1},
        "decode": {"nodes": "colocate", "workers": 1, "gpus": 1},
    },
    "benchmark": {"type": "custom", "command": "echo fake-benchmark"},
}


def _config(tmp_path: Path, data: dict) -> SrtConfig:
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(data))
    return SrtConfig.from_yaml(path)


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    """Write ``srtslurm.yaml`` with the given settings and point SRTSLURM_CONFIG at it."""

    def write(**settings) -> Path:
        path = tmp_path / "srtslurm.yaml"
        path.write_text(yaml.safe_dump(settings))
        monkeypatch.setenv("SRTSLURM_CONFIG", str(path))
        return path

    return write


@pytest.fixture
def docker(monkeypatch) -> DockerLauncher:
    monkeypatch.setenv("SRTCTL_JOB_ID", "docker-test")
    return DockerLauncher()


class TestSelection:
    def test_slurm_is_the_default(self, cluster):
        cluster()
        assert isinstance(get_launcher(), SlurmLauncher)

    def test_docker_from_cluster_config(self, cluster):
        cluster(launcher="docker")
        assert isinstance(get_launcher(), DockerLauncher)

    def test_unknown_name_fails(self):
        with (
            patch("srtctl.core.config.get_srtslurm_setting", return_value="kubernetes"),
            pytest.raises(ValueError, match="kubernetes"),
        ):
            get_launcher()

    def test_start_srun_process_goes_through_the_launcher(self):
        fake = MagicMock()
        with patch.object(launcher_mod, "get_launcher", return_value=fake):
            start_srun_process(["echo", "hi"], step_name="s", env_to_set={"A": "1"})
        spec = fake.launch.call_args.args[0]
        assert spec == LaunchSpec(command=["echo", "hi"], step_name="s", env_to_set={"A": "1"})

    def test_hostname_resolution_is_loopback_under_docker(self, cluster):
        cluster(launcher="docker")
        assert get_hostname_ip("any-host", "ib0") == "127.0.0.1"


class TestLocalDockerCommand:
    def test_container_runs_on_host_network_with_every_gpu(self, docker, cluster):
        cluster(launcher="docker", default_bash_preamble="ulimit -n 4096", docker_args=["--user", "1000:1000"])
        spec = LaunchSpec(
            command=["vllm", "serve", "/model"],
            container_image="nvcr.io#nvidia/vllm:25.01",
            container_mounts={Path("/data/model"): Path("/model")},
            env_to_set={"CUDA_VISIBLE_DEVICES": "2,3"},
            env_to_unset=["NCCL_DEBUG"],
            srun_export_env={"ENROOT_REMAP_ROOT": "yes"},
            step_name="worker_prefill_0",
        )
        cmd = docker.docker_command(spec, "srtctl_docker-test_worker_prefill_0")
        assert cmd[:5] == ["docker", "run", "--rm", "--name", "srtctl_docker-test_worker_prefill_0"]
        joined = " ".join(cmd)
        for flag in (
            "--gpus all",
            "--network host",
            "--ipc host",
            "--cap-add PERFMON",
            "--cap-add SYS_NICE",
            "-v /data/model:/model",
            "--entrypoint ",
        ):
            assert flag in joined
        assert "--label srtctl.job=docker-test" in joined
        assert "--label srtctl.step=worker_prefill_0" in joined
        assert "-e ENROOT_REMAP_ROOT=yes" in joined
        image_at = cmd.index("nvcr.io/nvidia/vllm:25.01")
        assert cmd[image_at - 2 : image_at] == ["--user", "1000:1000"]
        assert cmd[image_at + 1 : image_at + 3] == ["bash", "-c"]
        assert cmd[-1] == (
            "ulimit -n 4096 && export CUDA_VISIBLE_DEVICES=2,3 && unset -- NCCL_DEBUG && exec vllm serve /model"
        )

    def test_docker_gpus_setting_replaces_all(self, docker, cluster):
        cluster(launcher="docker", docker_gpus="device=2,3,4,5")
        spec = LaunchSpec(command=["true"], container_image="img:1", env_to_set={"CUDA_VISIBLE_DEVICES": "0,1,2,3"})
        cmd = docker.docker_command(spec, "c")
        # Docker splits --gpus on commas unless the whole value is wrapped in literal quotes.
        assert cmd[cmd.index("--gpus") + 1] == '"device=2,3,4,5"'
        assert "all" not in cmd

    @pytest.mark.parametrize("capabilities", [[], ["SYS_NICE"]])
    def test_cluster_can_omit_disallowed_capabilities(self, docker, cluster, capabilities):
        cluster(launcher="docker", docker_cap_add=capabilities)
        cmd = docker.docker_command(LaunchSpec(command=["true"], container_image="img:1"), "c")
        requested = [cmd[index + 1] for index, arg in enumerate(cmd) if arg == "--cap-add"]
        assert requested == capabilities
        assert "PERFMON" not in cmd

    def test_model_symlinks_need_no_root_owned_alias(self, docker, cluster, tmp_path, monkeypatch):
        cluster(launcher="docker", docker_args=["--user", "1000:1000"])
        snapshot = tmp_path / "cache" / "snapshots" / "revision"
        snapshot.mkdir(parents=True)
        blob = tmp_path / "shared-blobs" / "weights"
        blob.parent.mkdir()
        blob.write_text("weights")
        (snapshot / "model.safetensors").symlink_to(blob)
        host, target, model_arg = docker.model_mount(snapshot)
        assert host == target == model_arg == snapshot.resolve()
        spec = LaunchSpec(command=["serve", str(model_arg)], container_image="img:1", container_mounts={host: target})
        cmd = docker.docker_command(spec, "c")
        assert f"{tmp_path}:{tmp_path}" in cmd
        assert "ln -s" not in cmd[-1]
        assert cmd[-1].endswith(str(model_arg))
        monkeypatch.setenv("SRTCTL_OUTPUT_DIR", str(tmp_path / "out"))
        data = {**SINGLE_NODE_DISAGG, "model": {**SINGLE_NODE_DISAGG["model"], "path": str(snapshot)}}
        runtime = RuntimeContext.from_config(_config(tmp_path, data), "docker-test")
        assert runtime.shared_model_arg == str(snapshot.resolve())
        assert runtime.container_mounts[snapshot.resolve()] == snapshot.resolve()

    def test_explicit_devices_can_replace_gpu_runtime_request(self, docker, cluster):
        cluster(
            launcher="docker",
            docker_gpus="none",
            docker_args=["--device=/dev/kfd", "--device=/dev/dri"],
        )
        spec = LaunchSpec(command=["true"], container_image="rocm:1", env_to_set={"HIP_VISIBLE_DEVICES": "4,5,6,7"})
        cmd = docker.docker_command(spec, "c")
        assert "--gpus" not in cmd
        assert "--device=/dev/kfd" in cmd and "--device=/dev/dri" in cmd
        assert "HIP_VISIBLE_DEVICES=4,5,6,7" in cmd[-1]

    def test_empty_docker_gpus_is_rejected(self, docker, cluster, tmp_path):
        cluster(launcher="docker", docker_gpus="")
        with pytest.raises(ValueError, match="docker_gpus: none"):
            docker.docker_command(LaunchSpec(command=["true"], container_image="img:1"), "c")
        assert any("docker_gpus: none" in error for error in docker.validate(_config(tmp_path, SINGLE_NODE_DISAGG)))

    def test_model_without_escaping_symlinks_keeps_the_model_alias(self, docker, cluster, tmp_path):
        cluster(launcher="docker", docker_args=["--user", "1000:1000"])
        model = tmp_path / "models" / "plain"
        model.mkdir(parents=True)
        (model / "model.safetensors").write_text("weights")
        assert docker.model_mount(model) == (model, Path("/model"), Path("/model"))
        spec = LaunchSpec(
            command=["serve", "/model"], container_image="img:1", container_mounts={model: Path("/model")}
        )
        cmd = docker.docker_command(spec, "c")
        assert f"{model}:/model" in cmd
        assert cmd[-1] == "exec serve /model"

    def test_docker_gpus_single_device_or_all_is_not_quoted(self, docker, cluster):
        cluster(launcher="docker", docker_gpus="device=3")
        cmd = docker.docker_command(LaunchSpec(command=["true"], container_image="img:1"), "c")
        assert cmd[cmd.index("--gpus") + 1] == "device=3"
        cluster(launcher="docker")
        cmd = docker.docker_command(LaunchSpec(command=["true"], container_image="img:1"), "c")
        assert cmd[cmd.index("--gpus") + 1] == "all"

    def test_container_workdir_becomes_w_and_other_srun_options_are_dropped(self, docker, cluster, caplog):
        cluster(launcher="docker")
        spec = LaunchSpec(
            command=["true"],
            container_image="img:1",
            srun_options={"container-workdir": "/infmax-workspace", "mem": "0", "container-name": "x", "gres": "gpu:4"},
        )
        with caplog.at_level("WARNING", logger="srtctl.core.docker"):
            cmd = docker.docker_command(spec, "c")
            docker.docker_command(spec, "c2")
        assert cmd[cmd.index("-w") + 1] == "/infmax-workspace"
        assert not any(flag.startswith("--mem") or flag == "--gres" for flag in cmd)
        warnings = [r.message for r in caplog.records if "ignores srun_options" in r.message]
        assert warnings == ["launcher: docker ignores srun_options gres"]  # once, and only the unknown key

    def test_hf_snapshot_mount_brings_its_blob_store(self, docker, cluster, tmp_path):
        """A snapshot dir is a farm of relative symlinks into the hub's blobs; the mount must keep them working."""
        cluster(launcher="docker")
        hub = tmp_path / "hub"
        snapshot = hub / "models--org--name" / "snapshots" / "rev"
        snapshot.mkdir(parents=True)
        (hub / "models--org--name" / "blobs").mkdir()
        (hub / "blobs" / "ab").mkdir(parents=True)
        (hub / "blobs" / "ab" / "abc").write_text("weights")
        (hub / "models--org--name" / "blobs" / "abc").symlink_to("../../blobs/ab/abc")
        (snapshot / "model.safetensors").symlink_to("../../blobs/abc")
        (snapshot / "config.json").write_text("{}")
        plain = tmp_path / "logs"
        plain.mkdir()
        spec = LaunchSpec(
            command=["serve", "/model"],
            container_image="img:1",
            container_mounts={snapshot: Path("/model"), plain: Path("/logs")},
        )
        cmd = docker.docker_command(spec, "c")
        joined = " ".join(cmd)
        real_hub = os.path.realpath(hub)
        assert f"-v {real_hub}:{real_hub}" in joined
        assert f"-v {snapshot}:/model" not in joined
        assert f"-v {plain}:/logs" in joined
        assert cmd[-1] == f"ln -sfnT {os.path.realpath(snapshot)} /model && exec serve /model"

    def test_plain_directory_mounts_are_untouched(self, docker, cluster, tmp_path):
        cluster(launcher="docker")
        data = tmp_path / "data"
        data.mkdir()
        (data / "inside").write_text("x")
        (data / "link").symlink_to("inside")  # stays within the mount
        spec = LaunchSpec(command=["true"], container_image="img:1", container_mounts={data: Path("/data")})
        cmd = docker.docker_command(spec, "c")
        assert f"-v {data}:/data" in " ".join(cmd)
        assert cmd[-1] == "exec true"

    def test_bash_wrapper_matches_slurm(self, cluster):
        cluster(default_bash_preamble="ulimit -n 4096")
        spec = LaunchSpec(command=["python", "-m", "x"], env_to_set={"A": "a b"}, bash_preamble="echo hi")
        assert DockerLauncher().build_task_command(spec) == SlurmLauncher().build_task_command(spec)

    @pytest.mark.parametrize("image", ["docker://nvcr.io/nvidia/x:1", "nvcr.io#nvidia/x:1", "nvcr.io/nvidia/x:1"])
    def test_enroot_image_uris_become_docker_references(self, image):
        assert DockerLauncher.docker_image(image) == "nvcr.io/nvidia/x:1"

    def test_multi_task_launch_is_rejected(self, docker):
        with pytest.raises(ValueError, match="one task per launch"):
            docker.launch(LaunchSpec(command=["true"], ntasks=4))

    def test_other_hosts_are_rejected(self, docker):
        with pytest.raises(ValueError, match="other-node"):
            docker.launch(LaunchSpec(command=["true"], nodelist=["other-node"]))

    def test_container_step_is_signalled_with_docker_kill(self, docker, cluster):
        cluster(launcher="docker")
        popen = MagicMock()
        popen.poll.return_value = None
        with (
            patch("srtctl.core.docker.subprocess.Popen", return_value=popen),
            patch("srtctl.core.docker.shutil.which", return_value="/usr/bin/docker"),
            patch("srtctl.core.docker.subprocess.run", return_value=MagicMock(returncode=0)) as run,
        ):
            docker.launch(LaunchSpec(command=["sleep", "60"], container_image="img:1", step_name="tachometer"))
            assert docker.list_step_ids() == {"tachometer": "srtctl_docker-test_tachometer"}
            assert docker.signal_step("tachometer", "TERM")
        assert run.call_args.args[0] == ["docker", "kill", "--signal=TERM", "srtctl_docker-test_tachometer"]

    def test_relaunched_step_gets_a_fresh_container_name(self, docker, cluster):
        cluster(launcher="docker")
        popen = MagicMock()
        popen.poll.return_value = None
        with patch("srtctl.core.docker.subprocess.Popen", return_value=popen) as run:
            for _ in range(2):
                docker.launch(LaunchSpec(command=["true"], container_image="img:1", step_name="benchmark"))
        names = [call.args[0][call.args[0].index("--name") + 1] for call in run.call_args_list]
        assert names[0] == "srtctl_docker-test_benchmark"
        assert names[1] != names[0]
        assert docker.list_step_ids() == {"benchmark": names[1]}

    def test_launch_command_is_logged_at_info(self, docker, cluster, caplog):
        cluster(launcher="docker")
        with patch("srtctl.core.docker.subprocess.Popen", return_value=MagicMock()), caplog.at_level("INFO"):
            docker.launch(LaunchSpec(command=["true"], container_image="img:1", step_name="w"))
        assert any("docker launcher command: docker run" in r.getMessage() for r in caplog.records)


class TestLocalHostProcesses:
    def test_host_command_runs_the_wrapper_and_writes_output(self, docker, cluster, tmp_path):
        cluster(launcher="docker")
        out = tmp_path / "logs" / "host.out"
        proc = docker.launch(
            LaunchSpec(
                command=["bash", "-c", 'echo "$GREETING $EXPORTED"'],
                env_to_set={"GREETING": "hello"},
                srun_export_env={"EXPORTED": "world"},
                output=str(out),
            )
        )
        assert proc.wait(timeout=10) == 0
        assert out.read_text().strip() == "hello world"

    def test_named_host_step_is_signalled_through_its_process_group(self, docker, cluster, tmp_path):
        cluster(launcher="docker")
        proc = docker.launch(LaunchSpec(command=["sleep", "60"], step_name="sleeper", output=str(tmp_path / "s.out")))
        try:
            assert docker.list_step_ids() == {"sleeper": str(proc.pid)}
            assert docker.signal_step("sleeper", "TERM")
            assert proc.wait(timeout=10) == -15
            assert docker.list_step_ids() == {}
            assert not docker.signal_step("sleeper", "TERM")
        finally:
            if proc.poll() is None:
                proc.kill()

    def test_unknown_step_falls_back_to_the_caller(self, docker):
        assert not docker.signal_step("never-launched", "TERM")


class TestLocalPlacement:
    def test_every_role_is_this_host(self, docker):
        nodes = docker.nodes()
        host = socket.gethostname()
        assert (nodes.head, nodes.bench, nodes.infra, nodes.worker) == (host, host, host, (host,))

    def test_dedicated_roles_need_a_second_node(self):
        with pytest.raises(ValueError, match="at least 2 nodes"):
            Nodes.from_nodelist(["only-node"], frontend_dedicated_node=True)

    def test_job_id_comes_from_srtctl_job_id(self, docker):
        assert docker.job_id() == "docker-test"

    def test_submit_hands_out_distinct_ids(self, docker, tmp_path):
        first = docker.submit(tmp_path / "s.sh")
        time.sleep(0.002)
        assert first.startswith("docker-") and first != docker.submit(tmp_path / "s.sh")

    def test_start_runs_the_staged_script_without_slurm(self, docker, tmp_path, monkeypatch):
        monkeypatch.setenv("SLURM_JOB_ID", "999")
        (tmp_path / "sbatch_script.sh").write_text('echo "job=${SLURM_JOB_ID:-$SRTCTL_JOB_ID}"\nexit 3\n')
        assert docker.start("docker-1", tmp_path) == 3
        assert (tmp_path / "logs" / "sweep_docker-1.log").read_text() == "job=docker-1\n"


class TestLocalValidation:
    def test_single_node_disagg_is_accepted(self, tmp_path, cluster):
        cluster(launcher="docker")
        assert DockerLauncher().validate(_config(tmp_path, SINGLE_NODE_DISAGG)) == []

    def test_multi_node_and_enroot_files_are_rejected(self, tmp_path, cluster):
        cluster(launcher="docker")
        image = tmp_path / "vllm.sqsh"
        image.write_text("")
        data = {
            **SINGLE_NODE_DISAGG,
            "model": {**SINGLE_NODE_DISAGG["model"], "container": str(image)},
            "roles": {"prefill": {"nodes": 1, "workers": 1}, "decode": {"nodes": 1, "workers": 1}},
        }
        problems = DockerLauncher().validate(_config(tmp_path, data))
        assert any("needs 2 nodes" in p for p in problems)
        assert any("enroot image file" in p for p in problems)

    def test_mpi_step_engines_are_rejected(self, tmp_path, cluster):
        cluster(launcher="docker")
        data = {
            **SINGLE_NODE_DISAGG,
            "frontend": {"type": "dynamo"},
            "engine": "trtllm",
            "roles": {"agg": {"nodes": 1, "workers": 1, "gpus": 4}},
        }
        problems = DockerLauncher().validate(_config(tmp_path, data))
        assert any("multi-task MPI step" in p for p in problems)

    def test_slurm_accepts_everything(self, tmp_path):
        assert SlurmLauncher().validate(_config(tmp_path, SINGLE_NODE_DISAGG)) == []

    def test_dry_run_refuses_an_unsupported_recipe(self, tmp_path, cluster):
        from srtctl.cli.submit import submit_with_orchestrator

        cluster(launcher="docker")
        data = {**SINGLE_NODE_DISAGG, "roles": {"agg": {"nodes": 2, "workers": 1}}}
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(data))
        with pytest.raises(SrtFailure, match="cannot run under launcher: docker"):
            submit_with_orchestrator(config_path=path, config=SrtConfig.from_yaml(path), dry_run=True)


def test_mock_sweep_under_docker_launcher_places_everything_on_this_host(tmp_path, cluster):
    """The real orchestrator, with only process launches faked, carves its nodes from this machine."""
    cluster(launcher="docker")
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(SINGLE_NODE_DISAGG))
    launches: list[dict] = []
    exit_code = run_mock_sweep(
        config_path=path,
        output_dir=tmp_path / "out",
        job_id="docker-mock",
        options=MockOptions(phase_pause_s=0, on_srun=launches.append),
    )
    assert exit_code == 0
    host = socket.gethostname()
    placed = {node for launch in launches for node in launch.get("nodelist") or ()}
    assert placed == {host}


def test_subprocess_is_not_left_running(docker, cluster, tmp_path):
    cluster(launcher="docker")
    proc = docker.launch(LaunchSpec(command=["true"], step_name="quick", output=str(tmp_path / "q.out")))
    assert proc.wait(timeout=10) == 0
    assert isinstance(proc, subprocess.Popen)


REFUSAL_CONTEXT = "sbatch: error: CPU count per node can not be satisfied\n"


def _sbatch_error(stderr: str, returncode: int = 1, stdout: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(["sbatch"], returncode, stdout=stdout, stderr=stderr)


@pytest.mark.parametrize(
    ("message", "subcode"),
    [
        (
            "Requested time limit is invalid (missing or exceeds some limit)",
            "ESLURM_INVALID_TIME_LIMIT",
        ),
        (
            "Invalid account or account/partition combination specified",
            "ESLURM_INVALID_ACCOUNT",
        ),
        ("Requested node configuration is not available", "ESLURM_REQUESTED_NODE_CONFIG_UNAVAILABLE"),
    ],
)
def test_sbatch_refusal_is_rejected_with_subcode(message, subcode):
    stderr = f"{REFUSAL_CONTEXT}sbatch: error: Batch job submission failed: {message}\n"
    with patch("subprocess.run", return_value=_sbatch_error(stderr)), pytest.raises(SrtFailure) as excinfo:
        SlurmLauncher().submit(Path("job.sh"))
    failure = excinfo.value
    assert failure.code is FailureCode.SBATCH_REJECTED
    assert failure.subcode == subcode
    assert failure.message == "Slurm rejected the job"
    assert failure.cause.message == stderr.strip()
    assert failure.cause.return_code == 1
    assert failure.cause.producer == "sbatch"


@pytest.mark.parametrize(
    "stderr",
    [
        "sbatch: error: Batch job submission failed: Socket timed out on send/recv operation",
        "sbatch: error: Batch job submission failed: Unable to contact slurm controller (connect failure)",
        "sbatch: error: Batch job submission failed: Something nobody listed",
        "sbatch: error: Batch job submission failed: Communication connection failure",
        "sbatch: error: Batch job submission failed: Zero Bytes were transmitted or received",
    ],
)
def test_unlisted_or_communication_error_is_submission_failed(stderr):
    with patch("subprocess.run", return_value=_sbatch_error(stderr)), pytest.raises(SrtFailure) as excinfo:
        SlurmLauncher().submit(Path("job.sh"))
    assert excinfo.value.code is FailureCode.SUBMISSION_FAILED
    assert excinfo.value.subcode is None
    assert excinfo.value.message == "sbatch failed"


@pytest.mark.parametrize(
    "stdout",
    [
        "Submitted batch job 42\n",
        "Submitted batch job 42\r\n",
        "Submitted batch job 42 \n",
        "Submitted batch job 42 on cluster west\n",
        "42\n",
        "42;west\r\n",
    ],
)
def test_sbatch_job_id_from_every_output_format(stdout):
    with patch("subprocess.run", return_value=MagicMock(stdout=stdout, stderr="")):
        assert SlurmLauncher().submit(Path("job.sh")) == "42"


def test_sbatch_job_id_is_kept_when_sbatch_exits_nonzero():
    result = _sbatch_error("sbatch: error: job 42 failed\n", stdout="Submitted batch job 42\n")
    with patch("subprocess.run", return_value=result):
        assert SlurmLauncher().submit(Path("job.sh")) == "42"


def test_sbatch_without_job_id_is_submission_failed_with_stdout():
    result = _sbatch_error("", returncode=0, stdout="weird")
    with patch("subprocess.run", return_value=result), pytest.raises(SrtFailure) as excinfo:
        SlurmLauncher().submit(Path("job.sh"))
    assert excinfo.value.code is FailureCode.SUBMISSION_FAILED
    assert excinfo.value.message == "sbatch did not report a job id"
    assert excinfo.value.cause.message == "weird"
    assert excinfo.value.cause.return_code == 0


def test_sbatch_missing_binary_is_submission_failed():
    with patch("subprocess.run", side_effect=FileNotFoundError("sbatch")), pytest.raises(SrtFailure) as excinfo:
        SlurmLauncher().submit(Path("job.sh"))
    assert excinfo.value.code is FailureCode.SUBMISSION_FAILED
    assert excinfo.value.message == "Could not run sbatch"
    assert excinfo.value.cause.message == "sbatch"


def test_silent_sbatch_failure_omits_cause_message():
    failure = launcher_mod.sbatch_failure(1, "", "")
    assert failure.message == "sbatch failed"
    assert "message" not in failure.record()["cause"]
