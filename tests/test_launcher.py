# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``core/launcher.py``: launcher selection, the Docker and host launchers, and their validation."""

from __future__ import annotations

import json
import os
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from marshmallow import ValidationError

from srtctl.benchmarks import get_runner
from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.cli.submit import validate_setup
from srtctl.contract.failures import FailureCode, SrtFailure
from srtctl.core import launcher as launcher_mod
from srtctl.core.config import cluster_host_exclusive, load_config
from srtctl.core.docker import DockerLauncher
from srtctl.core.host import (
    HOST_PATH_ENV,
    HOST_VIRTUAL_ENV_ENV,
    ContainerPaths,
    HostLauncher,
    after_login,
    host_environment,
    scope_options,
)
from srtctl.core.host_lease import acquire_host_lease, host_lease_holder
from srtctl.core.launcher import JobClaim, LaunchSpec, SlurmLauncher, get_launcher, launchers
from srtctl.core.provision import cache_root
from srtctl.core.runtime import Nodes
from srtctl.core.schema import RuntimeConfig, SrtConfig
from srtctl.core.slurm import get_hostname_ip, start_srun_process
from srtctl.mock import MockOptions, run_mock_sweep
from tests.test_provision import _tarball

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

    def test_mount_options_stay_on_the_mount_not_on_the_linked_path(self, docker, cluster, tmp_path):
        """``/draft:ro`` is the path ``/draft`` mounted read-only, not a path named ``/draft:ro``."""
        cluster(launcher="docker")
        hub = tmp_path / "hub"
        for name in ("a", "b"):
            snapshot = hub / f"models--org--{name}" / "snapshots" / "rev"
            snapshot.mkdir(parents=True)
            (hub / f"models--org--{name}" / "blobs").mkdir()
            (hub / f"models--org--{name}" / "blobs" / "abc").write_text("weights")
            (snapshot / "model.safetensors").symlink_to("../../blobs/abc")
        a, b = (hub / f"models--org--{name}" / "snapshots" / "rev" for name in ("a", "b"))
        spec = LaunchSpec(command=["serve"], container_image="img:1", container_mounts={a: Path("/drafts/a:ro")})
        cmd = docker.docker_command(spec, "c")
        root = os.path.realpath(hub / "models--org--a")
        assert f"-v {root}:{root}:ro" in " ".join(cmd)
        assert cmd[-1] == f"mkdir -p /drafts && ln -sfnT {os.path.realpath(a)} /drafts/a && exec serve"

        # One root serving a read-only and a writable mount stays writable.
        (b / "sibling").symlink_to("../../../models--org--a/blobs/abc")
        both = LaunchSpec(
            command=["serve"], container_image="img:1", container_mounts={a: Path("/a:ro"), b: Path("/b")}
        )
        joined = " ".join(docker.docker_command(both, "c"))
        real_hub = os.path.realpath(hub)
        assert f"-v {real_hub}:{real_hub} " in joined and f"-v {root}:{root}:ro" in joined

    def test_a_root_the_image_provides_is_never_mounted_over_it(self, docker, cluster, tmp_path, monkeypatch):
        """A host library directory links into its parent; mounting that parent at its own
        path would put the host's /usr over the container's."""
        cluster(launcher="docker")
        usr = tmp_path / "usr"
        libs = usr / "lib" / "x86_64-linux-gnu"
        libs.mkdir(parents=True)
        (usr / "share").mkdir()
        (usr / "share" / "data").write_text("x")
        (libs / "data").symlink_to("../../share/data")
        monkeypatch.setattr(type(docker), "_SYSTEM_TREES", (os.path.realpath(usr),))
        spec = LaunchSpec(command=["true"], container_image="img:1", container_mounts={libs: Path("/host-usr-lib:ro")})
        cmd = docker.docker_command(spec, "c")
        assert f"-v {libs}:/host-usr-lib:ro" in " ".join(cmd)
        assert f"{os.path.realpath(usr)}:{os.path.realpath(usr)}" not in " ".join(cmd)
        assert cmd[-1] == "exec true"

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


@pytest.fixture
def host(monkeypatch, tmp_path) -> Iterator[HostLauncher]:
    """A host launcher whose scratch directory lands under ``tmp_path / "tmp"``, on a machine without user scopes."""
    monkeypatch.setenv("SRTCTL_JOB_ID", "host-test")
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr("srtctl.core.host.tempfile.gettempdir", lambda: str(tmp_path / "tmp"))
    monkeypatch.setattr("srtctl.core.host.scope_options", lambda: None)
    launcher = HostLauncher()
    yield launcher
    launcher._at_exit()


class TestHostSelection:
    def test_host_from_cluster_config(self, cluster):
        cluster(launcher="host")
        assert isinstance(get_launcher(), HostLauncher)

    def test_every_launcher_name_is_an_allowed_cluster_value(self):
        from typing import get_args, get_type_hints

        from srtctl.core.schema import ClusterConfig

        allowed = set(get_args(get_type_hints(ClusterConfig)["launcher"]))
        assert set(launchers()) == allowed == {"slurm", "docker", "host"}

    def test_hostname_resolution_is_loopback_under_host(self, cluster):
        cluster(launcher="host")
        assert get_hostname_ip("any-host", "ib0") == "127.0.0.1"


HOST_MOUNTS = {
    Path("/home/me/outputs/7/logs"): Path("/logs"),
    Path("/data/qwen"): Path("/model"),
    Path("/home/me/srt-slurm/configs"): Path("/configs"),
    Path("/scratch/stage"): Path("/scratch/stage"),
}


class TestContainerPaths:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("/model", "/data/qwen"),
            ("/logs/sa-bench/result.json", "/home/me/outputs/7/logs/sa-bench/result.json"),
            ("--model-path=/model", "--model-path=/data/qwen"),
            ("PATH=/configs:$PATH", "PATH=/home/me/srt-slurm/configs:$PATH"),
            (
                "export LOG='/logs/x' && cat \"/logs/y\"",
                "export LOG='/home/me/outputs/7/logs/x' && cat \"/home/me/outputs/7/logs/y\"",
            ),
            ("tee $(ls /logs)", "tee $(ls /home/me/outputs/7/logs)"),
            ("curl -d @/logs/x", "curl -d @/home/me/outputs/7/logs/x"),
        ],
    )
    def test_container_paths_become_host_paths(self, text, expected):
        assert ContainerPaths(HOST_MOUNTS).to_host(text) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "/models/other",  # a longer path segment
            "/data/logs/old",  # inside another path
            "http://127.0.0.1:8000/model",  # a URL
            "/v1/models",
            "/logs.bak",
            "/scratch/stage/qwen",  # mounted at its own path
        ],
    )
    def test_lookalikes_are_left_alone(self, text):
        assert ContainerPaths(HOST_MOUNTS).to_host(text) == text

    def test_a_rewritten_path_is_not_rewritten_again(self):
        paths = ContainerPaths({Path("/srv/model"): Path("/model"), Path("/x/model"): Path("/srv")})
        assert paths.to_host("/model /srv") == "/srv/model /x/model"

    @pytest.mark.parametrize("options", ["ro", "rw", "ro,rslave"])
    def test_mount_options_are_not_part_of_the_container_path(self, options):
        paths = ContainerPaths({Path("/scratch/ds"): Path(f"/data:{options}")})
        assert paths.to_host("--dataset /data/x.json --root=/data") == "--dataset /scratch/ds/x.json --root=/scratch/ds"

    def test_a_directory_mounted_at_its_own_path_stays_itself_below_another_mount(self):
        paths = ContainerPaths({Path("/scratch/ds"): Path("/data"), Path("/data/cache"): Path("/data/cache")})
        assert paths.to_host("/data/x /data/cache/y /data/cached") == "/scratch/ds/x /data/cache/y /scratch/ds/cached"

    def test_no_mounts_leave_text_unchanged(self):
        assert ContainerPaths(None).to_host("/logs/x") == "/logs/x"


class TestHostCommand:
    def test_command_runs_on_the_host_with_container_paths_rewritten(self, host, cluster):
        cluster(launcher="host", default_bash_preamble="mkdir -p /logs/cache")
        spec = LaunchSpec(
            command=["vllm", "serve", "/model", "--log-file", "/logs/worker.log"],
            container_image="vllm/vllm-openai:v0.11.0",
            container_mounts={Path("/data/qwen"): Path("/model"), Path("/home/me/outputs/7/logs"): Path("/logs")},
            env_to_set={"CUDA_VISIBLE_DEVICES": "0", "HF_HOME": "/model/.hf"},
            env_to_unset=["NCCL_DEBUG"],
            bash_preamble="cd /logs",
            step_name="worker_agg_0",
        )
        cmd, _, cwd = host.host_command(spec)
        assert cmd[:2] == ["bash", "-c"]
        assert "docker" not in cmd[2] and "vllm-openai" not in cmd[2]
        assert cmd[2] == (
            "mkdir -p /home/me/outputs/7/logs/cache && export CUDA_VISIBLE_DEVICES=0 && export HF_HOME=/data/qwen/.hf"
            " && unset -- NCCL_DEBUG && cd /home/me/outputs/7/logs"
            ' && export SRTCTL_LOGIN_PATH="$PATH"'
            " && exec vllm serve /data/qwen --log-file /home/me/outputs/7/logs/worker.log"
        )
        # Where the container's process would have started: the job's scratch directory, not the checkout.
        assert cwd == str(host.scratch_dir())

    def test_the_scratch_directory_is_private_and_outside_the_checkout(self, host, tmp_path):
        scratch = host.scratch_dir()
        assert scratch.parent == tmp_path / "tmp" and scratch.name.startswith("srtctl-host-test-")
        if os.name == "posix":
            assert scratch.stat().st_mode & 0o777 == 0o700
        assert host.scratch_dir() == scratch

    def test_srtctls_own_host_commands_keep_the_orchestrators_directory(self, host, cluster):
        cluster(launcher="host")
        assert host.host_command(LaunchSpec(command=["tachometer-scraper"]))[2] is None

    def test_an_application_step_without_an_image_starts_in_the_scratch_directory(self, host, cluster):
        cluster(launcher="host")
        assert host.host_command(LaunchSpec(command=["vllm"], uses_runtime=True))[2] == str(host.scratch_dir())

    def test_an_image_makes_a_step_an_application_step(self):
        assert LaunchSpec(command=["true"], container_image="img:1").uses_runtime
        assert not LaunchSpec(command=["true"]).uses_runtime

    def test_unwrapped_command_is_rewritten_argument_by_argument(self, host, cluster):
        cluster(launcher="host")
        spec = LaunchSpec(
            command=["/configs/nats-server", "-c", "/configs/nats.conf"],
            container_mounts={Path("/repo/configs"): Path("/configs")},
            use_bash_wrapper=False,
        )
        assert host.host_command(spec)[0] == [
            "bash",
            "-c",
            'exec -- "$@"',
            "bash",
            "/repo/configs/nats-server",
            "-c",
            "/repo/configs/nats.conf",
        ]

    def test_exported_env_and_workdir_are_rewritten(self, host, cluster, caplog, tmp_path):
        cluster(launcher="host")
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        spec = LaunchSpec(
            command=["true"],
            container_mounts={workspace: Path("/infmax-workspace")},
            srun_export_env={"RESULTS": "/infmax-workspace/results"},
            srun_options={"container-workdir": "/infmax-workspace", "mem": "0", "gres": "gpu:1"},
        )
        with caplog.at_level("WARNING"):
            _, env, cwd = host.host_command(spec)
        assert env["RESULTS"] == f"{workspace}/results"
        assert cwd == str(workspace)
        assert [r.getMessage() for r in caplog.records] == ["launcher: host ignores srun_options gres"]

    @pytest.mark.parametrize("image", ["vllm/vllm-openai:v0.11.0", None])
    def test_a_workdir_only_the_image_has_falls_back_with_one_warning(self, image, host, cluster, caplog, tmp_path):
        """The launch starts where it would without the option: the scratch directory, or the orchestrator's."""
        cluster(launcher="host")
        workdir = f"{tmp_path}/only-in-the-image"
        spec = LaunchSpec(
            command=["true"], container_image=image, srun_options={"container-workdir": workdir, "mem": "0"}
        )
        with caplog.at_level("WARNING"):
            cwds = [host.host_command(spec)[2] for _ in range(2)]
        assert cwds == [str(host.scratch_dir()) if image else None] * 2
        (warning,) = [r.getMessage() for r in caplog.records]
        assert f"container-workdir: {workdir}" in warning and "extra_mount" in warning

    def test_bash_wrapper_matches_slurm_without_mounts(self, cluster):
        cluster(default_bash_preamble="ulimit -n 4096", host_isolation="inherit")
        spec = LaunchSpec(command=["python", "-m", "x"], env_to_set={"A": "a b"}, bash_preamble="echo hi")
        assert HostLauncher().host_command(spec)[0] == SlurmLauncher().build_task_command(spec)

    def test_container_image_is_ignored_and_logged_once(self, host, cluster, caplog):
        cluster(launcher="host")
        with (
            patch("srtctl.core.local._ProcessGroup", return_value=MagicMock()) as popen,
            caplog.at_level("INFO"),
        ):
            for step in ("a", "b"):
                host.launch(LaunchSpec(command=["true"], container_image="img:1", step_name=step))
        assert [call.args[0][0] for call in popen.call_args_list] == ["bash", "bash"]
        ignored = [r for r in caplog.records if "ignores container image img:1" in r.getMessage()]
        assert len(ignored) == 1
        assert any("host launcher command: bash -c" in r.getMessage() for r in caplog.records)

    def test_multi_task_launch_is_rejected(self, host):
        with pytest.raises(ValueError, match="launcher: host runs one task per launch"):
            host.launch(LaunchSpec(command=["true"], ntasks=2))

    def test_other_hosts_are_rejected(self, host):
        with pytest.raises(ValueError, match="other-node"):
            host.launch(LaunchSpec(command=["true"], nodelist=["other-node"]))

    def test_a_host_path_a_shell_would_split_is_reached_through_a_symlink(self, host, cluster, tmp_path):
        cluster(launcher="host")
        model = tmp_path / "My Models" / "qwen"  # not created yet: the alias must not dangle
        spec = LaunchSpec(command=["vllm", "serve", "/model"], container_mounts={model: Path("/model")})
        cmd, _, _ = host.host_command(spec)
        alias = Path(cmd[2].rsplit(" ", 1)[1])
        assert alias.parent == host.scratch_dir()
        assert alias.is_symlink() and os.readlink(alias) == os.path.abspath(model.as_posix())
        assert model.is_dir()
        assert host.host_command(spec)[0] == cmd  # one alias per host path

    def test_a_missing_binary_fails_the_process_instead_of_the_orchestrator(self, host, cluster, tmp_path):
        """As in a container: tachometer-scraper or dcgm-exporter not installed costs that process, not the job."""
        cluster(launcher="host")
        out = tmp_path / "exporter.out"
        proc = host.launch(
            LaunchSpec(command=["no-such-exporter", "--port", "9401"], use_bash_wrapper=False, output=str(out))
        )
        assert proc.wait(timeout=10) == 127
        assert "not found" in out.read_text()


class TestHostEnvironment:
    """A host process gets this machine's Python, never srtctl's, and pip cannot install outside a virtualenv."""

    def test_pip_cannot_install_outside_a_virtualenv(self):
        assert host_environment({"PATH": "/usr/bin"}, None)["PIP_REQUIRE_VIRTUALENV"] == "1"

    def test_the_users_own_pip_setting_wins(self):
        assert host_environment({"PIP_REQUIRE_VIRTUALENV": "0"}, None)["PIP_REQUIRE_VIRTUALENV"] == "0"

    def test_srtctls_own_virtualenv_steps_aside(self, tmp_path):
        own = tmp_path / "srt-slurm" / ".venv"
        engine = tmp_path / "vllm-env" / "bin"
        base = {
            "PATH": os.pathsep.join([str(own / "bin"), str(engine), "/usr/bin"]),
            "VIRTUAL_ENV": str(own),
            "UV_PROJECT_ENVIRONMENT": str(own),
            "HOME": "/home/me",
        }
        env = host_environment(base, str(own))
        assert env["PATH"].split(os.pathsep) == [str(engine), "/usr/bin", str(own / "bin")]
        assert "VIRTUAL_ENV" not in env and "UV_PROJECT_ENVIRONMENT" not in env
        assert env["HOME"] == "/home/me"
        assert base["VIRTUAL_ENV"] == str(own)  # the caller's mapping is not modified

    def test_path_starts_again_from_the_shell_that_ran_apply(self, tmp_path):
        """What the job script (bin/, ~/.local/bin) and uv run put first goes after the user's PATH."""
        own = tmp_path / "srt-slurm" / ".venv"
        user = [str(tmp_path / "vllm-env" / "bin"), "/usr/bin"]
        added = [str(tmp_path / "srt-slurm" / "bin"), str(tmp_path / "home" / ".local" / "bin")]
        base = {"PATH": os.pathsep.join([str(own / "bin"), *added, *user]), HOST_PATH_ENV: os.pathsep.join(user)}
        env = host_environment(base, str(own))
        assert env["PATH"].split(os.pathsep) == [*user, *added, str(own / "bin")]
        assert HOST_PATH_ENV not in env

    def test_the_users_virtualenv_comes_back(self, tmp_path):
        """uv run replaced it with srtctl's; uv pip install must target the same environment pip does."""
        own = tmp_path / "srt-slurm" / ".venv"
        engine = tmp_path / "vllm-env"
        base = {"VIRTUAL_ENV": str(own), HOST_VIRTUAL_ENV_ENV: str(engine)}
        env = host_environment(base, str(own))
        assert env["VIRTUAL_ENV"] == str(engine) and HOST_VIRTUAL_ENV_ENV not in env
        # None active when apply ran, or apply itself ran from srtctl's virtualenv: none comes back.
        assert "VIRTUAL_ENV" not in host_environment({"VIRTUAL_ENV": str(own), HOST_VIRTUAL_ENV_ENV: ""}, str(own))
        assert "VIRTUAL_ENV" not in host_environment({HOST_VIRTUAL_ENV_ENV: str(own)}, str(own))

    def test_uv_run_apply_hides_the_users_virtualenv_and_path_finds_it(self, tmp_path):
        """`uv run srtctl apply` (the README's command) sets VIRTUAL_ENV to srtctl's before srtctl can see the user's."""
        own = tmp_path / "srt-slurm" / ".venv"
        engine = tmp_path / "vllm-env"
        (engine / "bin").mkdir(parents=True)
        (engine / "bin" / "python3").write_text("")
        (engine / "pyvenv.cfg").write_text("home = /usr/bin\n")
        apply_path = [str(own / "bin"), str(engine / "bin"), "/usr/bin"]
        base = {
            "PATH": os.pathsep.join([str(tmp_path / "srt-slurm" / "bin"), str(own / "bin"), *apply_path]),
            "VIRTUAL_ENV": str(own),
            HOST_PATH_ENV: os.pathsep.join(apply_path),
            HOST_VIRTUAL_ENV_ENV: str(own),
        }
        env = host_environment(base, str(own))
        assert env["VIRTUAL_ENV"] == str(engine)
        assert env["PATH"].split(os.pathsep)[0] == str(engine / "bin")
        # A python3 that is not a virtualenv's (system, Homebrew, conda) names none.
        (engine / "pyvenv.cfg").unlink()
        assert "VIRTUAL_ENV" not in host_environment(base, str(own))

    def test_another_virtualenv_is_left_alone(self, tmp_path):
        engine = tmp_path / "vllm-env"
        base = {"PATH": os.pathsep.join([str(engine / "bin"), "/usr/bin"]), "VIRTUAL_ENV": str(engine)}
        env = host_environment(base, str(tmp_path / "srt-slurm" / ".venv"))
        assert env["PATH"] == base["PATH"] and env["VIRTUAL_ENV"] == str(engine)

    def test_every_launch_starts_from_it(self, host, cluster, monkeypatch):
        cluster(launcher="host")
        monkeypatch.delenv("PIP_REQUIRE_VIRTUALENV", raising=False)
        _, env, _ = host.host_command(LaunchSpec(command=["true"]))
        assert env["PIP_REQUIRE_VIRTUALENV"] == "1"


class TestHostProcesses:
    def test_process_runs_with_rewritten_paths_and_writes_output(self, host, cluster, tmp_path):
        cluster(launcher="host")
        logs = tmp_path / "logs"
        logs.mkdir()
        out = logs / "worker.out"
        proc = host.launch(
            LaunchSpec(
                command=["bash", "-c", 'echo "$GREETING $EXPORTED" > /logs/marker && echo done'],
                container_image="ignored:1",
                container_mounts={logs: Path("/logs")},
                env_to_set={"GREETING": "hello"},
                srun_export_env={"EXPORTED": "world"},
                output=str(out),
            )
        )
        assert proc.wait(timeout=10) == 0
        assert (logs / "marker").read_text().strip() == "hello world"
        assert out.read_text().strip() == "done"

    def test_a_read_only_mount_reaches_its_host_directory(self, host, cluster, tmp_path):
        """``extra_mount: ["<host>:/srt-test-data:ro"]``."""
        cluster(launcher="host")
        dataset = tmp_path / "ds"
        dataset.mkdir()
        (dataset / "x.txt").write_text("rows\n")
        out = tmp_path / "cat.out"
        proc = host.launch(
            LaunchSpec(
                command=["cat", "/srt-test-data/x.txt"],
                container_mounts={dataset: Path("/srt-test-data:ro")},
                output=str(out),
            )
        )
        assert proc.wait(timeout=10) == 0, out.read_text()
        assert out.read_text() == "rows\n"

    def test_a_workdir_only_the_image_has_does_not_stop_the_launch(self, host, cluster, tmp_path):
        cluster(launcher="host")
        out = tmp_path / "pwd.out"
        proc = host.launch(
            LaunchSpec(
                command=["pwd", "-P"],
                container_image="ignored:1",
                srun_options={"container-workdir": "/srt-test-only-in-the-image"},
                output=str(out),
            )
        )
        assert proc.wait(timeout=10) == 0
        assert out.read_text().strip() == os.path.realpath(host.scratch_dir())

    def test_a_signal_handler_can_use_the_launcher_its_thread_was_using(self, host, cluster):
        """The handler cleans up on the main thread, which the signal may have caught inside the launcher."""
        cluster(launcher="host")
        with host._lock:
            assert host._lock.acquire(blocking=False)
            host._lock.release()
            assert host.list_step_ids() == {}

    def test_paths_a_shell_would_split_still_work(self, host, cluster, tmp_path):
        cluster(launcher="host")
        logs = tmp_path / "My Runs" / "it's logs"
        logs.mkdir(parents=True)
        out = tmp_path / "o.out"
        proc = host.launch(
            LaunchSpec(
                command=["bash", "-c", "echo ok > /logs/marker && cp /logs/marker '/logs/copy'"],
                container_mounts={logs: Path("/logs")},
                bash_preamble="cd /logs",
                output=str(out),
            )
        )
        assert proc.wait(timeout=10) == 0, out.read_text()
        assert (logs / "marker").read_text() == "ok\n" and (logs / "copy").exists()

    def test_what_an_exited_process_leaves_running_is_stopped(self, host, cluster, tmp_path):
        cluster(launcher="host")
        child = tmp_path / "child.pid"
        proc = host.launch(
            LaunchSpec(
                command=["bash", "-c", f"sleep 300 & echo $! > {shlex.quote(child.as_posix())}"],
                step_name="engine",
                output=str(tmp_path / "e.out"),
            )
        )
        assert proc.wait(timeout=10) == 0
        assert _gone_within(int(child.read_text()))

    def test_groups_still_running_after_cleanup_are_stopped(self, host, cluster, tmp_path):
        cluster(launcher="host")
        polite = host.launch(LaunchSpec(command=["sleep", "300"], output=str(tmp_path / "p.out")))
        ready = tmp_path / "stubborn.ready"
        stubborn = host.launch(
            LaunchSpec(
                command=["bash", "-c", f"trap '' TERM; touch {shlex.quote(ready.as_posix())}; sleep 300"],
                output=str(tmp_path / "s.out"),
            )
        )
        deadline = time.monotonic() + 10
        while not ready.exists() and time.monotonic() < deadline:  # SIGTERM before the trap would just kill it
            time.sleep(0.05)
        host.stop_leftovers(grace=1)
        assert polite.poll() == -15
        assert stubborn.poll() == -9

    def test_the_pip_guard_reaches_the_process(self, host, cluster, tmp_path, monkeypatch):
        cluster(launcher="host")
        monkeypatch.delenv("PIP_REQUIRE_VIRTUALENV", raising=False)
        out = tmp_path / "guard.out"
        proc = host.launch(LaunchSpec(command=["bash", "-c", 'echo "$PIP_REQUIRE_VIRTUALENV"'], output=str(out)))
        assert proc.wait(timeout=10) == 0
        assert out.read_text().strip() == "1"

    def test_named_step_is_signalled_through_its_process_group(self, host, cluster, tmp_path):
        cluster(launcher="host")
        proc = host.launch(LaunchSpec(command=["sleep", "60"], step_name="worker", output=str(tmp_path / "w.out")))
        try:
            assert host.list_step_ids() == {"worker": str(proc.pid)}
            assert host.signal_step("worker", "TERM")
            assert proc.wait(timeout=10) == -15
            assert host.list_step_ids() == {}
        finally:
            if proc.poll() is None:
                proc.kill()


class TestHostJob:
    def test_every_role_is_this_host(self, host):
        nodes = host.nodes()
        this = socket.gethostname()
        assert (nodes.head, nodes.bench, nodes.infra, nodes.worker) == (this, this, this, (this,))

    def test_job_id_and_submitted_ids(self, host, tmp_path):
        assert host.job_id() == "host-test"
        assert host.submit(tmp_path / "s.sh").startswith("host-")

    def test_start_runs_the_staged_script_without_slurm(self, host, tmp_path, monkeypatch):
        monkeypatch.setenv("SLURM_JOB_ID", "999")
        (tmp_path / "sbatch_script.sh").write_text('echo "job=${SLURM_JOB_ID:-$SRTCTL_JOB_ID}"\n')
        assert host.start("host-1", tmp_path) == 0
        assert (tmp_path / "logs" / "sweep_host-1.log").read_text() == "job=host-1\n"

    def test_start_hands_the_job_this_shells_path_and_virtualenv(self, host, tmp_path, monkeypatch):
        monkeypatch.setenv("VIRTUAL_ENV", "/opt/vllm-env")
        (tmp_path / "sbatch_script.sh").write_text(f'echo "${HOST_PATH_ENV}"\necho "${HOST_VIRTUAL_ENV_ENV}"\n')
        assert host.start("host-2", tmp_path) == 0
        lines = (tmp_path / "logs" / "sweep_host-2.log").read_text().splitlines()
        assert lines == [os.environ["PATH"], "/opt/vllm-env"]

    def test_status_hint_finds_the_job_by_id(self, host):
        assert "grep -F -- host-1" in host.status_hint("host-1")


class TestHostSetup:
    """`srtctl apply` under host asks for uv (and etcd/NATS when used), not the Linux binaries of make setup."""

    @pytest.fixture
    def source(self, tmp_path, monkeypatch) -> Path:
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
        source = tmp_path / "srt-slurm"
        source.mkdir()
        return source

    def test_uv_on_path_is_enough_without_a_discovery_plane(self, tmp_path, cluster, monkeypatch, source):
        cluster(launcher="host")
        monkeypatch.setattr("srtctl.core.host.shutil.which", lambda name: f"/opt/homebrew/bin/{name}")
        config = _config(tmp_path, SINGLE_NODE_DISAGG)
        assert HostLauncher().setup_problems(source, config) == []
        validate_setup(source, config)

    def test_missing_uv_is_reported(self, tmp_path, cluster, monkeypatch, source):
        cluster(launcher="host")
        monkeypatch.setattr("srtctl.core.host.shutil.which", lambda name: None)
        config = _config(tmp_path, SINGLE_NODE_DISAGG)
        problems = HostLauncher().setup_problems(source, config)
        assert len(problems) == 1 and problems[0].startswith("uv")
        with pytest.raises(SrtFailure, match="uv") as failed:
            validate_setup(source, config)
        assert failed.value.code is FailureCode.SETUP_INCOMPLETE
        (tmp_path / "home" / ".local" / "bin").mkdir(parents=True)
        (tmp_path / "home" / ".local" / "bin" / "uv").write_text("")
        assert HostLauncher().setup_problems(source, config) == []

    def test_a_dynamo_frontend_needs_its_critical_services_binaries(self, tmp_path, cluster, monkeypatch, source):
        cluster(launcher="host")
        monkeypatch.setattr("srtctl.core.host.shutil.which", lambda name: f"/opt/homebrew/bin/{name}")
        dynamo = {**SINGLE_NODE_DISAGG, "frontend": {"type": "dynamo"}, "dynamo": {"install": False}}
        problems = HostLauncher().setup_problems(source, _config(tmp_path, dynamo))
        # Only the services this recipe runs: etcd for discovery (no NATS on its request plane) and the collector.
        assert {problem.split(",")[0] for problem in problems} == {"configs/etcd", "configs/otelcol-contrib"}
        # A service the recipe switches off is not required; one it merely makes non-critical still is,
        # since the collector checks for its binary before it launches.
        without_otel = {**dynamo, "services": [{"name": "otel-collector", "type": "otel-collector", "enabled": False}]}
        problems = HostLauncher().setup_problems(source, _config(tmp_path, without_otel))
        assert {problem.split(",")[0] for problem in problems} == {"configs/etcd"}
        optional_otel = {
            **dynamo,
            "services": [{"name": "otel-collector", "type": "otel-collector", "critical": False}],
        }
        problems = HostLauncher().setup_problems(source, _config(tmp_path, optional_otel))
        assert "configs/otelcol-contrib" in {problem.split(",")[0] for problem in problems}

    def test_slurm_still_needs_make_setup(self, tmp_path, cluster, source):
        cluster()
        with pytest.raises(SrtFailure) as failed:
            validate_setup(source, _config(tmp_path, SINGLE_NODE_DISAGG))
        assert failed.value.code is FailureCode.SETUP_INCOMPLETE


class TestHostValidation:
    def test_single_node_recipe_is_accepted(self, tmp_path, cluster):
        cluster(launcher="host")
        assert HostLauncher().validate(_config(tmp_path, SINGLE_NODE_DISAGG)) == []

    def test_an_enroot_image_file_is_not_an_error(self, tmp_path, cluster):
        """The image is never used, so a .sqsh path (a Slurm recipe as is) does not block the run."""
        cluster(launcher="host")
        image = tmp_path / "vllm.sqsh"
        image.write_text("")
        data = {**SINGLE_NODE_DISAGG, "model": {**SINGLE_NODE_DISAGG["model"], "container": str(image)}}
        assert HostLauncher().validate(_config(tmp_path, data)) == []

    def test_multi_node_and_mpi_step_engines_are_rejected(self, tmp_path, cluster):
        cluster(launcher="host")
        two_nodes = {**SINGLE_NODE_DISAGG, "roles": {"agg": {"nodes": 2, "workers": 1}}}
        assert any(
            "launcher: host runs on one machine" in p for p in HostLauncher().validate(_config(tmp_path, two_nodes))
        )
        trtllm = {
            **SINGLE_NODE_DISAGG,
            "frontend": {"type": "dynamo"},
            "engine": "trtllm",
            "roles": {"agg": {"nodes": 1, "workers": 1, "gpus": 4}},
        }
        problems = HostLauncher().validate(_config(tmp_path, trtllm))
        assert any("which launcher: host does not support" in p for p in problems)

    def test_installing_dynamo_is_rejected(self, tmp_path, cluster):
        """The install and its done-marker would land in the user's own Python and outlive the job."""
        cluster(launcher="host")
        dynamo = {**SINGLE_NODE_DISAGG, "frontend": {"type": "dynamo"}}
        assert any("set dynamo.install: false" in p for p in HostLauncher().validate(_config(tmp_path, dynamo)))
        preinstalled = {**dynamo, "dynamo": {"install": False}}
        assert HostLauncher().validate(_config(tmp_path, preinstalled)) == []

    def test_ai_analysis_is_rejected(self, tmp_path, cluster):
        """It curl-installs Claude Code and gh into the home directory."""
        cluster(launcher="host", reporting={"ai_analysis": {"enabled": True}})
        problems = HostLauncher().validate(_config(tmp_path, SINGLE_NODE_DISAGG))
        assert any("set reporting.ai_analysis.enabled: false" in p for p in problems)
        cluster(launcher="host", reporting={"ai_analysis": {"enabled": False}})
        assert HostLauncher().validate(_config(tmp_path, SINGLE_NODE_DISAGG)) == []

    def test_s3_upload_is_rejected(self, tmp_path, cluster):
        """It pip-installs awscli into the user's virtualenv, or fails after the run without one."""
        reporting = {"s3": {"bucket": "logs"}}
        cluster(launcher="host", reporting=reporting)
        config = _config(tmp_path, SINGLE_NODE_DISAGG)
        (problem,) = HostLauncher().validate(config)
        assert "remove reporting.s3" in problem
        cluster(launcher="docker", reporting=reporting)
        assert DockerLauncher().validate(config) == []

    def test_benchmarks_whose_script_needs_a_container_are_rejected(self, tmp_path, cluster):
        cluster(launcher="host")
        bench = {"type": "sa-bench", "isl": 128, "osl": 128, "concurrencies": [1]}
        config = _config(tmp_path, {**SINGLE_NODE_DISAGG, "benchmark": bench})
        (problem,) = HostLauncher().validate(config)
        assert "benchmark.type: sa-bench" in problem and "/logs" in problem and "custom" in problem
        assert DockerLauncher().validate(config) == []
        # Serve-only never starts the benchmark.
        assert HostLauncher().validate(config, serve_only=True) == []
        for works in ({"type": "manual"}, {**bench, "type": "sglang-bench"}):
            assert HostLauncher().validate(_config(tmp_path, {**SINGLE_NODE_DISAGG, "benchmark": works})) == []

    def test_dry_run_refuses_a_container_only_benchmark_unless_serve_only(self, tmp_path, cluster):
        from srtctl.cli.submit import submit_with_orchestrator

        cluster(launcher="host")
        bench = {"type": "sa-bench", "isl": 128, "osl": 128, "concurrencies": [1]}
        config = _config(tmp_path, {**SINGLE_NODE_DISAGG, "benchmark": bench})
        with pytest.raises(SrtFailure, match="(?s)cannot run under launcher: host.*sa-bench"):
            submit_with_orchestrator(tmp_path / "recipe.yaml", config=config, dry_run=True)
        submit_with_orchestrator(tmp_path / "recipe.yaml", config=config, dry_run=True, serve_only=True)


def test_mock_sweep_under_host_launcher_places_everything_on_this_host(tmp_path, cluster):
    """The real orchestrator, with only process launches faked, carves its nodes from this machine."""
    cluster(launcher="host")
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(SINGLE_NODE_DISAGG))
    launches: list[dict] = []
    with patch.object(HostLauncher, "stop_leftovers") as stop_leftovers:
        exit_code = run_mock_sweep(
            config_path=path,
            output_dir=tmp_path / "out",
            job_id="host-mock",
            options=MockOptions(phase_pause_s=0, on_srun=launches.append),
        )
    assert exit_code == 0
    placed = {node for launch in launches for node in launch.get("nodelist") or ()}
    assert placed == {socket.gethostname()}
    stop_leftovers.assert_called_once_with()


@pytest.mark.parametrize(("launcher", "probed"), [("host", "127.0.0.1"), ("docker", "127.0.0.1"), ("slurm", "node0")])
def test_readiness_probes_a_host_that_resolves(tmp_path, cluster, launcher, probed):
    """A Mac's own hostname has no DNS or /etc/hosts entry: probing it never succeeds, however healthy the server is."""
    cluster(launcher=launcher)
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump({**SINGLE_NODE_DISAGG, "benchmark": {"type": "manual"}}))
    wait_for_service_ready = SweepOrchestrator._wait_for_service_ready
    hosts: list[str] = []

    def check_readiness(orchestrator, stop_event, registry=None):
        with patch(
            "srtctl.cli.mixins.benchmark_stage.wait_for_model",
            side_effect=lambda *, host, **_: hosts.append(host) or True,
        ):
            return wait_for_service_ready(orchestrator, stop_event, registry)

    with (
        patch("srtctl.core.local.socket.gethostname", return_value="unresolvable-mac"),
        patch.object(SweepOrchestrator, "_wait_for_service_ready", check_readiness),
    ):
        exit_code = run_mock_sweep(
            config_path=path,
            output_dir=tmp_path / "out",
            job_id=f"{launcher}-mock",
            options=MockOptions(phase_pause_s=0, nodelist=("node0",), end_manual_hold=True),
        )
    assert exit_code == 0
    assert hosts == [probed]


# An image that exists on a Slurm cluster and not on this machine.
MISSING_IMAGE = "/nonexistent/cluster/vllm.sqsh"
HOST_EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "host" / "vllm-agg-1gpu.yaml"

# Every kind of image `launcher: host` ignores: what each case adds to the host example, the
# preflight errors it gets under slurm (proving the recipe really names a missing image of that
# kind), and the image files the job's launches still name.
IGNORED_IMAGES = {
    "model": ({}, {"container-not-available"}, {"vllm.sqsh"}),
    "tachometer": (
        {
            "observability": {
                "tachometer": {
                    "enabled": True,
                    "dcgm_exporter": {"container_image": "/nonexistent/cluster/dcgm.sqsh", "port": 9401},
                    "node_exporter": {"container_image": "/nonexistent/cluster/node.sqsh", "port": 9101},
                }
            }
        },
        {"container-not-available", "tachometer-container-not-available"},
        {"vllm.sqsh", "dcgm.sqsh", "node.sqsh"},
    ),
    "power-telemetry": (
        {
            "benchmark": {"concurrencies": [8]},
            "telemetry": {
                "enabled": True,
                "collect_interval_ms": 1000,
                "storage_subdir": "power",
                "startup_timeout_seconds": 0.1,  # the mock run starts no collector; do not wait the default 30 s for it
                "dcgm_exporter": {"container_image": "/nonexistent/cluster/dcgm.sqsh", "port": 9401},
            },
        },
        {"container-not-available", "telemetry-container-not-available"},
        {"vllm.sqsh", "dcgm.sqsh"},
    ),
}


def _recipe_with_missing_images(tmp_path: Path, case: str = "model", **model) -> Path:
    """The host example with ``model.container`` (and ``case``'s exporter images) on no machine here."""
    data = _without_container(yaml.safe_load(HOST_EXAMPLE.read_text()))
    data["model"].update(container=MISSING_IMAGE, **model)
    for key, value in IGNORED_IMAGES[case][0].items():
        data[key] = {**data.get(key, {}), **value}
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def _srtctl(monkeypatch, recipe: Path, command: str, *args: str) -> tuple[int, list[dict]]:
    """``srtctl <command> -f <recipe>`` through ``main()``, with only the hand-off to the orchestrator stubbed.

    Returns the exit code and the hand-offs. The recipe is passed by its bare name from its
    directory, since ``-f`` splits ``path:selector`` on the colon of a Windows drive.
    """
    from srtctl.cli import submit as submit_cli

    handed_off: list[dict] = []
    monkeypatch.chdir(recipe.parent)
    monkeypatch.setattr(sys, "argv", ["srtctl", command, "-f", recipe.name, *args])
    with patch.object(submit_cli, "submit_with_orchestrator", side_effect=lambda **kwargs: handed_off.append(kwargs)):
        try:
            submit_cli.main()
        except SystemExit as exc:
            return exc.code if isinstance(exc.code, int) else 1, handed_off
    return 0, handed_off


class TestHostIgnoresImages:
    """A Slurm recipe's image need not exist on the machine ``launcher: host`` runs on.

    Host never opens an image, so neither preflight nor the job looks for one; the model and the
    topology are still checked, and the other launchers still require their images.
    """

    def test_only_host_runs_without_images(self):
        assert {name: cls.uses_container_images for name, cls in launchers().items()} == {
            "slurm": True,
            "docker": True,
            "host": False,
        }

    @pytest.mark.parametrize("case", sorted(IGNORED_IMAGES))
    def test_apply_reaches_submission_under_host_only(self, case, tmp_path, cluster, monkeypatch, capsys):
        from srtctl.core.config import load_cluster_config
        from srtctl.core.validation import preflight_config_variants

        recipe = _recipe_with_missing_images(tmp_path, case)
        cluster(launcher="slurm")
        (result,) = preflight_config_variants(yaml.safe_load(recipe.read_text()), cluster_config=load_cluster_config())
        assert {issue.code for issue in result.errors} == IGNORED_IMAGES[case][1]

        for launcher in ("slurm", "docker"):
            cluster(launcher=launcher)
            assert _srtctl(monkeypatch, recipe, "apply", "-y") == (1, []), launcher
            assert "Preflight failed" in capsys.readouterr().out

        cluster(launcher="host")
        code, handed_off = _srtctl(monkeypatch, recipe, "apply", "-y")
        assert (code, len(handed_off)) == (0, 1), capsys.readouterr().out

    def test_apply_under_host_still_runs_preflight(self, tmp_path, cluster, monkeypatch, capsys):
        """Only the image checks are skipped: a missing local model still stops the submission."""
        recipe = _recipe_with_missing_images(tmp_path, path="/nonexistent/models/qwen")
        cluster(launcher="host")
        assert _srtctl(monkeypatch, recipe, "apply", "-y") == (1, [])
        out = capsys.readouterr().out
        assert "Preflight failed" in out and "model.path" in out and "model.container" not in out

    def test_preflight_command_says_the_image_is_not_checked(self, tmp_path, cluster, monkeypatch, capsys):
        recipe = _recipe_with_missing_images(tmp_path)
        cluster(launcher="host")
        assert _srtctl(monkeypatch, recipe, "preflight") == (0, [])
        assert "not checked: launcher: host runs no container images" in " ".join(capsys.readouterr().out.split())

    @pytest.mark.parametrize("case", sorted(IGNORED_IMAGES))
    def test_the_job_starts_without_the_images(self, case, tmp_path, cluster):
        """The real orchestrator, with only process launches faked, starts although every image file is missing.

        The launches still name the images; dropping them is HostLauncher.launch's job, tested by
        test_container_image_is_ignored_and_logged_once.
        """
        cluster(launcher="host")
        launches: list[dict] = []
        with patch.object(HostLauncher, "stop_leftovers"):
            exit_code = run_mock_sweep(
                config_path=_recipe_with_missing_images(tmp_path, case),
                output_dir=tmp_path / "out",
                job_id="host-mock",
                options=MockOptions(phase_pause_s=0, on_srun=launches.append),
            )
        assert exit_code == 0
        named = {Path(str(launch["container_image"])).name for launch in launches if launch.get("container_image")}
        assert IGNORED_IMAGES[case][2] <= named

    def test_the_job_still_requires_the_image_where_it_runs(self, tmp_path, cluster):
        from srtctl.core.runtime import RuntimeContext

        cluster(launcher="docker")
        config = SrtConfig.from_yaml(_recipe_with_missing_images(tmp_path))
        with pytest.raises(FileNotFoundError, match="vllm.sqsh"):
            RuntimeContext.from_config(config, job_id="1", log_dir_base=tmp_path / "out")


def _without_container(data: dict) -> dict:
    """``data`` with neither ``runtime.container`` nor its alias ``model.container``."""
    without = {
        name: {k: v for k, v in data[name].items() if k != "container"} for name in ("model", "runtime") if name in data
    }
    return {**data, **without}


class TestRuntimeContainer:
    """``runtime.container`` and ``model.container`` are two spellings of one setting, wherever an image is read."""

    IMAGE = "vllm/vllm-openai:v0.11.0"

    def _recipe(self, runtime: str | None = None, model: str | None = None) -> dict:
        data = _without_container(SINGLE_NODE_DISAGG)
        data["model"] = {**data["model"], **({"container": model} if model is not None else {})}
        return {**data, **({"runtime": {"container": runtime}} if runtime is not None else {})}

    @pytest.mark.parametrize(
        ("runtime", "model"), [(IMAGE, None), (None, IMAGE), (IMAGE, IMAGE), (IMAGE, " "), ("", IMAGE)]
    )
    def test_either_spelling_is_the_jobs_image(self, runtime, model, tmp_path, cluster):
        from srtctl.core.config import load_cluster_config
        from srtctl.core.runtime import RuntimeContext
        from srtctl.core.validation import preflight_config_variants

        cluster(launcher="docker")
        data = self._recipe(runtime, model)
        config = _config(tmp_path, data)
        assert config.effective_container == self.IMAGE
        for launcher in (SlurmLauncher(), DockerLauncher(), HostLauncher()):
            assert launcher.missing_container(config.effective_container) is None
        context = RuntimeContext.from_config(config, job_id="1", log_dir_base=tmp_path / "out")
        assert str(context.container_image) == self.IMAGE
        (result,) = preflight_config_variants(data, cluster_config=load_cluster_config())
        assert not {issue.code for issue in result.errors} & {"container-missing", "recipe-rejected"}

    def test_two_different_images_are_rejected(self, tmp_path):
        with pytest.raises(
            ValidationError, match=r"runtime.container \(a:1\) and model.container \(b:1\) name different"
        ):
            _config(tmp_path, self._recipe("a:1", "b:1"))

    def test_an_alias_is_resolved_in_either_spelling(self, tmp_path, cluster):
        cluster(launcher="docker", containers={"engine": self.IMAGE, "client": "client:2"})
        data = self._recipe("engine", "engine")
        data["benchmark"] = {"type": "custom", "command": "true", "runtime": {"container": "client"}}
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(data))
        config = load_config(path)
        assert config.effective_container == self.IMAGE and config.benchmark.effective_container == "client:2"

    def test_the_benchmark_client_can_have_its_own_image(self, tmp_path, cluster):
        cluster(launcher="docker")
        client = {"type": "custom", "command": "true"}
        data = self._recipe(self.IMAGE)
        orchestrator = _orchestrator(tmp_path, {**data, "benchmark": {**client, "runtime": {"container": "client:2"}}})
        runner = get_runner("custom")
        assert runner.get_container_image(orchestrator.config, orchestrator.runtime) == "client:2"
        both = {**client, "container_image": "x:1", "runtime": {"container": "client:2"}}
        with pytest.raises(ValidationError, match="benchmark.runtime.container .* name different images"):
            _config(tmp_path, {**data, "benchmark": both})
        with pytest.raises(ValueError, match="does not use benchmark.runtime.container"):
            _config(tmp_path, {**data, "benchmark": {"type": "manual", "runtime": {"container": "client:2"}}})


# Host-valid recipes that mix application steps (workers, routers, services, exporters, the benchmark) with
# srtctl's own steps on the bare host (host_setup, the source clone, the scraper).
APPLICATION_STEP_RECIPES = {
    "disagg-router": SINGLE_NODE_DISAGG,
    "dynamo": {**SINGLE_NODE_DISAGG, "frontend": {"type": "dynamo"}, "dynamo": {"install": False}},
    "services-and-host-setup": {
        **SINGLE_NODE_DISAGG,
        "host_setup": {"commands": ["echo tuned"]},
        "services": [
            {
                "name": "built",
                "type": "generic",
                "command": ["./serve"],
                "source": {"git": "https://example.com/x.git", "rev": "v1.0"},
                "build_command": ["make"],
            }
        ],
        "observability": {
            "tachometer": {
                "enabled": True,
                "dcgm_exporter": {"container_image": "dcgm:1", "port": 9401},
                "node_exporter": {"container_image": "node:1", "port": 9101},
            }
        },
    },
}


class TestWithoutModelContainer:
    """``model.container`` is optional where no launch opens an image, and required everywhere else."""

    @pytest.mark.parametrize("blank", [{}, {"container": None}, {"container": ""}, {"container": "  "}])
    def test_only_host_accepts_a_recipe_without_one(self, blank, tmp_path, cluster):
        from srtctl.core.runtime import RuntimeContext

        data = _without_container(SINGLE_NODE_DISAGG)
        config = _config(tmp_path, {**data, "model": {**data["model"], **blank}})
        assert config.model.container is None
        cluster(launcher="host")
        assert HostLauncher().validate(config) == []
        runtime = RuntimeContext.from_config(config, job_id="1", log_dir_base=tmp_path / "out")
        assert runtime.container_image is None
        with pytest.raises(KeyError, match="container_image"):
            runtime.format_string("{container_image}")

        for launcher in (SlurmLauncher(), DockerLauncher()):
            (problem,) = launcher.validate(config)
            assert problem.startswith(f"model.container is required: launcher: {launcher.name}")
        cluster(launcher="docker")
        with pytest.raises(ValueError, match="model.container is required: launcher: docker"):
            RuntimeContext.from_config(config, job_id="1", log_dir_base=tmp_path / "out")
        cluster(launcher="slurm")
        with (
            patch("srtctl.core.launcher.SlurmLauncher.nodes", return_value=HostLauncher().nodes()),
            pytest.raises(ValueError, match="model.container is required: launcher: slurm"),
        ):
            RuntimeContext.from_config(config, job_id="1", log_dir_base=tmp_path / "out")

    @pytest.mark.parametrize(("launcher", "accepted"), [("slurm", False), ("docker", False), ("host", True)])
    def test_every_command_agrees(self, launcher, accepted, tmp_path, cluster, monkeypatch, capsys):
        """preflight, apply, dry-run and apply --no-preflight, on the host example without its image."""
        from srtctl.cli.submit import submit_with_orchestrator

        recipe = tmp_path / "recipe.yaml"
        recipe.write_text(yaml.safe_dump(_without_container(yaml.safe_load(HOST_EXAMPLE.read_text()))))
        cluster(launcher=launcher)
        for command in (("preflight",), ("apply", "-y")):
            code, handed_off = _srtctl(monkeypatch, recipe, *command)
            out = " ".join(capsys.readouterr().out.split())
            assert (code == 0) is accepted, out
            assert bool(handed_off) is (accepted and command[0] == "apply")
            assert ("model.container is required" in out) is not accepted, out

        # What --no-preflight and dry-run still go through.
        config = SrtConfig.from_yaml(recipe)
        if accepted:
            submit_with_orchestrator(recipe, config=config, dry_run=True)
            assert "Container: none" in capsys.readouterr().out
        else:
            with pytest.raises(SrtFailure, match="model.container is required") as failed:
                submit_with_orchestrator(recipe, config=config, dry_run=True)
            assert failed.value.code is FailureCode.RECIPE_INVALID

    @pytest.mark.parametrize("recipe", sorted(APPLICATION_STEP_RECIPES))
    def test_the_same_steps_are_application_steps_with_and_without_an_image(self, recipe, tmp_path, cluster, host):
        """The orchestrator runs end to end, and each step starts where it does when the recipe names an image."""
        cluster(launcher="host")
        data = APPLICATION_STEP_RECIPES[recipe]
        path = tmp_path / "recipe.yaml"

        def specs(data: dict) -> list[LaunchSpec]:
            path.write_text(yaml.safe_dump(data))
            assert HostLauncher().validate(SrtConfig.from_yaml(path)) == []
            launches: list[dict] = []
            with patch.object(HostLauncher, "stop_leftovers"):
                exit_code = run_mock_sweep(
                    config_path=path,
                    output_dir=tmp_path / "out",
                    job_id="host-mock",
                    options=MockOptions(phase_pause_s=0, on_srun=launches.append),
                )
            assert exit_code == 0
            return [
                LaunchSpec(**{key: value for key, value in launch.items() if key != "launched_from"})
                for launch in launches
            ]

        def outcome(specs: list[LaunchSpec]) -> list[tuple]:
            return sorted(
                (shlex.join(spec.command), spec.step_name or "", spec.uses_runtime, host.host_command(spec)[2] or "")
                for spec in specs
            )

        named, unnamed = specs(data), specs(_without_container(data))
        assert outcome(unnamed) == outcome(named)
        # With an image on every containerized step, the image is what says which steps those are.
        assert all(spec.uses_runtime == bool(spec.container_image) for spec in named)
        assert any(spec.uses_runtime and spec.container_image is None for spec in unnamed)
        assert not any("None" in str(spec.container_image) for spec in unnamed if spec.container_image)

    def test_the_launch_plan_is_the_same_but_for_the_image(self, tmp_path, cluster):
        from srtctl.launch_plan import generate_launch_plan

        cluster(launcher="host")
        path = tmp_path / "recipe.yaml"
        plans = []
        for data in (SINGLE_NODE_DISAGG, _without_container(SINGLE_NODE_DISAGG)):
            path.write_text(yaml.safe_dump(data))
            plans.append(generate_launch_plan(path, srtctl_source=tmp_path))
        named, unnamed = plans
        images = {entry["paths"].pop("image") for entry in named["processes"].values()}
        assert images == {"vllm/vllm-openai:latest"}
        assert {entry["paths"].pop("image") for entry in unnamed["processes"].values()} == {None}
        assert unnamed["processes"] == named["processes"]


def _alive(pid: int) -> bool:
    """Whether ``pid`` runs; a killed process waiting for its reaper (a zombie) does not."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return True


def _gone_within(pid: int, seconds: float = 10.0) -> bool:
    deadline = time.monotonic() + seconds
    while _alive(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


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


def _output(launcher: HostLauncher, tmp_path: Path, script: str, **spec) -> str:
    """What ``script`` prints when launched as a step that would have run in a container."""
    out = tmp_path / "step.out"
    command = spec.pop("command", ["bash", "-c", script])
    spec.setdefault("container_image", "ignored:1")
    proc = launcher.launch(LaunchSpec(command=command, output=str(out), **spec))
    assert proc.wait(timeout=20) == 0, out.read_text()
    return out.read_text()


def _tool(tmp_path: Path, name: str, says: str, **settings) -> RuntimeConfig:
    """An archive whose command ``name`` prints ``says``, with one shared library."""
    files = {name: f"#!/bin/sh\necho {says}\n", f"lib{name}.so": "elf"}
    url, sha256 = _tarball(tmp_path / f"{name}-{says}.tar.gz", files)
    return RuntimeConfig.Schema().load({"archives": {"url": url, "sha256": sha256}, **settings})


class TestHostIsolation:
    """``host_isolation: strict``, the default: nothing of the shell reaches a process but an allowlist."""

    def test_leaked_engine_and_python_settings_do_not_reach_a_worker(self, host, cluster, tmp_path, monkeypatch):
        cluster(launcher="host")
        monkeypatch.setenv("LLAMA_ARG_HF_REPO", "someone/else")
        monkeypatch.setenv("PYTHONPATH", "/leak")
        monkeypatch.setenv("LD_LIBRARY_PATH", "/leak")
        monkeypatch.setenv("LC_ALL", "C.UTF-8")
        monkeypatch.setenv("HF_TOKEN", "hf_test")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
        script = (
            'echo "${LLAMA_ARG_HF_REPO-} ${PYTHONPATH-} ${LD_LIBRARY_PATH-}|$LC_ALL $HF_TOKEN $CUDA_VISIBLE_DEVICES"'
        )
        assert _output(host, tmp_path, script).strip() == "|C.UTF-8 hf_test 3"

    def test_what_the_recipe_sets_still_arrives(self, host, cluster, tmp_path, monkeypatch):
        cluster(launcher="host")
        monkeypatch.setenv("PASSED", "through")
        script = 'echo "$LLAMA_ARG_CTX_SIZE $PASSED"'
        env = {"LLAMA_ARG_CTX_SIZE": "4096"}
        assert _output(host, tmp_path, script, env_to_set=env, env_to_pass_through=["PASSED"]) == "4096 through\n"

    def test_home_and_xdg_directories_are_the_jobs_own(self, host, cluster, tmp_path):
        cluster(launcher="host")
        script = 'touch "$HOME/x" "$TMPDIR/x"; echo "$HOME $XDG_CONFIG_HOME $XDG_CACHE_HOME $TMPDIR $PYTHONNOUSERSITE"'
        home, config, cache, tmp, no_user_site = _output(host, tmp_path, script).split()
        assert Path(home) == host.scratch_dir() / "home"
        assert Path(config).parent == Path(cache).parent == Path(home)
        assert tmp != tempfile.gettempdir() and len(tmp) <= 60  # room for a Unix socket's name
        assert no_user_site == "1"
        host._at_exit()
        assert not Path(home).exists() and not Path(tmp).exists()

    def test_the_model_cache_is_kept(self, host, cluster, tmp_path, monkeypatch):
        cluster(launcher="host")
        monkeypatch.setenv("HF_HOME", "/models/hf")
        assert _output(host, tmp_path, 'echo "$HF_HOME"') == "/models/hf\n"
        # Unset, it was in the home directory the process no longer sees.
        monkeypatch.delenv("HF_HOME")
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        monkeypatch.setenv("HOME", "/home/me")
        assert _output(host, tmp_path, 'echo "$HF_HOME"') == "/home/me/.cache/huggingface\n"

    def test_path_has_only_system_directories(self, host, cluster, monkeypatch):
        cluster(launcher="host")
        monkeypatch.setattr("srtctl.core.isolation.sys.platform", "linux")
        _, env, _ = host.host_command(LaunchSpec(command=["true"], container_image="i"))
        assert env["PATH"] == "/usr/local/bin:/usr/bin:/bin"
        # srtctl's own probes run python3, which a bare machine may not have.
        _, env, _ = host.host_command(LaunchSpec(command=["true"]))
        assert env["PATH"].startswith("/usr/local/bin:/usr/bin:/bin")

    def test_homebrew_is_a_system_directory_on_a_mac(self, monkeypatch):
        from srtctl.core.isolation import system_path

        monkeypatch.setattr("srtctl.core.isolation.sys.platform", "darwin")
        monkeypatch.setattr("srtctl.core.isolation.os.path.isdir", lambda path: path == "/opt/homebrew/bin")
        assert system_path() == ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"]

    def test_a_machine_wide_llama_cpp_config_is_reported(self, host, cluster, tmp_path, monkeypatch, caplog):
        cluster(launcher="host")
        config = tmp_path / "config.ini"
        config.write_text("ctx-size = 1\n")
        monkeypatch.setattr("srtctl.core.host.SYSTEM_CONFIG_FILES", (config,))
        monkeypatch.setenv("SECRET_SETTING", "do-not-print")
        with caplog.at_level("INFO"):
            host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path))
        assert f"{config} exists" in caplog.text
        assert "The recipe has no runtime: that installs anything" in caplog.text
        assert "SECRET_SETTING" in caplog.text and "do-not-print" not in caplog.text

    def test_inherit_keeps_the_shells_environment(self, host, cluster, tmp_path, monkeypatch):
        cluster(launcher="host", host_isolation="inherit")
        monkeypatch.setenv("LLAMA_ARG_HF_REPO", "mine/model")
        monkeypatch.setenv("HOME", "/home/me")
        assert _output(host, tmp_path, 'echo "$LLAMA_ARG_HF_REPO $HOME"') == "mine/model /home/me\n"

    @pytest.mark.parametrize(("started", "edited"), [("strict", "inherit"), ("inherit", "strict")])
    def test_an_edit_of_the_cluster_file_does_not_reach_a_running_job(
        self, host, cluster, tmp_path, monkeypatch, started, edited
    ):
        cluster(launcher="host", host_isolation=started, host_exclusive=False)
        monkeypatch.setenv("LLAMA_ARG_HF_REPO", "mine/model")
        claim = _orchestrator(tmp_path, SINGLE_NODE_DISAGG)._job_claim()
        assert (claim.host_isolation, claim.host_exclusive) == (started, False)
        cluster(launcher="host", host_isolation=edited, host_exclusive=True)
        host.begin_job(claim)
        script = 'echo "${LLAMA_ARG_HF_REPO-unset}"'
        assert _output(host, tmp_path, script) == ("unset\n" if started == "strict" else "mine/model\n")
        assert host.describe()[0].startswith(f"host_isolation: {started}")
        assert acquire_host_lease(job_id="b", recipe_name="b", gpus=(), exclusive=False).release() is None

    def test_an_unknown_mode_is_rejected(self, cluster):
        from marshmallow import ValidationError

        from srtctl.core.schema import ClusterConfig

        with pytest.raises(ValidationError, match="host_isolation"):
            ClusterConfig.Schema().load({"host_isolation": "loose"})


class TestHostRuntime:
    def test_a_launch_runs_from_the_provisioned_environment(self, host, cluster, tmp_path, monkeypatch):
        cluster(launcher="host")
        monkeypatch.setattr("srtctl.core.host.library_path_variable", lambda: "LD_LIBRARY_PATH")
        spec = _tool(tmp_path, "engine", "provisioned")
        host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path, runtime=spec))
        assert _output(host, tmp_path, "engine") == "provisioned\n"
        prefix = Path(json.loads((tmp_path / "runtime.json").read_text())["server"]["prefix"])
        path, libraries = _output(
            host, tmp_path, 'echo "$PATH $LD_LIBRARY_PATH"', env_to_set={"LD_LIBRARY_PATH": "/recipe/lib"}
        ).split()
        assert path.split(":")[0] == str(prefix / "bin")
        assert libraries == f"{prefix / 'lib'}:/recipe/lib"
        # srtctl's own host commands are not the job's software.
        _, env, _ = host.host_command(LaunchSpec(command=["true"]))
        assert str(prefix) not in env["PATH"] and "LD_LIBRARY_PATH" not in env

    def test_a_login_shell_keeps_the_provisioned_path(self, host, cluster, tmp_path):
        """`benchmark.type: custom` runs `bash -lc`, and /etc/profile resets PATH on Debian and macOS."""
        cluster(launcher="host")
        host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path, runtime=_tool(tmp_path, "engine", "found")))
        assert _output(host, tmp_path, "", command=["bash", "-lc", "engine"]) == "found\n"
        _, env, _ = host.host_command(LaunchSpec(command=["true"], container_image="i"))
        restored = subprocess.run(
            ["bash", "-c", "PATH=/reset; . ~/.bash_profile; echo $PATH"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert restored.stdout.strip() == env["PATH"]

    @pytest.mark.parametrize("where", ["default_bash_preamble", "bash_preamble"])
    def test_a_login_shell_keeps_what_a_preamble_puts_on_path(self, host, cluster, tmp_path, where):
        """The private .bash_profile restores PATH after /etc/profile; it must not restore the one before the preamble."""
        tools = tmp_path / "tools"
        tools.mkdir()
        (tools / "from-preamble").write_text("#!/bin/sh\necho preamble\n")
        (tools / "from-preamble").chmod(0o755)
        preamble = f"export PATH={tools}:$PATH"
        cluster(launcher="host", **({where: preamble} if where == "default_bash_preamble" else {}))
        host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path, runtime=_tool(tmp_path, "engine", "found")))
        spec = {"bash_preamble": preamble} if where == "bash_preamble" else {}
        script = "from-preamble; engine"
        worker = _output(host, tmp_path, "", command=["bash", "-c", script], **spec)
        client = _output(host, tmp_path, "", command=["bash", "-lc", script], **spec)
        assert worker == client == "preamble\nfound\n"

    def test_a_step_without_an_image_runs_from_it(self, host, cluster, tmp_path):
        """`model.container` is optional under `host`: `uses_runtime`, not an image, marks an application step."""
        cluster(launcher="host")
        host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path, runtime=_tool(tmp_path, "engine", "found")))
        assert _output(host, tmp_path, "engine", container_image=None, uses_runtime=True) == "found\n"
        _, env, _ = host.host_command(LaunchSpec(command=["engine"], uses_runtime=False))
        assert str(host._envs[0][1].bin) not in env["PATH"]

    def test_a_recipe_without_any_container_runs_its_benchmark_from_runtime(self, host, cluster, tmp_path):
        """The whole way: recipe, orchestrator, launch specs. No key of the recipe names an image."""
        cluster(launcher="host")
        url, sha256 = _tarball(tmp_path / "client.tar.gz", {"client": "#!/bin/sh\necho measured\n"})
        data = _without_container(SINGLE_NODE_DISAGG)
        data["runtime"] = {"archives": {"url": url, "sha256": sha256}, "binaries": ["client"]}
        data["benchmark"] = {"type": "custom", "command": "client"}
        orchestrator = _orchestrator(tmp_path, data)
        assert orchestrator.config.effective_container is None and orchestrator.runtime.container_image is None
        host.begin_job(orchestrator._job_claim())
        worker = LaunchSpec(
            command=["client"], container_image=orchestrator._worker_container_image("prefill"), uses_runtime=True
        )
        assert host.host_command(worker)[1]["PATH"].startswith(str(cache_root() / "archives"))
        with patch("srtctl.core.launcher.get_launcher", return_value=host):
            proc = orchestrator._run_benchmark_script(
                get_runner("custom"), orchestrator.runtime.log_dir / "b.out", threading.Event()
            )
        assert proc == 0
        assert "measured" in (orchestrator.runtime.log_dir / "b.out").read_text()

    def test_a_block_that_only_names_an_image_installs_nothing(self, host, cluster, tmp_path, caplog):
        cluster(launcher="host")
        image_only = RuntimeConfig(container="vllm/vllm-openai:v0.11.0")
        host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path, runtime=image_only))
        assert "The recipe has no runtime: that installs anything" in caplog.text
        assert _output(host, tmp_path, "echo system") == "system\n" and not (tmp_path / "runtime.json").exists()

    def test_a_client_that_only_names_an_image_runs_from_the_jobs_runtime(self, host, cluster, tmp_path):
        cluster(launcher="host")
        host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path, runtime=_tool(tmp_path, "tool", "server")))
        assert _output(host, tmp_path, "tool", runtime=RuntimeConfig(container="client:1")) == "server\n"

    @pytest.mark.parametrize(
        ("executables", "binaries", "missing"),
        [
            (("engine",), [], False),
            (("sh",), [], False),  # on the system's PATH
            (("vllm-not-there",), [], True),
            (("vllm-not-there",), ["engine"], False),  # what the recipe declares replaces the check
        ],
    )
    def test_the_engines_command_is_checked_unless_binaries_are_declared(
        self, host, cluster, tmp_path, executables, binaries, missing
    ):
        cluster(launcher="host")
        spec = _tool(tmp_path, "engine", "x", binaries=binaries)
        claim = JobClaim(recipe_name="r", log_dir=tmp_path, runtime=spec, executables=executables)
        if not missing:
            return host.begin_job(claim)
        with pytest.raises(SrtFailure, match=r"the engine needs vllm-not-there.*it has: engine") as excinfo:
            host.begin_job(claim)
        assert excinfo.value.subcode == "RUNTIME_BUILD_FAILED"

    def test_the_benchmark_client_can_have_its_own(self, host, cluster, tmp_path):
        cluster(launcher="host")
        server, client = _tool(tmp_path, "tool", "server"), _tool(tmp_path, "tool", "client")
        host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path, runtime=server, benchmark_runtime=client))
        assert _output(host, tmp_path, "tool") == "server\n"
        assert _output(host, tmp_path, "tool", runtime=client) == "client\n"
        assert set(json.loads((tmp_path / "runtime.json").read_text())) == {"server", "benchmark"}

    def test_it_comes_first_under_inherit_too(self, host, cluster, tmp_path):
        cluster(launcher="host", host_isolation="inherit")
        spec = _tool(tmp_path, "bash", "shadowed")
        host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path, runtime=spec, host_isolation="inherit"))
        assert _output(host, tmp_path, "", command=["sh", "-c", "bash"]) == "shadowed\n"

    @pytest.mark.parametrize("flags", [["-lc"], ["-l", "-c"], ["--login", "-eo", "pipefail", "-c"]])
    def test_a_login_profile_cannot_hide_it_under_inherit(self, host, cluster, tmp_path, monkeypatch, flags):
        """The profile is the user's own there, and `export PATH=/usr/bin:/bin` in one is common."""
        cluster(launcher="host", host_isolation="inherit")
        monkeypatch.setattr("srtctl.core.host.library_path_variable", lambda: "LD_LIBRARY_PATH")
        home = tmp_path / "home"
        home.mkdir()
        (home / ".bash_profile").write_text("export PATH=/usr/bin:/bin\nunset LD_LIBRARY_PATH\n")
        monkeypatch.setenv("HOME", str(home))
        spec = _tool(tmp_path, "engine", "found")
        host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path, runtime=spec, host_isolation="inherit"))
        script = 'engine; echo "$PATH|$LD_LIBRARY_PATH"'
        found, variables = _output(host, tmp_path, "", command=["bash", *flags, script]).splitlines()
        path, libraries = variables.split("|")
        prefix = Path(path.split(":")[0]).parent
        assert found == "found" and path == f"{prefix}/bin:/usr/bin:/bin" and libraries == f"{prefix}/lib"

    def test_only_a_login_shell_that_runs_a_script_is_changed(self):
        assert after_login(["/bin/bash", "-lc", "run", "arg0"], "x") == ["/bin/bash", "-lc", "x\nrun", "arg0"]
        for command in (["bash", "-c", "run"], ["bash", "-l", "run.sh"], ["bash", "-l"], ["env", "-lc", "run"], []):
            assert after_login(command, "x") == command

    def test_the_library_path_survives_a_shell_that_macos_strips_it_from(self, host, cluster, tmp_path, monkeypatch):
        """/bin/bash loses inherited DYLD_* variables, so the script it runs has to set them again."""
        cluster(launcher="host")
        monkeypatch.setattr("srtctl.core.host.library_path_variable", lambda: "DYLD_LIBRARY_PATH")
        host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path, runtime=_tool(tmp_path, "engine", "x")))
        prefix = json.loads((tmp_path / "runtime.json").read_text())["server"]["prefix"]
        spec = LaunchSpec(
            command=["printenv", "DYLD_LIBRARY_PATH"],
            container_image="i",
            use_bash_wrapper=False,
            srun_export_env={"DYLD_LIBRARY_PATH": "/recipe lib"},
        )
        cmd, env, _ = host.host_command(spec)
        assert env["DYLD_LIBRARY_PATH"] == f"{prefix}/lib:/recipe lib"
        stripped = {name: value for name, value in env.items() if name != "DYLD_LIBRARY_PATH"}
        assert subprocess.check_output(cmd, env=stripped, text=True) == f"{prefix}/lib:/recipe lib\n"

    def test_a_recipe_path_is_rewritten_for_login_shells_too(self, host, cluster, tmp_path):
        cluster(launcher="host")
        tools = tmp_path / "tools"
        tools.mkdir()
        (tools / "mounted").write_text("#!/bin/sh\necho mounted\n")
        (tools / "mounted").chmod(0o755)
        settings = {"container_mounts": {tools: Path("/tools")}, "env_to_set": {"PATH": "/tools:/usr/bin:/bin"}}
        assert _output(host, tmp_path, "", command=["bash", "-lc", "mounted"], **settings) == "mounted\n"

    def test_an_ephemeral_environment_ends_with_the_job(self, host, cluster, tmp_path):
        cluster(launcher="host")
        spec = _tool(tmp_path, "engine", "brief", cache=False)
        host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path, runtime=spec))
        prefix = Path(json.loads((tmp_path / "runtime.json").read_text())["server"]["prefix"])
        assert prefix.is_relative_to(host.scratch_dir()) and _output(host, tmp_path, "engine") == "brief\n"
        host.end_job()
        assert not prefix.exists()

    @pytest.mark.parametrize("end", ["end_job", "_at_exit"])
    def test_an_ephemeral_environment_with_read_only_directories_ends_too(self, host, cluster, tmp_path, end):
        """A Go module cache, for one, is read-only all the way down."""
        cluster(launcher="host")
        spec = _tool(tmp_path, "engine", "brief", cache=False)
        host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path, runtime=spec))
        module = host.scratch_dir() / "runtimes" / "archives" / "module"
        module.mkdir()
        (module / "source.go").write_text("x")
        (module / "source.go").chmod(0o444)
        module.chmod(0o500)
        if end == "_at_exit":
            (host.scratch_dir() / "tmp" / "ro").mkdir(parents=True)
            (host.scratch_dir() / "tmp" / "ro" / "f").write_text("")
            (host.scratch_dir() / "tmp" / "ro").chmod(0o500)
        getattr(host, end)()
        assert not module.parent.parent.exists()
        assert end == "end_job" or not list((tmp_path / "tmp").iterdir())

    def test_a_cached_environment_is_held_until_the_job_ends(self, host, cluster, tmp_path):
        from srtctl.core.provision import collect_garbage

        cluster(launcher="host")
        host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path, runtime=_tool(tmp_path, "engine", "x")))
        assert collect_garbage(unused_before=None).removed == []
        host.end_job()
        assert len(collect_garbage(unused_before=None).removed) == 1


@pytest.fixture
def busy_port() -> Iterator[int]:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        yield server.getsockname()[1]


class TestHostClaim:
    """What Slurm's allocation gives a job and a bare machine does not: nobody else on it."""

    def test_a_leftover_server_on_a_required_port_stops_the_job(self, host, cluster, tmp_path, busy_port):
        cluster(launcher="host")
        claim = JobClaim(recipe_name="r", log_dir=tmp_path, required_ports={busy_port: "public endpoint"})
        with pytest.raises(SrtFailure, match=rf"port {busy_port} \(public endpoint\)") as excinfo:
            host.begin_job(claim)
        assert excinfo.value.subcode == "PORT_IN_USE"
        host.end_job()
        assert host_lease_holder() is None

    def test_an_optional_port_only_warns(self, host, cluster, tmp_path, busy_port, caplog):
        cluster(launcher="host")
        host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path, optional_ports={busy_port: "services[grafana]"}))
        assert f"Port {busy_port}, allocated for services[grafana], is already in use" in caplog.text
        host.stop_leftovers()
        assert "still in use after the job" not in caplog.text  # it was not this job's

    @pytest.mark.parametrize("ports", ["required_ports", "optional_ports"])
    def test_a_survivor_on_a_port_is_reported_once_after_teardown(
        self, host, cluster, tmp_path, monkeypatch, caplog, ports
    ):
        cluster(launcher="host")
        monkeypatch.setattr("srtctl.core.host._PORT_RELEASE_SECONDS", 0)
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            port = server.getsockname()[1]
            server.close()
        host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path, **{ports: {port: "public endpoint"}}))
        with socket.socket() as survivor:
            survivor.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            survivor.bind(("127.0.0.1", port))
            survivor.listen()
            host.stop_leftovers()
            host.stop_leftovers()
        assert caplog.text.count(f"Port {port} (public endpoint) is still in use after the job stopped") == 1

    def test_a_second_job_is_refused_before_it_is_staged_and_again_when_it_starts(self, host, cluster, tmp_path):
        cluster(launcher="host")
        lease = acquire_host_lease(job_id="host-running", recipe_name="other", gpus=(0,))
        for refused in (
            lambda: host.submit(tmp_path / "job.sh"),
            lambda: host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path)),
        ):
            with pytest.raises(SrtFailure, match=rf"job host-running \(pid {os.getpid()}") as excinfo:
                refused()
            assert excinfo.value.subcode == "HOST_BUSY"
        lease.release()
        assert host.submit(tmp_path / "job.sh").startswith("host-")

    @pytest.mark.parametrize("how", ["cluster setting", "flag"])
    def test_sharing_the_machine_is_a_choice(self, host, cluster, tmp_path, monkeypatch, how):
        cluster(launcher="host", host_exclusive=how != "cluster setting")
        if how == "flag":
            monkeypatch.setenv("SRTCTL_SHARED_HOST", "1")
        lease = acquire_host_lease(job_id="host-running", recipe_name="other", gpus=())
        assert host.submit(tmp_path / "job.sh").startswith("host-")
        host.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path, host_exclusive=cluster_host_exclusive()))
        lease.release()
        # Its own lease keeps a job that wants the machine for itself from starting now.
        with pytest.raises(SrtFailure, match=rf"job host-test \(pid {os.getpid()}, recipe r"):
            acquire_host_lease(job_id="host-3", recipe_name="exclusive", gpus=())
        host.end_job()
        assert host_lease_holder() is None

    def test_the_lease_lasts_from_begin_to_end(self, host, cluster, tmp_path):
        cluster(launcher="host")
        host.begin_job(JobClaim(recipe_name="qwen", log_dir=tmp_path, gpus=(0, 1)))
        holder = host_lease_holder() or {}
        assert (holder["job_id"], holder["recipe_name"], holder["gpus"]) == ("host-test", "qwen", [0, 1])
        host.end_job()
        assert host_lease_holder() is None

    def test_shared_host_reaches_the_job_and_not_the_next_command(self, tmp_path, cluster, monkeypatch, capsys):
        from srtctl.cli import submit

        cluster(launcher="host")
        recipe = tmp_path / "recipe.yaml"
        recipe.write_text(yaml.safe_dump(SINGLE_NODE_DISAGG))
        seen = []
        monkeypatch.setattr(submit, "submit_single", lambda **_: seen.append(os.environ["SRTCTL_SHARED_HOST"]))
        monkeypatch.setattr("sys.argv", ["srtctl", "apply", "-f", str(recipe), "--shared-host"])
        submit.main()
        assert seen == ["1"] and "SRTCTL_SHARED_HOST" not in os.environ


def _orchestrator(tmp_path: Path, data: dict):
    from srtctl.cli.do_sweep import SweepOrchestrator
    from srtctl.core.runtime import RuntimeContext

    config = _config(tmp_path, data)
    runtime = RuntimeContext.from_config(config, job_id="host-test", log_dir_base=tmp_path / "out")
    return SweepOrchestrator(config=config, runtime=runtime)


class TestJobClaim:
    def test_it_covers_the_endpoint_the_workers_and_critical_services(self, tmp_path, cluster, host):
        cluster(launcher="host")
        services = [
            {"name": "router", "command": ["x"], "critical": True, "readiness": {"tcp": {"port": 7001}}},
            {
                "name": "dash",
                "command": ["x"],
                "critical": False,
                "readiness": {"tcp": {"port": 7002}},
            },
        ]
        provisioned = {"python": "3.12", "packages": ["vllm==0.11.0"]}
        orchestrator = _orchestrator(tmp_path, {**SINGLE_NODE_DISAGG, "services": services, "runtime": provisioned})
        claim = orchestrator._job_claim()
        assert claim.required_ports[8000] == "public endpoint"
        workers = {process.http_port for process in orchestrator.backend_processes}
        assert len(workers) == 2 and workers <= set(claim.required_ports)
        assert claim.required_ports[7001] == "services[router]"
        assert claim.optional_ports[7002] == "services[dash]"
        assert not set(claim.required_ports) & set(claim.optional_ports)
        assert claim.gpus == (0, 1)
        assert claim.runtime is not None and claim.benchmark_runtime is None
        assert claim.executables == ("vllm",)

    def test_every_port_of_a_process_is_enumerated(self):
        from dataclasses import fields

        from srtctl.core.topology import Process

        names = [field.name for field in fields(Process) if field.name.endswith("_port")]
        ports = {name: 9000 + index for index, name in enumerate(names)}
        process = Process(node="n", gpu_indices=frozenset(), endpoint_mode="agg", endpoint_index=0, **ports)
        assert process.ports == ports

    def test_the_benchmark_target_port_is_claimed(self, tmp_path, cluster, host, monkeypatch):
        """`target_port` need not be the port the service is probed on; a server left there would be measured."""
        cluster(launcher="host")
        services = [{"name": "gateway", "command": ["x"], "critical": False, "readiness": {"tcp": {"port": 7001}}}]
        benchmark = {"type": "custom", "command": "x", "target_service": "gateway", "target_port": 7005}
        orchestrator = _orchestrator(tmp_path, {**SINGLE_NODE_DISAGG, "services": services, "benchmark": benchmark})
        claim = orchestrator._job_claim()
        assert claim.required_ports[7005] == "benchmark target services[gateway]"
        assert claim.optional_ports[7001] == "services[gateway]"
        monkeypatch.setenv("EVAL_ONLY", "true")  # the eval sends its requests there too
        assert 7005 in orchestrator._job_claim().required_ports
        orchestrator.serve_only = True
        assert 7005 not in orchestrator._job_claim().required_ports

    def test_ports_that_only_a_launch_resolves_are_claimed(self, tmp_path, cluster, host):
        """LMCache and OTel pick their probe per instance, and the kind lists no default port for them."""
        from srtctl.ports import LMCACHE_HTTP_PORT

        cluster(launcher="host")
        services = [
            {"name": "cache", "type": "lmcache-server", "critical": True},
            {"name": "otel", "type": "otel-collector", "critical": False, "options": {"port": 14317}},
            {"name": "elsewhere", "type": "etcd", "external": "http://10.0.0.9:2379"},
        ]
        claim = _orchestrator(tmp_path, {**SINGLE_NODE_DISAGG, "services": services})._job_claim()
        assert claim.required_ports[LMCACHE_HTTP_PORT] == "services[cache]"
        assert claim.optional_ports[14317] == "services[otel]"
        assert 2379 not in {**claim.required_ports, **claim.optional_ports}

    @pytest.mark.parametrize("how", ["runs", "serve-only", "manual", "eval-only"])
    def test_the_client_environment_is_built_only_for_a_client(self, tmp_path, cluster, host, monkeypatch, how):
        cluster(launcher="host")
        client = {"python": "3.12", "packages": ["client==1"]}
        benchmark = {"type": "custom", "command": "x", "runtime": client}
        if how == "manual":
            benchmark = {"type": "manual", "runtime": client}
        orchestrator = _orchestrator(tmp_path, {**SINGLE_NODE_DISAGG, "benchmark": benchmark})
        orchestrator.serve_only = how == "serve-only"
        if how == "eval-only":
            monkeypatch.setenv("EVAL_ONLY", "true")
        assert (orchestrator._job_claim().benchmark_runtime is not None) is (how == "runs")

    def test_a_service_clone_uses_the_users_git_credentials(self, tmp_path, cluster, host, monkeypatch):
        """`strict` gives everything else a private HOME, where git finds neither ~/.netrc nor ~/.ssh."""
        cluster(launcher="host")
        home = tmp_path / "me"
        home.mkdir()
        repo = tmp_path / "private"
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        (repo / "file").write_text("cloned")
        subprocess.run([*git, "add", "."], cwd=repo, check=True)
        subprocess.run([*git, "commit", "-qm", "one"], cwd=repo, check=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        # Only the user's own configuration knows how to reach the repository.
        (home / ".gitconfig").write_text(f'[url "{repo.as_uri()}"]\n\tinsteadOf = https://private.invalid/repo\n')
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("SSH_AUTH_SOCK", "/run/agent")
        monkeypatch.setenv("GIT_SSH_COMMAND", "ssh -i key")
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        source = {"git": "https://private.invalid/repo", "rev": commit}
        orchestrator = _orchestrator(
            tmp_path, {**SINGLE_NODE_DISAGG, "services": [{"name": "side", "command": ["x"], "source": source}]}
        )
        (service,) = [item for item in orchestrator.config.services if item.name == "side"]
        launched = []
        launch = host.host_command

        def record(spec):
            launched.append(launch(spec))
            return launched[-1]

        monkeypatch.setattr(host, "host_command", record)
        with patch("srtctl.core.launcher.get_launcher", return_value=host):
            work_dir = orchestrator._clone_service_source(service, socket.gethostname(), None)
        assert work_dir is not None and (work_dir / "file").read_text() == "cloned"
        ((_, env, _),) = launched
        assert (env["HOME"], env["SSH_AUTH_SOCK"], env["GIT_SSH_COMMAND"]) == (str(home), "/run/agent", "ssh -i key")
        assert "XDG_CONFIG_HOME" not in env
        # Nothing else gets them.
        _, env, _ = launch(LaunchSpec(command=["true"]))
        assert env["HOME"] != str(home) and "SSH_AUTH_SOCK" not in env

    def test_a_refused_job_changes_nothing_and_fails(self, tmp_path, cluster, host, restore_signal_handlers):
        """The machine's own state (host_setup) and the other job's processes are left as they are."""
        cluster(launcher="host")
        setup = {"commands": [f"touch {tmp_path / 'setup'}"], "teardown": [f"touch {tmp_path / 'teardown'}"]}
        orchestrator = _orchestrator(tmp_path, {**SINGLE_NODE_DISAGG, "host_setup": setup})
        lease = acquire_host_lease(job_id="host-running", recipe_name="other", gpus=())
        with patch("srtctl.cli.do_sweep.get_launcher", return_value=host):
            assert orchestrator.run() == 1
        assert (host_lease_holder() or {})["job_id"] == "host-running"
        lease.release()
        assert not (tmp_path / "setup").exists() and not (tmp_path / "teardown").exists()


def _wait_until_scope_is_active(unit: str) -> None:
    show = ["systemctl", "--user", "show", "--property=ActiveState", "--value", unit]
    deadline = time.monotonic() + 10
    while subprocess.check_output(show, text=True).strip() != "active":
        assert time.monotonic() < deadline
        time.sleep(0.05)


class TestScopes:
    """A step runs in a systemd scope where the user has a manager, and in a process group where not."""

    @pytest.fixture
    def scoped(self, monkeypatch, tmp_path) -> Iterator[HostLauncher]:
        monkeypatch.setenv("SRTCTL_JOB_ID", f"test-{os.getpid()}")
        launcher = HostLauncher()
        yield launcher
        launcher._at_exit()

    def test_the_command_names_the_job_and_step(self, scoped, cluster, monkeypatch):
        cluster(launcher="host")
        monkeypatch.setenv("SRTCTL_JOB_ID", "host-7")
        monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
        monkeypatch.setattr("srtctl.core.host.shutil.which", lambda name: f"/usr/bin/{name}")
        monkeypatch.setattr("srtctl.core.host.scope_options", lambda: ("--user", "--scope"))
        started = MagicMock(return_value=None)
        with (
            patch("srtctl.core.local.subprocess.Popen.__init__", started),
            patch("srtctl.core.host._ScopedProcessGroup._end_group"),
        ):
            for _ in range(2):
                scoped._start_group(
                    ["bash", "-c", "x"], LaunchSpec(command=["x"], step_name="worker/0"), env={"A": "1"}
                )
        scoped._groups.clear()
        first, second = (call.args[0] for call in started.call_args_list)
        assert first[:3] == ["/usr/bin/systemd-run", "--user", "--scope"]
        unit = re.fullmatch(r"--unit=srtctl-host-7-worker_0-([0-9a-f]{8})-1\.scope", first[3])
        assert unit is not None and first[4] == "--"
        # The manager's address is for systemd-run; the step was not given it.
        hidden = ["/usr/bin/env", "-u", "XDG_RUNTIME_DIR", "-u", "DBUS_SESSION_BUS_ADDRESS"]
        assert first[-8:] == [*hidden, "bash", "-c", "x"]
        assert f"--unit=srtctl-host-7-worker_0-{unit[1]}-2.scope" in second  # a relaunch does not collide
        assert HostLauncher()._scope_nonce != unit[1]  # nor does another orchestrator with the same job ID
        environment = started.call_args.kwargs["env"]
        assert environment["XDG_RUNTIME_DIR"] == "/run/user/1000" and environment["A"] == "1"

    def test_without_a_user_manager_steps_are_process_groups(self, host, cluster, tmp_path):
        from srtctl.core.host import _ScopedProcessGroup

        cluster(launcher="host")
        proc = host.launch(LaunchSpec(command=["true"], output=str(tmp_path / "o")))
        assert proc.wait(timeout=10) == 0
        assert not isinstance(proc, _ScopedProcessGroup)

    @pytest.mark.parametrize(
        ("platform", "exit_codes", "extra"),
        [
            ("linux", [0], ["--expand-environment=no"]),
            ("linux", [1, 0], []),  # systemd before 254 does not know the option
            ("linux", [1, 1], None),  # no user manager
            ("darwin", [], None),
        ],
    )
    def test_availability_is_probed_once(self, monkeypatch, platform, exit_codes, extra):
        monkeypatch.setattr("srtctl.core.host.sys.platform", platform)
        monkeypatch.setattr("srtctl.core.host.shutil.which", lambda name: f"/usr/bin/{name}")
        probe = MagicMock(side_effect=[MagicMock(returncode=code) for code in exit_codes])
        monkeypatch.setattr("srtctl.core.host.subprocess.run", probe)
        scope_options.cache_clear()
        try:
            expected = None if extra is None else ("--user", "--scope", "--quiet", "--collect", *extra)
            assert [scope_options(), scope_options()] == [expected, expected]
        finally:
            scope_options.cache_clear()
        assert probe.call_count == len(exit_codes)

    @pytest.mark.parametrize("created", [True, False])
    def test_only_a_scope_the_step_got_into_is_stopped(self, tmp_path, monkeypatch, caplog, created):
        """A refused ``systemd-run`` exits non-zero, and the unit of that name is another job's."""
        from srtctl.core.host import _ScopedProcessGroup

        systemd_run = tmp_path / "systemd-run"
        systemd_run.write_text('#!/bin/bash\nwhile [ "$1" != -- ]; do shift; done; shift\nexec "$@"\n')
        if not created:
            systemd_run.write_text("#!/bin/sh\necho 'Unit x.scope was already loaded' >&2\nexit 1\n")
        systemd_run.chmod(0o755)
        monkeypatch.setattr("srtctl.core.host.shutil.which", lambda name: str(systemd_run))
        stopped = MagicMock()
        monkeypatch.setattr("srtctl.core.host.stop_scope", stopped)
        proc = _ScopedProcessGroup(["true"], scope=("--user",), unit="x.scope", env=dict(os.environ))
        assert (proc.wait(timeout=10) == 0) is created
        assert [call.args for call in stopped.call_args_list] == ([("x.scope",)] if created else [])
        assert ("did not create the scope x.scope" in caplog.text) is not created

    @pytest.mark.parametrize(
        ("codes", "state", "warned"),
        [
            ({"kill": 0, "stop": 0}, "", False),
            ({"kill": 0, "stop": 5}, "inactive", False),  # collected in between
            ({"kill": 1}, "inactive", False),
            ({"kill": 1, "stop": 1}, "active", True),
        ],
    )
    def test_a_systemctl_failure_is_told_from_a_scope_that_is_gone(self, monkeypatch, caplog, codes, state, warned):
        from srtctl.core.host import stop_scope

        def run(cmd, **_):
            return MagicMock(returncode=codes.get(cmd[2], 0), stdout=f"{state}\n", stderr="Access denied")

        monkeypatch.setattr("srtctl.core.host.subprocess.run", run)
        stop_scope("x.scope")
        assert ("may still be running: Access denied" in caplog.text) is warned

    @pytest.mark.skipif(scope_options() is None, reason="no systemd user manager")
    def test_a_name_collision_does_not_kill_the_scope_that_has_the_name(self, scoped, cluster):
        from srtctl.core.host import _ScopedProcessGroup

        cluster(launcher="host")
        options = scope_options()
        assert options is not None
        settings = {"scope": options, "unit": f"srtctl-test-{os.getpid()}-taken.scope", "env": dict(os.environ)}
        with _ScopedProcessGroup(["sleep", "60"], start_new_session=True, **settings) as owner:
            try:
                _wait_until_scope_is_active(settings["unit"])
                intruder = _ScopedProcessGroup(["true"], stderr=subprocess.DEVNULL, start_new_session=True, **settings)
                assert intruder.wait(timeout=20) != 0
                time.sleep(0.2)
                assert owner.poll() is None
            finally:
                owner.kill()

    @pytest.mark.parametrize("ask", ["list_step_ids", "stop_leftovers"])
    def test_a_slow_scope_stop_does_not_hold_up_other_launches(self, host, cluster, tmp_path, monkeypatch, ask):
        cluster(launcher="host")
        proc = host.launch(LaunchSpec(command=["true"], step_name="w", output=str(tmp_path / "o")))
        polling, free = threading.Event(), threading.Event()

        def poll():
            polling.set()
            assert free.wait(timeout=10)
            return 0

        monkeypatch.setattr(proc, "poll", poll)
        asking = threading.Thread(target=getattr(host, ask))
        asking.start()
        assert polling.wait(timeout=10)
        acquired = host._lock.acquire(timeout=5)
        free.set()
        asking.join(timeout=10)
        assert acquired
        host._lock.release()

    @pytest.mark.skipif(scope_options() is None, reason="no systemd user manager")
    def test_a_daemonized_descendant_ends_with_its_step(self, scoped, cluster, tmp_path):
        """``setsid`` leaves the process group, which is all ``killpg`` reaches; it cannot leave the scope."""
        cluster(launcher="host")
        pid = tmp_path / "daemon.pid"
        script = f"setsid bash -c 'echo $$ > {pid}; exec sleep 300' & while [ ! -s {pid} ]; do sleep 0.05; done"
        out = tmp_path / "o.out"
        proc = scoped.launch(LaunchSpec(command=["bash", "-c", script], step_name="engine", output=str(out)))
        assert proc.wait(timeout=20) == 0, out.read_text()
        assert _gone_within(int(pid.read_text()))

    @pytest.mark.skipif(scope_options() is None, reason="no systemd user manager")
    def test_a_scoped_step_is_signalled_and_sees_its_own_environment(self, scoped, cluster, tmp_path):
        cluster(launcher="host")
        assert _output(scoped, tmp_path, 'echo "${XDG_RUNTIME_DIR-unset} $0 100%"') == "unset bash 100%\n"
        proc = scoped.launch(LaunchSpec(command=["sleep", "60"], step_name="w", output=str(tmp_path / "w.out")))
        time.sleep(0.5)
        assert scoped.signal_step("w", "TERM")
        assert proc.wait(timeout=10) == -15
