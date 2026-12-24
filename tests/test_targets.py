# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``--target`` resolution, ``srtctl targets`` and the machine probe."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from srtctl.cli import remote, submit
from srtctl.contract.failures import ClusterConfigError
from srtctl.core.config import get_srtslurm_setting, load_cluster_config, read_cluster_config
from srtctl.core.launcher import get_launcher
from srtctl.core.targets import TARGET_ENV, select_target
from srtctl.runtime_scripts import ssh_job, target_probe

REPO = Path(__file__).parents[1]
RECIPE = REPO / "examples" / "host" / "vllm-agg-1gpu.yaml"


@pytest.fixture
def configs(tmp_path, monkeypatch):
    """Write srtslurm.yaml and the user's targets file, each only when given."""
    monkeypatch.delenv(TARGET_ENV, raising=False)
    cluster_path, user_path = tmp_path / "srtslurm.yaml", tmp_path / "user" / "targets.yaml"
    user_path.parent.mkdir()
    monkeypatch.setenv("SRTSLURM_CONFIG", str(cluster_path))
    monkeypatch.setenv("SRTCTL_TARGETS_CONFIG", str(user_path))

    def write(cluster: dict | None = None, user: dict | None = None) -> None:
        for path, settings in ((cluster_path, cluster), (user_path, user)):
            path.unlink(missing_ok=True)
            if settings is not None:
                path.write_text(yaml.safe_dump(settings))

    return write


def run_cli(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["srtctl", *argv])
    try:
        submit.main()
    except SystemExit as exc:
        return exc.code or 0
    return 0


# -- resolution ------------------------------------------------------------------

SSH = {"host": "default-box", "workdir": "/repo"}


def test_without_a_target_srtslurm_yaml_applies_as_written(configs):
    configs({"launcher": "host", "ssh": SSH, "targets": {"spark": {"launcher": "docker"}}})
    assert read_cluster_config() == {"launcher": "host", "ssh": SSH, "targets": {"spark": {"launcher": "docker"}}}
    assert get_srtslurm_setting("ssh")["host"] == "default-box"
    configs()
    assert read_cluster_config() is None and load_cluster_config() is None


@pytest.mark.parametrize(
    ("cluster", "launcher"),
    [
        (None, "host"),
        ({"launcher": "slurm"}, "host"),
        ({"launcher": "host", "ssh": SSH}, "host"),
        ({"launcher": "docker", "ssh": SSH}, "docker"),
    ],
)
def test_localhost_is_this_machine_without_ssh(configs, cluster, launcher):
    configs(cluster)
    with select_target("localhost"):
        assert get_launcher().name == launcher
        assert get_srtslurm_setting("ssh") is None and remote.ssh_client() is None


def test_localhost_entry_adds_settings_but_cannot_be_another_machine(configs):
    configs({"launcher": "slurm", "targets": {"localhost": {"gpus_per_node": 2}}})
    with select_target("localhost"):
        assert get_launcher().name == "host" and get_srtslurm_setting("gpus_per_node") == 2
    configs({"targets": {"localhost": {"ssh": {"host": "elsewhere"}}}})
    with select_target("localhost"), pytest.raises(ClusterConfigError, match="localhost is this machine"):
        load_cluster_config()


def test_a_named_target_overlays_the_cluster_settings(configs):
    configs(
        {
            "launcher": "slurm",
            "ssh": None,
            "cluster": "lab",
            "gpus_per_node": 8,
            "default_mounts": {"/lustre": "/lustre"},
            "output_dir": "/lustre/out",
            "model_paths": {"qwen": "/lustre/qwen"},
            "targets": {
                "spark": {
                    "description": "desk",
                    "launcher": "docker",
                    "ssh": {"host": "spark01"},
                    "gpus_per_node": 1,
                    "default_mounts": {"/data": "/data"},
                    "default_bash_preamble": "ulimit -n 65536",
                    "environment": {"HF_HOME": "/data/hf"},
                    "output_dir": None,
                }
            },
        }
    )
    with select_target("spark"):
        assert read_cluster_config() == {
            "launcher": "docker",
            "ssh": {"host": "spark01"},
            "cluster": "lab",
            "gpus_per_node": 1,
            "default_mounts": {"/data": "/data"},  # replaced, not merged
            "default_bash_preamble": "ulimit -n 65536",
            "default_environment": {"HF_HOME": "/data/hf"},
            "output_dir": None,  # null clears the cluster's
            "model_paths": {"qwen": "/lustre/qwen"},
        }
        client = remote.ssh_client()
    assert client is not None and client.config.host == "spark01" and client.config.workdir is None
    assert client.remote_command("status", "ssh-1") == "srtctl remote status ssh-1 --target spark"


def test_a_target_never_inherits_another_machines_ssh(configs):
    configs({"launcher": "host", "ssh": SSH, "targets": {"desk": {"launcher": "docker"}}})
    with select_target("desk"):
        assert remote.ssh_client() is None and get_launcher().name == "docker"


@pytest.mark.parametrize("name", ["mac-studio-m4", "bench@10.0.0.7"])
def test_any_other_name_is_an_ssh_destination(configs, name):
    configs({"launcher": "docker", "ssh": SSH})
    with select_target(name):
        client = remote.ssh_client()
        assert client is not None
        # Nothing of the default target's ssh block, such as its checkout, applies to another machine.
        assert (client.config.host, client.config.workdir, client.config.bootstrap) == (name, None, "auto")
        assert get_launcher().name == "host"
    assert client.command()[-2] == name


@pytest.mark.parametrize("name", ["-oProxyCommand=x", "two words", ""])
def test_a_name_that_is_no_ssh_destination_is_refused(configs, name):
    configs()
    with select_target(name), pytest.raises(ClusterConfigError, match="not a target name or an SSH destination"):
        load_cluster_config()


def test_user_targets_are_merged_under_the_projects(configs):
    configs(
        {"targets": {"shared": {"ssh": {"host": "project-box"}}}},
        {"targets": {"shared": {"ssh": {"host": "user-box"}, "gpus_per_node": 4}, "mine": {"ssh": {"host": "mac"}}}},
    )
    with select_target("mine"):
        assert get_srtslurm_setting("ssh")["host"] == "mac"
    with select_target("shared"):
        assert get_srtslurm_setting("ssh")["host"] == "project-box"
        assert get_srtslurm_setting("gpus_per_node") is None  # the project's entry replaces the user's
    configs(None, {"targets": {"mine": {"ssh": {"host": "mac"}}}})
    with select_target("mine"):
        assert get_srtslurm_setting("ssh")["host"] == "mac"


@pytest.mark.parametrize(
    ("user", "message"),
    [
        ({"launcher": "host"}, "only `targets` goes here"),
        ({"targets": ["a"]}, "mapping of names"),
        ({"targets": {"x": {"gpus": 1}}}, "targets.x"),
        ({"targets": {"x": {"launcher": "slurm", "ssh": {"host": "a"}}}}, "ssh requires launcher"),
    ],
)
def test_a_broken_user_file_fails_only_when_a_target_is_named(configs, user, message):
    configs({"launcher": "host"}, user)
    assert get_launcher().name == "host"
    with select_target("x"), pytest.raises(ClusterConfigError, match=message):
        load_cluster_config()


def test_the_job_resolves_the_target_it_was_submitted_with(configs, monkeypatch, tmp_path, capsys):
    configs({"launcher": "slurm", "targets": {"desk": {"launcher": "host", "gpus_per_node": 2}}})
    monkeypatch.chdir(tmp_path)
    assert run_cli(monkeypatch, "dry-run", "-f", str(RECIPE), "--target", "desk") == 0
    out = capsys.readouterr().out
    assert f"export {TARGET_ENV}=desk" in out and "Target: desk, jobs start from this machine" in out
    assert TARGET_ENV not in os.environ and get_launcher().name == "slurm"  # nothing outlives the command
    monkeypatch.setenv(TARGET_ENV, "desk")  # inside the job
    assert get_launcher().name == "host" and get_srtslurm_setting("gpus_per_node") == 2
    # A job that cannot find its target must not take the name for an SSH machine and dispatch again.
    monkeypatch.setenv(TARGET_ENV, "gone")
    with pytest.raises(ClusterConfigError, match="no such target"):
        load_cluster_config()


def test_a_local_target_runs_the_whole_job_with_its_settings(configs, monkeypatch, tmp_path, capsys):
    """apply under --target localhost, down to what the job script exports, with srtslurm.yaml set to Slurm."""
    seen = tmp_path / "seen"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    uv = bindir / "uv"
    uv.write_text(f'#!/bin/sh\n[ "$1" = run ] && echo "$SRTCTL_TARGET $FROM_TARGET" > {seen}\nexit 0\n')
    uv.chmod(0o755)
    monkeypatch.setenv("HOME", str(tmp_path))  # so the job script finds no other uv first
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    root = tmp_path / "checkout"
    root.mkdir()
    settings = {
        "launcher": "slurm",
        "srtctl_root": str(root),
        "targets": {"localhost": {"environment": {"FROM_TARGET": "yes"}}},
    }
    configs(settings)
    args = (
        "apply",
        "-f",
        str(RECIPE),
        "--target",
        "localhost",
        "--no-preflight",
        "-o",
        str(tmp_path / "out"),
        "--json",
    )
    assert run_cli(monkeypatch, *args) == 0, capsys.readouterr()
    assert seen.read_text() == "localhost yes\n"
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert records[0]["slurm_job_id"].startswith("host-")


# -- srtctl targets --------------------------------------------------------------


def test_targets_list(configs, monkeypatch, capsys):
    configs(
        {"launcher": "docker", "targets": {"desk": {"description": "under the desk"}}},
        {"targets": {"mac": {"ssh": {"host": "mac.local"}}}},
    )
    assert run_cli(monkeypatch, "targets", "list", "--json") == 0
    desk, mac = json.loads(capsys.readouterr().out)
    assert (desk["name"], desk["launcher"], desk["ssh_host"]) == ("desk", "docker", None)
    assert desk["description"] == "under the desk" and desk["source"].endswith("srtslurm.yaml")
    assert (mac["name"], mac["launcher"], mac["ssh_host"]) == ("mac", "host", "mac.local")
    assert mac["source"].endswith("targets.yaml")
    monkeypatch.setenv("COLUMNS", "200")
    assert run_cli(monkeypatch, "targets", "list") == 0
    out = capsys.readouterr().out
    assert "under the desk" in out and "mac.local" in out
    configs()
    assert run_cli(monkeypatch, "targets", "list") == 0
    assert "No named targets" in capsys.readouterr().out


def test_probe_localhost_reports_this_machine_and_writes_nothing(configs, monkeypatch, capsys, tmp_path):
    configs({"launcher": "host", "ssh": SSH})
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert run_cli(monkeypatch, "targets", "probe", "localhost", "--json") == 0
    facts = json.loads(capsys.readouterr().out)
    assert facts["ssh_host"] is None and facts["cpu"]["count"] == os.cpu_count() and facts["memory_gib"] > 0
    assert facts["srtctl"]["checkout"] == str(REPO) and facts["srtctl"]["checkout_ready"] is True
    assert facts["srtctl"]["runtime"] is None
    assert not (tmp_path / "home").exists()
    assert run_cli(monkeypatch, "targets", "probe", "localhost") == 0
    assert "none: this machine" in capsys.readouterr().out


def fake_ssh(directory: Path, home: Path) -> None:
    """An ``ssh`` that runs the remote command here, as a login with its own home and a minimal PATH."""
    directory.mkdir(exist_ok=True)
    home.mkdir(exist_ok=True)
    path = directory / "ssh"
    path.write_text(
        f"#!{sys.executable}\nimport os, shlex, sys\n"
        "command = shlex.split(sys.argv[-1])[1:]\n"
        f"command[0] = {sys.executable!r}\n"
        f"os.execve(command[0], command, {{'PATH': '/usr/bin:/bin', 'HOME': {str(home)!r}}})\n"
    )
    path.chmod(0o755)


def test_probe_over_ssh(configs, monkeypatch, capsys, tmp_path):
    fake_ssh(tmp_path / "bin", tmp_path / "home")
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    configs({"targets": {"spark": {"launcher": "docker", "ssh": {"host": "spark01", "workdir": "~/srt-slurm"}}}})
    assert run_cli(monkeypatch, "targets", "probe", "spark", "--json") == 0
    facts = json.loads(capsys.readouterr().out)
    assert facts["ssh_host"] == "spark01" and facts["arch"]
    own = facts["srtctl"]
    assert own["checkout_ready"] is False and own["runtime_ready"] is False
    assert own["runtime"].startswith(str(tmp_path / "home" / ".cache" / "srtctl" / "runtime"))
    assert list((tmp_path / "home").iterdir()) == []  # read-only
    uv = tmp_path / "home" / ".local" / "bin" / "uv"
    uv.parent.mkdir(parents=True)
    uv.write_text("#!/bin/sh\necho 'uv 0.9.1 (abc)'\n")
    uv.chmod(0o755)
    (tmp_path / "home" / "srt-slurm" / ssh_job.CHECKOUT_MARKER).parent.mkdir(parents=True)
    (tmp_path / "home" / "srt-slurm" / ssh_job.CHECKOUT_MARKER).touch()
    assert run_cli(monkeypatch, "targets", "probe", "spark") == 0
    out = capsys.readouterr().out
    assert f"yes (0.9.1, {uv})" in out and "~/srt-slurm: yes" in out


def test_probe_of_an_unreachable_target_is_a_clear_error(configs, monkeypatch, capsys):
    configs()
    run = subprocess.run

    def answer(command, **kwargs):
        if command[0] != "ssh":
            return run(command, **kwargs)
        return subprocess.CompletedProcess(command, 255, "", "ssh: Could not resolve hostname typo")

    with patch.object(remote.subprocess, "run", side_effect=answer):
        assert run_cli(monkeypatch, "targets", "probe", "typo") == 1
    assert "SSH probe of typo failed: ssh: Could not resolve hostname typo" in capsys.readouterr().err


PROBE_REQUEST: target_probe.ProbeRequest = {
    "uv": "uv",
    "uv_directories": [],
    "checkout": None,
    "checkout_marker": "x",
    "runtime": None,
    "runtime_marker": "y",
}


def _machine(monkeypatch, *, system="Linux", release="6.8.0", machine="x86_64", files=(), commands=(), binaries=()):
    """Stand in for another machine: what its files, commands and platform answer."""
    monkeypatch.setattr(target_probe.platform, "system", lambda: system)
    monkeypatch.setattr(target_probe.platform, "release", lambda: release)
    monkeypatch.setattr(target_probe.platform, "machine", lambda: machine)
    monkeypatch.setattr(target_probe.platform, "mac_ver", lambda: ("26.1", ("", "", ""), machine))
    monkeypatch.setattr(target_probe, "_read", lambda path: dict(files).get(path, ""))
    monkeypatch.setattr(target_probe.shutil, "which", lambda name, path=None: name if name in binaries else None)
    answers = dict(commands)
    monkeypatch.setattr(target_probe, "_run", lambda *command: answers.get(" ".join(command), (1, "not mocked")))


MEMINFO = {"/proc/meminfo": "MemTotal:       125829120 kB\n"}  # 120 GiB
GPU_QUERY = "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits"


def test_probe_of_a_unified_memory_gpu_reports_the_machines_memory(monkeypatch):
    header = "| NVIDIA-SMI 580.95.05  Driver Version: 580.95.05  CUDA Version: 13.0 |"
    _machine(
        monkeypatch,
        machine="aarch64",
        files=MEMINFO,
        binaries=("nvidia-smi",),
        commands={GPU_QUERY: (0, "NVIDIA GB10, [N/A], 580.95.05"), "nvidia-smi": (0, header)},
    )
    facts = target_probe.probe(PROBE_REQUEST)
    assert facts["gpus"] == [{"name": "NVIDIA GB10", "memory_gib": 120.0, "memory_type": "unified"}]
    assert (facts["driver_version"], facts["cuda_version"]) == ("580.95.05", "13.0")


def test_probe_of_wsl2_and_a_gpu_with_its_own_memory(monkeypatch):
    _machine(
        monkeypatch,
        release="6.6.87.2-microsoft-standard-WSL2",
        files={**MEMINFO, "/etc/os-release": 'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04.3 LTS"\n'},
        binaries=("nvidia-smi", "docker"),
        commands={
            GPU_QUERY: (0, "NVIDIA GeForce RTX 5090, 32607, 591.10"),
            "docker version --format {{.Server.Version}}": (1, "permission denied while trying to connect"),
        },
    )
    facts = target_probe.probe(PROBE_REQUEST)
    assert facts["os"] == {"name": "wsl2", "version": "Ubuntu 24.04.3 LTS"}
    assert facts["gpus"][0]["memory_gib"] == 31.8 and facts["gpus"][0]["memory_type"] == "dedicated"
    assert facts["cuda_version"] is None  # not reported: unknown, not a guess
    assert facts["docker"] == {
        "available": False,
        "version": None,
        "error": "permission denied while trying to connect",
    }


def test_probe_of_apple_silicon(monkeypatch):
    _machine(
        monkeypatch,
        system="Darwin",
        machine="arm64",
        commands={
            "sysctl -n hw.memsize": (0, str(128 * 1024**3)),
            "sysctl -n machdep.cpu.brand_string": (0, "Apple M4 Max"),
        },
    )
    facts = target_probe.probe(PROBE_REQUEST)
    assert facts["os"] == {"name": "macos", "version": "26.1"} and facts["memory_gib"] == 128.0
    assert facts["gpus"] == [{"name": "Apple M4 Max", "memory_gib": 128.0, "memory_type": "unified"}]
    assert facts["driver_version"] is None


def test_probe_says_why_there_is_no_gpu(monkeypatch):
    _machine(monkeypatch, binaries=("nvidia-smi",), commands={GPU_QUERY: (9, "couldn't communicate with the driver")})
    facts = target_probe.probe(PROBE_REQUEST)
    assert facts["gpus"] == [] and "couldn't communicate" in facts["error"]
    assert facts["memory_gib"] is None


@pytest.mark.parametrize("helper", [ssh_job, target_probe])
def test_helpers_sent_to_a_target_run_on_a_stock_macos_python(helper):
    source = Path(helper.__file__).read_text()
    tree = ast.parse(source, feature_version=(3, 9))
    imported = {
        name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for name in ([node.module or ""] if isinstance(node, ast.ImportFrom) else [alias.name for alias in node.names])
    }
    assert imported <= sys.stdlib_module_names
    # One argument of the remote command line; Linux caps one at 128 KiB.
    assert len(remote.SSHClient(remote.SSHConfig(host="x")).command(helper)[-1].encode()) < 100_000
