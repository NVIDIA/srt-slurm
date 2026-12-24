# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SSH transport contracts with a local fake SSH executable and real detached processes."""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import tomli as tomllib
import yaml

from srtctl.cli import interactive, remote, remote_runtime, submit
from srtctl.cli.remote_runtime import build_runtime_bundle
from srtctl.contract.failures import FailureCode, SrtFailure
from srtctl.core.config import load_cluster_config
from srtctl.core.docker import DockerLauncher
from srtctl.core.launcher import LaunchSpec
from srtctl.core.schema import SSHConfig, TargetConfig
from srtctl.runtime_scripts import ssh_job
from srtctl.version import package_version


def executable(path: Path, source: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{source}", encoding="utf-8")
    path.chmod(0o755)
    return path


REPO = Path(__file__).parents[1]
VALID_RECIPE = REPO / "examples" / "host" / "vllm-agg-1gpu.yaml"


def host_recipe() -> dict:
    """``VALID_RECIPE`` for tests with a stand-in uv and engine, without the ``provision`` that would install vLLM."""
    recipe = yaml.safe_load(VALID_RECIPE.read_text())
    recipe.pop("provision", None)
    return recipe


def refuse_ssh():
    """Fail on any connection; other commands (``git``) run."""
    run = subprocess.run

    def guard(command, **kwargs):
        assert command[0] != "ssh", "connected"
        return run(command, **kwargs)

    return patch.object(remote.subprocess, "run", side_effect=guard)


def wait_until(condition, seconds: float = 10) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.05)


def is_running(pid: int) -> bool:
    return pid in ssh_job._processes()


def wait_for_state(client: remote.SSHClient, job_id: str, expected: tuple[str, ...], seconds: float = 10) -> dict:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = client.run(client.request("status", job_id))
        assert isinstance(result, dict)
        if result["state"] in expected:
            return result
        time.sleep(0.05)
    pytest.fail(f"job did not reach {expected}: {result}")


FAKE_UV = """\
import json, os, signal, subprocess, sys, time
from pathlib import Path
args = sys.argv[1:]
recipe = Path(args[args.index("--file") + 1].split(":")[0])
text = recipe.read_text()
spec = json.loads(text) if text.startswith("{") else {}  # a YAML recipe is only recorded
cluster = json.loads(Path(os.environ["SRTSLURM_CONFIG"]).read_text())
print(json.dumps({"args": args, "cwd": os.getcwd(), "cluster": cluster,
    "venv": os.environ.get("VIRTUAL_ENV"), "path": os.environ["PATH"]}), flush=True)
if spec.get("schema") == 2:
    from srtctl.mock import MockOptions, run_mock_sweep
    def capture(call):
        print("mock-step=" + str(call.get("step_name")), flush=True)
    sys.exit(run_mock_sweep(config_path=recipe, output_dir=recipe.parent / "mock-run",
        job_id="4242", options=MockOptions(on_srun=capture)))
if spec.get("sleep"):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    print("child=" + str(child.pid), flush=True)
    try:
        child.wait()
    except KeyboardInterrupt:
        child.wait(timeout=5)
        print("graceful shutdown", flush=True)
if spec.get("hang"):
    # An apply that ignores Ctrl+C, with an engine in a session of its own, as the host launcher starts it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    engine = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"], start_new_session=True)
    print("child=" + str(engine.pid), flush=True)
    engine.wait()
    print("engine gone", flush=True)
sys.exit(spec.get("exit_code", 0))
"""

# Runs what `uv run` would with this interpreter, so the real apply, job script and orchestrator run.
PASSTHROUGH_UV = """\
import os, sys, time
from pathlib import Path
args = sys.argv[1:]
if args[0] == "run":
    if "--project" in args:
        # `uv run` imports srtctl from the project it is given, whatever this interpreter has installed.
        source = args[args.index("--project") + 1] + "/src"
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [os.environ.get("PYTHONPATH"), source]))
    if "srtctl.cli.do_sweep" in args:
        Path("orchestrator-starting").touch()
        time.sleep(float(os.environ.get("SLOW_ORCHESTRATOR_START", "0")))
        os.execv(sys.executable, [sys.executable, *args[args.index("-m"):]])
    os.execv(sys.executable, [sys.executable, *args[args.index("python") + 1:]])
print("uv passthrough")
"""

# ENGINE_PID_FILE is replaced by its path: a job's processes need not get the variables of the SSH session.
FAKE_VLLM = """\
import os, time
from pathlib import Path
Path(ENGINE_PID_FILE).write_text(str(os.getpid()))
time.sleep(300)
"""


@pytest.fixture
def target(tmp_path, monkeypatch):
    """Execute the exact remote helper locally, with no SSH server, GPU or Slurm."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    executable(
        bindir / "ssh",
        "import os, shlex, sys\n"
        "assert '-T' in sys.argv and 'BatchMode=yes' in sys.argv\n"
        "assert 'StrictHostKeyChecking=yes' in sys.argv\n"
        "command = shlex.split(sys.argv[-1])\n"
        "assert command.pop(0) == 'exec'\n"
        "os.execv(command[0], command)\n",
    )
    monkeypatch.setenv("PATH", str(bindir) + os.pathsep + os.environ["PATH"])
    workdir = tmp_path / "remote checkout's files"
    marker = workdir / ssh_job.CHECKOUT_MARKER
    marker.parent.mkdir(parents=True)
    marker.touch()
    uv = executable(bindir / "fake uv", FAKE_UV)
    config = SSHConfig(
        host="gpu-box",
        workdir=str(workdir),
        bootstrap="checkout",
        python=sys.executable,
        uv=str(uv),
        stop_timeout_seconds=30,
    )
    client = remote.SSHClient(config)
    jobs: list[str] = []

    def launch(**recipe):
        request = client.request("submit", "ssh-" + uuid.uuid4().hex)
        request["recipe"] = json.dumps(recipe)
        request["recipe_name"] = "recipe.yaml"
        request["stop_timeout_seconds"] = recipe.get("stop_timeout", 30)
        request["cluster_config"] = {"launcher": "host"}
        result = client.run(request)
        assert isinstance(result, dict)
        jobs.append(result["job_id"])
        return result

    yield client, launch
    for job_id in jobs:
        state = client.run(client.request("status", job_id))
        if state["state"] not in ssh_job.TERMINAL_STATES:
            client.run(client.request("stop", job_id))
            wait_for_state(client, job_id, ssh_job.TERMINAL_STATES)


def test_ssh_requires_a_launcher_that_supports_it():
    ssh = {"host": "gpu", "workdir": "/repo"}
    with pytest.raises(ValueError, match="ssh requires launcher: docker or host"):
        TargetConfig.Schema().load({"launcher": "slurm", "ssh": ssh})
    for launcher in ("docker", "host"):
        assert TargetConfig.Schema().load({"launcher": launcher, "ssh": ssh}).launcher == launcher


@pytest.mark.parametrize(
    "settings",
    [
        {"host": "-oProxyCommand=bad", "workdir": "/repo"},
        {"host": "gpu box", "workdir": "/repo"},
        {"host": "@gpu", "workdir": "/repo"},
        {"host": "user@", "workdir": "/repo"},
        {"host": "@", "workdir": "/repo"},
        {"host": "gpu", "workdir": "relative/repo"},
        {"host": "gpu", "bootstrap": "checkout"},
        {"host": "gpu", "bootstrap": "git"},
        {"host": "gpu", "workdir": "/repo", "venv": "/remote/engine-env"},
    ],
)
def test_invalid_ssh_config_never_falls_back_to_local(settings, tmp_path, monkeypatch):
    config = tmp_path / "srtslurm.yaml"
    config.write_text(yaml.safe_dump({"default_target": "gpu", "targets": {"gpu": {"ssh": settings}}}))
    monkeypatch.setenv("SRTSLURM_CONFIG", str(config))
    with pytest.raises(ValueError, match=r"Invalid targets\.gpu"):
        load_cluster_config()


def test_ssh_uses_passwordless_auth_and_existing_known_hosts():
    command = remote.SSHClient(SSHConfig(host="user@gpu-box", workdir="~/srt-slurm")).command()
    assert command[command.index("--") + 1] == "user@gpu-box"
    assert "BatchMode=yes" in command
    assert "StrictHostKeyChecking=yes" in command


@pytest.fixture
def mac_python(tmp_path, monkeypatch):
    """Runs a client's remote command line as a Mac's non-interactive session does; returns the python3 that ran.

    ``python3`` on its PATH is Apple's stub, which fails until the Xcode license is accepted.
    """
    homebrew, local, system = (tmp_path / name / "python3" for name in ("homebrew", "local", "system"))
    for path in (homebrew, local, system):
        path.parent.mkdir()
    executable(system, "import sys\nsys.exit('You have not agreed to the Xcode license agreements.')\n")
    assert remote._PYTHON_PATHS == ("/opt/homebrew/bin/python3", "/usr/local/bin/python3")
    monkeypatch.setattr(remote, "_PYTHON_PATHS", (str(homebrew), str(local)))

    def run(**ssh: str) -> subprocess.CompletedProcess[str]:
        command = remote.SSHClient(SSHConfig(host="mac", **ssh)).command()[-1]
        return subprocess.run(
            ["/bin/sh", "-c", command], env={"PATH": str(system.parent)}, capture_output=True, text=True, check=False
        )

    return run, homebrew, local


# Prints its own path, and checks it got the helper's source unchanged.
REPORT_PYTHON = (
    "import sys\nfrom pathlib import Path\n"
    f"assert sys.argv[1:] == ['-u', '-c', Path({ssh_job.__file__!r}).read_text()]\nprint(sys.argv[0])\n"
)


def test_the_default_python_prefers_homebrew_over_the_xcode_stub(mac_python):
    run, homebrew, local = mac_python
    result = run()
    assert result.returncode == 1 and "Xcode license" in result.stderr  # nothing else is installed
    executable(local, REPORT_PYTHON)
    assert run().stdout.strip() == str(local)
    executable(homebrew, REPORT_PYTHON)
    assert run(python="python3").stdout.strip() == str(homebrew)
    homebrew.chmod(0o644)  # not executable, so not taken
    assert run().stdout.strip() == str(local)


def test_an_explicit_python_is_run_as_configured(mac_python, tmp_path):
    run, homebrew, _local = mac_python
    executable(homebrew, REPORT_PYTHON)
    custom = executable(tmp_path / "python3", REPORT_PYTHON)
    assert run(python=str(custom)).stdout.strip() == str(custom)
    custom.unlink()
    result = run(python=str(custom))
    assert result.returncode == 127 and not result.stdout  # an error, not a fallback
    command = remote.SSHClient(SSHConfig(host="mac", python="/custom/python3")).command()[-1]
    assert command.startswith("exec /custom/python3 -u -c ")


def test_remote_environment_reuses_existing_host_environment(tmp_path, monkeypatch):
    uv_home = tmp_path / "uv-home"
    uv_home.mkdir()
    uv = executable(uv_home / "uv", "")
    client = remote.SSHClient(SSHConfig(host="gpu", workdir=str(tmp_path), uv=str(uv)))
    request = client.request("submit", "ssh-" + "a" * 32)
    environment = {
        "PATH": "/remote/engine-env/bin:/usr/bin",
        "SRTCTL_TARGET": "stale-target",
        "VIRTUAL_ENV": "/remote/engine-env",
        "SLURM_JOB_ID": "stale-allocation",
        "SRTCTL_HOST_PATH": "/stale/tools",
        "SRTCTL_HOST_VIRTUAL_ENV": "/stale/env",
    }
    with patch.dict(os.environ, environment, clear=True):
        actual = ssh_job._environment(request, tmp_path / "job", tmp_path)
    # The job script runs this uv; a recipe's commands find it by name, after the engine's directories.
    assert actual[ssh_job.UV_BIN_ENV] == str(uv)
    assert actual["PATH"] == f"{environment['PATH']}:{uv_home}"
    assert "SRTCTL_TARGET" not in actual and actual[ssh_job.SSH_JOB_ENV] == request["job_id"]
    assert actual["VIRTUAL_ENV"] == environment["VIRTUAL_ENV"]
    assert actual["UV_PROJECT_ENVIRONMENT"] == str(tmp_path / ".venv")
    assert not any(key.startswith(("SLURM_", "SRTCTL_HOST_")) for key in actual)
    assert "venv" not in request


def test_detached_submit_stages_recipe_and_remote_config(target):
    client, launch = target
    state = launch()
    state = wait_for_state(client, state["job_id"], ("succeeded",))
    root = Path(state["output_dir"])
    assert root.stat().st_mode & 0o777 == 0o700
    assert json.loads((root / "recipe.yaml").read_text()) == {}
    record = json.loads((root / "apply.log").read_text().splitlines()[0])
    assert record["cwd"] == client.config.workdir
    assert "ssh" not in record["cluster"]
    assert record["cluster"]["srtctl_root"] == client.config.workdir
    assert "venv" not in json.loads((root / "request.json").read_text())
    assert record["venv"] == os.environ.get("VIRTUAL_ENV")
    assert record["path"] == os.environ["PATH"]
    assert "--yes" in record["args"] and "--json" in record["args"]
    assert state["exit_code"] == 0


def test_transferred_recipe_runs_a_host_sweep_through_the_mock_orchestrator(target):
    client, launch = target
    state = launch(**host_recipe())
    state = wait_for_state(client, state["job_id"], ("succeeded", "failed"))
    log = Path(state["log_file"]).read_text()
    assert state["state"] == "succeeded", log
    assert "mock-step=agg_0_" in log
    assert "mock-step=benchmark" in log


def test_job_survives_submit_connection_and_can_be_stopped_later(target):
    client, launch = target
    state = launch(sleep=True)
    # The submit SSH process has exited. A second SSH connection can still see and stop the job.
    state = wait_for_state(client, state["job_id"], ("running",))
    root = Path(state["output_dir"])
    deadline = time.monotonic() + 5
    while "child=" not in (root / "apply.log").read_text() and time.monotonic() < deadline:
        time.sleep(0.05)
    listing = client.run(client.request("list"))
    assert any(item["job_id"] == state["job_id"] for item in listing)
    child_pid = int((root / "apply.log").read_text().split("child=")[1].splitlines()[0])
    os.kill(child_pid, 0)
    response = client.run(client.request("stop", state["job_id"]))
    assert response["stop_requested"]
    state = wait_for_state(client, state["job_id"], ("stopped",))
    assert "graceful shutdown" in (root / "apply.log").read_text()
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


def test_failure_preserves_exit_code_and_logs(target, capfd):
    client, launch = target
    state = launch(exit_code=7)
    state = wait_for_state(client, state["job_id"], ("failed",))
    assert state["exit_code"] == 7
    client.run(client.request("logs", state["job_id"]))
    assert '"cwd":' in capfd.readouterr().out


def test_interrupting_log_follow_leaves_the_job_running(target):
    client, launch = target
    state = launch(sleep=True)
    follower = subprocess.Popen(
        client.command(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        # As in a terminal, even when pytest itself runs in the background of a script, with SIGINT ignored.
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),  # noqa: PLW1509
    )
    try:
        assert follower.stdin is not None and follower.stdout is not None
        follower.stdin.write(json.dumps(client.request("logs", state["job_id"], follow=True)))
        follower.stdin.close()
        assert '"cwd":' in follower.stdout.readline()  # it is following
        follower.send_signal(signal.SIGINT)
        follower.wait(timeout=10)
        current = client.run(client.request("status", state["job_id"]))
        assert current["state"] == "running" and not current["stop_requested"]
    finally:
        follower.kill()
        follower.wait(timeout=5)


def test_stop_of_a_stale_job_leaves_a_marker_and_never_signals_a_saved_pid(tmp_path):
    directory = tmp_path / "outputs" / "ssh" / ("ssh-" + "a" * 32)
    directory.mkdir(parents=True)
    state = {"state": "running", "updated_at": time.time() - 60, "pid": os.getpid()}
    (directory / "status.json").write_text(json.dumps(state))
    request = remote.SSHClient(SSHConfig(host="gpu", workdir=str(tmp_path))).request("stop", directory.name)
    with patch.object(ssh_job.os, "killpg") as killpg:
        assert ssh_job.read_state(directory)["state"] == "unknown"
        response = ssh_job.handle(request)
        killpg.assert_not_called()
    # A supervisor that was only slow to write its heartbeat still finds the request.
    assert (directory / "stop.requested").exists()
    assert response["state"] == "unknown" and "unconfirmed" in response["error"]


@pytest.mark.parametrize("job_id", ["../other-job", "123", "ssh-../../x", "ssh-" + "g" * 32])
def test_control_rejects_invalid_job_ids(job_id):
    with pytest.raises(ValueError, match="job ID"):
        ssh_job.job_directory("/repo", job_id)


def test_missing_remote_checkout_fails_before_staging(tmp_path):
    client = remote.SSHClient(SSHConfig(host="gpu", workdir=str(tmp_path), bootstrap="checkout"))
    request = client.request("submit", "ssh-" + "a" * 32)
    request["cluster_config"] = {"launcher": "host"}
    with pytest.raises(ssh_job.SetupError, match="checkout"):
        ssh_job.submit(request)
    assert not (tmp_path / "outputs").exists()


@pytest.fixture
def ssh_cluster(target, tmp_path, monkeypatch):
    """Make the fake SSH target ``default_target``; returns its client and a function that runs ``srtctl``.

    ``cluster`` holds more srtslurm.yaml settings, and ``ssh`` changes of the target's.
    """
    client, _launch = target
    config = tmp_path / "cluster.yaml"

    def srtctl(*argv: str, cluster: dict | None = None, ssh: dict | None = None) -> int:
        box = {"ssh": {**SSHConfig.Schema().dump(client.config), **(ssh or {})}}
        settings = {"launcher": "host", "default_target": "box", "targets": {"box": box}, **(cluster or {})}
        config.write_text(yaml.safe_dump(settings))
        monkeypatch.setenv("SRTSLURM_CONFIG", str(config))
        monkeypatch.delenv("RUNNER_NAME", raising=False)
        monkeypatch.setattr(sys, "argv", ["srtctl", *argv])
        try:
            submit.main()
        except SystemExit as exc:
            return exc.code
        return 0

    return client, srtctl


def test_cli_dispatches_without_local_path_checks_and_preserves_arguments(ssh_cluster, tmp_path, capsys):
    client, srtctl = ssh_cluster
    recipe = tmp_path / "recipe.yaml"
    base = {**host_recipe(), "model": {"path": "/only/on/remote", "container": "x"}}
    base["model"]["precision"] = "fp8"
    recipe.write_text(json.dumps({"base": base, "override_variant": {"name": "variant-job"}}))
    value = "name=do not expand $(touch /no-such-marker)"
    assert srtctl("apply", "-f", f"{recipe}:override_variant", "--json", "--set", value) == 0

    (record,) = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert record["schema_version"] == 1 and record["status"] == "accepted" and record["submission_index"] == 1
    assert record["recipe_path"] == str(recipe) and record["ssh_host"] == "gpu-box"
    assert record["job_name"] == value.partition("=")[2]
    assert "slurm_job_id" not in record
    state = wait_for_state(client, record["ssh_job_id"], ("succeeded",))
    assert record["output_dir"] == state["output_dir"] and record["log_file"] == state["log_file"]
    seen = json.loads(Path(state["log_file"]).read_text().splitlines()[0])
    assert seen["args"][seen["args"].index("--set") + 1] == value
    assert seen["args"][seen["args"].index("--file") + 1].endswith("recipe.yaml:override_variant")
    # `remote list` tells submissions apart by recipe.
    (listed,) = client.run(client.request("list"))
    assert listed["recipe"] == "recipe.yaml:override_variant"


def test_apply_sends_only_the_cluster_keys_the_user_wrote(ssh_cluster, capsys):
    client, srtctl = ssh_cluster
    written = {"default_bash_preamble": "export PATH=/engine/bin:$PATH", "containers": {"img": "vllm/vllm"}}
    assert srtctl("apply", "-f", str(VALID_RECIPE), "--json", cluster=written) == 0
    record = json.loads(capsys.readouterr().out)
    state = wait_for_state(client, record["ssh_job_id"], ("succeeded", "failed"))
    staged = json.loads((Path(state["output_dir"]) / "srtslurm.yaml").read_text())
    assert staged == {"launcher": "host", **written, "srtctl_root": client.config.workdir}


def test_a_job_sent_to_the_default_target_is_not_sent_on(ssh_cluster, capsys):
    """The staged settings are the target's own: none that would select a target there again."""
    client, srtctl = ssh_cluster
    paths = {"model_paths": {"qwen": "/data/qwen"}, "docker_gpus": "device=1"}
    box = {"description": "desk", "ssh": SSHConfig.Schema().dump(client.config), **paths}
    cluster = {"targets": {"box": box, "other": {"ssh": {"host": "elsewhere"}}}, "model_paths": {"qwen": "/lustre"}}
    assert srtctl("apply", "-f", str(VALID_RECIPE), "--json", cluster=cluster) == 0
    record = json.loads(capsys.readouterr().out)
    # Follow-ups name the target, so they still find the job when default_target changes.
    assert record["target"] == "box"
    state = wait_for_state(client, record["ssh_job_id"], ("succeeded", "failed"))
    staged = json.loads((Path(state["output_dir"]) / "srtslurm.yaml").read_text())
    assert staged == {"launcher": "host", **paths, "srtctl_root": client.config.workdir}


@pytest.mark.parametrize("command", ["dry-run", "preflight", "apply"])
def test_a_host_recipe_without_a_container_runs_over_ssh(ssh_cluster, tmp_path, capfd, command):
    """``launcher: host`` opens no image, so ``model.container`` may be left out, there as here."""
    client, srtctl = ssh_cluster
    config = host_recipe()
    del config["model"]["container"]
    config["model"]["path"] = str(tmp_path)
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(json.dumps(config))
    # The target's srtctl is the real one for a preflight, and the real orchestrator (mocked) for a job.
    ssh = {}
    if command == "preflight":
        (Path(client.config.workdir) / "src").rename(tmp_path / "unused")
        (Path(client.config.workdir) / "src").symlink_to(REPO / "src")
        ssh = {"uv": str(executable(tmp_path / "bin" / "passthrough", PASSTHROUGH_UV))}
    options = ["--json"] if command == "apply" else []
    assert srtctl(command, "-f", str(recipe), *options, ssh=ssh) in (0, None), capfd.readouterr()
    out = capfd.readouterr().out
    if command == "dry-run":
        assert "SSH job plan" in out and "Generated sbatch Script" in out
    elif command == "preflight":
        assert "model.path" in out and "container-missing" not in out
    else:
        state = wait_for_state(client, json.loads(out)["ssh_job_id"], ("succeeded", "failed"), seconds=30)
        log = Path(state["log_file"]).read_text()
        assert state["state"] == "succeeded" and "mock-step=agg_0_" in log, log


def test_a_docker_target_still_needs_a_container(ssh_cluster, tmp_path, capsys):
    client, srtctl = ssh_cluster
    config = host_recipe()
    del config["model"]["container"]
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(json.dumps(config))
    box = {"launcher": "docker", "ssh": SSHConfig.Schema().dump(client.config)}
    with refuse_ssh():
        assert srtctl("apply", "-f", str(recipe), "--json", cluster={"targets": {"box": box}}) == 1
    record = json.loads(capsys.readouterr().out)
    assert record["code"] == "recipe_invalid" and "model.container" in record["error"]


@pytest.mark.parametrize("rejection", ["unknown key", "older srtctl ignores the file"])
def test_target_that_does_not_load_the_staged_config_starts_nothing(target, tmp_path, monkeypatch, rejection):
    client, _launch = target
    fallback = tmp_path / "sitecustomize"
    fallback.mkdir()
    if rejection.startswith("older"):
        # What load_cluster_config did before it raised: warn and carry on with the default launcher.
        (fallback / "sitecustomize.py").write_text(
            "import srtctl.core.config as config\nconfig.load_cluster_config = lambda: None\n"
        )
        monkeypatch.setenv("PYTHONPATH", str(fallback))
    submitted = tmp_path / "submitted"
    executable(tmp_path / "bin" / "sbatch", f"open({str(submitted)!r}, 'w')")
    uv = executable(tmp_path / "bin" / "passthrough", PASSTHROUGH_UV)
    request = client.request("submit", "ssh-" + "b" * 32)
    request |= {"uv": str(uv), "recipe": VALID_RECIPE.read_text(), "recipe_name": "recipe.yaml"}
    request["cluster_config"] = {"launcher": "host", "key_from_a_newer_srtctl": 1}
    client.run(request)
    state = wait_for_state(client, request["job_id"], ssh_job.TERMINAL_STATES, seconds=30)
    log = Path(state["log_file"]).read_text()
    assert state["state"] == "failed" and state["exit_code"] != 0, log
    if rejection.startswith("older"):
        assert "loaded as launcher: None, not host" in log and "did not load" in state["error"]
    else:
        assert "key_from_a_newer_srtctl" in log
    assert not submitted.exists() and not (Path(state["output_dir"]) / "runs").exists()


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("{{{ not yaml", "recipe_invalid"),
        (VALID_RECIPE.read_text() + "\nbenchmrak: {}\n", "recipe_invalid"),
        (VALID_RECIPE.read_text().replace("nodes: 1", "nodes: 2"), "recipe_invalid"),
        (VALID_RECIPE.read_text().replace('type: "custom"', "type: sa-bench"), "recipe_invalid"),
        (VALID_RECIPE.read_text() + "\nsweep: {bogus: 3}\n", "recipe_invalid"),
    ],
    ids=["yaml", "unknown-key", "two-nodes", "container-benchmark", "sweep"],
)
def test_apply_rejects_an_invalid_recipe_before_connecting(ssh_cluster, tmp_path, capsys, text, code):
    _client, srtctl = ssh_cluster
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(text)
    with refuse_ssh():
        assert srtctl("apply", "-f", str(recipe), "--json") == 1
    record = json.loads(capsys.readouterr().out)
    assert (record["status"], record["code"]) == ("error", code), record
    assert "ssh_job_id" not in record


def test_serve_only_apply_accepts_a_benchmark_the_host_launcher_cannot_run(ssh_cluster, tmp_path, capsys):
    client, srtctl = ssh_cluster
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(json.dumps({**host_recipe(), "benchmark": {"type": "sa-bench"}}))
    # sa-bench needs its own settings; an unsupported type is refused only when it would run.
    config = yaml.safe_load(recipe.read_text())
    config["benchmark"] |= {"isl": 1, "osl": 1, "concurrencies": "1", "req_rate": "inf"}
    recipe.write_text(json.dumps(config))
    assert srtctl("apply", "-f", str(recipe), "--json") == 1
    assert "runs a script written for a container" in json.loads(capsys.readouterr().out)["error"]
    assert srtctl("apply", "-f", str(recipe), "--json", "--serve-only") == 0
    record = json.loads(capsys.readouterr().out)
    state = wait_for_state(client, record["ssh_job_id"], ("succeeded", "failed"))
    assert "--serve-only" in json.loads(Path(state["log_file"]).read_text().splitlines()[0])["args"]


@pytest.mark.parametrize(
    ("ssh_result", "code", "return_code"),
    [
        (subprocess.CompletedProcess([], 255, "", "Permission denied (publickey)."), "submission_failed", 255),
        (subprocess.CompletedProcess([], 0, "motd: welcome", ""), "submission_failed", 0),
        (subprocess.TimeoutExpired("ssh", 30), "submission_failed", None),
        (subprocess.CompletedProcess([], 127, "", "python3: not found"), "setup_incomplete", 127),
        (subprocess.CompletedProcess([], 3, "", "SSH job: ssh.workdir must contain"), "setup_incomplete", 3),
    ],
    ids=["auth", "garbage", "timeout", "no-python", "not-set-up"],
)
def test_submission_failures_are_records_naming_the_job(ssh_cluster, capsys, ssh_result, code, return_code):
    _client, srtctl = ssh_cluster
    run = subprocess.run

    def answer_ssh(command, **kwargs):
        if command[0] != "ssh":  # `git`, for the parser's --version
            return run(command, **kwargs)
        if isinstance(ssh_result, Exception):
            raise ssh_result
        return ssh_result

    with patch.object(remote.subprocess, "run", side_effect=answer_ssh):
        assert srtctl("apply", "-f", str(VALID_RECIPE), "--json") == 1
    record = json.loads(capsys.readouterr().out)
    assert (record["schema_version"], record["status"], record["code"]) == (1, "error", code)
    assert record["ssh_job_id"] in record["error"] and record["ssh_host"] == "gpu-box"
    assert record["cause"].get("return_code") == return_code and record["cause"]["producer"] == "ssh"
    # Only an unanswered submission may have left a job behind.
    assert ("srtctl remote status" in record["error"]) == (code == "submission_failed")


@pytest.mark.parametrize("argv", [("cache-inputs",), ("render", "--to", "out"), ("apply", "--mock")])
def test_commands_that_cannot_run_over_ssh_are_refused(ssh_cluster, argv, capsys):
    _client, srtctl = ssh_cluster
    with refuse_ssh():
        assert srtctl(argv[0], "-f", str(VALID_RECIPE), *argv[1:]) in (1, 2)
    assert "SSH" in "".join(capsys.readouterr())


@pytest.mark.parametrize(
    "text",
    [
        "launcher: host\ntargets:\n  box:\n    ssh:\n   host: gpu-box\n",  # mis-indented: not YAML
        "launcher: host\ntargets:\nbox:\n  ssh: {host: gpu-box}\n",  # mis-indented: YAML, but targets is empty
        "launcher: host\nssh: {host: gpu-box}\n",  # an SSH machine is a target
        "launcher: hots\n",
        "- launcher: host\n",
    ],
    ids=["syntax", "dedented", "top-level-ssh", "unknown-launcher", "list"],
)
def test_broken_cluster_config_never_falls_back_to_slurm(text, tmp_path, monkeypatch, capsys):
    config = tmp_path / "srtslurm.yaml"
    config.write_text(text)
    monkeypatch.setenv("SRTSLURM_CONFIG", str(config))
    monkeypatch.setattr(sys, "argv", ["srtctl", "apply", "-f", str(VALID_RECIPE), "--no-preflight", "--json"])
    with (
        patch.object(submit.subprocess, "run", side_effect=AssertionError("started something")),
        pytest.raises(SystemExit) as result,
    ):
        submit.main()
    assert result.value.code == 1
    record = json.loads(capsys.readouterr().out)
    assert record["code"] == "setup_incomplete" and str(config) in record["error"]


def test_missing_or_empty_cluster_config_is_no_config(tmp_path, monkeypatch):
    monkeypatch.setenv("SRTSLURM_CONFIG", str(tmp_path / "missing.yaml"))
    assert load_cluster_config() is None
    (tmp_path / "empty.yaml").write_text("# launcher: host\n")
    monkeypatch.setenv("SRTSLURM_CONFIG", str(tmp_path / "empty.yaml"))
    assert load_cluster_config() is None


# -- interactive mode ------------------------------------------------------------


class _Answers:
    """Stands in for questionary's prompts."""

    def __init__(self, *answers) -> None:
        self.answers = list(answers)

    def __call__(self, *_args, **_kwargs):
        return self

    def ask(self):
        return self.answers.pop(0)


@pytest.mark.parametrize("sweep", [False, True])
def test_interactive_submit_goes_to_the_ssh_target(ssh_cluster, tmp_path, monkeypatch, sweep):
    client, srtctl = ssh_cluster
    recipe = tmp_path / "recipe.yaml"
    config = host_recipe()
    recipe.write_text(json.dumps({**config, **({"sweep": {"n": [1, 2]}} if sweep else {})}))
    monkeypatch.setattr(interactive, "select_example", lambda: recipe)
    monkeypatch.setattr(interactive.questionary, "select", _Answers("submit"))
    monkeypatch.setattr(interactive.questionary, "confirm", _Answers(True))
    with patch.object(submit, "submit_with_orchestrator", side_effect=AssertionError("launched locally")):
        assert srtctl() == 0
    (job,) = client.run(client.request("list"))
    assert job["recipe"] == "recipe.yaml"
    wait_for_state(client, job["job_id"], ssh_job.TERMINAL_STATES, seconds=30)


def test_no_caller_starts_a_job_on_this_machine_when_the_target_is_an_ssh_machine(ssh_cluster):
    _client, srtctl = ssh_cluster
    assert srtctl("dry-run", "-f", str(VALID_RECIPE)) == 0  # writes the cluster config
    with (
        patch.object(submit.get_launcher(), "submit", side_effect=AssertionError("launched locally")),
        pytest.raises(SrtFailure, match="do not start on this machine") as failure,
    ):
        submit.submit_single(config_path=VALID_RECIPE, enforce_preflight=False)
    assert failure.value.code is FailureCode.INVOCATION_INVALID


# -- supervisor ------------------------------------------------------------------


def test_stop_timeout_terminates_engines_in_their_own_sessions(target):
    client, launch = target
    state = launch(hang=True, stop_timeout=1)
    log = Path(state["log_file"])
    wait_until(lambda: "child=" in log.read_text())
    engine = int(log.read_text().split("child=")[1].splitlines()[0])
    client.run(client.request("stop", state["job_id"]))
    state = wait_for_state(client, state["job_id"], ssh_job.TERMINAL_STATES, seconds=30)
    assert state["state"] == "failed" and "stop_timeout_seconds (1)" in state["error"]
    assert not is_running(engine)
    # Without its engine the apply could finish by itself, so its own cleanup ran.
    assert "engine gone" in log.read_text() and "teardown" not in state["error"]


def _supervisor(tmp_path: Path, **request) -> ssh_job.Supervisor:
    now = time.time()
    (tmp_path / "request.json").write_text(json.dumps({"stop_timeout_seconds": 0.5, **request}))
    (tmp_path / "status.json").write_text(json.dumps({"state": "running", "updated_at": now, "error": None}))
    return ssh_job.Supervisor(tmp_path)


def test_stop_timeout_kills_engines_before_an_orchestrator_that_never_exits(tmp_path, monkeypatch):
    monkeypatch.setattr(ssh_job, "FORCE_GRACE_SECONDS", 0.5)
    supervisor = _supervisor(tmp_path)
    ignore = "import signal, time; [signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGTERM)]; "
    engine = ignore + "print('engine up', flush=True); time.sleep(300)"
    orchestrator = (
        f"import subprocess, sys; {ignore}"
        f"p = subprocess.Popen([sys.executable, '-c', {engine!r}], start_new_session=True); "
        "print(p.pid, flush=True); time.sleep(300)"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", orchestrator], stdout=subprocess.PIPE, text=True, start_new_session=True
    )
    assert child.stdout is not None
    lines = {child.stdout.readline().strip(), child.stdout.readline().strip()}
    engine_pid = int((lines - {"engine up"}).pop())
    supervisor.stop(child)
    assert child.returncode == -signal.SIGKILL
    assert not is_running(engine_pid)
    assert "host_setup.teardown may not have run" in supervisor.state["error"]
    assert "still running" not in supervisor.state["error"]


def test_a_failed_heartbeat_write_is_retried_and_the_job_lives(tmp_path, capfd):
    supervisor = _supervisor(tmp_path)
    write = ssh_job._write_state
    with patch.object(ssh_job, "_write_state", side_effect=[OSError("disk full"), OSError("disk full"), None]):
        assert [supervisor.save(), supervisor.save(), supervisor.save()] == [False, False, True]
    assert capfd.readouterr().err.count("disk full") == 1  # once per streak, not once per beat
    with patch.object(ssh_job, "_write_state", side_effect=write) as beats:
        supervisor.next_heartbeat = 0
        for _ in range(20):
            supervisor.heartbeat()
    assert beats.call_count == 1  # one write per HEARTBEAT_SECONDS, however often it is polled


def test_spawned_apply_gets_the_default_sighup_handler(target):
    _client, launch = target
    state = launch(sleep=True)
    log = Path(state["log_file"])
    wait_until(lambda: "child=" in log.read_text())
    pid = int(log.read_text().split("child=")[1].splitlines()[0])
    if not Path("/proc").exists():
        pytest.skip("needs /proc")
    status = dict(
        line.split(":\t", 1) for line in Path(f"/proc/{pid}/status").read_text().splitlines() if ":\t" in line
    )
    assert not int(status["SigIgn"], 16) & (1 << (signal.SIGHUP - 1))


def test_following_logs_prints_what_was_written_as_the_job_ended(tmp_path, capsys):
    (tmp_path / "apply.log").write_text("first\n")

    def finish(_directory):
        with (tmp_path / "apply.log").open("a") as log:
            log.write("last words\n")
        return {"state": "succeeded"}

    with patch.object(ssh_job, "read_state", side_effect=finish):
        ssh_job.logs(tmp_path, follow=True)
    assert capsys.readouterr().out == "first\nlast words\n"


def test_following_logs_of_a_stale_job_says_why_it_ends(tmp_path, capsys):
    (tmp_path / "apply.log").write_text("first\n")
    (tmp_path / "status.json").write_text(json.dumps({"state": "running", "updated_at": 0}))
    ssh_job.logs(tmp_path, follow=True)
    output = capsys.readouterr()
    assert output.out == "first\n" and "heartbeat is stale" in output.err


def test_remote_status_of_an_unknown_job_is_a_clear_error(ssh_cluster, capsys):
    _client, srtctl = ssh_cluster
    job_id = "ssh-" + "c" * 32
    assert srtctl("remote", "status", job_id) == 1
    error = capsys.readouterr().err
    assert f"no SSH job {job_id}" in error and "submission" not in error


# -- the real apply, job script and orchestrator on the target -------------------------


@pytest.fixture(params=["checkout"])
def real_target(request, tmp_path, monkeypatch):
    """A target with a non-interactive session's PATH, uv only in ``~/.local/bin`` and vLLM only in a virtualenv.

    Only uv, vLLM and ssh are stand-ins: the staged supervisor runs the real ``srtctl apply``, which runs the
    real job script and orchestrator under ``launcher: host``, from a checkout there or from this srtctl uploaded.
    With ``custom-uv`` the only uv is one that ``ssh.uv`` names, under another file name.
    """
    uploaded = request.param == "uploaded"
    custom_uv = tmp_path / "tools" / "uv-custom" if request.param == "custom-uv" else None
    home, workdir, venv = tmp_path / "home", tmp_path / "checkout", tmp_path / "engine-venv"
    for directory in (home / ".local" / "bin", workdir, venv / "bin", tmp_path / "bin"):
        directory.mkdir(parents=True)
    for name in ("src", "configs"):
        if not uploaded:
            (workdir / name).symlink_to(REPO / name)
    if custom_uv is not None:
        custom_uv.parent.mkdir()
    executable(custom_uv or home / ".local" / "bin" / "uv", PASSTHROUGH_UV)
    engine_pid = tmp_path / "engine.pid"
    executable(venv / "bin" / "vllm", FAKE_VLLM.replace("ENGINE_PID_FILE", repr(str(engine_pid))))
    executable(
        tmp_path / "bin" / "ssh",
        "import os, shlex, sys\n"
        "command = shlex.split(sys.argv[-1])[1:]\n"
        f"env = {{'PATH': '/usr/local/bin:/usr/bin:/bin', 'HOME': {str(home)!r}, 'TMPDIR': {str(tmp_path)!r},\n"
        "       'SLOW_ORCHESTRATOR_START': os.environ.get('SLOW_ORCHESTRATOR_START', '0')}\n"
        "os.execve(command[0], command, env)\n",
    )
    assert shutil.which("uv", path="/usr/local/bin:/usr/bin:/bin") is None or pytest.skip("uv is a system binary")
    monkeypatch.setenv("PATH", str(tmp_path / "bin") + os.pathsep + os.environ["PATH"])
    client = remote.SSHClient(
        SSHConfig(
            host="gpu-box",
            workdir=None if uploaded else str(workdir),
            bootstrap="auto" if uploaded else "checkout",
            python=sys.executable,
            uv=str(custom_uv or "uv"),
            stop_timeout_seconds=60,
        )
    )
    model = tmp_path / "model"
    model.mkdir()
    recipe = host_recipe()
    recipe["model"]["path"] = str(model)
    recipe["observability"] = {"tachometer": {"enabled": False}}
    request = client.request("submit", "ssh-" + uuid.uuid4().hex)
    request |= {"recipe": json.dumps(recipe), "recipe_name": "recipe.yaml", "runtime": client.prepare_runtime()}
    request["cluster_config"] = {
        "launcher": "host",
        "default_bash_preamble": f"export PATH={venv / 'bin'}:$PATH",
    }

    def submit_job(*args: str, **cluster_config) -> dict:
        request["args"] = list(args)
        request["cluster_config"] |= cluster_config
        result = client.run(request)
        assert isinstance(result, dict)
        return result

    yield client, submit_job, workdir, engine_pid
    state = client.run(client.request("status", request["job_id"]))
    if state["state"] not in ssh_job.TERMINAL_STATES:
        client.run(client.request("stop", request["job_id"]))
        wait_for_state(client, request["job_id"], ssh_job.TERMINAL_STATES, seconds=90)


@pytest.mark.parametrize("real_target", ["checkout", "uploaded", "custom-uv"], indirect=True)
def test_stop_ends_a_real_host_job_whose_uv_and_engine_are_not_on_the_ssh_path(real_target):
    client, submit_job, _workdir, engine_pid = real_target
    state = submit_job()
    log = Path(state["log_file"])
    wait_until(lambda: engine_pid.exists() and engine_pid.read_text() or not _supervising(client, state), seconds=60)
    assert engine_pid.exists(), log.read_text()
    engine = int(engine_pid.read_text())
    assert is_running(engine)
    client.run(client.request("stop", state["job_id"]))
    state = wait_for_state(client, state["job_id"], ssh_job.TERMINAL_STATES, seconds=60)
    assert state["state"] == "stopped", log.read_text()
    assert "Received signal SIGINT, initiating cleanup" in log.read_text()
    assert not is_running(engine)
    # The job script ran the orchestrator from the srtctl the job was submitted with.
    assert (Path(state["runtime"]) / "orchestrator-starting").exists()


def _supervising(client: remote.SSHClient, state: dict) -> bool:
    return client.run(client.request("status", state["job_id"]))["state"] not in ssh_job.TERMINAL_STATES


def test_stop_during_orchestrator_startup_is_not_lost(real_target, monkeypatch):
    """The job script starts the orchestrator in the background, where bash makes it ignore SIGINT until it
    installs its handler, so the stop's first SIGINT has no effect."""
    client, submit_job, workdir, _engine_pid = real_target
    monkeypatch.setenv("SLOW_ORCHESTRATOR_START", "1.5")
    state = submit_job()
    log = Path(state["log_file"])
    wait_until(lambda: (workdir / "orchestrator-starting").exists(), seconds=60)
    client.run(client.request("stop", state["job_id"]))
    state = wait_for_state(client, state["job_id"], ssh_job.TERMINAL_STATES, seconds=60)
    assert state["state"] == "stopped", log.read_text()
    # It got past the ignored signal, and a repeat reached the handler.
    assert "Received signal SIGINT" in log.read_text()


# -- without a checkout on the target ----------------------------------------------------


@pytest.fixture
def bare_target(target, tmp_path, monkeypatch):
    """The fake SSH target with a home directory of its own and no srt-slurm in it; records the actions sent."""
    home = tmp_path / "remote-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    client = remote.SSHClient(replace(target[0].config, workdir=None, bootstrap="auto"))
    actions: list[str] = []
    exchange = remote.SSHClient.exchange

    def record(self, action, request, **kwargs):
        actions.append(json.loads(request).get("action", action))
        return exchange(self, action, request, **kwargs)

    monkeypatch.setattr(remote.SSHClient, "exchange", record)
    config = tmp_path / "bare.yaml"

    def srtctl(*argv: str, cluster: dict | None = None) -> int:
        ssh = {k: v for k, v in SSHConfig.Schema().dump(client.config).items() if v is not None}
        config.write_text(yaml.safe_dump({"targets": {"box": {"ssh": ssh, **(cluster or {})}}}))
        monkeypatch.setenv("SRTSLURM_CONFIG", str(config))
        monkeypatch.setattr(sys, "argv", ["srtctl", *argv, "--target", "box"])
        try:
            submit.main()
        except SystemExit as exc:
            return exc.code or 0
        return 0

    return client, srtctl, home, actions


def test_apply_uploads_srtctl_once_and_runs_from_it(bare_target, capsys):
    client, srtctl, home, actions = bare_target
    assert srtctl("apply", "-f", str(VALID_RECIPE), "--json") == 0
    record = json.loads(capsys.readouterr().out)
    assert record["target"] == "box" and actions == ["runtime", "stage", "submit"]
    state = wait_for_state(client, record["ssh_job_id"], ("succeeded", "failed"))
    log = Path(state["log_file"]).read_text()
    assert state["state"] == "succeeded", log
    # The jobs are not in the cache, which may be deleted.
    assert Path(state["output_dir"]).parent == home / ".local" / "share" / "srtctl" / "outputs" / "ssh"
    assert client.bundle is not None
    runtime = home / ".cache" / "srtctl" / "runtime" / client.bundle.digest
    seen = json.loads(log.splitlines()[0])
    assert state["runtime"] == str(runtime) == seen["cluster"]["srtctl_root"]
    assert seen["args"][seen["args"].index("--project") + 1] == str(runtime)
    assert not {"targets", "ssh"} & set(seen["cluster"])
    for name, content, _executable in client.bundle.files:
        assert (runtime / name).read_bytes() == content
    assert not list(runtime.parent.glob(".*"))  # no partial upload stays

    actions.clear()
    assert srtctl("apply", "-f", str(VALID_RECIPE), "--json") == 0
    again = json.loads(capsys.readouterr().out)
    assert actions == ["runtime", "submit"]
    wait_for_state(client, again["ssh_job_id"], ("succeeded",))
    # An upload that was never finished is not used.
    (runtime / ssh_job.COMPLETE).unlink()
    actions.clear()
    assert srtctl("apply", "-f", str(VALID_RECIPE), "--json") == 0
    assert actions == ["runtime", "stage", "submit"]
    wait_for_state(client, json.loads(capsys.readouterr().out)["ssh_job_id"], ("succeeded",))


def test_auto_bootstrap_prefers_the_checkout_in_workdir(target, capsys):
    client = remote.SSHClient(replace(target[0].config, bootstrap="auto"))
    found = client.run({**client.request("runtime"), "runtime": client.prepare_runtime()})
    assert found == {"runtime": str(Path(client.config.workdir).resolve())}


def test_a_workdir_without_a_checkout_holds_the_jobs_of_an_uploaded_srtctl(bare_target, tmp_path, capsys):
    client, _srtctl, _home, actions = bare_target
    client = remote.SSHClient(replace(client.config, workdir=str(tmp_path / "data")))
    client.prepare_runtime()
    assert actions == ["runtime", "stage"]
    assert ssh_job.job_directory(client.config.workdir, "ssh-" + "a" * 32).parent == tmp_path / "data/outputs/ssh"


def test_a_failure_before_submission_names_no_job(ssh_cluster, capsys):
    """Nothing can have started while srtctl is being prepared, so there is nothing to check before a retry."""
    _client, srtctl = ssh_cluster
    run = subprocess.run

    def answer_ssh(command, **kwargs):
        if command[0] != "ssh":
            return run(command, **kwargs)
        return subprocess.CompletedProcess([], 255, "", "Permission denied (publickey).")

    with patch.object(remote.subprocess, "run", side_effect=answer_ssh):
        assert srtctl("apply", "-f", str(VALID_RECIPE), "--json", ssh={"bootstrap": "auto"}) == 1
    record = json.loads(capsys.readouterr().out)
    assert "Permission denied" in record["error"] and "ssh_job_id" not in record and "may be" not in record["error"]


def _stage_request(files: dict[str, bytes], digest: str | None = None, **member) -> dict:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            for key, value in member.items():
                setattr(info, key, value)
            archive.addfile(info, io.BytesIO(content))
    digest = digest or ssh_job.tree_digest((name, content, False) for name, content in files.items())
    return {"action": "stage", "runtime": digest, "bundle": base64.b64encode(buffer.getvalue()).decode()}


@pytest.mark.parametrize(
    "request_",
    [
        _stage_request({"../escaped": b"x"}),
        _stage_request({"/tmp/escaped": b"x"}),
        _stage_request({"link": b""}, type=tarfile.SYMTYPE, linkname="/etc/passwd"),
        _stage_request({"file": b"changed"}, digest="0" * 32),
    ],
    ids=["parent", "absolute", "symlink", "other-content"],
)
def test_a_bad_upload_leaves_nothing(request_, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    with pytest.raises(RuntimeError, match="unexpected entry|does not match"):
        ssh_job.handle(request_)
    assert [path for path in tmp_path.rglob("*") if path.is_file() or path.is_symlink()] == []


@pytest.mark.parametrize("incomplete", [True, False], ids=["repair", "first"])
def test_concurrent_uploads_of_one_srtctl_all_succeed(tmp_path, monkeypatch, incomplete):
    monkeypatch.setenv("HOME", str(tmp_path))
    files = {f"src/srtctl/m{n}.py": b"x" * n for n in range(50)}
    request = _stage_request(files)
    runtime = ssh_job.runtime_directory(request["runtime"])
    uploads = 4
    # Every one finds the directory incomplete and unpacks its own copy before any of them publishes.
    unpacked = threading.Barrier(uploads)
    digest = ssh_job.tree_digest

    def tree_digest(entries):
        unpacked.wait(timeout=30)
        return digest(entries)

    monkeypatch.setattr(ssh_job, "tree_digest", tree_digest)
    for _round in range(5):
        if incomplete:
            (runtime / "stale").mkdir(parents=True, exist_ok=True)
            for n in range(200):
                (runtime / "stale" / str(n)).touch()
            (runtime / ssh_job.COMPLETE).unlink(missing_ok=True)
        else:
            shutil.rmtree(runtime, ignore_errors=True)
        results: list[object] = []

        def upload(results=results):
            try:
                results.append(ssh_job.stage(request))
            except Exception as exc:  # noqa: BLE001 - reported by the assertion below
                results.append(exc)

        threads = [threading.Thread(target=upload) for _ in range(uploads)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        assert results == [runtime] * uploads
        assert {p.relative_to(runtime).as_posix() for p in runtime.rglob("*") if p.is_file()} == {
            *files,
            ssh_job.COMPLETE,
        }
        assert not list(runtime.parent.glob(".*"))


def test_the_uploaded_srtctl_is_what_git_would_track(tmp_path):
    root = tmp_path / "repo"
    package = root / "src" / "srtctl"
    files = {
        "src/srtctl/__init__.py": "",
        "src/srtctl/new.py": "uncommitted = True",
        "src/srtctl/_version.py": "generated",
        "configs/setup.sh": "#!/bin/sh",
        "configs/etcd": "binary for this machine",
        "srtslurm.yaml": "secret: x",
        ".gitignore": "configs/etcd\nsrtslurm.yaml\n_version.py\n",
        "pyproject.toml": "[project]",
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    (root / "configs/setup.sh").chmod(0o755)
    expected = {"pyproject.toml", "src/srtctl/__init__.py", "src/srtctl/new.py", "configs/setup.sh"}
    plain = build_runtime_bundle(package)
    assert {name for name, _, _ in plain.files} == expected
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    bundle = build_runtime_bundle(package)
    assert {name for name, _, _ in bundle.files} == expected
    assert bundle.digest == plain.digest
    pyproject = tomllib.loads({name: text for name, text, _ in bundle.files}["pyproject.toml"].decode())
    assert pyproject["project"]["version"] == package_version()
    assert any(requirement.startswith("pyyaml") for requirement in pyproject["project"]["dependencies"])
    (package / "new.py").write_text("changed = True")
    assert build_runtime_bundle(package).digest != bundle.digest


def _source_tree(root: Path, *extra: str) -> Path:
    """A minimal srt-slurm source tree without git, with ``extra`` files; returns its package."""
    for name in ("pyproject.toml", "src/srtctl/__init__.py", "configs/setup.sh", *extra):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(name)
    return root / "src" / "srtctl"


@pytest.mark.parametrize("git", [True, False], ids=["git", "plain"])
@pytest.mark.parametrize("link", ["configs/notes.sh", "configs/data", "src/srtctl/extra.py"])
def test_a_link_in_the_source_is_never_followed_into_the_upload(tmp_path, git, link):
    root = tmp_path / "repo"
    package = _source_tree(root)
    secret = tmp_path / "secret"
    secret.mkdir()
    (secret / "key.sh").write_text("private")
    (root / link).symlink_to(secret if link == "configs/data" else secret / "key.sh")
    if git:
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "add", "."], cwd=root, check=True)
    with pytest.raises(SrtFailure, match=f"{link} is a link") as failure:
        build_runtime_bundle(package)
    assert failure.value.code is FailureCode.SETUP_INCOMPLETE


def test_a_tracked_directory_replaced_by_a_link_is_not_uploaded(tmp_path):
    root = tmp_path / "repo"
    package = _source_tree(root, "configs/patches/fix.sh")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    (root / "configs" / "patches").rename(tmp_path / "elsewhere")
    (root / "configs" / "patches").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(SrtFailure, match="is a link or below one"):
        build_runtime_bundle(package)


def test_local_files_are_not_taken_for_source(tmp_path, caplog):
    """Without git nothing says what is ignored, so only the kinds of file srtctl consists of are uploaded."""
    local = (
        "src/srtctl/.env",
        "src/srtctl/credentials.json",
        "configs/.env",
        "configs/srtslurm.yaml",
        "configs/token",
        "configs/id_rsa.pem",
        "configs/dg-cache/model.safetensors",
        "configs/flashinfer-cache/kernel.so",
        "srtslurm.yaml",
        ".env",
    )
    root = tmp_path / "repo"
    package = _source_tree(root, *local)
    (root / "configs" / "dump.py").write_bytes(b"#" * (remote_runtime._MAX_SOURCE_BYTES + 1))
    expected = {"pyproject.toml", "src/srtctl/__init__.py", "configs/setup.sh"}
    assert {name for name, _, _ in build_runtime_bundle(package).files} == expected
    # In a checkout, what git neither tracks nor ignores is held to the same, and named.
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    assert {name for name, _, _ in build_runtime_bundle(package).files} == expected
    assert f"Not uploading {root / 'configs/token'}" in caplog.text


def test_every_tracked_source_file_is_a_known_kind():
    """An srtctl without git (a wheel, an uploaded one) must upload what a checkout does."""
    tracked = subprocess.run(
        ["git", "ls-files", "src/srtctl", "configs"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.split()
    unknown = {name for name in tracked if not remote_runtime._is_source(name, (REPO / name).stat().st_size)}
    # Nothing on a target reads these: a test recipe and git's own file.
    assert unknown == {"configs/cpu-power-test.yaml", "configs/router-plugins/least-active/.gitignore"}, (
        "add the kind of file to _SOURCE_KINDS in cli/remote_runtime.py"
    )


def test_an_installed_srtctl_can_be_uploaded_too(tmp_path):
    package = tmp_path / "lib" / "site-packages" / "srtctl"
    (package / "__pycache__").mkdir(parents=True)
    (package / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"")
    (package / "__init__.py").touch()
    (package.parent / "yaml").mkdir()
    (package.parent / "yaml" / "__init__.py").touch()
    assert [name for name, _, _ in build_runtime_bundle(package).files] == ["pyproject.toml", "src/srtctl/__init__.py"]


def test_preflight_checks_the_paths_on_the_target(bare_target, tmp_path, capfd):
    _client, srtctl, home, _actions = bare_target
    uv = executable(tmp_path / "bin" / "passthrough", PASSTHROUGH_UV)
    ssh = {"host": "gpu-box", "python": sys.executable, "uv": str(uv)}
    recipe = tmp_path / "recipe.yaml"
    config = host_recipe()
    recipe.write_text(json.dumps({**config, "model": {**config["model"], "path": str(tmp_path / "missing")}}))
    assert srtctl("preflight", "-f", str(recipe), cluster={"ssh": ssh}) == 1
    out = capfd.readouterr().out
    assert "model.path" in out and "preflight failed on gpu-box" in out
    (tmp_path / "missing").mkdir()
    assert srtctl("preflight", "-f", str(recipe), cluster={"ssh": ssh}) == 0
    assert "model.path" in capfd.readouterr().out
    assert not (home / ".local").exists()  # it records no job


# -- containers on the target --------------------------------------------------------------


def test_docker_jobs_run_over_ssh_and_leave_no_container(bare_target, tmp_path, capsys):
    client, srtctl, _home, _actions = bare_target
    calls = tmp_path / "docker-calls"
    executable(
        tmp_path / "bin" / "docker",
        f"import sys\nopen({str(calls)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
        "print('c1\\nc2' if sys.argv[1] == 'ps' else '')\n",
    )
    recipe = REPO / "examples" / "docker" / "vllm-agg-1gpu.yaml"
    assert srtctl("apply", "-f", str(recipe), "--json", cluster={"launcher": "docker"}) == 0
    job_id = json.loads(capsys.readouterr().out)["ssh_job_id"]
    state = wait_for_state(client, job_id, ("succeeded", "failed"))
    seen = json.loads(Path(state["log_file"]).read_text().splitlines()[0])
    assert state["state"] == "succeeded" and seen["cluster"]["launcher"] == "docker"
    assert "docker" in seen["args"]  # the launcher the target must load the settings with
    # What the engine's containers are labelled with, whatever became of the processes that started them.
    label = f"label=srtctl.ssh-job={job_id}"
    assert calls.read_text().splitlines() == [f"ps -aq --filter {label}", "rm -f c1 c2"]


DOCKER_FAILURES = {
    "inspection": ("print('Cannot connect to the Docker daemon', file=sys.stderr); sys.exit(1)", "Cannot connect"),
    "removal": (
        "sys.argv[1] == 'ps' and (print('c1'), sys.exit(0)); print('cannot remove c1', file=sys.stderr); sys.exit(1)",
        "cannot remove c1",
    ),
    "timeout": ("import time; time.sleep(300)", "no answer after 0.5 s"),
}


@pytest.mark.parametrize("failure", DOCKER_FAILURES)
def test_a_failed_container_cleanup_is_an_error_of_the_job(tmp_path, monkeypatch, failure):
    source, reason = DOCKER_FAILURES[failure]
    executable(tmp_path / "docker", f"import sys\n{source}\n")
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(ssh_job, "CLEANUP_SECONDS", 0.5 if failure == "timeout" else 30)
    supervisor = _supervisor(tmp_path, cleanup=DockerLauncher.ssh_cleanup_command("ssh-" + "a" * 32))
    supervisor.clean_up()
    assert reason in supervisor.state["error"] and "may still be running" in supervisor.state["error"]
    # What a forced stop had to say is kept.
    supervisor.state["error"] = "Apply exceeded stop_timeout_seconds (1)"
    supervisor.clean_up()
    assert supervisor.state["error"].startswith("Apply exceeded stop_timeout_seconds (1); Cleanup failed")
    assert reason in supervisor.state["error"]


def test_a_stopped_job_whose_containers_may_remain_is_not_reported_as_stopped(target, tmp_path):
    client, _launch = target
    executable(tmp_path / "bin" / "docker", f"import sys\n{DOCKER_FAILURES['inspection'][0]}\n")
    job_id = "ssh-" + uuid.uuid4().hex
    request = client.request("submit", job_id)
    request |= {"recipe": json.dumps({"sleep": True}), "recipe_name": "recipe.yaml"}
    request |= {"cluster_config": {"launcher": "docker"}, "cleanup": DockerLauncher.ssh_cleanup_command(job_id)}
    log = Path(client.run(request)["log_file"])
    wait_until(lambda: "child=" in log.read_text())
    client.run(client.request("stop", job_id))
    state = wait_for_state(client, job_id, ssh_job.TERMINAL_STATES)
    assert state["state"] == "failed" and state["stop_requested"] and state["exit_code"] == 0
    assert "Cannot connect to the Docker daemon" in state["error"]
    assert "Cannot connect to the Docker daemon" in log.read_text()


def test_containers_of_an_ssh_job_carry_its_id(monkeypatch):
    spec = LaunchSpec(command=["true"], container_image="img")
    monkeypatch.setenv(ssh_job.SSH_JOB_ENV, "ssh-" + "a" * 32)
    assert "srtctl.ssh-job=ssh-" + "a" * 32 in DockerLauncher().docker_command(spec, "c")
    monkeypatch.delenv(ssh_job.SSH_JOB_ENV)
    assert not any("ssh-job" in word for word in DockerLauncher().docker_command(spec, "c"))


# -- srtctl remote pull -----------------------------------------------------------------


def test_pull_copies_results_wherever_the_job_put_them(ssh_cluster, tmp_path, capsys, monkeypatch):
    client, srtctl = ssh_cluster
    assert srtctl("apply", "-f", str(VALID_RECIPE), "--json") == 0
    record = json.loads(capsys.readouterr().out)
    job_id = record["ssh_job_id"]
    root = Path(wait_for_state(client, job_id, ("succeeded",))["output_dir"])
    inside, elsewhere = root / "runs" / "host-1", tmp_path / "scratch" / "host-2"
    secret = tmp_path / "secret"
    secret.write_text("not a result")
    for run in (inside, elsewhere):
        (run / "logs").mkdir(parents=True)
        (run / "recipe.lock.yaml").write_text(run.name)
        (run / "logs" / "benchmark.out").write_bytes(b"\x00\xffresult")
        (run / "logs" / "latest").symlink_to("benchmark.out")
        (run / "logs" / "outside").symlink_to(secret)
    # As the target's apply does; it starts the job without this variable.
    monkeypatch.setenv(ssh_job.SSH_RUNS_ENV, str(root / ssh_job.RUNS_FILE))
    for run in (inside, elsewhere):
        ssh_job.record_run(run)
    # An engine can print anything into this log, a copy of apply's own records included.
    private = tmp_path / "private"
    private.mkdir()
    (private / "id_rsa").write_text("not a result")
    with (root / "apply.log").open("a") as log:
        for status in ("accepted", "submitted"):
            record = {"schema_version": 1, "status": status, "slurm_job_id": "private", "output_dir": str(private)}
            log.write(json.dumps(record) + "\n")
    dest = tmp_path / "here"
    assert srtctl("remote", "pull", job_id, "--output", str(dest)) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["destination"] == str(dest / job_id)
    assert "outside: a link to outside" in captured.err
    pulled = {path.relative_to(dest / job_id).as_posix() for path in dest.rglob("*") if path.is_file()}
    run_files = ("recipe.lock.yaml", "logs/benchmark.out", "logs/latest")
    assert pulled == {
        "apply.log",
        "recipe.yaml",
        "srtslurm.yaml",
        "status.json",
        *(f"runs/{run}/{name}" for run in ("host-1", "host-2") for name in run_files),
    }
    assert (dest / job_id / "runs/host-2/logs/benchmark.out").read_bytes() == b"\x00\xffresult"
    # Pulling again updates the files and leaves your own beside them.
    (dest / job_id / "runs/host-1/logs/perf-analysis.md").write_text("mine")
    (inside / "recipe.lock.yaml").write_text("newer")
    assert srtctl("remote", "pull", job_id, "--output", str(dest)) == 0
    assert (dest / job_id / "runs/host-1/recipe.lock.yaml").read_text() == "newer"
    assert (dest / job_id / "runs/host-1/logs/perf-analysis.md").read_text() == "mine"
    assert [path.name for path in dest.iterdir()] == [job_id]
    assert (dest / job_id).stat().st_mode & 0o777 == 0o700


def _archive(name: str, content: bytes = b"x", **member) -> bytes:
    return base64.b64decode(_stage_request({"fine.log": b"ok", name: content}, **member)["bundle"])


@pytest.mark.parametrize(
    "archive",
    [
        _archive("../../escaped"),
        _archive("runs/../../../escaped"),
        _archive("/tmp/srtctl-test-escaped"),
        _archive("runs\\..\\escaped"),
        _archive("link", b"", type=tarfile.SYMTYPE, linkname="/etc/passwd"),
        _archive("hard", b"", type=tarfile.LNKTYPE, linkname="/etc/passwd"),
        _archive("device", b"", type=tarfile.CHRTYPE),
        b"Welcome to gpu-box!\n",
        _archive("cut.log", b"y" * 100_000)[:-60],
        b"",
    ],
    ids=["parent", "nested", "absolute", "windows", "symlink", "hardlink", "device", "motd", "cut", "empty"],
)
def test_pull_writes_nothing_from_an_unsafe_or_broken_archive(archive, ssh_cluster, tmp_path, capsys):
    _client, srtctl = ssh_cluster
    (tmp_path / "archive").write_bytes(archive)
    executable(
        tmp_path / "bin" / "ssh",
        f"import sys\nsys.stdin.read()\nsys.stdout.buffer.write(open({str(tmp_path / 'archive')!r}, 'rb').read())\n",
    )
    before = {path for path in tmp_path.rglob("*")}
    assert srtctl("remote", "pull", "ssh-" + "a" * 32, "--output", str(tmp_path / "here")) == 1
    error = capsys.readouterr().err
    assert "refused archive entry" in error or "no valid archive" in error
    created = {path for path in tmp_path.rglob("*")} - before
    assert created <= {tmp_path / "here", tmp_path / "cluster.yaml"}
    assert not Path("/tmp/srtctl-test-escaped").exists()


def test_pull_never_writes_through_a_link_in_the_destination(ssh_cluster, tmp_path, capsys):
    client, srtctl = ssh_cluster
    assert srtctl("apply", "-f", str(VALID_RECIPE), "--json") == 0
    job_id = json.loads(capsys.readouterr().out)["ssh_job_id"]
    root = Path(wait_for_state(client, job_id, ("succeeded",))["output_dir"])
    (root / "runs" / "host-1").mkdir(parents=True)
    (root / "runs" / "host-1" / "x.log").touch()
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "here" / job_id).mkdir(parents=True)
    (tmp_path / "here" / job_id / "runs").symlink_to(outside)
    assert srtctl("remote", "pull", job_id, "--output", str(tmp_path / "here")) == 1
    assert "is a link" in capsys.readouterr().err
    assert list(outside.iterdir()) == []


def test_pull_replaces_nothing_when_a_file_is_where_a_directory_goes(ssh_cluster, tmp_path, capsys):
    client, srtctl = ssh_cluster
    assert srtctl("apply", "-f", str(VALID_RECIPE), "--json") == 0
    job_id = json.loads(capsys.readouterr().out)["ssh_job_id"]
    root = Path(wait_for_state(client, job_id, ("succeeded",))["output_dir"])
    (root / "runs" / "host-1").mkdir(parents=True)
    (root / "runs" / "host-1" / "x.log").touch()
    here = tmp_path / "here" / job_id
    here.mkdir(parents=True)
    (here / "apply.log").write_text("an earlier pull")  # sorts before runs/
    (here / "runs").write_text("mine")
    assert srtctl("remote", "pull", job_id, "--output", str(tmp_path / "here")) == 1
    assert f"{here / 'runs'} is a file here" in capsys.readouterr().err
    assert {path.name: path.read_text() for path in here.iterdir()} == {"apply.log": "an earlier pull", "runs": "mine"}


@pytest.mark.parametrize("setting", ["--output", "output_dir"])
def test_pull_finds_the_run_of_a_relative_output_directory(real_target, tmp_path, setting):
    """The real apply, in ``ssh.workdir``, records where a relative path led; what it starts cannot."""
    client, submit_job, workdir, engine_pid = real_target
    base = workdir / "results" / "of this run"
    relative = str(base.relative_to(workdir))
    state = submit_job("--output", relative) if setting == "--output" else submit_job(output_dir=relative)
    log = Path(state["log_file"])
    wait_until(lambda: engine_pid.exists() and engine_pid.read_text() or not _supervising(client, state), seconds=60)
    assert engine_pid.exists(), log.read_text()
    (run,) = base.iterdir()
    if Path("/proc").exists():
        environment = Path(f"/proc/{engine_pid.read_text()}/environ").read_text()
        assert "HEAD_NODE_IP" in environment and ssh_job.SSH_RUNS_ENV not in environment
    client.run(client.request("stop", state["job_id"]))
    wait_for_state(client, state["job_id"], ssh_job.TERMINAL_STATES, seconds=60)
    records = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{"schema_version"')]
    assert {record["output_dir"] for record in records if "output_dir" in record} == {str(run)}
    pulled = client.pull(state["job_id"], tmp_path / "pulled")
    assert Path("runs", run.name, "config.yaml") in pulled
    assert Path("runs", run.name, "logs", f"sweep_{run.name}.log") in pulled


@pytest.mark.parametrize("job_id", ["../../etc", "123", "ssh-" + "a" * 31])
def test_pull_refuses_an_invalid_job_id_before_connecting(ssh_cluster, tmp_path, capsys, job_id):
    _client, srtctl = ssh_cluster
    with patch.object(remote.subprocess, "Popen", side_effect=AssertionError("connected")):
        assert srtctl("remote", "pull", job_id, "--output", str(tmp_path / "here")) == 1
    assert "not an SSH job ID" in capsys.readouterr().err


def test_pull_reports_a_job_the_target_does_not_have(ssh_cluster, tmp_path, capsys):
    _client, srtctl = ssh_cluster
    assert srtctl("remote", "pull", "ssh-" + "c" * 32, "--output", str(tmp_path / "here")) == 1
    assert "no SSH job ssh-ccc" in capsys.readouterr().err


def test_remote_commands_need_an_ssh_target(ssh_cluster, capsys):
    _client, srtctl = ssh_cluster
    assert srtctl("remote", "list", "--target", "localhost") == 1
    assert "target localhost is not an SSH machine" in capsys.readouterr().err
    assert srtctl("remote", "list", cluster={"default_target": None}) == 1
    assert "srtslurm.yaml sets no default_target" in capsys.readouterr().err
