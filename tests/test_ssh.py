# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SSH transport contracts with a local fake SSH executable and real detached processes."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from srtctl.cli import interactive, remote, submit
from srtctl.contract.failures import FailureCode, SrtFailure
from srtctl.core.config import load_cluster_config
from srtctl.core.schema import ClusterConfig, SSHConfig
from srtctl.runtime_scripts import ssh_job


def executable(path: Path, source: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{source}", encoding="utf-8")
    path.chmod(0o755)
    return path


REPO = Path(__file__).parents[1]
VALID_RECIPE = REPO / "examples" / "host" / "vllm-agg-1gpu.yaml"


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
spec = json.loads(recipe.read_text())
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
    if "srtctl.cli.do_sweep" in args:
        Path("orchestrator-starting").touch()
        time.sleep(float(os.environ.get("SLOW_ORCHESTRATOR_START", "0")))
        os.execv(sys.executable, [sys.executable, *args[args.index("-m"):]])
    os.execv(sys.executable, [sys.executable, *args[args.index("python") + 1:]])
print("uv passthrough")
"""

FAKE_VLLM = """\
import os, time
from pathlib import Path
Path(os.environ["ENGINE_PID_FILE"]).write_text(str(os.getpid()))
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
    host = workdir / "src" / "srtctl" / "core" / "host.py"
    host.parent.mkdir(parents=True)
    host.touch()
    uv = executable(bindir / "fake uv", FAKE_UV)
    config = SSHConfig(host="gpu-box", workdir=str(workdir), python=sys.executable, uv=str(uv), stop_timeout_seconds=30)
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


@pytest.mark.parametrize("launcher", ["slurm", "docker"])
def test_ssh_requires_capable_launcher(launcher):
    with pytest.raises(ValueError, match="ssh requires launcher: host"):
        ClusterConfig.Schema().load({"launcher": launcher, "ssh": {"host": "gpu", "workdir": "/repo"}})


@pytest.mark.parametrize(
    "settings",
    [
        {"host": "-oProxyCommand=bad", "workdir": "/repo"},
        {"host": "gpu box", "workdir": "/repo"},
        {"host": "gpu", "workdir": "relative/repo"},
        {"host": "gpu", "workdir": "/repo", "venv": "/remote/engine-env"},
    ],
)
def test_invalid_ssh_config_never_falls_back_to_local(settings, tmp_path, monkeypatch):
    config = tmp_path / "srtslurm.yaml"
    config.write_text(yaml.safe_dump({"launcher": "host", "ssh": settings}))
    monkeypatch.setenv("SRTSLURM_CONFIG", str(config))
    with pytest.raises(ValueError, match="Invalid cluster config"):
        load_cluster_config()


def test_ssh_uses_passwordless_auth_and_existing_known_hosts():
    command = remote.SSHClient(SSHConfig(host="user@gpu-box", workdir="~/srt-slurm")).command()
    assert command[command.index("--") + 1] == "user@gpu-box"
    assert "BatchMode=yes" in command
    assert "StrictHostKeyChecking=yes" in command


def test_remote_environment_reuses_existing_host_environment(tmp_path, monkeypatch):
    client = remote.SSHClient(SSHConfig(host="gpu", workdir=str(tmp_path)))
    request = client.request("submit", "ssh-" + "a" * 32)
    environment = {
        "PATH": "/remote/engine-env/bin:/usr/bin",
        "VIRTUAL_ENV": "/remote/engine-env",
        "SLURM_JOB_ID": "stale-allocation",
        "SRTCTL_HOST_PATH": "/stale/tools",
        "SRTCTL_HOST_VIRTUAL_ENV": "/stale/env",
    }
    with patch.dict(os.environ, environment, clear=True):
        actual = ssh_job._environment(request, tmp_path / "job")
    assert actual["PATH"] == environment["PATH"]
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
    recipe = Path(__file__).parents[1] / "examples" / "host" / "vllm-agg-1gpu.yaml"
    state = launch(**yaml.safe_load(recipe.read_text()))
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
    client = remote.SSHClient(SSHConfig(host="gpu", workdir=str(tmp_path)))
    request = client.request("submit", "ssh-" + "a" * 32)
    request["cluster_config"] = {"launcher": "host"}
    with pytest.raises(ssh_job.SetupError, match="checkout"):
        ssh_job.submit(request)
    assert not (tmp_path / "outputs").exists()


@pytest.fixture
def ssh_cluster(target, tmp_path, monkeypatch):
    """Point the CLI at the fake SSH target; returns its client and a function that runs ``srtctl``."""
    client, _launch = target
    config = tmp_path / "cluster.yaml"

    def srtctl(*argv: str, cluster: dict | None = None) -> int:
        settings = {"launcher": "host", "ssh": SSHConfig.Schema().dump(client.config), **(cluster or {})}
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
    base = {**yaml.safe_load(VALID_RECIPE.read_text()), "model": {"path": "/only/on/remote", "container": "x"}}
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
    with patch.object(remote.subprocess, "run", side_effect=AssertionError("connected")):
        assert srtctl("apply", "-f", str(recipe), "--json") == 1
    record = json.loads(capsys.readouterr().out)
    assert (record["status"], record["code"]) == ("error", code), record
    assert "ssh_job_id" not in record


def test_serve_only_apply_accepts_a_benchmark_the_host_launcher_cannot_run(ssh_cluster, tmp_path, capsys):
    client, srtctl = ssh_cluster
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(json.dumps({**yaml.safe_load(VALID_RECIPE.read_text()), "benchmark": {"type": "sa-bench"}}))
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


@pytest.mark.parametrize("argv", [("preflight",), ("render", "--to", "out"), ("apply", "--mock")])
def test_commands_that_cannot_run_over_ssh_are_refused(ssh_cluster, argv, capsys):
    _client, srtctl = ssh_cluster
    with patch.object(remote.subprocess, "run", side_effect=AssertionError("connected")):
        assert srtctl(argv[0], "-f", str(VALID_RECIPE), *argv[1:]) in (1, 2)
    assert "SSH" in "".join(capsys.readouterr())


@pytest.mark.parametrize(
    "text",
    [
        "launcher: host\nssh:\n  host: gpu-box\n workdir: /repo\n",  # mis-indented: not YAML
        "launcher: host\nssh:\nhost: gpu-box\nworkdir: /repo\n",  # mis-indented: YAML, but ssh is empty
        "launcher: hots\n",
        "- launcher: host\n",
    ],
    ids=["syntax", "dedented", "unknown-launcher", "list"],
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
    config = yaml.safe_load(VALID_RECIPE.read_text())
    recipe.write_text(json.dumps({**config, **({"sweep": {"n": [1, 2]}} if sweep else {})}))
    monkeypatch.setattr(interactive, "select_example", lambda: recipe)
    monkeypatch.setattr(interactive.questionary, "select", _Answers("submit"))
    monkeypatch.setattr(interactive.questionary, "confirm", _Answers(True))
    with patch.object(submit, "submit_with_orchestrator", side_effect=AssertionError("launched locally")):
        assert srtctl() == 0
    (job,) = client.run(client.request("list"))
    assert job["recipe"] == "recipe.yaml"
    wait_for_state(client, job["job_id"], ssh_job.TERMINAL_STATES, seconds=30)


def test_no_caller_starts_a_job_on_this_machine_when_ssh_is_set(ssh_cluster):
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


@pytest.fixture
def real_target(tmp_path, monkeypatch):
    """A target with a non-interactive session's PATH, uv only in ``~/.local/bin`` and vLLM only in a virtualenv.

    Only uv, vLLM and ssh are stand-ins: the staged supervisor runs the real ``srtctl apply``, which runs the
    real job script and orchestrator under ``launcher: host``.
    """
    home, workdir, venv = tmp_path / "home", tmp_path / "checkout", tmp_path / "engine-venv"
    for directory in (home / ".local" / "bin", workdir, venv / "bin", tmp_path / "bin"):
        directory.mkdir(parents=True)
    for name in ("src", "configs"):
        if (REPO / name).exists():
            (workdir / name).symlink_to(REPO / name)
    executable(home / ".local" / "bin" / "uv", PASSTHROUGH_UV)
    executable(venv / "bin" / "vllm", FAKE_VLLM)
    engine_pid = tmp_path / "engine.pid"
    executable(
        tmp_path / "bin" / "ssh",
        "import os, shlex, sys\n"
        "command = shlex.split(sys.argv[-1])[1:]\n"
        f"env = {{'PATH': '/usr/local/bin:/usr/bin:/bin', 'HOME': {str(home)!r}, 'TMPDIR': {str(tmp_path)!r},\n"
        f"       'ENGINE_PID_FILE': {str(engine_pid)!r},\n"
        "       'SLOW_ORCHESTRATOR_START': os.environ.get('SLOW_ORCHESTRATOR_START', '0')}\n"
        "os.execve(command[0], command, env)\n",
    )
    assert shutil.which("uv", path="/usr/local/bin:/usr/bin:/bin") is None or pytest.skip("uv is a system binary")
    monkeypatch.setenv("PATH", str(tmp_path / "bin") + os.pathsep + os.environ["PATH"])
    client = remote.SSHClient(
        SSHConfig(host="gpu-box", workdir=str(workdir), python=sys.executable, stop_timeout_seconds=60)
    )
    model = tmp_path / "model"
    model.mkdir()
    recipe = yaml.safe_load(VALID_RECIPE.read_text())
    recipe["model"]["path"] = str(model)
    recipe["observability"] = {"tachometer": {"enabled": False}}
    request = client.request("submit", "ssh-" + uuid.uuid4().hex)
    request |= {"recipe": json.dumps(recipe), "recipe_name": "recipe.yaml"}
    request["cluster_config"] = {
        "launcher": "host",
        "default_bash_preamble": f"export PATH={venv / 'bin'}:$PATH",
    }

    def submit_job() -> dict:
        result = client.run(request)
        assert isinstance(result, dict)
        return result

    yield client, submit_job, workdir, engine_pid
    state = client.run(client.request("status", request["job_id"]))
    if state["state"] not in ssh_job.TERMINAL_STATES:
        client.run(client.request("stop", request["job_id"]))
        wait_for_state(client, request["job_id"], ssh_job.TERMINAL_STATES, seconds=90)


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
