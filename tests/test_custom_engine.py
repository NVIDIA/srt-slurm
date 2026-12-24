# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``engine.type: custom`` with ``frontend.type: custom``: a server the recipe starts, and when it is ready.

The readiness tests run against real local servers and processes.
"""

from __future__ import annotations

import json
import os
import shlex
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import yaml
from marshmallow import ValidationError

from srtctl.backends import CustomBackend
from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.cli.submit import show_config_details
from srtctl.core.config import resolve_config_with_defaults
from srtctl.core.health import wait_for_model
from srtctl.core.launcher import LaunchSpec, SlurmLauncher
from srtctl.core.schema import CustomReadinessConfig, SrtConfig
from srtctl.core.topology import Process
from srtctl.frontends import CustomFrontend, get_frontend
from srtctl.mock import MockOptions, run_mock_sweep

NODE = "node0"


def _recipe(command: str | list[str] = "serve", *, readiness: dict | None = None, **overrides: Any) -> dict[str, Any]:
    recipe: dict[str, Any] = {
        "schema": 2,
        "name": "custom-engine",
        "model": {"path": "hf:Qwen/Qwen3-0.6B", "container": "registry/server:1", "precision": "bf16"},
        "resources": {"gpu_type": "h100", "gpus_per_node": 8},
        "engine": {"type": "custom", "command": command},
        "frontend": {"type": "custom", "enable_multiple_frontends": False},
        "roles": {"agg": {"nodes": 1, "workers": 1, "gpus": 1}},
        "benchmark": {"type": "custom", "command": "true"},
        "health_check": {"max_attempts": 100, "interval_seconds": 1},
    }
    if readiness is not None:
        recipe["frontend"]["readiness"] = readiness
    for key, value in overrides.items():
        merge = isinstance(value, dict) and isinstance(recipe.get(key), dict)
        recipe[key] = {**recipe[key], **value} if merge else value
    return recipe


def _load(recipe: dict[str, Any]) -> SrtConfig:
    return SrtConfig.Schema().load(resolve_config_with_defaults(recipe, None))


def _mock_run(recipe: dict[str, Any], tmp_path: Path) -> tuple[int, list[dict[str, Any]], SweepOrchestrator]:
    """Run ``recipe`` through the real orchestrator with srun faked; its exit code, srun calls and orchestrator."""
    config_path = tmp_path / "recipe.yaml"
    config_path.write_text(yaml.safe_dump(recipe))
    calls: list[dict[str, Any]] = []
    orchestrators: list[SweepOrchestrator] = []
    exit_code = run_mock_sweep(
        config_path=config_path,
        output_dir=tmp_path / "output",
        job_id="4242",
        options=MockOptions(
            child_duration_s=0,
            phase_pause_s=0,
            nodelist=(NODE,),
            on_srun=calls.append,
            on_orchestrator=orchestrators.append,
        ),
    )
    return exit_code, calls, orchestrators[0]


def _worker_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [call for call in calls if call["launched_from"].endswith("worker_stage")]


# ---------------------------------------------------------------------------
# The recipe
# ---------------------------------------------------------------------------

# Launch commands in the shape local-inference recipes write them, with srtctl's variables for the host, port and
# model. srtctl never parses them, so the list stands for any server: OpenAI-compatible or not, string or argv.
FRAMEWORKS: dict[str, dict[str, Any]] = {
    "mlx-lm": {
        "command": 'python3 -m mlx_lm server --model "$SRT_MODEL_PATH" --host "$SRT_HOST" --port "$SRT_PORT" '
        "--prompt-cache-size 0 --chat-template-args '{\"enable_thinking\":true}'",
        "engine": {"served_model_name": "default_model"},
    },
    "mlx-vlm": {
        "command": 'python3 -m mlx_vlm.server --model "$SRT_MODEL_PATH" --host "$SRT_HOST" --port "$SRT_PORT"',
        "readiness": {"openai": True, "smoke_prompt": False},
    },
    "ollama-mlx": {
        "command": 'export OLLAMA_HOST="http://$SRT_HOST:$SRT_PORT"\n'
        "export OLLAMA_CONTEXT_LENGTH=49152\n"
        "export OLLAMA_NUM_PARALLEL=1\n"
        "exec ollama serve\n",
        "engine": {"served_model_name": "qwen3:0.6b"},
    },
    "llama-cpp": {
        "command": 'exec "$LLAMA_SERVER" --model "$SRT_MODEL_PATH/model.gguf" --host "$SRT_HOST" --port "$SRT_PORT" '
        '--alias "$SRT_MODEL_NAME" --parallel 1 --gpu-layers all --metrics',
        "engine": {"metrics_path": "/metrics"},
        "roles": {"agg": {"nodes": 1, "workers": 1, "gpus": 1, "env": {"LLAMA_SERVER": "/opt/llama-server"}}},
        "readiness": {"http": "/health"},
    },
    "mistral.rs": {"command": 'exec mistralrs-server --port "$SRT_PORT" plain -m "$SRT_MODEL_PATH"'},
    "splash": {"command": 'splash-server --model "$SRT_MODEL_PATH" --port "$SRT_PORT"'},
    "freetoken": {
        "command": 'freetoken --model "$SRT_MODEL_PATH" --port "$SRT_PORT"',
        "readiness": {"log": r"listening on .*:\d+"},
    },
    "http-server": {
        "command": ["python3", "-m", "http.server", "8000", "--directory", "/a dir/[x]"],
        "readiness": {"http": "/"},
    },
    "tcp-server": {"command": 'my-grpc-server --port "$SRT_PORT"', "readiness": {"tcp": True}},
    "file-server": {
        "command": 'my-server --ready-file "$SRT_LOG_DIR/ready"',
        "readiness": {"file": "ready"},
    },
    "command-probe": {
        "command": "my-server",
        "readiness": {"command": 'grpc_health_probe -addr="$SRT_FRONTEND_HOST:$SRT_FRONTEND_PORT"'},
    },
}


@pytest.mark.parametrize("name", FRAMEWORKS)
def test_any_framework_loads_dry_runs_and_launches_its_command_verbatim(name: str, tmp_path: Path, capsys) -> None:
    framework = dict(FRAMEWORKS[name])
    command = framework.pop("command")
    engine = {"type": "custom", "command": command, **framework.pop("engine", {})}
    recipe = _recipe(command, engine=engine, **framework)

    config = _load(recipe)
    dumped = SrtConfig.Schema().dump(config)
    assert dumped["engine"]["command"] == command
    assert "roles" not in dumped["engine"]

    show_config_details(config)
    shown = "".join(capsys.readouterr().out.split())
    assert "EngineLaunchSettings" in shown
    assert "".join((config.frontend.readiness or CustomReadinessConfig()).describe().split()) in shown

    exit_code, calls, _ = _mock_run(recipe, tmp_path)
    assert exit_code == 0
    (worker,) = _worker_calls(calls)
    assert worker["command"] == (["bash", "-c", command] if isinstance(command, str) else command)
    assert worker["env_to_set"]["SRT_MODEL_NAME"] == engine.get("served_model_name", "Qwen3-0.6B")
    assert not [call for call in calls if call["launched_from"].startswith("srtctl.frontends")], "no router process"


def test_worker_environment_contract(tmp_path: Path) -> None:
    recipe = _recipe(
        roles={"agg": {"nodes": 1, "workers": 1, "gpus": 2, "env": {"MINE": "role", "BOTH": "role"}}},
        environment={"BOTH": "global", "SRT_MODEL_NAME": "recipe-wins"},
    )
    _, calls, orchestrator = _mock_run(recipe, tmp_path)
    env = _worker_calls(calls)[0]["env_to_set"]
    contract = {key: value for key, value in env.items() if key.startswith("SRT_")}
    assert contract == {
        "SRT_HOST": "0.0.0.0",
        "SRT_PORT": str(orchestrator.runtime.frontend_port),
        "SRT_MODEL_PATH": "Qwen/Qwen3-0.6B",
        "SRT_MODEL_NAME": "recipe-wins",
        "SRT_LOG_DIR": "/logs",
        "SRT_GPUS": "0,1",
    }
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert (env["MINE"], env["BOTH"]) == ("role", "global")


def test_a_local_model_is_named_by_the_path_the_worker_sees(tmp_path: Path) -> None:
    model = tmp_path / "My-Model"
    model.mkdir()
    _, calls, orchestrator = _mock_run(_recipe(model={"path": str(model)}), tmp_path)
    env = _worker_calls(calls)[0]["env_to_set"]
    assert env["SRT_MODEL_PATH"] == str(orchestrator.runtime.container_model_path) == "/model"
    assert env["SRT_MODEL_NAME"] == "My-Model"


@pytest.mark.parametrize("command", ['echo "$SRT_PORT"', ["echo", "$SRT_PORT", "a b", '{"x": [1]}']])
def test_a_string_expands_variables_and_a_list_does_not(command: str | list[str], tmp_path: Path) -> None:
    """Through the same bash wrapper an srun step runs."""
    _, calls, _ = _mock_run(_recipe(command), tmp_path)
    worker = _worker_calls(calls)[0]
    spec = LaunchSpec(command=worker["command"], env_to_set=worker["env_to_set"])
    argv = SlurmLauncher().build_task_command(spec)
    printed = subprocess.run(argv, capture_output=True, text=True, check=True, timeout=20).stdout.strip()
    assert printed == ("8000" if isinstance(command, str) else '$SRT_PORT a b {"x": [1]}')


@pytest.mark.parametrize("metrics_path", ["/metrics", "/prometheus", None])
def test_metrics_path_yields_one_scrape_target_or_none(metrics_path: str | None, tmp_path: Path) -> None:
    engine = {"type": "custom", "command": "serve", "metrics_path": metrics_path}
    _mock_run(_recipe(engine=engine), tmp_path)
    (scrape_config,) = (tmp_path / "output").rglob("tachometer*.toml")
    public = [line for line in scrape_config.read_text().splitlines() if line.startswith("url") and ":8000/" in line]
    assert public == ([f'url = "http://127.0.0.1:8000{metrics_path}"'] if metrics_path else [])


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"engine": {"command": ""}}, "engine.command must not be empty"),
        ({"engine": {"command": "  \n"}}, "engine.command must not be empty"),
        ({"engine": {"command": []}}, "engine.command must not be empty"),
        ({"engine": {"metrics_path": "metrics"}}, "engine.metrics_path must start with '/'"),
        ({"engine": {"served_model_name": " "}}, "engine.served_model_name must not be empty"),
        ({"engine": "custom"}, "command"),
        (
            {"roles": {"agg": {"nodes": 1, "workers": 1, "gpus": 1, "args": {"ctx-size": 1}}}},
            "engine.type: custom runs engine.command verbatim; put flags in engine.command instead of roles.agg.args",
        ),
        ({"roles": {"agg": {"nodes": 1, "workers": 1, "gpus": 1, "extra_args": ["-x"]}}}, "roles.agg.extra_args"),
        ({"roles": {"agg": {"nodes": 1, "workers": 2, "gpus": 1}}}, "exactly one aggregate worker, got 2"),
        ({"roles": {"agg": {"nodes": 2, "workers": 1, "gpus": 16}}}, "runs engine.command on one node"),
        ({"frontend": {"enable_multiple_frontends": True}}, "set frontend.enable_multiple_frontends: false"),
        ({"frontend": {"type": "dynamo"}}, r"engine custom \(agg\) requires frontend.type: custom"),
        ({"frontend": {"type": "smg"}}, r"engine custom \(agg\) requires frontend.type: custom"),
        ({"engine": "vllm"}, "frontend.type: custom requires backend.type: custom"),
        ({"profiling": {"type": "torch", "aggregated": {"start_step": 1, "stop_step": 2}}}, "nsys-time"),
    ],
)
def test_invalid_recipes_are_rejected_at_load(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _load(_recipe(**overrides))


def test_disaggregated_roles_are_rejected() -> None:
    recipe = _recipe()
    recipe["roles"] = {
        "prefill": {"nodes": 1, "workers": 1, "gpus": 4},
        "decode": {"nodes": 1, "workers": 1, "gpus": 4},
    }
    with pytest.raises(ValidationError, match="not a prefill/decode layout"):
        _load(recipe)


@pytest.mark.parametrize(
    ("readiness", "message"),
    [
        ({"openai": True, "http": "/health"}, "takes one probe of .*; got openai, http"),
        ({"tcp": True, "command": "true"}, "got tcp, command"),
        ({"openai": False}, "openai: false selects no probe"),
        ({"tcp": False}, "tcp: false selects no probe"),
        ({"http": "health"}, "must be a path starting with '/'"),
        ({"http": "/health", "smoke_prompt": False}, "smoke_prompt only applies to the openai probe, not http"),
        ({"log": "("}, "log is not a valid regular expression"),
        ({"log": ""}, "log must not be empty"),
        ({"file": "/tmp/ready"}, "file must be a relative path"),
        ({"file": "../ready"}, "file must be a relative path"),
        ({"file": ""}, "file must be a relative path"),
        ({"command": ""}, "command must not be empty"),
        ({"command": []}, "command must not be empty"),
        ({"kind": "http"}, "Unknown field"),
    ],
)
def test_invalid_readiness_is_rejected_at_load(readiness: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _load(_recipe(readiness=readiness))


def test_readiness_defaults_to_openai_with_a_smoke_prompt() -> None:
    assert _load(_recipe()).frontend.readiness is None
    for readiness in (CustomReadinessConfig(), CustomReadinessConfig(openai=True)):
        assert readiness.uses_openai
        assert readiness.smoke_prompt is True


def test_readiness_is_refused_for_other_frontends() -> None:
    frontend = {"type": "vllm", "enable_multiple_frontends": False, "readiness": {"tcp": True}}
    with pytest.raises(ValidationError, match="frontend.readiness is not supported with frontend.type: vllm"):
        _load(_recipe(engine="vllm", frontend=frontend))


# ---------------------------------------------------------------------------
# Readiness against real servers and processes
# ---------------------------------------------------------------------------


class FakeServer(ThreadingHTTPServer):
    """An OpenAI-compatible server whose ``/health`` is 200 from the start, before it can generate."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.models: list[str] | None = ["served"]
        self.failing_completions = 0
        self.completion_delay = 0.0
        self.requests: list[tuple[str, dict[str, Any] | None]] = []

    @property
    def port(self) -> int:
        return self.server_address[1]

    @property
    def completions(self) -> list[dict[str, Any]]:
        return [body for path, body in self.requests if path == "/v1/chat/completions" and body is not None]


class _Handler(BaseHTTPRequestHandler):
    server: FakeServer

    def _reply(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self.server.requests.append((self.path, None))
        if self.path == "/health":
            self._reply(200, {})
        elif self.path == "/v1/models":
            models = self.server.models
            self._reply(200, {"data": None if models is None else [{"id": model} for model in models]})
        else:
            self._reply(404, {})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))
        time.sleep(self.server.completion_delay)
        if len(self.server.completions) <= self.server.failing_completions:
            self._reply(503, {"error": "loading weights"})
        else:
            self._reply(200, {"choices": [{"message": {"content": "x"}}]})

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def server() -> Iterator[FakeServer]:
    with FakeServer() as fake:
        threading.Thread(target=fake.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        yield fake
        fake.shutdown()


def _worker() -> Process:
    return Process(
        node=NODE,
        gpu_indices=frozenset([0]),
        sys_port=7500,
        http_port=6100,
        endpoint_mode="agg",
        endpoint_index=0,
    )


def _wait(
    config: SrtConfig,
    port: int,
    log_dir: Path,
    *,
    stop_event: threading.Event | None = None,
    timeout: float = 5.0,
) -> bool:
    """``wait_for_model`` with the probe the benchmark stage would hand it."""
    runtime: Any = SimpleNamespace(log_dir=log_dir)
    probe = get_frontend("custom").readiness_probe(config, runtime, [_worker()], stop_event)
    return wait_for_model(
        "127.0.0.1",
        port,
        poll_interval=0.02,
        timeout=timeout,
        frontend_type="custom",
        config=config,
        stop_event=stop_event,
        probe=probe,
    )


def _wait_aborts(config: SrtConfig, port: int, log_dir: Path) -> float:
    """Set ``stop_event`` 0.3 s into a wait that cannot succeed; seconds until the wait returned False."""
    stop_event = threading.Event()
    threading.Timer(0.3, stop_event.set).start()
    started = time.monotonic()
    assert _wait(config, port, log_dir, stop_event=stop_event, timeout=30) is False
    return time.monotonic() - started


@pytest.mark.parametrize("readiness", [None, {"openai": True}, {"openai": True, "smoke_prompt": True}])
def test_openai_waits_for_a_generated_token_not_for_health(
    server: FakeServer, tmp_path: Path, readiness: dict[str, Any] | None
) -> None:
    server.failing_completions = 2
    assert _wait(_load(_recipe(readiness=readiness)), server.port, tmp_path)
    assert len(server.completions) == 3
    assert server.completions[-1]["max_tokens"] == 1
    assert server.completions[-1]["model"] == "served"


def test_openai_without_smoke_prompt_sends_no_completion(server: FakeServer, tmp_path: Path) -> None:
    assert _wait(_load(_recipe(readiness={"openai": True, "smoke_prompt": False})), server.port, tmp_path)
    assert server.completions == []


@pytest.mark.parametrize("models", [[], None])
def test_openai_is_not_ready_until_a_model_is_listed(
    server: FakeServer, tmp_path: Path, models: list[str] | None
) -> None:
    server.models = models
    assert not _wait(_load(_recipe()), server.port, tmp_path, timeout=0.2)
    assert server.completions == []


@pytest.mark.parametrize(
    ("listed", "served_model_name", "requested"),
    [
        (["other", "Qwen3-0.6B"], None, "Qwen3-0.6B"),  # the name benchmark clients send, when it is listed
        (["first", "second"], None, "first"),
        (["first"], "alias", "alias"),  # an explicit name is what clients send, listed or not
    ],
)
def test_smoke_prompt_model(
    server: FakeServer, tmp_path: Path, listed: list[str], served_model_name: str | None, requested: str
) -> None:
    server.models = listed
    engine = {"type": "custom", "command": "serve", "served_model_name": served_model_name}
    assert _wait(_load(_recipe(engine=engine)), server.port, tmp_path)
    assert server.completions[-1]["model"] == requested


def test_a_name_the_server_does_not_list_is_reported(server: FakeServer, tmp_path: Path, caplog) -> None:
    assert _wait(_load(_recipe()), server.port, tmp_path)
    assert "set engine.served_model_name" in caplog.text


def test_a_slow_first_token_is_awaited_not_retried(server: FakeServer, tmp_path: Path) -> None:
    server.completion_delay = 0.6
    assert _wait(_load(_recipe()), server.port, tmp_path)
    assert len(server.completions) == 1


def test_stop_event_abandons_a_smoke_prompt_in_flight(server: FakeServer, tmp_path: Path) -> None:
    server.completion_delay = 5
    assert _wait_aborts(_load(_recipe()), server.port, tmp_path) < 2
    assert len(server.completions) == 1


def test_http_readiness(server: FakeServer, tmp_path: Path) -> None:
    assert _wait(_load(_recipe(readiness={"http": "/health"})), server.port, tmp_path)
    assert not _wait(_load(_recipe(readiness={"http": "/missing"})), server.port, tmp_path, timeout=0.2)


def test_tcp_readiness(tmp_path: Path) -> None:
    config = _load(_recipe(readiness={"tcp": True}))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        assert not _wait(config, port, tmp_path, timeout=0.2)
        listener.listen()
        assert _wait(config, port, tmp_path)


def test_log_readiness_reads_the_workers_log(tmp_path: Path) -> None:
    config = _load(_recipe(readiness={"log": r"listening on :\d+"}))
    # The name start_worker gives the log, from a real launch.
    _, calls, _ = _mock_run(_recipe(), tmp_path)
    log = tmp_path / Path(_worker_calls(calls)[0]["output"]).name
    log.write_text("listening on nothing yet\n")
    assert not _wait(config, 1, tmp_path, timeout=0.2)
    log.write_text("loading\nlistening on :8000\n")
    assert _wait(config, 1, tmp_path)


def test_file_readiness(tmp_path: Path) -> None:
    config = _load(_recipe(readiness={"file": "state/ready"}))
    assert not _wait(config, 1, tmp_path, timeout=0.2)
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "ready").touch()
    assert _wait(config, 1, tmp_path)


def test_a_ready_file_of_an_earlier_attempt_is_removed_before_the_worker_starts(tmp_path: Path) -> None:
    logs = tmp_path / "output" / "logs"
    logs.mkdir(parents=True)
    (logs / "ready").touch()
    seen: list[bool] = []
    launch = SweepOrchestrator.start_worker

    def start_worker(self, *args, **kwargs):
        seen.append((self.runtime.log_dir / "ready").exists())
        return launch(self, *args, **kwargs)

    with patch.object(SweepOrchestrator, "start_worker", start_worker):
        exit_code, _, orchestrator = _mock_run(_recipe(readiness={"file": "ready"}), tmp_path)
    assert (exit_code, orchestrator.runtime.log_dir.resolve(), seen) == (0, logs.resolve(), [False])


@pytest.mark.parametrize("as_list", [False, True])
def test_command_readiness(tmp_path: Path, as_list: bool) -> None:
    """The probe gets the endpoint in its environment, runs in the logs directory, and is retried until it exits 0."""
    script = 'echo "$SRT_FRONTEND_HOST:$SRT_FRONTEND_PORT" >> attempts; [ "$(wc -l < attempts)" -ge 3 ] || { echo no; exit 7; }'
    config = _load(_recipe(readiness={"command": ["bash", "-c", script] if as_list else script}))
    assert _wait(config, 8123, tmp_path)
    assert (tmp_path / "attempts").read_text().splitlines() == ["127.0.0.1:8123"] * 3


def test_a_failing_or_missing_probe_command_says_why(tmp_path: Path) -> None:
    def message(command: str | list[str]) -> str:
        result = CustomFrontend().probe_ready("h", 1, 0, 1, _load(_recipe(readiness={"command": command})))
        assert not result.ready
        return result.message

    assert "exit code 7: not yet" in message("echo not yet; exit 7")
    assert "could not start" in message(["/no/such/probe"])


def test_stop_event_kills_a_probe_command_in_flight(tmp_path: Path) -> None:
    config = _load(_recipe(readiness={"command": "echo $$ > pid; sleep 30 & wait"}))
    assert _wait_aborts(config, 1, tmp_path) < 2
    pid = int((tmp_path / "pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)


# ---------------------------------------------------------------------------
# The whole path: the worker's launch command as a real process, gated by the real benchmark stage
# ---------------------------------------------------------------------------

SERVER_SCRIPT = """
import http.server, json, os, sys
polls = 0
class Handler(http.server.BaseHTTPRequestHandler):
    def reply(self, status, body):
        body = json.dumps(body).encode()
        self.send_response(status); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        self.reply(200, {"data": [{"id": os.environ["SRT_MODEL_NAME"]}]})
    def do_POST(self):
        global polls
        polls += 1
        self.rfile.read(int(self.headers["Content-Length"]))
        if "crash" in sys.argv: os._exit(3)
        print("poll", polls, flush=True)
        self.reply(200 if polls > 2 else 503, {})
http.server.ThreadingHTTPServer((os.environ["SRT_HOST"], int(os.environ["SRT_PORT"])), Handler).serve_forever()
"""


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.parametrize("crash", [False, True])
def test_launched_server_is_gated_by_the_benchmark_stage(tmp_path: Path, crash: bool) -> None:
    script = tmp_path / "server.py"
    script.write_text(SERVER_SCRIPT)
    recipe = _recipe(f"exec {shlex.quote(sys.executable)} {shlex.quote(str(script))} {'crash' if crash else ''}")
    _, calls, orchestrator = _mock_run(recipe, tmp_path)
    worker = _worker_calls(calls)[0]
    port = _free_port()
    spec = LaunchSpec(command=worker["command"], env_to_set={**worker["env_to_set"], "SRT_PORT": str(port)})
    with (tmp_path / "server.log").open("w") as log:
        process = subprocess.Popen(SlurmLauncher().build_task_command(spec), stdout=log, stderr=log)

    failures: list[str] = []
    registry: Any = SimpleNamespace(
        early_exits=lambda: [] if process.poll() is None else [("agg_0", process.returncode)],
        record_failure=lambda name, reason: failures.append(f"{name} {reason}"),
    )
    try:
        with (
            patch("srtctl.cli.mixins.benchmark_stage.FRONTEND_PUBLIC_PORT", port),
            patch.object(SweepOrchestrator, "_public_api_node", lambda self: "127.0.0.1"),
        ):
            ready = orchestrator._wait_for_service_ready(threading.Event(), registry)
    finally:
        process.kill()
        process.wait()
    if crash:
        assert ready is False
        assert failures == ["agg_0 exited with code 3 before the server became healthy"]
    else:
        assert ready is True
        assert "poll 3" in (tmp_path / "server.log").read_text()


def test_backend_rejects_layouts_the_schema_never_lets_through() -> None:
    backend = CustomBackend(command="serve")
    with pytest.raises(ValueError, match="exactly one aggregate worker on one node"):
        backend.allocate_endpoints(0, 0, 2, 0, 0, 1, 8, [NODE])
