# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the coordinator failure log and its process-registry inputs."""

import json
import logging
import signal
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from srtctl.contract.failures import FailureCode, SrtFailure
from srtctl.core.config import resolve_config_with_defaults
from srtctl.core.failure_log import FailureLog, _cause_message
from srtctl.core.processes import ManagedProcess, ProcessRegistry, setup_signal_handlers
from srtctl.core.schema import ReportingConfig


def _failure() -> SrtFailure:
    return SrtFailure(FailureCode.BENCHMARK_FAILED, "benchmark exited 1")


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_write_appends_record_and_human_line(tmp_path, caplog):
    log = FailureLog(tmp_path, slurm_job_id="42", restart_count=1)
    failure = _failure()
    with caplog.at_level(logging.ERROR, logger="srtctl.core.failure_log"):
        log.write(failure)

    assert "Error [benchmark_failed]" in caplog.text
    assert "accepted" not in caplog.text
    assert _lines(tmp_path / "failures.jsonl") == [failure.record()]
    assert failure.record()["slurm_job_id"] == "42"
    assert failure.record()["restart_count"] == 1
    assert log.written


def test_file_created_lazily_and_stdout_copy_is_opt_in(tmp_path, capsys):
    log = FailureLog(tmp_path, slurm_job_id="42", restart_count=0)
    assert not (tmp_path / "failures.jsonl").exists()
    assert not log.written
    log.write(_failure())
    assert (tmp_path / "failures.jsonl").exists()
    assert "SRT_FAILURE {" not in capsys.readouterr().out

    out_dir = tmp_path / "out"
    FailureLog(out_dir, slurm_job_id="42", restart_count=0, stdout=True).write(_failure())
    assert "SRT_FAILURE {" in capsys.readouterr().out

    no_file = tmp_path / "nofile"
    FailureLog(no_file, slurm_job_id="42", restart_count=0, file=False).write(_failure())
    assert not no_file.exists()


def test_disabled_is_inert(tmp_path, monkeypatch, capsys, caplog):
    monkeypatch.chdir(tmp_path)
    log = FailureLog.disabled()
    log.registry = _registry()
    log.registry.record_failure("decode_0")
    failure = _failure()
    with caplog.at_level(logging.ERROR):
        log.write(failure)
        assert log.flush_process_failures() is False
        log.write_unless_process_failed(failure)

    assert not log.written and failure.identity == {} and caplog.text == "" and capsys.readouterr().out == ""
    assert list(tmp_path.iterdir()) == []
    assert log._written_processes == set()


def test_write_never_raises_on_io_error(tmp_path, caplog):
    blocker = tmp_path / "logs"
    blocker.write_text("a file, not a directory")
    log = FailureLog(blocker, slurm_job_id="42", restart_count=0)
    with caplog.at_level(logging.WARNING):
        log.write(_failure())
    assert "Could not write failure record" in caplog.text


def test_rotate_renames_previous_attempt(tmp_path):
    (tmp_path / "failures.jsonl").write_text("new\n")
    (tmp_path / "failures.1.jsonl").write_text("old\n")
    FailureLog(tmp_path, slurm_job_id="42", restart_count=2).rotate()

    assert not (tmp_path / "failures.jsonl").exists()
    assert (tmp_path / "failures.2.jsonl").read_text() == "new\n"
    assert (tmp_path / "failures.1.jsonl").read_text() == "old\n"


def test_rotate_never_raises(tmp_path, monkeypatch, caplog):
    (tmp_path / "failures.jsonl").write_text("x\n")
    monkeypatch.setattr(Path, "rename", lambda *args: (_ for _ in ()).throw(OSError("read-only")))
    with caplog.at_level(logging.WARNING):
        FailureLog(tmp_path, slurm_job_id="42", restart_count=1).rotate()
    assert "Could not rotate" in caplog.text


def _registry(exit_code: int | None = None) -> ProcessRegistry:
    registry = ProcessRegistry("1")
    for name in ("decode_0", "prefill_0"):
        popen = SimpleNamespace(pid=1, poll=lambda: exit_code)
        registry.add_process(ManagedProcess(name=name, popen=popen, log_file=None))
    return registry


def test_supporting_service_process_failure_is_infra_service_failed(tmp_path):
    registry = _registry()
    registry.add_process(
        ManagedProcess(
            name="service_nats",
            popen=SimpleNamespace(pid=1, poll=lambda: 1),
            failure_code=FailureCode.INFRA_SERVICE_FAILED,
        )
    )
    registry.record_failure("service_nats")
    registry.record_failure("decode_0")
    log = FailureLog(tmp_path, slurm_job_id="42", restart_count=0)
    log.registry = registry

    log.flush_process_failures()

    records = _lines(tmp_path / "failures.jsonl")
    assert [(r["code"], r["cause"]["producer"]) for r in records] == [
        ("infra_service_failed", "service_nats"),
        ("worker_failed", "decode_0"),
    ]


def test_process_failures_written_once_in_detection_order(tmp_path):
    registry = _registry()
    registry.record_failure("decode_0", "Rank0 Task exit code: 1")
    registry.record_failure("prefill_0")
    log = FailureLog(tmp_path, slurm_job_id="42", restart_count=0)
    log.registry = registry
    timeout = SrtFailure(FailureCode.HEALTH_CHECK_TIMEOUT, "timed out")

    log.write_unless_process_failed(timeout)
    records = _lines(tmp_path / "failures.jsonl")
    assert [(r["code"], r["cause"]["producer"]) for r in records] == [
        ("worker_failed", "decode_0"),
        ("worker_failed", "prefill_0"),
    ]
    assert records[0]["cause"]["message"] == "Rank0 Task exit code: 1"

    log.write_unless_process_failed(timeout)
    assert len(_lines(tmp_path / "failures.jsonl")) == 2


def test_flush_finds_a_process_that_died_since_the_last_monitor_tick(tmp_path):
    log = FailureLog(tmp_path, slurm_job_id="42", restart_count=0)
    log.registry = _registry(exit_code=1)

    log.write_unless_process_failed(SrtFailure(FailureCode.BENCHMARK_FAILED, "benchmark exited 1"))

    assert [r["code"] for r in _lines(tmp_path / "failures.jsonl")] == ["worker_failed", "worker_failed"]


@pytest.mark.parametrize("shutdown", ["signal", "stop_event"])
def test_flush_does_not_scan_once_shutdown_started(tmp_path, shutdown):
    log = FailureLog(tmp_path, slurm_job_id="42", restart_count=0)
    log.registry = _registry(exit_code=143)  # stopped by the shutdown, not failed
    log.stop_event = threading.Event()
    if shutdown == "signal":
        log.registry.received_signal = "SIGTERM"
    else:
        log.stop_event.set()

    assert log.flush_process_failures() is False
    assert not (tmp_path / "failures.jsonl").exists()


def test_registry_failures_tail_reads_only_the_end_of_a_large_log(tmp_path):
    registry = ProcessRegistry("1")
    log_file = tmp_path / "w.log"
    log_file.write_text("".join(f"line {i:06d} {'x' * 80}\n" for i in range(5000)))  # ~450 KiB
    registry.add_process(ManagedProcess(name="w", popen=SimpleNamespace(pid=1, poll=lambda: 1), log_file=log_file))
    registry.record_failure("w")

    ((_, _, _, last_two),) = registry.failures(tail_lines=2)
    ((_, _, _, window),) = registry.failures(tail_lines=100_000)

    assert last_two.splitlines() == [f"line 004998 {'x' * 80}", f"line 004999 {'x' * 80}"]
    assert all(line.startswith("line ") and len(line) == 92 for line in window.splitlines())  # no partial line


def test_cause_message_is_a_plain_capped_log_tail(tmp_path):
    log_file = tmp_path / "w.log"
    log_file.write_text("".join(f"\x1b[2m{i:03d}\x1b[0m \x1b[32m INFO\x1b[0m {'x' * 300}\n" for i in range(100)))
    registry = ProcessRegistry("1")
    registry.add_process(ManagedProcess(name="w", popen=SimpleNamespace(pid=1, poll=lambda: 137), log_file=log_file))
    registry.record_failure("w")
    log = FailureLog(tmp_path, slurm_job_id="42", restart_count=0)
    log.registry = registry

    log.flush_process_failures()

    (record,) = _lines(tmp_path / "failures.jsonl")
    message = record["cause"]["message"]
    assert "\x1b" not in message
    assert len(message) <= 4000
    assert len(message.splitlines()) <= 20
    assert all(line.endswith(f"  INFO {'x' * 300}") for line in message.splitlines())  # whole lines only
    assert message.endswith(f"099  INFO {'x' * 300}")


@pytest.mark.parametrize(
    ("detail", "expected"),
    [
        ("see \x1b]8;;https://x.example/a\x07docs\x1b]8;;\x07 here", "see docs here"),
        ("\x1b]0;title\x1b\\\x1b[31merror\x1b[0m", "error"),
        ("y" * 5000, "y" * 4000),
        ("\x1b[2m\x1b[0m", None),
    ],
    ids=["osc-bel", "osc-st-and-csi", "one-long-line", "only-escapes"],
)
def test_cause_message_strips_escapes_and_caps(detail, expected):
    assert _cause_message(detail) == expected


def test_registry_failures_detail_prefers_fatal_line_then_tail(tmp_path):
    registry = ProcessRegistry("1")
    log_file = tmp_path / "w.log"
    log_file.write_text("\n".join(f"line {i}" for i in range(5)))
    for name, path in (("a", log_file), ("b", log_file), ("c", None)):
        registry.add_process(ManagedProcess(name=name, popen=SimpleNamespace(pid=1, poll=lambda: 3), log_file=path))
    registry.record_failure("a", "fatal marker")
    registry.record_failure("b")
    registry.record_failure("c")

    assert registry.failures(tail_lines=2) == [
        ("a", FailureCode.WORKER_FAILED, None, "fatal marker"),  # 3 is cleanup's exit, not the cause
        ("b", FailureCode.WORKER_FAILED, 3, "line 3\nline 4"),
        ("c", FailureCode.WORKER_FAILED, 3, ""),
    ]
    assert registry.failures(skip={"a", "c"}) == [
        ("b", FailureCode.WORKER_FAILED, 3, "line 0\nline 1\nline 2\nline 3\nline 4")
    ]


def test_signal_hook_runs_once_before_cleanup(restore_signal_handlers):
    order: list[str] = []
    registry = ProcessRegistry("1")
    registry.cleanup = lambda: order.append("cleanup")  # type: ignore[method-assign]

    def hook(name: str) -> None:
        order.append(f"hook {name}")
        signal.raise_signal(signal.SIGTERM)  # a forwarded copy arrives while the first is handled

    setup_signal_handlers(threading.Event(), registry, on_signal=hook)
    with pytest.raises(SystemExit):
        signal.raise_signal(signal.SIGTERM)
    signal.raise_signal(signal.SIGTERM)

    assert order == ["hook SIGTERM", "cleanup"]


def test_from_env_without_job_id_is_none(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SRTCTL_JOB_ID", raising=False)
    assert FailureLog.from_env(tmp_path / "recipe.yaml") is None


def test_from_env_resolves_log_dir_and_restart_count(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "3")
    monkeypatch.delenv("SRTCTL_OUTPUT_DIR", raising=False)
    log = FailureLog.from_env(tmp_path / "recipe.yaml")
    assert log is not None
    log.write(_failure())
    record = _lines(tmp_path / "logs" / "failures.jsonl")[0]
    assert (record["slurm_job_id"], record["restart_count"]) == ("42", 3)

    monkeypatch.setenv("SRTCTL_OUTPUT_DIR", str(tmp_path / "out"))
    log2 = FailureLog.from_env(tmp_path / "recipe.yaml")
    assert log2 is not None
    log2.write(_failure())
    assert (tmp_path / "out" / "logs" / "failures.jsonl").exists()


def _reporting(recipe: dict, cluster: dict):
    resolved = resolve_config_with_defaults({"schema": 2, "name": "t", **recipe}, cluster)
    return ReportingConfig.Schema().load(resolved["reporting"]) if "reporting" in resolved else None


def test_reporting_failures_defaults_and_cluster_block_rule():
    cluster = {"reporting": {"failures": {"stdout": True}}}

    inherited = _reporting({}, cluster)
    assert inherited is not None and inherited.failures is not None
    assert (inherited.failures.file, inherited.failures.stdout) == (True, True)

    own = _reporting({"reporting": {"status": {"endpoint": "http://x"}}}, cluster)
    assert own is not None and own.failures is None
    assert ReportingConfig.Schema().load({"failures": {}}).failures.file is True
    assert ReportingConfig.Schema().load({"failures": {}}).failures.stdout is False


def test_raising_signal_hook_does_not_skip_cleanup(restore_signal_handlers):
    order: list[str] = []
    registry = ProcessRegistry("1")
    registry.cleanup = lambda: order.append("cleanup")  # type: ignore[method-assign]

    def hook(name: str) -> None:
        raise RuntimeError("hook broke")

    stop = threading.Event()
    setup_signal_handlers(stop, registry, on_signal=hook)
    with pytest.raises(SystemExit):
        signal.raise_signal(signal.SIGTERM)
    assert order == ["cleanup"] and stop.is_set()


def test_primary_is_the_first_written_failure(tmp_path):
    first, second = _failure(), SrtFailure(FailureCode.UNKNOWN, "later")
    log = FailureLog(tmp_path, slurm_job_id="42", restart_count=0)
    log.write(first)
    log.write(second)
    assert log.primary is first

    quiet = FailureLog(tmp_path, slurm_job_id="42", restart_count=0, file=False)
    quiet.write(first)
    assert quiet.primary is first
    assert FailureLog.disabled().primary is None


def test_record_exception_writes_once_per_exception(tmp_path):
    log = FailureLog(tmp_path, slurm_job_id="42", restart_count=0)
    exc = SrtFailure(FailureCode.UNKNOWN, "boom")
    log.record_exception(exc)
    log.record_exception(exc)
    assert len(_lines(tmp_path / "failures.jsonl")) == 1

    other = FailureLog(tmp_path / "other", slurm_job_id="42", restart_count=0)
    other.record_exception(ValueError("x"))
    (record,) = _lines(tmp_path / "other" / "failures.jsonl")
    assert (record["code"], record["error"]) == ("unknown", "x")
