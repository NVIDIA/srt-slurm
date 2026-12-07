# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the runtime events contract, ``reporting.events`` configuration and ``EventLog``."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from srtctl.contract.events import EventStage
from srtctl.contract.failures import FailureCode, SrtFailure
from srtctl.core.event_log import EventLog
from srtctl.core.failure_log import FailureLog
from srtctl.core.schema import ReportingConfig, ReportingEventsConfig


def _events(path: Path) -> list[dict]:
    return [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]


@pytest.fixture
def failures(tmp_path) -> FailureLog:
    return FailureLog(tmp_path, slurm_job_id="42", restart_count=1)


def test_reporting_events_config_defaults_and_yaml():
    defaults = ReportingEventsConfig()
    assert defaults.file is True and defaults.stdout is False

    reporting = ReportingConfig.Schema().load({"events": {"stdout": True}})
    assert reporting.events.stdout is True and reporting.events.file is True
    assert ReportingConfig.Schema().load({}).events is None


def test_stage_writes_started_and_finished_pair(tmp_path, failures):
    log = EventLog(failures)
    with log.stage(EventStage.WORKERS):
        pass

    started, finished = _events(tmp_path)
    for record in (started, finished):
        assert record["schema_version"] == 1
        assert record["kind"] == "stage"
        assert record["slurm_job_id"] == "42"
        assert record["restart_count"] == 1
        assert record["stage"] == "workers"
        assert record["updated_at"].endswith("Z")
    assert started["started_at"] == finished["started_at"]
    assert [started["sequence"], finished["sequence"]] == [1, 2]
    assert started["phase"] == "started"
    assert finished["phase"] == "finished"
    assert finished["stage_start_sequence"] == 1
    assert finished["outcome"] == "success"
    assert "code" not in finished


def test_elapsed_ms_is_monotonic_duration(tmp_path, failures, monkeypatch):
    ticks = iter([100.0, 101.0, 103.5])
    monkeypatch.setattr("srtctl.core.event_log.time", SimpleNamespace(monotonic=lambda: next(ticks)))
    log = EventLog(failures)
    with log.stage(EventStage.WORKERS):
        pass

    started, finished = _events(tmp_path)
    assert started["elapsed_ms"] == 1000
    assert finished["elapsed_ms"] == 3500


def test_handle_failed_copies_primary_failure(tmp_path, failures):
    failures.write(SrtFailure(FailureCode.WORKER_FAILED, "Process decode_0 failed"))
    with EventLog(failures).stage(EventStage.WORKERS) as h:
        h.failed = True

    finished = _events(tmp_path)[-1]
    assert finished["outcome"] == "failed"
    assert finished["code"] == "worker_failed"
    assert finished["error"] == "Process decode_0 failed"
    assert "cause" not in finished


def test_failed_stage_without_primary_has_no_code(tmp_path, failures):
    with EventLog(failures).stage(EventStage.READINESS) as h:
        h.failed = True

    finished = _events(tmp_path)[-1]
    assert finished["outcome"] == "failed"
    assert "code" not in finished


def test_exception_records_failure_before_finish(tmp_path, failures):
    exc = SrtFailure(FailureCode.INFRA_SERVICE_FAILED, "staging failed")
    with pytest.raises(SrtFailure) as raised, EventLog(failures).stage(EventStage.MODEL):
        raise exc

    assert raised.value is exc
    recorded = [json.loads(line) for line in (tmp_path / "failures.jsonl").read_text().splitlines()]
    assert [r["code"] for r in recorded] == ["infra_service_failed"]
    finished = _events(tmp_path)[-1]
    assert finished["outcome"] == "failed"
    assert finished["code"] == "infra_service_failed"

    failures.record_exception(exc)
    assert len((tmp_path / "failures.jsonl").read_text().splitlines()) == 1


def test_system_exit_fails_stage_without_recording(tmp_path, failures):
    with pytest.raises(SystemExit), EventLog(failures).stage(EventStage.BENCHMARK):
        raise SystemExit(1)

    assert _events(tmp_path)[-1]["outcome"] == "failed"
    assert not (tmp_path / "failures.jsonl").exists()


def test_record_failures_false_never_records_or_copies(tmp_path, failures):
    failures.write(SrtFailure(FailureCode.WORKER_FAILED, "Process decode_0 failed"))
    before = (tmp_path / "failures.jsonl").read_text()
    with pytest.raises(RuntimeError), EventLog(failures).stage(EventStage.CLEANUP, record_failures=False):
        raise RuntimeError("cleanup broke")

    finished = _events(tmp_path)[-1]
    assert finished["outcome"] == "failed"
    assert "code" not in finished
    assert (tmp_path / "failures.jsonl").read_text() == before


def test_exit_code_marks_the_final_record(tmp_path, failures):
    with EventLog(failures).stage(EventStage.CLEANUP) as h:
        h.exit_code = 7

    started, finished = _events(tmp_path)
    assert "exit_code" not in started
    assert finished["exit_code"] == 7
    assert finished["completed_at"].endswith("Z")


def test_when_false_writes_nothing(tmp_path, failures):
    ran = False
    with EventLog(failures).stage(EventStage.EVAL, when=False) as h:
        ran = True
        h.failed = True

    assert ran
    assert not (tmp_path / "events.jsonl").exists()


def test_repeated_stage_pairs_with_its_own_start(tmp_path, failures):
    log = EventLog(failures)
    for _ in range(2):
        with log.stage(EventStage.SERVICES):
            pass

    finishes = [r for r in _events(tmp_path) if r["phase"] == "finished"]
    assert [r["stage_start_sequence"] for r in finishes] == [1, 3]


def test_copy_works_when_failure_file_is_off(tmp_path):
    failures = FailureLog(tmp_path, slurm_job_id="42", restart_count=1, file=False)
    failures.write(SrtFailure(FailureCode.WORKER_FAILED, "Process decode_0 failed"))
    with EventLog(failures).stage(EventStage.WORKERS) as h:
        h.failed = True

    assert _events(tmp_path)[-1]["code"] == "worker_failed"
    assert not (tmp_path / "failures.jsonl").exists()


def test_toggles_and_stdout_prefix(tmp_path, failures, capsys):
    log = EventLog(failures)
    log.configure(ReportingConfig(events=ReportingEventsConfig(file=False, stdout=True)))
    with log.stage(EventStage.FRONTEND):
        pass

    assert not (tmp_path / "events.jsonl").exists()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert all(line.startswith("SRT_EVENT {") for line in lines)


def test_rotate_moves_previous_attempt(tmp_path, failures):
    (tmp_path / "events.jsonl").write_text('{"sequence": 1}\n')
    log = EventLog(failures)
    log.rotate()
    with log.stage(EventStage.PREFLIGHT):
        pass

    assert (tmp_path / "events.1.jsonl").read_text() == '{"sequence": 1}\n'
    assert _events(tmp_path)[0]["sequence"] == 1


def test_unwritable_dir_never_raises(tmp_path):
    log_dir = tmp_path / "logs"
    log_dir.write_text("not a directory")
    ran = False
    with EventLog(FailureLog(log_dir, slurm_job_id="42", restart_count=0)).stage(EventStage.WORKERS):
        ran = True

    assert ran


def test_disabled_is_inert(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with EventLog.disabled().stage(EventStage.WORKERS) as h:
        assert h.failed is False and h.exit_code is None

    assert list(tmp_path.iterdir()) == []
    assert capsys.readouterr().out == ""
