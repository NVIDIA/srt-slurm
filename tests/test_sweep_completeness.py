# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Completeness metadata: a partial sweep keeps its results and says it is partial.

``TestRollup`` runs ``sa-bench/rollup.py`` as postprocess and a user would, as a script.
``TestSweep`` runs the real orchestrator under the mock, with only the benchmark step replaced.
"""

from __future__ import annotations

import csv
import json
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from srtctl.benchmarks.base import SCRIPTS_DIR
from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.cli.mixins.postprocess_stage import COMPLETENESS_FIELDS, RUN_COMPLETENESS_FILENAME
from srtctl.mock import MockOptions, run_mock_sweep

ROLLUP = SCRIPTS_DIR / "sa-bench" / "rollup.py"
JOB_ID = "4242"
POINTS = [4, 8, 16, 32, 64]
SA_BENCH = {"type": "sa-bench", "isl": 128, "osl": 32, "concurrencies": POINTS}


def _write_result(log_dir: Path, concurrency: int, *, completed: int = 40) -> None:
    result_dir = log_dir / "sa-bench_isl_128_osl_32"
    result_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "model_id": "m",
        "max_concurrency": concurrency,
        "output_throughput": concurrency * 10.0,
        "completed": completed,
    }
    (result_dir / f"results_concurrency_{concurrency}_gpus_8.json").write_text(json.dumps(result))


def _missing(*concurrencies: int, isl: int | None = 128, osl: int | None = 32) -> list[dict]:
    return [{"isl": isl, "osl": osl, "concurrency": c} for c in concurrencies]


def _completeness(record: dict) -> dict:
    return {field: record[field] for field in COMPLETENESS_FIELDS}


class TestRollup:
    @staticmethod
    def _rollup(log_dir: Path, *args: str) -> dict | None:
        subprocess.run([sys.executable, str(ROLLUP), str(log_dir), *args], check=True, capture_output=True)
        path = log_dir / "benchmark-rollup.json"
        return json.loads(path.read_text()) if path.exists() else None

    @staticmethod
    def _write_metadata(log_dir: Path, **benchmark) -> None:
        metadata = {"job_id": JOB_ID, "benchmark": {"type": "sa-bench", "isl": 128, "osl": 32, **benchmark}}
        (log_dir / f"{JOB_ID}.json").write_text(json.dumps(metadata))

    def test_full_sweep_is_complete(self, tmp_path):
        self._write_metadata(tmp_path)
        for concurrency in POINTS:
            _write_result(tmp_path, concurrency)

        rollup = self._rollup(tmp_path, "--concurrencies=4x8x16x32x64", "--exit-code=0")

        assert _completeness(rollup) == {
            "complete": True,
            "status": "complete",
            "requested_points": 5,
            "completed_points": 5,
            "missing_points": [],
        }

    def test_partial_sweep_keeps_its_rows_and_names_the_missing_points(self, tmp_path):
        self._write_metadata(tmp_path)
        for concurrency in POINTS[:3]:
            _write_result(tmp_path, concurrency)

        rollup = self._rollup(tmp_path, "--concurrencies=4x8x16x32x64", "--exit-code=1")

        assert sorted(run["concurrency"] for run in rollup["runs"]) == [4, 8, 16]
        with (tmp_path / "benchmark-rollup.csv").open(newline="") as f:
            assert [row["Concurrency"] for row in csv.DictReader(f)] == ["4", "8", "16"]
        assert _completeness(rollup) == {
            "complete": False,
            "status": "partial",
            "requested_points": 5,
            "completed_points": 3,
            "missing_points": _missing(32, 64),
        }

    @pytest.mark.parametrize("exit_code", ["0", "1"])
    def test_no_results_is_failed(self, tmp_path, exit_code):
        self._write_metadata(tmp_path)

        rollup = self._rollup(tmp_path, "--concurrencies=4x8", f"--exit-code={exit_code}")

        assert rollup["runs"] == []
        assert rollup["config"] == {"model": None, "isl": 128, "osl": 32}
        assert _completeness(rollup) == {
            "complete": False,
            "status": "failed",
            "requested_points": 2,
            "completed_points": 0,
            "missing_points": _missing(4, 8),
        }

    def test_failed_run_with_every_point_is_partial(self, tmp_path):
        _write_result(tmp_path, 4)

        rollup = self._rollup(tmp_path, "--concurrencies=4", "--exit-code=-15")

        assert (rollup["complete"], rollup["status"], rollup["missing_points"]) == (False, "partial", [])

    @pytest.mark.parametrize("content", ['{"model_id": "m", "max_conc', "", "null", b"\xff\xfe"])
    def test_truncated_result_is_a_missing_point(self, tmp_path, content):
        _write_result(tmp_path, 4)
        _write_result(tmp_path, 8)
        truncated = tmp_path / "sa-bench_isl_128_osl_32" / "results_concurrency_8_gpus_8.json"
        truncated.write_bytes(content if isinstance(content, bytes) else content.encode())

        rollup = self._rollup(tmp_path, "--concurrencies=4x8", "--exit-code=0")

        assert rollup["status"] == "partial"
        assert rollup["missing_points"] == _missing(8, isl=None, osl=None)

    def test_point_without_a_successful_request_is_missing_but_keeps_its_row(self, tmp_path):
        _write_result(tmp_path, 4)
        _write_result(tmp_path, 8, completed=0)

        rollup = self._rollup(tmp_path, "--concurrencies=4x8", "--exit-code=0")

        assert len(rollup["runs"]) == 2
        assert (rollup["completed_points"], [p["concurrency"] for p in rollup["missing_points"]]) == (1, [8])

    def test_repeated_concurrency_is_one_point(self, tmp_path):
        _write_result(tmp_path, 4)

        rollup = self._rollup(tmp_path, "--concurrencies=4x4", "--exit-code=0")

        assert (rollup["complete"], rollup["requested_points"]) == (True, 1)

    @pytest.mark.parametrize("concurrencies", ["4x8", [4, 8]])
    def test_standalone_reads_the_sweep_from_job_metadata(self, tmp_path, concurrencies):
        self._write_metadata(tmp_path, concurrencies=concurrencies)
        _write_result(tmp_path, 4)

        rollup = self._rollup(tmp_path)

        assert rollup["status"] == "partial"
        assert rollup["missing_points"] == _missing(8)

    def test_standalone_without_a_known_sweep_is_unchanged(self, tmp_path):
        """Older job metadata does not name the points: no fields rather than a guess that reads as complete."""
        self._write_metadata(tmp_path)
        assert self._rollup(tmp_path) is None

        _write_result(tmp_path, 4)

        assert set(self._rollup(tmp_path)) == {"benchmark_type", "timestamp", "config", "runs"}


@pytest.fixture
def restore_signal_handlers():
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    yield
    for sig, handler in handlers.items():
        signal.signal(sig, handler)


class TestSweep:
    """The coordinator's cleanup writes the metadata however the sweep ends."""

    @pytest.fixture(autouse=True)
    def _no_eval_env(self, monkeypatch):
        monkeypatch.delenv("EVAL_ONLY", raising=False)
        monkeypatch.delenv("RUN_EVAL", raising=False)

    @staticmethod
    def _sweep(tmp_path: Path, script, *, benchmark: dict | None = None, **options) -> tuple[int | None, Path]:
        """Run a mock sweep whose benchmark step is ``script(log_dir) -> exit code``."""
        config = {
            "schema": 2,
            "name": "completeness",
            "model": {"path": "hf:fake/model", "container": "nvcr.io/fake:latest", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "roles": {"agg": {"nodes": 1, "workers": 1}},
            "benchmark": benchmark or SA_BENCH,
        }
        config_path = tmp_path / "cfg.yaml"
        config_path.write_text(yaml.safe_dump(config))
        output_dir = tmp_path / "outputs" / JOB_ID
        log_dir = output_dir / "logs"
        with patch.object(SweepOrchestrator, "_run_benchmark_script", lambda *_args: script(log_dir)):
            try:
                exit_code = run_mock_sweep(
                    config_path=config_path,
                    output_dir=output_dir,
                    job_id=JOB_ID,
                    options=MockOptions(child_duration_s=0.0, phase_pause_s=0.0, **options),
                )
            except SystemExit as exc:
                exit_code = exc.code
        return exit_code, log_dir

    @staticmethod
    def _run_record(log_dir: Path) -> dict:
        return json.loads((log_dir / RUN_COMPLETENESS_FILENAME).read_text())

    def test_successful_sweep(self, tmp_path):
        def script(log_dir: Path) -> int:
            for concurrency in POINTS:
                _write_result(log_dir, concurrency)
            return 0

        exit_code, log_dir = self._sweep(tmp_path, script)

        assert exit_code == 0
        assert self._run_record(log_dir) == {
            "schema_version": 1,
            "slurm_job_id": JOB_ID,
            "benchmark_type": "sa-bench",
            "exit_code": 0,
            "signal": None,
            "complete": True,
            "status": "complete",
            "requested_points": 5,
            "completed_points": 5,
            "missing_points": [],
        }
        assert list(log_dir.glob(".*.tmp")) == []

    def test_failed_sweep_keeps_partial_results(self, tmp_path):
        def script(log_dir: Path) -> int:
            for concurrency in POINTS[:3]:
                _write_result(log_dir, concurrency)
            return 7

        exit_code, log_dir = self._sweep(tmp_path, script)

        assert exit_code == 7
        rollup = json.loads((log_dir / "benchmark-rollup.json").read_text())
        record = self._run_record(log_dir)
        assert sorted(run["concurrency"] for run in rollup["runs"]) == [4, 8, 16]
        assert (record["exit_code"], record["complete"], record["status"]) == (7, False, "partial")
        assert (record["requested_points"], record["completed_points"]) == (5, 3)
        assert [point["concurrency"] for point in record["missing_points"]] == [32, 64]
        assert _completeness(record) == _completeness(rollup)
        assert (log_dir / "failures.jsonl").exists()

    def test_signalled_sweep_is_partial(self, tmp_path, restore_signal_handlers):
        def script(log_dir: Path) -> int:
            _write_result(log_dir, 4)
            signal.raise_signal(signal.SIGTERM)
            raise AssertionError("the signal handler exits")

        exit_code, log_dir = self._sweep(tmp_path, script)

        assert exit_code == 1
        record = self._run_record(log_dir)
        assert (record["signal"], record["exit_code"], record["status"]) == ("SIGTERM", 1, "partial")
        assert record["completed_points"] == 1

    def test_signal_after_the_benchmark_is_not_complete(self, tmp_path, monkeypatch, restore_signal_handlers):
        """exit_code is already 0 when the post-benchmark eval is cut off."""
        monkeypatch.setenv("RUN_EVAL", "true")

        def script(log_dir: Path) -> int:
            for concurrency in POINTS:
                _write_result(log_dir, concurrency)
            return 0

        with patch.object(SweepOrchestrator, "_run_post_eval", lambda *_: signal.raise_signal(signal.SIGTERM)):
            _, log_dir = self._sweep(tmp_path, script)

        record = self._run_record(log_dir)
        assert (record["complete"], record["status"], record["missing_points"]) == (False, "partial", [])

    def test_run_that_never_reached_the_benchmark_is_failed(self, tmp_path):
        with patch.object(SweepOrchestrator, "start_all_workers", side_effect=RuntimeError("no workers")):
            exit_code, log_dir = self._sweep(tmp_path, lambda _: 0)

        assert exit_code == 1
        record = self._run_record(log_dir)
        assert (record["status"], record["completed_points"], record["requested_points"]) == ("failed", 0, 5)

    @pytest.mark.parametrize("breakage", ["timeout", "truncated"])
    def test_unusable_rollup_is_not_complete_and_does_not_break_cleanup(self, tmp_path, breakage):
        """A stale rollup from an earlier attempt must not vouch for this run either."""
        real_run = subprocess.run

        def broken_run(command, *args, **kwargs):
            if str(ROLLUP) not in command:
                return real_run(command, *args, **kwargs)
            if breakage == "timeout":
                raise subprocess.TimeoutExpired(command, 30)
            (Path(command[2]) / "benchmark-rollup.json").write_text('{"complete": tr')
            return subprocess.CompletedProcess(command, 0, "", "")

        def script(log_dir: Path) -> int:
            stale = dict.fromkeys(COMPLETENESS_FIELDS) | {"complete": True, "status": "complete"}
            (log_dir / "benchmark-rollup.json").write_text(json.dumps(stale))
            return 0

        with patch("srtctl.cli.mixins.postprocess_stage.subprocess.run", broken_run):
            exit_code, log_dir = self._sweep(tmp_path, script)

        assert exit_code == 0
        assert _completeness(self._run_record(log_dir)) == {
            "complete": False,
            "status": "failed",
            "requested_points": 5,
            "completed_points": None,
            "missing_points": [],
        }

    def test_unwritable_record_does_not_break_cleanup(self, tmp_path):
        def script(log_dir: Path) -> int:
            (log_dir / RUN_COMPLETENESS_FILENAME).mkdir()
            return 0

        exit_code, _ = self._sweep(tmp_path, script)

        assert exit_code == 0

    def test_rerunning_postprocess_replaces_the_record_with_the_same_content(self, tmp_path):
        orchestrators: list[SweepOrchestrator] = []

        def script(log_dir: Path) -> int:
            _write_result(log_dir, 4)
            return 1

        _, log_dir = self._sweep(tmp_path, script, on_orchestrator=orchestrators.append)
        first = (log_dir / RUN_COMPLETENESS_FILENAME).read_text()

        rollup_current = orchestrators[0]._generate_rollup(1)
        orchestrators[0]._write_run_completeness(1, None, rollup_current=rollup_current)

        assert (log_dir / RUN_COMPLETENESS_FILENAME).read_text() == first

    @pytest.mark.parametrize(("script_exit", "status"), [(0, "complete"), (3, "failed")])
    def test_benchmark_without_points_follows_the_exit_code(self, tmp_path, script_exit, status):
        _, log_dir = self._sweep(tmp_path, lambda _: script_exit, benchmark={"type": "custom", "command": "true"})

        assert _completeness(self._run_record(log_dir)) == {
            "complete": script_exit == 0,
            "status": status,
            "requested_points": None,
            "completed_points": None,
            "missing_points": [],
        }

    def test_eval_only_run_reports_no_sweep(self, tmp_path, monkeypatch):
        monkeypatch.setenv("EVAL_ONLY", "true")
        with patch.object(SweepOrchestrator, "_run_post_eval", return_value=0):
            exit_code, log_dir = self._sweep(tmp_path, lambda _: 1)

        assert exit_code == 0
        assert not (log_dir / RUN_COMPLETENESS_FILENAME).exists()
        assert not (log_dir / "benchmark-rollup.json").exists()
