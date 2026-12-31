# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""output.spool_dir: step logs on the orchestrator node's local disk, copied into the log directory."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from srtctl.core.log_spool import LogSpool, live_path, redirect_output, rename_log
from srtctl.core.processes import ManagedProcess, ProcessRegistry
from srtctl.core.readiness import probe_log
from srtctl.mock import MOCK_NODE_LOCAL, MockOptions, mock_infrastructure, run_mock_sweep
from tests.launch_snapshots import _isolated_cluster

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = REPO_ROOT / "examples/features/log-spool.yaml"
JOB_ID = "4242"
NODES = ("node-01", "node-02", "node-03")


@pytest.fixture
def spool(tmp_path: Path) -> Iterator[LogSpool]:
    """An active spool whose thread never runs a pass on its own; tests call sync() themselves."""
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    spool = LogSpool(log_dir, tmp_path / "local" / f"{JOB_ID}.0", interval_seconds=3600)
    spool.start()
    yield spool
    spool.close()


@contextmanager
def _example_cluster(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Resolve the example's model and container aliases to placeholders, as the launch snapshots do."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    container_file = tmp_path / "container.sqsh"
    container_file.touch()
    monkeypatch.chdir(tmp_path)
    with _isolated_cluster(model_dir, container_file):
        yield


def _write(path: Path, text: str) -> None:
    with path.open("a") as f:
        f.write(text)


class TestRedirect:
    def test_literal_paths_in_the_log_dir_go_to_the_local_dir(self, spool: LogSpool) -> None:
        assert redirect_output(str(spool.log_dir / "node-01_frontend_0.out")) == str(
            spool.local_dir / "node-01_frontend_0.out"
        )
        # srun does not create the directory of --output; the spool does, locally.
        assert redirect_output(str(spool.log_dir / "power" / "probe.out")) == str(spool.local_dir / "power/probe.out")
        assert (spool.local_dir / "power").is_dir()

    @pytest.mark.parametrize("name", ["telemetry_cpu_power.%N.out", "x_%t.out"])
    def test_filename_patterns_stay_in_the_log_dir(self, spool: LogSpool, name: str) -> None:
        output = str(spool.log_dir / name)
        assert redirect_output(output) == output

    def test_paths_outside_the_log_dir_and_no_output_are_unchanged(self, spool: LogSpool, tmp_path: Path) -> None:
        assert redirect_output(str(tmp_path / "elsewhere.out")) == str(tmp_path / "elsewhere.out")
        assert redirect_output(None) is None

    def test_nothing_is_redirected_after_close(self, tmp_path: Path) -> None:
        spool = LogSpool(tmp_path / "logs", tmp_path / "local", interval_seconds=3600)
        spool.start()
        spool.close()
        output = str(tmp_path / "logs" / "postprocess.log")
        assert redirect_output(output) == output
        assert live_path(Path(output)) == Path(output)


class TestCopy:
    def test_each_pass_appends_what_the_file_gained(self, spool: LogSpool) -> None:
        local = Path(redirect_output(str(spool.log_dir / "w.out")) or "")
        _write(local, "one\n")
        spool.sync()
        assert (spool.log_dir / "w.out").read_text() == "one\n"
        _write(local, "two\n")
        spool.sync()
        assert (spool.log_dir / "w.out").read_text() == "one\ntwo\n"

    def test_an_empty_log_is_copied_as_an_empty_file(self, spool: LogSpool) -> None:
        Path(redirect_output(str(spool.log_dir / "quiet.out")) or "").touch()
        spool.sync()
        assert (spool.log_dir / "quiet.out").read_text() == ""

    def test_lines_appended_to_the_copy_are_kept(self, spool: LogSpool) -> None:
        """Benchmark stage banners are appended to the worker log in the log directory."""
        local = Path(redirect_output(str(spool.log_dir / "w.out")) or "")
        _write(local, "a\n")
        spool.sync()
        _write(spool.log_dir / "w.out", "== banner ==\n")
        _write(local, "b\n")
        spool.sync()
        assert (spool.log_dir / "w.out").read_text() == "a\n== banner ==\nb\n"

    def test_a_requeued_attempt_appends_to_the_previous_attempts_log(self, spool: LogSpool) -> None:
        (spool.log_dir / "w.out").write_text("attempt 0\n")
        _write(Path(redirect_output(str(spool.log_dir / "w.out")) or ""), "attempt 1\n")
        spool.sync()
        assert (spool.log_dir / "w.out").read_text() == "attempt 0\nattempt 1\n"

    def test_close_copies_the_rest_and_removes_the_local_dir(self, tmp_path: Path) -> None:
        spool = LogSpool(tmp_path / "logs", tmp_path / "local" / "1.0", interval_seconds=3600)
        spool.start()
        local = Path(redirect_output(str(spool.log_dir / "sub" / "w.out")) or "")
        _write(local, "one\n")
        spool.sync()
        _write(local, "two\n")
        spool.close()
        assert (spool.log_dir / "sub" / "w.out").read_text() == "one\ntwo\n"
        assert not spool.local_dir.exists()

    def test_a_file_that_cannot_be_copied_stays_local(self, tmp_path: Path, caplog) -> None:
        spool = LogSpool(tmp_path / "logs", tmp_path / "local", interval_seconds=3600)
        spool.start()
        _write(Path(redirect_output(str(spool.log_dir / "w.out")) or ""), "kept\n")
        (spool.log_dir / "w.out").mkdir(parents=True)  # the copy cannot be opened
        with caplog.at_level(logging.WARNING, logger="srtctl.core.log_spool"):
            spool.close()
        assert (spool.local_dir / "w.out").read_text() == "kept\n"
        assert "could not be copied" in caplog.text

    def test_close_without_a_local_dir_is_a_no_op(self, tmp_path: Path) -> None:
        LogSpool(tmp_path / "logs", tmp_path / "never-created").close()

    def test_the_local_dir_must_be_outside_the_log_dir(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="outside the log directory"):
            LogSpool(tmp_path / "logs", tmp_path / "logs" / "spool")

    def test_the_thread_copies_without_being_asked(self, tmp_path: Path) -> None:
        spool = LogSpool(tmp_path / "logs", tmp_path / "local", interval_seconds=0.01)
        spool.start()
        try:
            _write(Path(redirect_output(str(spool.log_dir / "w.out")) or ""), "live\n")
            copy = spool.log_dir / "w.out"
            for _ in range(500):
                # The copy appears before its bytes do: the thread can copy the local file while it is still
                # empty, and _copy creates the copy before writing to it. Wait for the text, not the file.
                if copy.exists() and copy.read_text() == "live\n":
                    break
                spool._stop.wait(0.01)
            assert copy.exists(), "the copy thread never created w.out"
            assert copy.read_text() == "live\n"
        finally:
            spool.close()


class TestLiveReaders:
    def test_rotation_renames_the_local_file_and_its_copy(self, spool: LogSpool) -> None:
        """The supervisor rotates a relaunched worker's log to ``<log>.<life>``."""
        log = spool.log_dir / "w.out"
        local = Path(redirect_output(str(log)) or "")
        _write(local, "life 0, copied\n")
        spool.sync()
        _write(local, "life 0, not yet copied\n")
        rename_log(log, log.with_name("w.out.0"))
        _write(Path(redirect_output(str(log)) or ""), "life 1\n")
        spool.sync()
        assert (spool.log_dir / "w.out.0").read_text() == "life 0, copied\nlife 0, not yet copied\n"
        assert (spool.log_dir / "w.out").read_text() == "life 1\n"

    def test_fatal_markers_are_found_before_the_copy(self, spool: LogSpool) -> None:
        log = spool.log_dir / "node-01_decode_w0.out"
        proc = ManagedProcess(name="decode_0", popen=MagicMock(), log_file=log, fatal_log_patterns=(r"engine died",))
        _write(Path(redirect_output(str(log)) or ""), "INFO ok\nERROR engine died\n")
        assert not log.exists()
        assert proc.scan_log_for_fatal_marker() == (r"engine died", "ERROR engine died")

    def test_readiness_log_probe_reads_the_live_file(self, spool: LogSpool) -> None:
        log = spool.log_dir / "service_etcd.out"
        _write(Path(redirect_output(str(log)) or ""), "ready to serve client requests\n")
        assert probe_log(log, "ready to serve")

    def test_failure_records_carry_the_live_log_tail(self, spool: LogSpool) -> None:
        """A frontend that exits during readiness: its failure record is written before any copy."""
        log = spool.log_dir / "node-01_frontend_0.out"
        _write(Path(redirect_output(str(log)) or ""), "Traceback\nValueError: bad flag\n")
        popen = MagicMock()
        popen.poll.return_value = 2
        popen.returncode = 2
        registry = ProcessRegistry(job_id=JOB_ID)
        registry.add_process(ManagedProcess(name="frontend_0", popen=popen, log_file=log))
        assert registry.check_failures()
        ((name, _code, exit_code, detail),) = registry.failures()
        assert (name, exit_code) == ("frontend_0", 2)
        assert "ValueError: bad flag" in detail


class TestOrchestrator:
    def test_step_logs_are_spooled_and_end_up_in_the_log_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict[str, Any]] = []
        output_dir = tmp_path / "output"
        with _example_cluster(tmp_path, monkeypatch):
            exit_code = run_mock_sweep(
                config_path=EXAMPLE,
                output_dir=output_dir,
                job_id=JOB_ID,
                options=MockOptions(child_duration_s=0.0, phase_pause_s=0.0, nodelist=NODES, on_srun=calls.append),
            )
        assert exit_code == 0

        local_dir = output_dir / MOCK_NODE_LOCAL / "tmp/srtctl-logs" / f"{JOB_ID}.0"
        outputs = {Path(c["output"]).name: Path(c["output"]) for c in calls if c.get("output")}
        for name in ("node-01_frontend_0.out", "node-01_agg_w0.out", "node-01_agg_w1.out", "benchmark.out"):
            assert outputs[name] == local_dir / name
            # Copied back under the usual name; the local copy is gone.
            assert "exit=0" in (output_dir / "logs" / name).read_text()
        assert not local_dir.exists()

    @pytest.mark.parametrize(("restart_count", "attempt_dir"), [(None, f"{JOB_ID}.0"), ("2", f"{JOB_ID}.2")])
    def test_each_attempt_gets_its_own_local_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restart_count: str | None, attempt_dir: str
    ) -> None:
        from srtctl.core import config as config_module
        from srtctl.core.runtime import RuntimeContext

        monkeypatch.setenv("SRTCTL_OUTPUT_DIR", str(tmp_path / "output"))
        monkeypatch.setenv("SLURM_JOB_ID", JOB_ID)
        monkeypatch.setenv("SLURM_NODELIST", "node-01,node-02,node-03")
        monkeypatch.setenv("SLURM_NNODES", "3")
        if restart_count is None:
            monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)
        else:
            monkeypatch.setenv("SLURM_RESTART_COUNT", restart_count)
        options = MockOptions(nodelist=NODES)
        with (
            _example_cluster(tmp_path, monkeypatch),
            mock_infrastructure(options=options, output_dir=tmp_path / "output"),
        ):
            runtime = RuntimeContext.from_config(config_module.load_config(EXAMPLE), job_id=JOB_ID)
        assert runtime.log_spool_dir == Path("/tmp/srtctl-logs") / attempt_dir
