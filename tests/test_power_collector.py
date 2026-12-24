# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Head-node power collector lifecycle against fake DCGM endpoints."""

import csv
import hashlib
import json
import logging
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.cli.mixins.benchmark_stage import BenchmarkStageMixin
from srtctl.cli.mixins.telemetry_stage import TelemetryStageMixin
from srtctl.core.power.contract import MANIFEST_FILENAME, SAMPLES_FILENAME, WINDOWS_DIRNAME, Reason
from srtctl.core.power.diagnostics import ScrapeDiagnostics
from srtctl.core.power.identity import WorkerGpuIdentity, WorkerIdentityProof
from srtctl.core.power.manifest import ExpectedWindow
from srtctl.core.power.nvswitch_session import HEADER, NvSwitchPowerCollector, parse_switch_scrape
from srtctl.core.power.samples import SampleRow, read_samples
from srtctl.core.power.scrape_collector import ScrapeEndpoint, ScrapeSettings
from srtctl.core.power.session import (
    PowerEndpoint,
    PowerSessionSettings,
    PowerTelemetrySession,
    _EndpointResult,
    _run_daemon_workers,
)
from srtctl.core.power.topology import DeviceAssignment, build_expected_devices, build_pool_expected_devices
from srtctl.core.power.validate_artifacts import validate_power_artifacts
from srtctl.core.processes import ManagedProcess, ProcessRegistry
from srtctl.core.schema import TelemetryExporterConfig
from srtctl.core.topology import Process

GPUS_PER_NODE = 4


def _processes():
    return [
        Process(
            node="node-a",
            gpu_indices=frozenset(range(GPUS_PER_NODE)),
            sys_port=8081,
            http_port=30000,
            endpoint_mode="prefill",
            endpoint_index=0,
            het_group=0,
        ),
        Process(
            node="node-b",
            gpu_indices=frozenset(range(GPUS_PER_NODE)),
            sys_port=8082,
            http_port=30000,
            endpoint_mode="decode",
            endpoint_index=0,
            het_group=1,
        ),
    ]


def _body(prefix, count=GPUS_PER_NODE, watts=400.0, utilization=False):
    lines = ["# TYPE DCGM_FI_DEV_POWER_USAGE gauge"]
    for index in range(count):
        lines.append(
            f'DCGM_FI_DEV_POWER_USAGE{{gpu="{index}",UUID="GPU-{prefix}{index}",'
            f'device="nvidia{index}",Hostname="exporter-lies"}} {watts + index}'
        )
    if utilization:
        lines.append("# TYPE DCGM_FI_DEV_GPU_UTIL gauge")
        lines.append("# TYPE DCGM_FI_PROF_SM_ACTIVE gauge")
        for index in range(count):
            lines.append(f'DCGM_FI_DEV_GPU_UTIL{{gpu="{index}",UUID="GPU-{prefix}{index}"}} {10 * index}')
            lines.append(f'DCGM_FI_PROF_SM_ACTIVE{{gpu="{index}",UUID="GPU-{prefix}{index}"}} {0.1 * index}')
    return "\n".join(lines) + "\n"


class FakeExporter:
    """A localhost DCGM exporter whose body and latency are controllable."""

    def __init__(self, body, delay=0.0, barrier=None, fail_requests=0):
        self.body = body
        self.delay = delay
        self.barrier = barrier
        self.fail_requests = fail_requests
        self.request_count = 0
        exporter = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                exporter.request_count += 1
                if exporter.request_count <= exporter.fail_requests:
                    self.send_response(503)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if exporter.barrier is not None:
                    try:
                        exporter.barrier.wait(timeout=5)
                    except threading.BrokenBarrierError:
                        self.send_response(500)
                        self.end_headers()
                        return
                if exporter.delay:
                    time.sleep(exporter.delay)
                payload = exporter.body.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=lambda: self._server.serve_forever(poll_interval=0.01), daemon=True)
        self._thread.start()

    @property
    def url(self):
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/metrics"

    def stop(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def exporters():
    started = []

    def make(body, delay=0.0, barrier=None, fail_requests=0):
        exporter = FakeExporter(body, delay=delay, barrier=barrier, fail_requests=fail_requests)
        started.append(exporter)
        return exporter

    yield make
    for exporter in started:
        exporter.stop()


def _settings(tmp_path, **overrides):
    image = tmp_path / "dcgm-exporter.sqsh"
    image.write_bytes(b"squashfs")
    fields = {
        "power_dir": tmp_path / "logs" / "power",
        "job_id": "12345",
        "run_name": "recipe_12345",
        "sample_interval_seconds": 0.05,
        "startup_timeout_seconds": 2.0,
        "request_timeout_seconds": 0.5,
        "collector_join_timeout_seconds": 5.0,
        "required": True,
        "exporter_port": 9401,
        "exporter_image": str(image),
        "exporter_command": "dcgm-exporter --collect-interval=100 --address :9401",
    }
    fields.update(overrides)
    return PowerSessionSettings(**fields)


def _session(tmp_path, endpoints, *, processes=None, windows=None, **overrides):
    return PowerTelemetrySession(
        settings=_settings(tmp_path, **overrides),
        expected_devices=build_expected_devices(processes if processes is not None else _processes()),
        expected_windows=windows if windows is not None else [ExpectedWindow("sa-bench", 4)],
        nodes=["node-a", "node-b"],
        endpoints=endpoints,
    )


def _endpoints(*pairs):
    return [PowerEndpoint(hostname=hostname, url=url) for hostname, url in pairs]


def _running_exporter():
    """A just-launched srun process: still running, so poll() is None."""
    proc = MagicMock()
    proc.poll.return_value = None
    return proc


def _exited_exporter(name, returncode):
    popen = MagicMock(spec=subprocess.Popen)
    popen.poll.return_value = returncode
    popen.pid = 4242
    return ManagedProcess(name=name, popen=popen, log_file=None, node="node-a", critical=False)


def _manifest(session):
    return json.loads((session.power_dir / MANIFEST_FILENAME).read_text())


class TestScrapeDiagnostics:
    def test_queue_overflow_is_bounded_and_reported(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setattr("srtctl.core.power.diagnostics._MAX_PENDING_RECORDS", 2)
        entered, release = threading.Event(), threading.Event()
        real_open = Path.open
        path = tmp_path / "timings.jsonl"

        def blocked_open(path, *args, **kwargs):
            entered.set()
            assert release.wait(5)
            return real_open(path, *args, **kwargs)

        with monkeypatch.context() as context:
            context.setattr(Path, "open", blocked_open)
            sink = ScrapeDiagnostics(path)
            try:
                assert entered.wait(1)
                for index in range(10):
                    sink.record({"scrape_seq": index})
                assert sink._queue.qsize() == 2
                sink.close(time.monotonic())
            finally:
                release.set()
                sink.close(time.monotonic() + 1)
        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert [record["scrape_seq"] for record in records[:-1]] == [0, 1]
        assert records[-1] == {"event": "diagnostic_summary", "dropped_records": 8}
        assert "timings.jsonl fell behind: 8 records dropped, 2 still queued at close" in caplog.text

    def test_write_wait_and_schedule_lag_have_separate_monotonic_timings(self, tmp_path):
        session = _session(tmp_path, [], windows=[])
        session.initialize()
        result = _EndpointResult("node-a", [], [], None, started_monotonic=90.0)
        with patch("srtctl.core.power.session.time.monotonic", side_effect=[100.0, 101.0, 103.0]):
            session._persist_cycle(
                [result], [], scrape_seq=0, scheduled_monotonic=89.0, scheduled_at_unix=1_700_000_000.0
            )
        session.stop_and_finalize()
        scrape, cycle, _ = [
            json.loads(line) for line in (session.power_dir / "scrape-timings.jsonl").read_text().splitlines()
        ]
        assert scrape["event"] == "scrape"
        assert scrape["schedule_lag_seconds"] == 1.0
        assert "writer_lock_wait_seconds" not in scrape
        assert "request_started_monotonic" not in scrape
        assert cycle["event"] == "cycle_write"
        assert cycle["scrape_seq"] == 0
        assert cycle["scheduled_at_unix"] == 1_700_000_000.0
        assert cycle["writer_lock_wait_seconds"] == 1.0
        assert cycle["sample_write_seconds"] == 2.0

    @pytest.mark.parametrize("failure", ["timeout", "http_error"])
    def test_failed_request_and_recovery_keep_timing_and_sample_identity(self, tmp_path, exporters, failure):
        endpoint = exporters(
            _body("a"), delay=0.1 if failure == "timeout" else 0, fail_requests=1 if failure == "http_error" else 0
        )
        session = _session(tmp_path, _endpoints(("node-a", endpoint.url)), windows=[], request_timeout_seconds=0.02)
        session.initialize()
        assert session.collect_once() == 0
        endpoint.delay = 0
        assert session.collect_once() == GPUS_PER_NODE
        session.stop_and_finalize()

        records = [json.loads(line) for line in (session.power_dir / "scrape-timings.jsonl").read_text().splitlines()]
        failed, failed_write, recovered, recovered_write, summary = records
        assert failed["error_type"] == ("ReadTimeout" if failure == "timeout" else "HTTPError")
        assert failed["request_duration_seconds"] > 0
        assert failed["sample_timestamp_unix"] is None
        assert failed["parse_seconds"] is None
        assert failed["row_count"] == 0
        assert recovered["http_status"] == 200
        assert recovered["parse_seconds"] >= 0
        assert recovered["error_type"] is None
        assert failed_write["row_count"] == 0
        assert recovered_write["sample_write_completed"]
        assert recovered_write["row_count"] == GPUS_PER_NODE
        assert recovered["job_id"] == "12345"
        rows, _ = read_samples(session.samples_path)
        assert {(r.hostname, r.scrape_seq, r.timestamp_unix) for r in rows} == {
            (recovered["hostname"], recovered["scrape_seq"], recovered["sample_timestamp_unix"])
        }
        assert _manifest(session)["max_scrape_duration_seconds"] == recovered["request_duration_seconds"]
        assert summary == {"event": "diagnostic_summary", "dropped_records": 0}

    @pytest.mark.parametrize("operation", ["open", "write", "close"])
    def test_blocked_diagnostics_do_not_stop_other_endpoints_or_shutdown(
        self, tmp_path, exporters, monkeypatch, operation
    ):
        entered, release = threading.Event(), threading.Event()
        real_open = Path.open

        def blocked_open(path, *args, **kwargs):
            if path.name != "scrape-timings.jsonl":
                return real_open(path, *args, **kwargs)
            if operation == "open":
                entered.set()
                assert release.wait(5)
            handle = real_open(path, *args, **kwargs)
            if operation != "open":
                original = getattr(handle, operation)

                def block(*args, **kwargs):
                    entered.set()
                    assert release.wait(5)
                    return original(*args, **kwargs)

                setattr(handle, operation, block)
            return handle

        monkeypatch.setattr(Path, "open", blocked_open)
        a, b = exporters(_body("a")), exporters(_body("b"))
        session = _session(
            tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)), windows=[], collector_join_timeout_seconds=0.2
        )
        session.initialize()
        try:
            assert session.start_and_wait_for_readiness()
            if operation != "close":
                assert entered.wait(1)
            before = {row.hostname: row.scrape_seq for row in read_samples(session.samples_path)[0]}
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                after = {row.hostname: row.scrape_seq for row in read_samples(session.samples_path)[0]}
                if all(after.get(host, -1) > seq for host, seq in before.items()):
                    break
                time.sleep(0.01)
            assert set(before) == {"node-a", "node-b"}
            assert all(after.get(host, -1) > seq for host, seq in before.items())
            stopped = threading.Event()
            stopper = threading.Thread(target=lambda: (session.stop_and_finalize(), stopped.set()), daemon=True)
            stopper.start()
            assert stopped.wait(1), "diagnostic I/O must not hold shutdown"
            assert entered.wait(1)
            assert session.writer_closed
            assert _manifest(session)["status"] == "complete"
        finally:
            release.set()
            session.stop_and_finalize()
            if session._diagnostics is not None:
                session._diagnostics.close(time.monotonic() + 1)

    def test_sample_write_failure_is_named_and_distinct_from_refusal(self, tmp_path, exporters):
        endpoint = exporters(_body("a"))
        session = _session(tmp_path, _endpoints(("node-a", endpoint.url)), windows=[])
        session.initialize()
        with (
            patch.object(session._writer, "append", side_effect=OSError("samples disk failure")),
            pytest.raises(OSError, match="samples disk failure"),
        ):
            session.collect_once()
        # Refusal is only reachable when finalization wins the race between poll and persist.
        result = _EndpointResult(
            "node-a",
            [SampleRow(100.0, 1, "node-a", gpu, f"GPU-{gpu}", 100.0) for gpu in range(GPUS_PER_NODE)],
            [],
            0.01,
        )
        session._mutation_disabled = True
        assert session._persist_cycle([result], result.rows, scrape_seq=1, scheduled_monotonic=None) == 0
        session._mutation_disabled = False
        session.stop_and_finalize()

        records = [json.loads(line) for line in (session.power_dir / "scrape-timings.jsonl").read_text().splitlines()]
        assert all("sample_write_completed" not in r for r in records if r["event"] == "scrape")
        failed, refused, summary = [r for r in records if r["event"] != "scrape"]
        assert failed["event"] == refused["event"] == "cycle_write"
        assert failed["row_count"] == GPUS_PER_NODE
        assert failed["sample_write_completed"] is False
        assert failed["sample_write_error"] == "OSError"
        assert refused["row_count"] == GPUS_PER_NODE
        assert refused["sample_write_completed"] is False
        assert refused["sample_write_error"] is None
        assert summary["event"] == "diagnostic_summary"

    def test_final_bracket_scrape_records_null_lag_on_last_seq(self, tmp_path, exporters):
        a, b = exporters(_body("a")), exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)), windows=[])
        session.initialize()
        started = time.time()
        assert session.start_and_wait_for_readiness()
        session.stop_and_finalize()
        finished = time.time()

        records = [json.loads(line) for line in (session.power_dir / "scrape-timings.jsonl").read_text().splitlines()]
        assert records[-1]["event"] == "diagnostic_summary"
        rows, _ = read_samples(session.samples_path)
        last_seq = max(row.scrape_seq for row in rows)
        scrapes = [r for r in records if r["event"] == "scrape"]
        bracket = [r for r in scrapes if r["scrape_seq"] == last_seq]
        assert {r["hostname"] for r in bracket} == {"node-a", "node-b"}
        assert all(r["schedule_lag_seconds"] is None for r in bracket)
        (bracket_write,) = [r for r in records if r["event"] == "cycle_write" and r["scrape_seq"] == last_seq]
        assert bracket_write["sample_write_completed"]
        assert bracket_write["scheduled_at_unix"] is None
        scheduled = [r for r in scrapes if r["scrape_seq"] < last_seq]
        assert scheduled and all(r["schedule_lag_seconds"] is not None for r in scheduled)
        assert all("request_started_monotonic" not in r for r in scrapes)
        slots = [r["scheduled_at_unix"] for r in records if r["event"] == "cycle_write" and r["scrape_seq"] < last_seq]
        assert slots and all(started <= slot <= finished for slot in slots)
        interval = session._settings.sample_interval_seconds
        assert all(later - earlier == pytest.approx(interval) for earlier, later in pairwise(slots))

    def test_diagnostic_write_failure_preserves_samples(self, tmp_path, exporters, monkeypatch):
        real_open = Path.open

        def failing_open(path, *args, **kwargs):
            handle = real_open(path, *args, **kwargs)
            if path.name == "scrape-timings.jsonl":

                def fail(_text):
                    raise OSError("diagnostic disk failure")

                handle.write = fail
            return handle

        monkeypatch.setattr(Path, "open", failing_open)
        a, b = exporters(_body("a")), exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)), windows=[])
        session.initialize()
        assert session.collect_once() == 2 * GPUS_PER_NODE
        assert session.collect_once() == 2 * GPUS_PER_NODE
        assert session.stop_and_finalize().status == "complete"
        assert len(read_samples(session.samples_path)[0]) == 4 * GPUS_PER_NODE


class TestDaemonWorkers:
    def test_completed_workers_return_values_and_failures(self):
        def succeed(value):
            return value * 2

        def fail(_value):
            raise RuntimeError("worker failed")

        results, failures = _run_daemon_workers(
            [("success", succeed, 2), ("failure", fail, None)],
            deadline=time.monotonic() + 1,
        )

        assert results == (4,)
        assert len(failures) == 1
        assert isinstance(failures[0], RuntimeError)

    @pytest.mark.parametrize("raises", [False, True])
    def test_late_worker_cannot_mutate_the_returned_snapshot(self, raises):
        release = threading.Event()
        finished = threading.Event()

        def finish_late(_argument):
            release.wait(5)
            finished.set()
            if raises:
                raise RuntimeError("late failure")
            return "late"

        results, failures = _run_daemon_workers(
            [("late-worker", finish_late, None)],
            deadline=time.monotonic() + 0.01,
        )

        assert results == ()
        assert failures == ()
        release.set()
        assert finished.wait(1)
        assert results == ()


class TestInitialize:
    def test_writes_header_and_starting_manifest_before_launch(self, tmp_path):
        session = _session(tmp_path, _endpoints(("node-a", "http://127.0.0.1:1/metrics")))

        session.initialize()

        manifest = _manifest(session)
        assert manifest["status"] == "starting"
        assert manifest["publication_valid"] is None
        assert manifest["stopped_at_unix"] is None
        assert len(manifest["expected_devices"]) == 2 * GPUS_PER_NODE
        assert manifest["dcgm_exporter"]["container_image_sha256"] is not None
        assert (session.power_dir / SAMPLES_FILENAME).read_text().startswith("schema_version,timestamp_unix")

        session.stop_and_finalize()


class TestCollection:
    def test_two_endpoints_yield_eight_unique_devices(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)))
        session.initialize()

        written = session.collect_once()
        session.stop_and_finalize()

        rows, reasons = read_samples(session.power_dir / SAMPLES_FILENAME)
        assert written == 2 * GPUS_PER_NODE
        assert reasons == ()
        assert len({(row.hostname, row.gpu_index) for row in rows}) == 2 * GPUS_PER_NODE
        assert len({row.gpu_uuid for row in rows}) == 2 * GPUS_PER_NODE
        assert {row.hostname for row in rows} == {"node-a", "node-b"}
        assert {row.scrape_seq for row in rows} == {0}

    def test_idle_gpus_are_retained_and_require_worker_identity_proof(self, tmp_path, exporters):
        a = exporters(_body("a", count=2 * GPUS_PER_NODE))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)))
        session.initialize()

        written = session.collect_once()
        outcome = session.stop_and_finalize()

        rows, _ = read_samples(session.power_dir / SAMPLES_FILENAME)
        assert written == 3 * GPUS_PER_NODE
        assert {(row.hostname, row.gpu_index) for row in rows} == {
            ("node-a", index) for index in range(2 * GPUS_PER_NODE)
        } | {("node-b", index) for index in range(GPUS_PER_NODE)}
        assert Reason.UNEXPECTED_DEVICE in outcome.reason_codes
        assert outcome.publication_valid is False
        assert Reason.EXPECTED_DEVICE_MISSING not in outcome.reason_codes

    def test_a_node_without_workers_keeps_every_gpu(self, tmp_path, exporters):
        a = exporters(_body("a"))
        pool = exporters(_body("p"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", pool.url)), processes=_processes()[:1])
        session.initialize()

        session.collect_once()
        outcome = session.stop_and_finalize()

        rows, _ = read_samples(session.power_dir / SAMPLES_FILENAME)
        assert outcome.publication_valid is False
        assert Reason.UNEXPECTED_DEVICE in outcome.reason_codes
        assert {row.gpu_index for row in rows if row.hostname == "node-b"} == set(range(GPUS_PER_NODE))

    def test_terminal_manifest_records_the_samples_digest(self, tmp_path, exporters):
        endpoint = exporters(_body("a"))
        session = _session(
            tmp_path,
            _endpoints(("node-a", endpoint.url)),
            processes=_processes()[:1],
        )
        session.initialize()
        session.collect_once()

        session.stop_and_finalize()

        samples = session.power_dir / SAMPLES_FILENAME
        assert _manifest(session)["samples_sha256"] == hashlib.sha256(samples.read_bytes()).hexdigest()

    def test_utilization_is_persisted_when_the_exporter_reports_it(self, tmp_path, exporters):
        a = exporters(_body("a", utilization=True) + 'DCGM_FI_DEV_GPU_TEMP{gpu="0",UUID="GPU-a0"} 64.5\n')
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)), windows=[])
        session.initialize()

        session.collect_once()
        outcome = session.stop_and_finalize()

        rows, reasons = read_samples(session.power_dir / SAMPLES_FILENAME)
        assert reasons == ()
        by_host = {}
        for row in rows:
            by_host.setdefault(row.hostname, []).append(row)
        node_a = sorted(by_host["node-a"], key=lambda row: row.gpu_index)
        assert [(row.gpu_util_pct, row.sm_active) for row in node_a] == [
            (float(10 * index), 0.1 * index) for index in range(GPUS_PER_NODE)
        ]
        assert all(row.gpu_util_pct is None and row.sm_active is None for row in by_host["node-b"])
        assert node_a[0].temperature_c == 64.5
        assert all(row.temperature_c is None for row in by_host["node-b"])
        assert outcome.status == "complete"
        assert outcome.reason_codes == ()

    def test_hostname_comes_from_the_endpoint_map(self, tmp_path, exporters):
        a = exporters(_body("a"))
        session = _session(
            tmp_path,
            _endpoints(("node-a", a.url)),
            processes=_processes()[:1],
        )
        session.initialize()
        session.collect_once()
        session.stop_and_finalize()

        rows, _ = read_samples(session.power_dir / SAMPLES_FILENAME)

        assert {row.hostname for row in rows} == {"node-a"}
        assert "exporter-lies" not in (session.power_dir / SAMPLES_FILENAME).read_text()

    def test_endpoints_are_polled_concurrently(self, tmp_path, exporters):
        barrier = threading.Barrier(2)
        a = exporters(_body("a"), barrier=barrier)
        b = exporters(_body("b"), barrier=barrier)
        session = _session(
            tmp_path,
            _endpoints(("node-a", a.url), ("node-b", b.url)),
            request_timeout_seconds=5.0,
        )
        session.initialize()

        written = session.collect_once()
        session.stop_and_finalize()

        assert written == 2 * GPUS_PER_NODE
        assert not barrier.broken

    def test_endpoint_timeout_does_not_reuse_stale_power(self, tmp_path, exporters):
        a = exporters(_body("a"))
        stalled = exporters(_body("b"), delay=5.0)
        session = _session(
            tmp_path,
            _endpoints(("node-a", a.url), ("node-b", stalled.url)),
            request_timeout_seconds=0.2,
        )
        session.initialize()

        session.collect_once()
        session.stop_and_finalize()

        rows, _ = read_samples(session.power_dir / SAMPLES_FILENAME)
        assert {row.hostname for row in rows} == {"node-a"}
        assert Reason.ENDPOINT_TIMEOUT in _manifest(session)["reason_codes"]

    def test_abandoned_poller_is_reported_as_endpoint_timeout(self, tmp_path, exporters, monkeypatch):
        """A worker still alive at the cycle deadline settles nothing but must still count as a miss."""
        a = exporters(_body("a"))
        session = _session(
            tmp_path,
            _endpoints(("node-a", a.url), ("node-b", a.url)),
            request_timeout_seconds=0.05,
        )
        session.initialize()
        real_poll = session._poll

        def poll(endpoint, scrape_seq):
            if endpoint.hostname == "node-b":
                time.sleep(3.0)
            return real_poll(endpoint, scrape_seq)

        monkeypatch.setattr(session, "_poll", poll)
        session.collect_once()
        session.stop_and_finalize()

        rows, _ = read_samples(session.power_dir / SAMPLES_FILENAME)
        assert {row.hostname for row in rows} == {"node-a"}
        assert Reason.ENDPOINT_TIMEOUT in _manifest(session)["reason_codes"]

    def test_endpoint_recovers_on_a_later_cycle(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"), fail_requests=1)
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)))
        session.initialize()

        first = session.collect_once()
        second = session.collect_once()
        session.stop_and_finalize()

        assert first == GPUS_PER_NODE
        assert second == 2 * GPUS_PER_NODE
        assert Reason.ENDPOINT_HTTP_ERROR in _manifest(session)["reason_codes"]


class TestReadiness:
    def test_readiness_uses_the_persisted_cycle_signal_without_rescanning_csv(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)))
        session.initialize()

        with patch(
            "srtctl.core.power.session.read_samples",
            side_effect=AssertionError("readiness must not rescan samples.csv"),
        ):
            ready = session.start_and_wait_for_readiness()

        assert ready is True
        session.stop_and_finalize()

    def test_complete_scrape_after_the_startup_deadline_is_not_ready(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)))
        session.initialize()
        session.collect_once()

        assert session._wait_for_readiness(time.monotonic() - 1.0) is False

        outcome = session.stop_and_finalize()
        assert Reason.EXPORTER_STARTUP_TIMEOUT in outcome.reason_codes

    def test_complete_scrape_before_deadline_survives_waiter_scheduling_delay(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)))
        session.initialize()
        session.collect_once()
        assert session._ready_at_monotonic is not None
        deadline = session._ready_at_monotonic + 1.0

        with patch("srtctl.core.power.session.time.monotonic", return_value=deadline + 1.0):
            assert session._wait_for_readiness(deadline) is True

        session.stop_and_finalize()

    def test_required_mode_reaches_readiness_when_every_device_reports(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)))
        session.initialize()

        assert session.start_and_wait_for_readiness() is True

        outcome = session.stop_and_finalize()
        assert outcome.status == "complete"
        assert Reason.EXPECTED_DEVICE_MISSING not in outcome.reason_codes
        assert Reason.EXPORTER_STARTUP_TIMEOUT not in outcome.reason_codes

    def test_missing_endpoint_fails_required_startup_within_one_deadline(self, tmp_path, exporters):
        a = exporters(_body("a"))
        session = _session(
            tmp_path,
            _endpoints(("node-a", a.url), ("node-b", "http://127.0.0.1:9/metrics")),
            startup_timeout_seconds=1.0,
        )
        session.initialize()

        started = time.perf_counter()
        ready = session.start_and_wait_for_readiness()
        elapsed = time.perf_counter() - started
        outcome = session.stop_and_finalize()

        assert ready is False
        assert elapsed < 4.0
        assert outcome.status == "failed"
        assert Reason.EXPORTER_STARTUP_TIMEOUT in outcome.reason_codes
        assert outcome.exit_nonzero is True

    def test_best_effort_mode_survives_a_missing_endpoint(self, tmp_path, exporters):
        a = exporters(_body("a"))
        session = _session(
            tmp_path,
            _endpoints(("node-a", a.url), ("node-b", "http://127.0.0.1:9/metrics")),
            startup_timeout_seconds=1.0,
            required=False,
        )
        session.initialize()

        session.start_and_wait_for_readiness()
        outcome = session.stop_and_finalize()

        assert outcome.exit_nonzero is False
        assert outcome.publication_valid is False
        assert (session.power_dir / SAMPLES_FILENAME).exists()

    def test_unresolvable_node_is_bounded_by_the_startup_deadline(self, tmp_path):
        session = PowerTelemetrySession(
            settings=_settings(tmp_path, startup_timeout_seconds=1.0),
            expected_devices=build_expected_devices(_processes()),
            expected_windows=[ExpectedWindow("sa-bench", 4)],
            nodes=["node-a", "node-b"],
        )
        session.initialize()

        released = threading.Event()

        def never_resolves(node, _interface=None):
            released.wait(30)
            return "10.0.0.1"

        try:
            with patch("srtctl.core.power.session.get_hostname_ip", side_effect=never_resolves):
                started = time.perf_counter()
                ready = session.start_and_wait_for_readiness()
                elapsed = time.perf_counter() - started

            outcome = session.stop_and_finalize()
        finally:
            released.set()

        assert ready is False
        assert elapsed < 5.0
        assert Reason.ENDPOINT_RESOLUTION_FAILED in outcome.reason_codes


class TestFailurePaths:
    def test_collector_exception_keeps_partial_artifacts_and_fails_strict(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)))
        session.initialize()
        assert session.start_and_wait_for_readiness() is True

        with patch("srtctl.core.power.session.parse_power_scrape", side_effect=RuntimeError("boom")):
            deadline = time.monotonic() + 5.0
            while session.collector_alive and time.monotonic() < deadline:
                time.sleep(0.02)
            outcome = session.stop_and_finalize()

        manifest = _manifest(session)

        assert Reason.COLLECTOR_EXCEPTION in outcome.reason_codes
        assert outcome.status == "incomplete"
        assert outcome.publication_valid is False
        assert outcome.exit_nonzero is True
        assert manifest["status"] == "incomplete"
        assert manifest["sample_row_count"] > 0

    def test_exporter_exit_is_recorded_as_fatal(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)))
        session.initialize()
        session.add_exporter(_exited_exporter("telemetry_dcgm_exporter_g0", 1))

        session.collect_once()
        outcome = session.stop_and_finalize()

        assert Reason.EXPORTER_EXITED in outcome.reason_codes
        assert outcome.status == "incomplete"

    def test_normal_shutdown_does_not_report_exporter_exit(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)))
        session.initialize()
        running = MagicMock(spec=subprocess.Popen)
        running.poll.return_value = None
        running.pid = 99
        session.add_exporter(
            ManagedProcess(name="telemetry_dcgm_exporter", popen=running, node="node-a", critical=False)
        )

        outcome = session.stop_and_finalize()

        assert Reason.EXPORTER_EXITED not in outcome.reason_codes


class TestPublication:
    """A complete session with a covered formal window is publishable."""

    def _write_window_and_result(self, session, start, end):
        result_dir = session.power_dir.parent / "sa-bench_isl_8192_osl_1024"
        result_dir.mkdir(parents=True, exist_ok=True)
        stem = "results_concurrency_4_gpus_8_ctx_4_gen_4"
        (result_dir / f"{stem}.json").write_text(
            json.dumps(
                {
                    "duration": end - start,
                    "benchmark_start_time_unix": start,
                    "benchmark_end_time_unix": end,
                    "completed": 40,
                }
            )
        )
        (session.windows_dir / f"{stem}.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "benchmark_type": "sa-bench",
                    "result_path": f"sa-bench_isl_8192_osl_1024/{stem}.json",
                    "concurrency": 4,
                    "benchmark_start_time_unix": start,
                    "benchmark_end_time_unix": end,
                    "duration": end - start,
                    "clock_source": "head_node_unix_clock",
                    "status": "completed",
                    "reason": None,
                }
            )
        )

    def test_covered_window_publishes(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)), sample_interval_seconds=0.2)
        session.initialize()
        assert session.start_and_wait_for_readiness() is True

        start = time.time()
        time.sleep(0.6)
        end = time.time()
        self._write_window_and_result(session, start, end)

        outcome = session.stop_and_finalize(allow_window_mutation=True)
        manifest = _manifest(session)

        assert outcome.status == "complete"
        assert outcome.publication_valid is True
        assert outcome.exit_nonzero is False
        assert outcome.reason_codes == ()
        assert manifest["window_validations"][0]["power_coverage_valid"] is True
        assert len(manifest["window_validations"][0]["per_device_max_sample_gap_seconds"]) == 2 * GPUS_PER_NODE
        assert manifest["artifact_errors"] == []

        # Round-trip the producer's package through the offline validator so the
        # two publication_valid formulas can never drift apart silently.
        report = validate_power_artifacts(
            power_dir=session.power_dir,
            result_root=session.power_dir.parent,
        )
        assert report.ok is True, report.failures

    @pytest.mark.parametrize("case", ["matching", "index_mismatch", "no_record", "failed"])
    def test_partly_used_node_publishes_only_with_matching_worker_identity(self, tmp_path, exporters, case):
        """A B300 run using four of eight GPUs: the rows stay, publication needs the worker record."""
        a = exporters(_body("a", count=8))
        process = _processes()[0]
        session = _session(tmp_path, _endpoints(("node-a", a.url)), processes=[process], sample_interval_seconds=0.2)
        session.initialize()
        assert session.start_and_wait_for_readiness()
        shift = 4 if case == "index_mismatch" else 0
        worker = WorkerGpuIdentity(
            hostname="node-a",
            assignment=DeviceAssignment.from_process(process),
            step_name="agg_0",
            step_id="1.0",
            gpu_uuids=tuple(f"GPU-a{index + shift}" for index in range(GPUS_PER_NODE)),
        )
        if case == "failed":
            session.record_worker_identity(WorkerIdentityProof(100.0, error="worker step listing unavailable"))
        elif case != "no_record":
            session.record_worker_identity(WorkerIdentityProof(100.0, workers=(worker,)))

        start = time.time()
        time.sleep(0.6)
        end = time.time()
        self._write_window_and_result(session, start, end)
        outcome = session.stop_and_finalize()
        report = validate_power_artifacts(power_dir=session.power_dir, result_root=session.power_dir.parent)

        assert outcome.publication_valid is (case == "matching")
        assert report.ok is (case == "matching"), report.failures
        assert not any("recomputed" in f or "disk-derived reason_codes mismatch" in f for f in report.failures)
        rows, _ = read_samples(session.samples_path)
        assert {row.gpu_index for row in rows if row.hostname == "node-a"} == set(range(8))
        assert (
            outcome.reason_codes
            == {
                "matching": (),
                "index_mismatch": (Reason.UNEXPECTED_DEVICE, Reason.WORKER_GPU_UUID_MISMATCH),
                "no_record": (Reason.UNEXPECTED_DEVICE,),
                "failed": (Reason.UNEXPECTED_DEVICE, Reason.WORKER_IDENTITY_INVALID),
            }[case]
        )

    @pytest.mark.parametrize("reported_gpus", [4, 8])
    def test_pool_samples_are_retained_and_extra_devices_block_publication(self, tmp_path, exporters, reported_gpus):
        exporter = exporters(_body("p", count=reported_gpus))
        session = PowerTelemetrySession(
            settings=_settings(tmp_path, sample_interval_seconds=0.2),
            expected_devices=build_pool_expected_devices({"trainer": ("node-p",)}, gpus_per_node=4),
            expected_windows=[ExpectedWindow("sa-bench", 4)],
            nodes=["node-p"],
            endpoints=_endpoints(("node-p", exporter.url)),
        )
        session.initialize()
        assert session.start_and_wait_for_readiness()
        session.record_worker_identity(WorkerIdentityProof(100.0, error="no engine workers to probe"))

        start = time.time()
        time.sleep(0.6)
        self._write_window_and_result(session, start, time.time())
        outcome = session.stop_and_finalize()
        report = validate_power_artifacts(power_dir=session.power_dir, result_root=session.power_dir.parent)

        rows, errors = read_samples(session.samples_path)
        assert not errors
        assert {row.gpu_index for row in rows} == set(range(reported_gpus))
        assert outcome.publication_valid is (reported_gpus == 4)
        assert report.ok is (reported_gpus == 4), report.failures
        assert outcome.reason_codes == (() if reported_gpus == 4 else (Reason.UNEXPECTED_DEVICE,))
        assert not any(
            "recomputed" in failure or "disk-derived reason_codes mismatch" in failure for failure in report.failures
        )

    def test_unverified_clock_sync_blocks_publication_without_failing_best_effort(self, tmp_path, exporters):
        """Identical to the covered case except the orchestrator reported an unsynced node.

        ``required`` governs the exit code only; the manifest must still say
        the coverage math rests on clocks nobody proved comparable.
        """
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(
            tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)), sample_interval_seconds=0.2, required=False
        )
        session.record_clock_sync_failures(["node-b", "node-b"])
        session.initialize()
        assert session.start_and_wait_for_readiness() is True

        start = time.time()
        time.sleep(0.6)
        end = time.time()
        self._write_window_and_result(session, start, end)

        outcome = session.stop_and_finalize(allow_window_mutation=True)
        manifest = _manifest(session)

        assert outcome.status == "complete"
        assert outcome.publication_valid is False
        assert outcome.exit_nonzero is False
        assert outcome.reason_codes == ("clock_sync_unverified",)
        assert manifest["clock_sync_failures"] == ["node-b"]
        # Coverage itself was fine; the gate is the clock, not the samples.
        assert manifest["window_validations"][0]["power_coverage_valid"] is True

        report = validate_power_artifacts(power_dir=session.power_dir, result_root=session.power_dir.parent)
        assert report.ok is False
        # The validator must *agree* with the producer that this package is unpublishable
        # (stored false, recomputed false) -- not fail only because the two disagree.
        assert "stored publication_valid is false" in report.failures, report.failures
        assert not any("recomputed True" in failure for failure in report.failures), report.failures

    def test_offline_validator_rejects_a_tampered_verdict_on_an_unverified_clock(self, tmp_path, exporters):
        """Flipping stored publication_valid to true must not make a clock-unverified package pass."""
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(
            tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)), sample_interval_seconds=0.2, required=False
        )
        session.record_clock_sync_failures(["node-b"])
        session.initialize()
        assert session.start_and_wait_for_readiness() is True
        start = time.time()
        time.sleep(0.6)
        end = time.time()
        self._write_window_and_result(session, start, end)
        session.stop_and_finalize(allow_window_mutation=True)

        tampered = json.loads(session.manifest_path.read_text())
        tampered["publication_valid"] = True
        session.manifest_path.write_text(json.dumps(tampered))

        report = validate_power_artifacts(power_dir=session.power_dir, result_root=session.power_dir.parent)
        assert report.ok is False
        assert any("publication_valid is True, recomputed False" in failure for failure in report.failures), (
            report.failures
        )

    def test_no_clock_sync_failures_is_a_noop(self, tmp_path, exporters):
        session = _session(tmp_path, _endpoints(("node-a", exporters(_body("a")).url)))
        session.record_clock_sync_failures([])
        assert session._manifest.clock_sync_failures == []
        assert session._reasons == []

    def test_digest_io_failure_is_not_reclassified_as_malformed(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)), sample_interval_seconds=0.2)
        session.initialize()
        assert session.start_and_wait_for_readiness() is True

        start = time.time()
        time.sleep(0.6)
        end = time.time()
        self._write_window_and_result(session, start, end)

        with patch("srtctl.core.power.session.sha256_file", side_effect=PermissionError("digest denied")):
            outcome = session.stop_and_finalize(allow_window_mutation=True)
        report = validate_power_artifacts(power_dir=session.power_dir, result_root=session.power_dir.parent)

        assert outcome.publication_valid is False
        assert Reason.SAMPLES_DIGEST_UNAVAILABLE in outcome.reason_codes
        assert Reason.SAMPLES_CSV_MALFORMED not in outcome.reason_codes
        assert not any("disk-derived reason_codes mismatch" in failure for failure in report.failures)
        assert not any("publication_valid is False, recomputed True" in failure for failure in report.failures)

    def test_a_stray_artifact_file_blocks_publication(self, tmp_path, exporters):
        """A valid expected window must not publish beside an unusable file."""
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)), sample_interval_seconds=0.2)
        session.initialize()
        assert session.start_and_wait_for_readiness() is True

        start = time.time()
        time.sleep(0.6)
        end = time.time()
        self._write_window_and_result(session, start, end)
        (session.windows_dir / "broken.json").write_text("{not json")

        outcome = session.stop_and_finalize(allow_window_mutation=True)
        manifest = _manifest(session)

        assert manifest["window_validations"][0]["power_coverage_valid"] is True
        assert outcome.publication_valid is False
        assert outcome.exit_nonzero is True
        assert Reason.MEASUREMENT_WINDOW_MALFORMED in outcome.reason_codes
        assert [error["path"] for error in manifest["artifact_errors"]] == [f"{WINDOWS_DIRNAME}/broken.json"]

    def test_exporter_dying_during_the_final_scrape_is_recorded(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)), sample_interval_seconds=0.2)
        session.initialize()

        popen = MagicMock(spec=subprocess.Popen)
        popen.poll.side_effect = lambda: 1 if session._stop.is_set() else None
        popen.pid = 4242
        session.add_exporter(ManagedProcess(name="telemetry_dcgm_exporter", popen=popen, node="node-a", critical=False))
        assert session.start_and_wait_for_readiness() is True

        start = time.time()
        time.sleep(0.5)
        end = time.time()
        self._write_window_and_result(session, start, end)

        outcome = session.stop_and_finalize(allow_window_mutation=True)

        assert Reason.EXPORTER_EXITED in outcome.reason_codes
        assert outcome.status == "incomplete"
        assert outcome.publication_valid is False
        assert _manifest(session)["publication_valid"] is False


class TestSessionOwnership:
    """The session must be finalizable even if startup blows up mid-flight."""

    def _harness(self, tmp_path, srun):
        class Harness(TelemetryStageMixin):
            def __init__(self):
                self.config = MagicMock()
                self.config.telemetry.enabled = True
                self.config.telemetry.storage_subdir = "power"
                self.config.telemetry.collect_interval_ms = 50
                self.config.telemetry.startup_timeout_seconds = 0.2
                self.config.telemetry.request_timeout_seconds = 0.1
                self.config.telemetry.collector_join_timeout_seconds = 1.0
                self.config.telemetry.resolved_collector_join_timeout_seconds = 1.0
                self.config.telemetry.required = True
                self.config.telemetry.dcgm_exporter = TelemetryExporterConfig(
                    container_image="dcgm-exporter", port=9401
                )
                self.config.benchmark.type = "sa-bench"
                self.config.benchmark.get_concurrency_list.return_value = [4]
                self.runtime = MagicMock()
                self.runtime.log_dir = tmp_path
                self.runtime.job_id = "12345"
                self.runtime.run_name = "recipe_12345"
                self.runtime.network_interface = "eth0"
                self.runtime.nodes.het = False
                self.runtime.srun_options = {}
                self.runtime.container_mounts = {}

            @property
            def backend_processes(self):
                return _processes()[:1]

        return Harness()

    @pytest.mark.parametrize(
        ("method", "error"),
        [("initialize", OSError), ("start_and_wait_for_readiness", RuntimeError)],
    )
    def test_a_startup_failure_still_leaves_a_stored_session(self, tmp_path, method, error):
        """A run with no manifest at all is worse than one with a failed manifest."""
        harness = self._harness(tmp_path, None)

        with (
            patch("srtctl.cli.mixins.telemetry_stage.start_srun_process", return_value=_running_exporter()),
            patch.object(PowerTelemetrySession, method, side_effect=error("startup blew up")),
            pytest.raises(error),
        ):
            harness.start_power_telemetry(ProcessRegistry(job_id="12345"))

        assert harness._power_session is not None
        exit_code = harness.finalize_power_telemetry(0)
        manifest = json.loads((tmp_path / "power" / MANIFEST_FILENAME).read_text())
        assert manifest["status"] in ("complete", "incomplete", "failed")
        assert manifest["stopped_at_unix"] is not None
        assert exit_code == 1

    def test_missing_samples_are_not_reclassified_as_malformed(self, tmp_path):
        session = _session(tmp_path, [])

        outcome = session.stop_and_finalize()
        report = validate_power_artifacts(power_dir=session.power_dir, result_root=session.power_dir.parent)

        assert Reason.SAMPLES_CSV_MISSING in outcome.reason_codes
        assert Reason.SAMPLES_CSV_MALFORMED not in outcome.reason_codes
        assert not any("disk-derived reason_codes mismatch" in failure for failure in report.failures)

    def test_exporter_launch_failure_blocks_the_benchmark(self, tmp_path):
        """Sibling of the readiness gate: a failed launch must not run the workload."""
        harness = self._harness(tmp_path, None)

        with patch(
            "srtctl.cli.mixins.telemetry_stage.start_srun_process",
            side_effect=RuntimeError("srun refused"),
        ):
            session = harness.start_power_telemetry(ProcessRegistry(job_id="12345"))

        assert harness.power_telemetry_blocks_benchmark() is True
        outcome = session.stop_and_finalize()
        assert Reason.EXPORTER_LAUNCH_FAILED in outcome.reason_codes
        assert outcome.exit_nonzero is True


class TestRequiredReadinessGate:
    """Required-mode startup failure must not burn the allocation."""

    def _orchestrator(self, tmp_path, *, required, ready):
        config = MagicMock()
        config.telemetry.enabled = True
        config.telemetry.required = required
        config.telemetry.cpu_power_exporter = None
        config.frontend.type = "dynamo"
        config.profiling.enabled = False
        config.reporting = None
        runtime = MagicMock()
        runtime.log_dir = tmp_path
        runtime.job_id = "12345"
        orchestrator = SweepOrchestrator(config=config, runtime=runtime)
        orchestrator._power_session = MagicMock()
        orchestrator._power_telemetry_ready = ready
        return orchestrator

    @pytest.mark.parametrize(
        ("required", "ready", "blocks"),
        [(True, False, True), (False, False, False), (True, True, False)],
    )
    def test_gate_truth_table(self, tmp_path, required, ready, blocks):
        orchestrator = self._orchestrator(tmp_path, required=required, ready=ready)

        assert orchestrator.power_telemetry_blocks_benchmark() is blocks

    def test_unset_readiness_fails_closed(self, tmp_path):
        """A stored session whose readiness was never recorded must block."""
        orchestrator = self._orchestrator(tmp_path, required=True, ready=False)
        del orchestrator._power_telemetry_ready

        assert orchestrator.power_telemetry_blocks_benchmark() is True

    def test_run_skips_the_benchmark_when_required_telemetry_failed(self, tmp_path):
        orchestrator = self._orchestrator(tmp_path, required=True, ready=False)

        with (
            patch.object(SweepOrchestrator, "start_tachometer", return_value=[]) as start_tachometer,
            patch.object(SweepOrchestrator, "start_power_telemetry") as start_power,
            patch.object(SweepOrchestrator, "run_benchmark") as run_benchmark,
            patch.object(SweepOrchestrator, "start_all_workers", return_value={}),
            patch.object(SweepOrchestrator, "start_frontend", return_value=[]),
            patch.object(SweepOrchestrator, "start_head_infrastructure"),
            patch.object(SweepOrchestrator, "start_services", return_value=[]),
            patch.object(SweepOrchestrator, "_print_connection_info"),
            patch.object(SweepOrchestrator, "run_postprocess"),
            patch.object(SweepOrchestrator, "finalize_power_telemetry", side_effect=lambda code, **_: code),
            patch("srtctl.cli.do_sweep.record_resource_snapshot"),
            patch("srtctl.cli.do_sweep.write_lockfile"),
            patch("srtctl.cli.do_sweep.StatusReporter"),
            patch("srtctl.cli.do_sweep.setup_signal_handlers"),
            patch("srtctl.cli.do_sweep.start_process_monitor"),
        ):
            start_power.side_effect = lambda registry: orchestrator._power_session
            orchestrator.runtime.staged_model_path = None
            orchestrator.runtime.is_hf_model = False
            exit_code = orchestrator.run()

        run_benchmark.assert_not_called()
        # Tachometer aligns with the load window (started inside
        # run_benchmark); a run whose benchmark was skipped has no window,
        # so nothing starts the capture.
        start_tachometer.assert_not_called()
        assert exit_code == 1

    def test_eval_only_run_never_starts_power_telemetry(self, tmp_path):
        """Eval-only skips the benchmark, so required telemetry must not fail the run over missing windows."""
        orchestrator = self._orchestrator(tmp_path, required=True, ready=False)
        orchestrator._power_session = None

        with (
            patch.object(SweepOrchestrator, "start_tachometer", return_value=[]) as start_tachometer,
            patch.object(SweepOrchestrator, "start_power_telemetry") as start_power,
            patch.object(SweepOrchestrator, "run_benchmark") as run_benchmark,
            patch.object(SweepOrchestrator, "_wait_for_eval_ready", return_value=True),
            patch.object(SweepOrchestrator, "_run_post_eval", return_value=0),
            patch.object(SweepOrchestrator, "start_all_workers", return_value={}),
            patch.object(SweepOrchestrator, "start_frontend", return_value=[]),
            patch.object(SweepOrchestrator, "start_head_infrastructure"),
            patch.object(SweepOrchestrator, "start_services", return_value=[]),
            patch.object(SweepOrchestrator, "_print_connection_info"),
            patch.object(SweepOrchestrator, "run_postprocess"),
            patch("srtctl.cli.do_sweep.record_resource_snapshot"),
            patch("srtctl.cli.do_sweep.write_lockfile"),
            patch("srtctl.cli.do_sweep.StatusReporter"),
            patch("srtctl.cli.do_sweep.setup_signal_handlers"),
            patch("srtctl.cli.do_sweep.start_process_monitor"),
            patch.dict("os.environ", {"EVAL_ONLY": "true"}),
        ):
            orchestrator.runtime.staged_model_path = None
            orchestrator.runtime.is_hf_model = False
            exit_code = orchestrator.run()

        start_power.assert_not_called()
        start_tachometer.assert_called_once()
        run_benchmark.assert_not_called()
        assert exit_code == 0


class TestBenchmarkChildReaping:
    """An unreaped benchmark child is fatal and must never mutate a window."""

    class _Harness(TelemetryStageMixin):
        def __init__(self, session, reaped, *, allows_window_mutation=None):
            self._power_session = session
            self.benchmark_child_reaped = reaped
            self.benchmark_child_allows_window_mutation = allows_window_mutation

    def _session_with_running_window(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)))
        session.initialize()
        session.collect_once()
        (session.windows_dir / "results_concurrency_4_gpus_8_ctx_4_gen_4.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "benchmark_type": "sa-bench",
                    "result_path": "sa-bench_isl_8192_osl_1024/results_concurrency_4_gpus_8_ctx_4_gen_4.json",
                    "concurrency": 4,
                    "benchmark_start_time_unix": time.time(),
                    "benchmark_end_time_unix": None,
                    "duration": None,
                    "clock_source": "head_node_unix_clock",
                    "status": "running",
                    "reason": None,
                }
            )
        )
        return session

    def test_unreaped_child_is_recorded_and_leaves_the_window_alone(self, tmp_path, exporters):
        session = self._session_with_running_window(tmp_path, exporters)

        exit_code = self._Harness(session, False, allows_window_mutation=False).finalize_power_telemetry(0)

        window = json.loads((session.windows_dir / "results_concurrency_4_gpus_8_ctx_4_gen_4.json").read_text())
        manifest = _manifest(session)
        assert Reason.BENCHMARK_CHILD_REAP_TIMEOUT in manifest["reason_codes"]
        assert manifest["status"] == "incomplete"
        assert manifest["publication_valid"] is False
        assert window["status"] == "running"  # a surviving child must not be overwritten
        assert exit_code == 1

    def test_reaped_child_converts_the_window_and_records_nothing(self, tmp_path, exporters):
        session = self._session_with_running_window(tmp_path, exporters)

        self._Harness(session, True, allows_window_mutation=True).finalize_power_telemetry(0)

        window = json.loads((session.windows_dir / "results_concurrency_4_gpus_8_ctx_4_gen_4.json").read_text())
        manifest = _manifest(session)
        assert window["status"] == "interrupted"
        assert Reason.BENCHMARK_CHILD_REAP_TIMEOUT not in manifest["reason_codes"]
        assert Reason.MEASUREMENT_WINDOW_INCOMPLETE in manifest["reason_codes"]
        assert manifest["publication_valid"] is False

    def test_force_killed_local_child_leaves_the_window_alone(self, tmp_path, exporters):
        session = self._session_with_running_window(tmp_path, exporters)

        self._Harness(session, True, allows_window_mutation=False).finalize_power_telemetry(0)

        window = json.loads((session.windows_dir / "results_concurrency_4_gpus_8_ctx_4_gen_4.json").read_text())
        manifest = _manifest(session)
        assert window["status"] == "running"
        assert Reason.BENCHMARK_CHILD_REAP_TIMEOUT not in manifest["reason_codes"]
        assert Reason.MEASUREMENT_WINDOW_INCOMPLETE in manifest["reason_codes"]

    def test_no_benchmark_child_is_not_a_reap_failure(self, tmp_path, exporters):
        session = self._session_with_running_window(tmp_path, exporters)

        self._Harness(session, None, allows_window_mutation=None).finalize_power_telemetry(0)

        assert Reason.BENCHMARK_CHILD_REAP_TIMEOUT not in _manifest(session)["reason_codes"]

    def test_unexpected_finalizer_error_fails_even_in_best_effort_mode(self):
        """An operational finalizer crash is not ordinary measurement invalidity."""
        session = MagicMock()
        session.stop_and_finalize.side_effect = OSError("artifact write failed")
        harness = self._Harness(session, None)
        harness.config = MagicMock()
        harness.config.telemetry.required = False

        assert harness.finalize_power_telemetry(0) == 1

    @staticmethod
    def _benchmark_harness(tmp_path):
        from srtctl.core.schema import FrontendConfig

        class Harness(BenchmarkStageMixin):
            config = MagicMock()
            runtime = MagicMock()

            def _benchmark_node(self):
                return "node-a"

            def _get_benchmark_env(self, runner):
                return {}

        harness = Harness()
        harness.config.benchmark.target_service = None
        harness.config.frontend = FrontendConfig()
        harness.runtime.log_dir = tmp_path
        harness.runtime.srun_options = {}
        harness.runtime.nodes.het_group_for.return_value = None
        runner = MagicMock()
        runner.build_command.return_value = ["bench"]
        runner.get_environment.return_value = {}
        runner.get_container_image.return_value = "img"
        runner.get_container_mounts.return_value = {}
        runner.name = "SA-Bench"
        return harness, runner

    def test_sigterm_unwind_still_reaps_the_child(self, tmp_path):
        """The signal handler raises SystemExit, so only `finally` can reap."""
        proc = MagicMock(spec=subprocess.Popen)
        proc.poll.return_value = None
        proc.wait.return_value = -15
        harness, runner = self._benchmark_harness(tmp_path)

        with (
            patch("srtctl.cli.mixins.benchmark_stage.start_srun_process", return_value=proc),
            patch("srtctl.cli.mixins.benchmark_stage.time.sleep", side_effect=SystemExit(1)),
            pytest.raises(SystemExit),
        ):
            harness._run_benchmark_script(runner, tmp_path / "benchmark.out", threading.Event())

        proc.terminate.assert_called_once()
        proc.kill.assert_not_called()
        assert harness.benchmark_child_reaped is True

    def test_stop_request_reaps_the_child_before_returning(self, tmp_path):
        proc = MagicMock(spec=subprocess.Popen)
        proc.poll.return_value = None
        proc.wait.return_value = -15
        harness, runner = self._benchmark_harness(tmp_path)
        stop_event = threading.Event()
        stop_event.set()

        with (
            patch("srtctl.cli.mixins.benchmark_stage.start_srun_process", return_value=proc),
        ):
            exit_code = harness._run_benchmark_script(runner, tmp_path / "benchmark.out", stop_event)

        assert exit_code == 1
        proc.terminate.assert_called_once()
        proc.kill.assert_not_called()
        assert harness.benchmark_child_reaped is True

    def test_unreapable_child_on_unwind_stays_false(self, tmp_path):
        proc = MagicMock(spec=subprocess.Popen)
        proc.poll.return_value = None
        proc.wait.side_effect = subprocess.TimeoutExpired(cmd="bench", timeout=1)
        harness, runner = self._benchmark_harness(tmp_path)

        with (
            patch("srtctl.cli.mixins.benchmark_stage.start_srun_process", return_value=proc),
            patch("srtctl.cli.mixins.benchmark_stage.time.sleep", side_effect=SystemExit(1)),
            pytest.raises(SystemExit),
        ):
            harness._run_benchmark_script(runner, tmp_path / "benchmark.out", threading.Event())

        assert harness.benchmark_child_reaped is False

    def test_force_killed_child_on_unwind_does_not_allow_window_mutation(self, tmp_path):
        proc = MagicMock(spec=subprocess.Popen)
        proc.poll.return_value = None
        proc.wait.side_effect = [subprocess.TimeoutExpired(cmd="bench", timeout=1), -9]
        harness, runner = self._benchmark_harness(tmp_path)

        with (
            patch("srtctl.cli.mixins.benchmark_stage.start_srun_process", return_value=proc),
            patch("srtctl.cli.mixins.benchmark_stage.time.sleep", side_effect=SystemExit(1)),
            pytest.raises(SystemExit),
        ):
            harness._run_benchmark_script(runner, tmp_path / "benchmark.out", threading.Event())

        assert harness.benchmark_child_reaped is True
        assert harness.benchmark_child_allows_window_mutation is False


class TestExporterIdentity:
    """The manifest must record the image string srun actually received."""

    @pytest.mark.parametrize(
        "image",
        [
            "docker://nvcr.io/nvidia/k8s/dcgm-exporter:3.3.5-3.4.0-ubuntu22.04",
            "dcgm-exporter",
        ],
    )
    def test_registry_uris_are_recorded_verbatim(self, tmp_path, image):
        session = _session(tmp_path, _endpoints(), exporter_image=image)
        session.initialize()
        session.stop_and_finalize()

        exporter = _manifest(session)["dcgm_exporter"]
        assert exporter["container_image_resolved"] == image
        assert exporter["container_image_sha256"] is None

    def test_a_local_squashfs_is_still_hashed(self, tmp_path):
        session = _session(tmp_path, _endpoints())
        session.initialize()
        session.stop_and_finalize()

        exporter = _manifest(session)["dcgm_exporter"]
        assert exporter["container_image_resolved"].endswith("dcgm-exporter.sqsh")
        assert len(exporter["container_image_sha256"]) == 64


class TestTerminalStatusAndExit:
    """Lifecycle precedence and the required/best-effort exit table."""

    def _finalize(self, tmp_path, reasons, *, required):
        session = _session(tmp_path, _endpoints(), required=required)
        session.initialize()
        for reason in reasons:
            session.record_reason(reason)
        return session.stop_and_finalize()

    @pytest.mark.parametrize(
        ("reasons", "required", "status"),
        [
            ([Reason.EXPORTER_STARTUP_TIMEOUT, Reason.COLLECTOR_EXCEPTION], True, "incomplete"),
            ([Reason.COLLECTOR_EXCEPTION], True, "incomplete"),
            ([Reason.COLLECTOR_EXCEPTION], False, "incomplete"),
            ([Reason.EXPORTER_STARTUP_TIMEOUT], True, "failed"),
            ([Reason.EXPORTER_LAUNCH_FAILED], True, "failed"),
            ([Reason.ENDPOINT_RESOLUTION_FAILED], True, "failed"),
            ([Reason.EXPORTER_STARTUP_TIMEOUT], False, "complete"),
            ([], False, "complete"),
        ],
    )
    def test_terminal_status_precedence(self, tmp_path, reasons, required, status):
        outcome = self._finalize(tmp_path, reasons, required=required)

        assert outcome.status == status
        # No endpoint ever answered, so nothing here can be publishable, complete or not.
        assert outcome.publication_valid is False

    @pytest.mark.parametrize(
        ("reasons", "required", "exit_nonzero"),
        [
            ([], True, True),
            ([Reason.EXPORTER_STARTUP_TIMEOUT], True, True),
            ([], False, False),
            ([Reason.EXPORTER_STARTUP_TIMEOUT], False, False),
            ([Reason.COLLECTOR_EXCEPTION], False, False),
            ([Reason.BENCHMARK_CHILD_REAP_TIMEOUT], False, True),
            ([Reason.COLLECTOR_JOIN_TIMEOUT], False, True),
            ([Reason.BENCHMARK_CHILD_REAP_TIMEOUT], True, True),
        ],
    )
    def test_exit_code_table(self, tmp_path, reasons, required, exit_nonzero):
        assert self._finalize(tmp_path, reasons, required=required).exit_nonzero is exit_nonzero


class TestShutdown:
    def test_finalize_stops_the_collector_and_closes_the_writer(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)))
        session.initialize()
        session.start_and_wait_for_readiness()

        session.stop_and_finalize()

        assert session.collector_alive is False
        assert session.writer_closed is True
        assert not [thread for thread in threading.enumerate() if thread.name.startswith("PowerCollector")]

    def test_join_timeout_cannot_block_global_cleanup(self, tmp_path, exporters):
        """A wedged collector must not stop the orchestrator reaching registry cleanup."""
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(
            tmp_path,
            _endpoints(("node-a", a.url), ("node-b", b.url)),
            collector_join_timeout_seconds=1.0,
        )
        session.initialize()
        session.collect_once()

        release = threading.Event()

        def hold_writer():
            with session._writer_lock:
                release.wait(30)

        holder = threading.Thread(target=hold_writer, daemon=True)
        holder.start()
        deadline = time.monotonic() + 5.0
        while not session._writer_lock.locked() and time.monotonic() < deadline:
            time.sleep(0.01)

        started = time.perf_counter()
        outcome = session.stop_and_finalize()
        elapsed = time.perf_counter() - started
        release.set()

        assert elapsed < 4.0
        assert outcome.status == "incomplete"
        assert Reason.COLLECTOR_JOIN_TIMEOUT in outcome.reason_codes
        assert outcome.publication_valid is False
        assert outcome.exit_nonzero is True
        assert session.artifact_mutation_disabled is False
        assert session.writer_closed is False
        manifest = _manifest(session)
        assert manifest["status"] == "incomplete"
        assert manifest["publication_valid"] is False
        assert Reason.COLLECTOR_JOIN_TIMEOUT in manifest["reason_codes"]

    def test_finalize_is_idempotent(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)))
        session.initialize()
        session.start_and_wait_for_readiness()

        first = session.stop_and_finalize()
        manifest_after_first = _manifest(session)
        second = session.stop_and_finalize()

        assert second == first
        assert _manifest(session) == manifest_after_first

    def test_interrupted_shutdown_is_incomplete_but_preserves_rows(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)))
        session.initialize()
        session.collect_once()

        outcome = session.stop_and_finalize(interrupted=True)

        assert outcome.status == "incomplete"
        assert Reason.COLLECTOR_INTERRUPTED in outcome.reason_codes
        assert len(read_samples(session.power_dir / SAMPLES_FILENAME)[0]) == 2 * GPUS_PER_NODE

    def test_final_scrape_runs_on_normal_stop(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)), sample_interval_seconds=30.0)
        session.initialize()
        session.start_and_wait_for_readiness()

        session.stop_and_finalize()

        rows, _ = read_samples(session.power_dir / SAMPLES_FILENAME)
        assert max(row.scrape_seq for row in rows) >= 1

    def test_manifest_records_disk_derived_counts(self, tmp_path, exporters):
        a = exporters(_body("a"))
        b = exporters(_body("b"))
        session = _session(tmp_path, _endpoints(("node-a", a.url), ("node-b", b.url)))
        session.initialize()
        session.collect_once()
        session.collect_once()

        session.stop_and_finalize()
        manifest = _manifest(session)

        assert manifest["sample_row_count"] == 4 * GPUS_PER_NODE
        assert manifest["scrape_count"] == 2
        assert manifest["max_scrape_duration_seconds"] > 0
        assert len(manifest["observed_devices"]) == 2 * GPUS_PER_NODE
        assert Path(manifest["dcgm_exporter"]["container_image_resolved"]).name == "dcgm-exporter.sqsh"


def _switch_collector(tmp_path, *pairs):
    return NvSwitchPowerCollector(
        settings=ScrapeSettings(
            power_dir=tmp_path / "power",
            sample_interval_seconds=0.05,
            request_timeout_seconds=0.5,
            collector_join_timeout_seconds=5.0,
            exporter_port=9402,
        ),
        nodes=[hostname for hostname, _ in pairs],
        endpoints=[ScrapeEndpoint(hostname, url) for hostname, url in pairs if url],
    )


def _switch_rows(collector):
    with open(collector.samples_path, newline="") as handle:
        header, *rows = csv.reader(handle)
    assert tuple(header) == HEADER
    return [row[2:] for row in rows]


def _switches(model, *lines):
    return f'DCGM_FI_DEV_GPU_TEMP{{gpu="0",modelName="{model}"}} 40\n' + "".join(
        f"DCGM_FI_DEV_NVSWITCH_POWER_{line}\n" for line in lines
    )


class TestNvSwitchCollector:
    def test_repeated_switch_labels_and_both_metric_spellings_are_recorded(self, tmp_path, exporters):
        # dcgm-exporter 4.4.1-4.6.0 through 4.5.3-4.8.2 labels every switch nvswitch0; H200 uses the
        # _WATTS names. A 0 W rail is left blank; an all-zero switch writes no row but keeps its repeat slot.
        b300 = exporters(
            _switches(
                "NVIDIA B300",
                'VDD{nvswitch="nvswitch0"} 289',
                'VDD{nvswitch="nvswitch0"} 295',
                'VDD{nvswitch="nvswitch0"} 0',
            )
        )
        h200 = exporters(
            _switches(
                "NVIDIA H200",
                *(f'{r}_WATTS{{nvswitch="nvswitch1"}} {w}' for r, w in (("VDD", 20), ("DVDD", 5), ("HVDD", 0))),
            )
        )
        collector = _switch_collector(tmp_path, ("node-a", b300.url), ("node-b", h200.url))

        collector.collect_once()
        collector.stop_and_finalize()

        assert _switch_rows(collector) == [
            ["0", "node-a", "nvswitch0", "NVIDIA B300", "289.0", "", ""],
            ["0", "node-a", "nvswitch0#1", "NVIDIA B300", "295.0", "", ""],
            ["0", "node-b", "nvswitch1", "NVIDIA H200", "20.0", "5.0", ""],
        ]

    def test_repeated_labels_keep_scrape_order_past_ten_switches(self):
        lines = [f'VDD{{nvswitch="nvswitch0"}} {300 + n}' for n in range(11)]
        _, switches = parse_switch_scrape(_switches("NVIDIA H100", *lines))
        assert [switches[name]["vdd_w"] for name in switches] == [300.0 + n for n in range(11)]

    def test_a_skipped_rail_drops_the_scrape_instead_of_shifting_watts_onto_another_switch(self, tmp_path, exporters):
        # node-a's rails disagree on the switch count; node-b's second scrape lost a whole switch.
        h100 = exporters(
            _switches(
                "NVIDIA H100",
                'VDD{nvswitch="nvswitch0"} 10',
                'VDD{nvswitch="nvswitch0"} 11',
                'DVDD{nvswitch="nvswitch0"} 20',
            )
        )
        b300 = exporters(_switches("NVIDIA B300", 'VDD{nvswitch="nvswitch0"} 289', 'VDD{nvswitch="nvswitch0"} 295'))
        collector = _switch_collector(tmp_path, ("node-a", h100.url), ("node-b", b300.url))

        collector.collect_once()
        b300.body = _switches("NVIDIA B300", 'VDD{nvswitch="nvswitch0"} 295')
        collector.collect_once()
        collector.stop_and_finalize()

        assert [row[:3] for row in _switch_rows(collector)] == [
            ["0", "node-b", "nvswitch0"],
            ["0", "node-b", "nvswitch0#1"],
        ]

    def test_a_missing_uniquely_labeled_switch_keeps_the_other_switches(self, tmp_path, exporters):
        # dcgm-exporter 4.8.4+ names each switch, so losing one cannot misplace the others.
        b300 = exporters(_switches("NVIDIA B300", 'VDD{nvswitch="nvswitch0"} 289', 'VDD{nvswitch="nvswitch1"} 295'))
        collector = _switch_collector(tmp_path, ("node-a", b300.url))

        collector.collect_once()
        b300.body = _switches("NVIDIA B300", 'VDD{nvswitch="nvswitch1"} 296')
        collector.collect_once()
        collector.stop_and_finalize()

        assert [row[:3] for row in _switch_rows(collector)] == [
            ["0", "node-a", "nvswitch0"],
            ["0", "node-a", "nvswitch1"],
            ["1", "node-a", "nvswitch1"],
        ]

    def test_a_cycle_that_outlives_the_join_writes_nothing_after_finalize(self, tmp_path, exporters):
        b300 = exporters(_switches("NVIDIA B300", 'VDD{nvswitch="nvswitch0"} 289'))
        collector = _switch_collector(tmp_path, ("node-a", b300.url))
        collector.collect_once()
        collector.stop_and_finalize()

        collector.collect_once()

        assert [row[0] for row in _switch_rows(collector)] == ["0"]

    def test_finalize_names_each_node_that_recorded_no_switch_rows(self, tmp_path, exporters, caplog):
        # An HTTP 500 (dcgm-exporter 4.6.0-4.8.3), a scrape without switch fields, an unparseable
        # body and an unresolved address all write no file.
        failing = exporters(_switches("NVIDIA B300", 'VDD{nvswitch="nvswitch0"} 289'), fail_requests=2)
        no_switches = exporters(_switches("NVIDIA B300"))
        garbled = exporters("DCGM_FI_DEV_NVSWITCH_POWER_VDD{nvswitch= 289\n")
        collector = _switch_collector(
            tmp_path,
            ("node-a", failing.url),
            ("node-b", no_switches.url),
            ("node-c", garbled.url),
            ("node-d", None),
        )

        collector.collect_once()
        collector.collect_once()
        with caplog.at_level(logging.INFO, logger="srtctl.core.power.nvswitch_session"):
            collector.stop_and_finalize()

        assert not collector.samples_path.exists()
        assert "node-a: 0 rows, 2 failed scrapes, 0 scrapes without switch rows" in caplog.text
        assert "node-b: 0 rows, 0 failed scrapes, 2 scrapes without switch rows" in caplog.text
        assert "node-c: 0 rows, 2 failed scrapes, 0 scrapes without switch rows" in caplog.text
        assert "node-d: no rows, its address did not resolve" in caplog.text
        # A node without switch power is a warning: the leg is on for every GPU type by default.
        assert {record.levelno for record in caplog.records} == {logging.WARNING}
        assert len(caplog.records) == 4

    def test_finalize_warns_only_for_the_nodes_without_switch_rows(self, tmp_path, exporters, caplog):
        with_switches = exporters(_switches("NVIDIA B300", 'VDD{nvswitch="nvswitch0"} 289'))
        no_switches = exporters(_switches("NVIDIA B300"))
        collector = _switch_collector(tmp_path, ("node-a", with_switches.url), ("node-b", no_switches.url))

        collector.collect_once()
        with caplog.at_level(logging.INFO, logger="srtctl.core.power.nvswitch_session"):
            collector.stop_and_finalize()

        levels = {record.getMessage().split(":")[0]: record.levelno for record in caplog.records}
        assert levels == {"NVSwitch power on node-a": logging.INFO, "NVSwitch power on node-b": logging.WARNING}
        assert "node-a: 1 rows, 0 failed scrapes, 0 scrapes without switch rows" in caplog.text
        assert "node-b: 0 rows, 0 failed scrapes, 1 scrapes without switch rows" in caplog.text

    def test_finalize_names_a_collector_that_never_started(self, tmp_path, caplog):
        # The telemetry stage skips start() when the exporter launch fails, so no address was looked up.
        collector = NvSwitchPowerCollector(
            settings=ScrapeSettings(
                power_dir=tmp_path / "power",
                sample_interval_seconds=0.05,
                request_timeout_seconds=0.5,
                collector_join_timeout_seconds=5.0,
                exporter_port=9402,
            ),
            nodes=["node-a", "node-b"],
        )

        with caplog.at_level(logging.INFO, logger="srtctl.core.power.nvswitch_session"):
            collector.stop_and_finalize()

        assert not collector.samples_path.exists()
        for node in ("node-a", "node-b"):
            assert f"NVSwitch power on {node}: no rows, collection never started" in caplog.text
        assert "did not resolve" not in caplog.text
        assert [record.levelno for record in caplog.records] == [logging.WARNING] * 2

    def test_finalize_blames_the_address_when_a_started_collector_resolved_no_node(self, tmp_path, caplog):
        # Started, but no address resolved: the endpoint list is empty, not missing.
        collector = _switch_collector(tmp_path, ("node-a", None), ("node-b", None))

        with caplog.at_level(logging.INFO, logger="srtctl.core.power.nvswitch_session"):
            collector.stop_and_finalize()

        for node in ("node-a", "node-b"):
            assert f"NVSwitch power on {node}: no rows, its address did not resolve" in caplog.text
        assert "never started" not in caplog.text
        assert [record.levelno for record in caplog.records] == [logging.WARNING] * 2

    def test_a_switch_reading_zero_keeps_its_place_among_repeated_labels(self, tmp_path, exporters):
        b300 = exporters(_switches("NVIDIA B300", 'VDD{nvswitch="nvswitch0"} 289', 'VDD{nvswitch="nvswitch0"} 295'))
        collector = _switch_collector(tmp_path, ("node-a", b300.url))

        collector.collect_once()
        b300.body = _switches("NVIDIA B300", 'VDD{nvswitch="nvswitch0"} 0', 'VDD{nvswitch="nvswitch0"} 295')
        collector.collect_once()
        collector.stop_and_finalize()

        assert [row[:3] for row in _switch_rows(collector)] == [
            ["0", "node-a", "nvswitch0"],
            ["0", "node-a", "nvswitch0#1"],
            ["1", "node-a", "nvswitch0#1"],
        ]

    def test_losing_the_host_hostengine_stops_switch_rows_but_not_gpu_power(self, tmp_path, exporters):
        # The switch exporter exits when the host hostengine drops; the GPU exporter embeds its own DCGM.
        gpu = [exporters(_body(prefix)) for prefix in "ab"]
        switch = exporters(_switches("NVIDIA B300", 'VDD{nvswitch="nvswitch0"} 289'))
        session = _session(tmp_path, _endpoints(("node-a", gpu[0].url), ("node-b", gpu[1].url)), windows=[])
        collector = _switch_collector(tmp_path, ("node-a", switch.url))
        session.initialize()

        for cycle in range(4):
            if cycle == 2:
                switch.stop()
            session.collect_once()
            collector.collect_once()
        collector.stop_and_finalize()
        outcome = session.stop_and_finalize()

        assert (outcome.status, outcome.reason_codes) == ("complete", ())
        rows, _ = read_samples(session.power_dir / SAMPLES_FILENAME)
        assert sorted({row.scrape_seq for row in rows if row.hostname == "node-a"}) == [0, 1, 2, 3]
        assert [row[0] for row in _switch_rows(collector)] == ["0", "1"]
