# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Discovery of aiperf artifacts written without a ``conc_<N>`` directory.

A ``benchmark.type: custom`` recipe that runs AIPerf through the AgentX harness
with ``--output-artifact-dir /logs/agentic/aiperf_results`` collects power but
gets no ``power_energy_report.json``: discovery only accepts
``conc_*/aiperf_artifacts/profile_export.jsonl``. The concurrency is recorded in
the aggregate export's ``input_config.phases``; these tests read it from there.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from srtctl.analysis.power_energy_report import PowerReportError, build_reports, discover_run

AIPERF_LOG = (
    "17:59:31.680 NOTICE   Phase profiling (profiling) started (runner.py:593)\n"
    "19:00:01.681 NOTICE   Phase profiling (profiling) complete (runner.py:1162)\n"
)


def _phases(concurrency: int | None) -> list[dict]:
    profiling: dict = {"name": "profiling", "kind": "profiling", "type": "concurrency"}
    if concurrency is not None:
        profiling["concurrency"] = concurrency
    warmup = {"name": "warmup", "kind": "warmup", "type": "concurrency", "exclude_from_results": True, "concurrency": 1}
    return [warmup, profiling]


def _write_aiperf_run(artifact_dir: Path, *, phases: list[dict] | None, start_s: float = 10.0) -> Path:
    """The two files aiperf writes per run, shaped like a real agentx-harness export."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    jsonl = artifact_dir / "profile_export.jsonl"
    rows = [
        {"metadata": {"benchmark_phase": "warmup", "request_start_ns": 1, "request_end_ns": 2}},
        {
            "metadata": {
                "benchmark_phase": "profiling",
                "request_start_ns": int(start_s * 1e9),
                "request_end_ns": int((start_s + 10.0) * 1e9),
            }
        },
    ]
    jsonl.write_text("".join(json.dumps(row) + "\n" for row in rows))
    aggregate: dict = {"total_osl": {"avg": 5.0}, "total_isl": {"avg": 2.0}}
    if phases is not None:
        aggregate["input_config"] = {"phases": phases}
    (artifact_dir / "profile_export_aiperf.json").write_text(json.dumps(aggregate))
    # aiperf also writes per-phase aggregates; they have no profile_export.jsonl beside them.
    (artifact_dir / "phases" / "profiling").mkdir(parents=True)
    (artifact_dir / "phases" / "profiling" / "profile_export_aiperf.json").write_text(json.dumps(aggregate))
    return jsonl


def _log_dir(tmp_path: Path) -> Path:
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "benchmark.out").write_text(AIPERF_LOG)
    path = log_dir / "power" / "cpu" / "samples.csv"
    path.parent.mkdir(parents=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "schema_version",
                "timestamp_unix",
                "hostname",
                "source",
                "sensor",
                "socket_id",
                "power_w",
                "total_power_w",
            ]
        )
        for t, w in ((9.0, 40.0), (15.0, 44.0), (21.0, 42.0), (31.0, 42.0), (41.0, 40.0)):
            writer.writerow([2, t, "node-a", "acpi", "CPU0:cpuPowerUsageW", 0, w, w])
    return log_dir


def test_agentx_custom_output_dir_is_discovered_with_concurrency_from_export(tmp_path: Path) -> None:
    """Frank's layout: /logs/agentic/aiperf_results/, no conc_<N> anywhere."""
    log_dir = _log_dir(tmp_path)
    jsonl = _write_aiperf_run(log_dir / "agentic" / "aiperf_results", phases=_phases(56))

    paths = discover_run(log_dir)
    reports = build_reports(log_dir)

    assert paths.concurrency_sources == ((56, jsonl),)
    assert [r.window.concurrency for r in reports] == [56]
    assert reports[0].window.start_unix == pytest.approx(10.0)
    assert reports[0].window.end_unix == pytest.approx(20.0)
    assert reports[0].cpu_total_joules > 0.0


def test_agentx_launcher_default_layout_is_discovered(tmp_path: Path) -> None:
    """benchmarks/agentx.sh defaults (RESULT_DIR=/logs/agentic, IS_MULTINODE=false) give agentic/aiperf_artifacts/."""
    log_dir = _log_dir(tmp_path)
    jsonl = _write_aiperf_run(log_dir / "agentic" / "aiperf_artifacts", phases=_phases(8))

    assert discover_run(log_dir).concurrency_sources == ((8, jsonl),)


def test_aiperf_native_sweep_layout_is_discovered_per_concurrency(tmp_path: Path) -> None:
    """``aiperf profile --concurrency 2,4`` writes concurrency_<N>/, each export naming its own point."""
    log_dir = _log_dir(tmp_path)
    c2 = _write_aiperf_run(log_dir / "out" / "concurrency_2", phases=_phases(2), start_s=10.0)
    c4 = _write_aiperf_run(log_dir / "out" / "concurrency_4", phases=_phases(4), start_s=25.0)

    assert discover_run(log_dir).concurrency_sources == ((2, c2), (4, c4))


def test_export_without_concurrency_fails_with_a_clear_message(tmp_path: Path) -> None:
    log_dir = _log_dir(tmp_path)
    _write_aiperf_run(log_dir / "agentic" / "aiperf_results", phases=_phases(None))

    with pytest.raises(PowerReportError, match=r"profile_export_aiperf\.json.*concurrency"):
        discover_run(log_dir)


def test_two_exports_for_the_same_concurrency_fail_instead_of_picking_one(tmp_path: Path) -> None:
    log_dir = _log_dir(tmp_path)
    _write_aiperf_run(log_dir / "agentic" / "aiperf_results", phases=_phases(56))
    _write_aiperf_run(log_dir / "agentic" / "rerun", phases=_phases(56))

    with pytest.raises(PowerReportError, match=r"concurrency 56"):
        discover_run(log_dir)


def test_conc_dir_layout_is_unchanged_and_wins_over_other_exports(tmp_path: Path) -> None:
    """Existing layout keeps its exact sources, even with an unrelated export elsewhere in the tree."""
    log_dir = _log_dir(tmp_path)
    jsonl = _write_aiperf_run(log_dir / "agentic" / "conc_4" / "aiperf_artifacts", phases=_phases(4))
    _write_aiperf_run(log_dir / "al_gate" / "aiperf_artifacts", phases=_phases(16))

    assert discover_run(log_dir).concurrency_sources == ((4, jsonl),)
