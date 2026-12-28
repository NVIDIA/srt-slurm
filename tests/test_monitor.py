# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests that srtctl monitor data-gathering is read-only."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

from srtctl.cli.monitor import _gather_all, _gather_job_info


def _make_job(outputs: Path, job_id: str) -> None:
    logs = outputs / job_id / "logs"
    logs.mkdir(parents=True)
    (logs / f"sweep_{job_id}.log").write_text("2026-04-27 10:35:18 [ERROR] Benchmark failed with exit code 1\n")


def test_gather_job_info_does_not_write_files(tmp_path: Path):
    _make_job(tmp_path, "99")
    before = {p: p.stat().st_mtime for p in tmp_path.rglob("*")}
    _gather_job_info("99", tmp_path, sq=None)
    after = {p: p.stat().st_mtime for p in tmp_path.rglob("*")}
    assert before == after


def test_gather_all_never_calls_subprocess(tmp_path: Path):
    _make_job(tmp_path, "99")
    with patch("srtctl.cli.monitor._squeue_jobs", return_value={}), patch("subprocess.run") as mock_run:
        _gather_all(tmp_path, include_all=True, seen_job_ids={"99"})
    mock_run.assert_not_called()


def test_gather_all_accepts_array_and_het_job_ids(tmp_path: Path):
    """squeue lists every job of the user, so one job array must not break the dashboard."""
    squeue = "\n".join(
        f"{job_id}|job|PENDING|0:00||batch" for job_id in ("100", "101_3", "102_[4-9%2]", "103+1", "104")
    )
    with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout=squeue)):
        jobs = _gather_all(tmp_path, include_all=False, seen_job_ids=set())

    assert [job["job_id"] for job in jobs] == ["104", "103+1", "102_[4-9%2]", "101_3", "100"]


def test_gather_job_info_shows_effective_cpu_allocation_warning(tmp_path: Path):
    _make_job(tmp_path, "31315")
    (tmp_path / "31315" / "31315.json").write_text(
        json.dumps(
            {
                "resources": {
                    "gpu_type": "b300",
                    "gpus_per_node": 8,
                    "agg_nodes": 1,
                    "cpu_allocation": {"allocated_total": 256, "effective_for_check": 2},
                    "cpu_check": {"status": "warning", "minimum_cpu_count": 4},
                }
            }
        )
    )

    info = _gather_job_info("31315", tmp_path, sq=None)

    assert info["cpu_info"] == "CPU 2 eff/256 alloc  ⚠ min 4"
