# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for configs/cpu-keepawake.py, the no-root deep-idle avoidance service."""

import importlib.util
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "configs" / "cpu-keepawake.py"
_spec = importlib.util.spec_from_file_location("cpu_keepawake", SCRIPT)
assert _spec is not None and _spec.loader is not None
keepawake = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(keepawake)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", set()),
        ("0", {0}),
        ("0-3", {0, 1, 2, 3}),
        ("0-1,4,6-7", {0, 1, 4, 6, 7}),
        (" 2 , 5-6 ", {2, 5, 6}),
        ("0-3,", {0, 1, 2, 3}),
    ],
)
def test_parse_cpus(text, expected):
    assert keepawake.parse_cpus(text) == expected


@pytest.mark.parametrize("text", ["3-1", "a", "1-b"])
def test_parse_cpus_rejects_bad_lists(text):
    with pytest.raises(ValueError):
        keepawake.parse_cpus(text)


def test_plan_covers_every_allowed_cpu_without_warning():
    cpus, warnings = keepawake.plan_cpus(set(range(8)), set(range(8)), None, set())
    assert cpus == list(range(8))
    assert warnings == []


def test_plan_warns_when_the_step_is_confined():
    # A step confined to two CPUs of an eight-CPU node: it covers those two and says so.
    cpus, warnings = keepawake.plan_cpus({0, 1}, set(range(8)), None, set())
    assert cpus == [0, 1]
    assert len(warnings) == 1
    assert "covering 2 of 8 online CPUs" in warnings[0]
    assert "whole" in warnings[0]


def test_plan_excluded_cpus_are_not_counted_as_uncovered():
    cpus, warnings = keepawake.plan_cpus(set(range(8)), set(range(8)), None, {6, 7})
    assert cpus == list(range(6))
    assert warnings == []


def test_plan_requested_cpus_outside_affinity_are_reported():
    cpus, warnings = keepawake.plan_cpus({0, 1, 2, 3}, {0, 1, 2, 3}, {2, 3, 4, 5}, set())
    assert cpus == [2, 3]
    assert any("2 requested CPUs are outside" in w for w in warnings)


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="needs Linux CPU affinity")
def test_runs_until_sigterm_and_reaps_its_children():
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPT), "--period-ms", "2", "--report-s", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        assert proc.stdout is not None
        deadline = time.monotonic() + 30
        lines = []
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            lines.append(line)
            if "waking" in line:
                break
        assert any("waking" in line and "CPUs every 2 ms" in line for line in lines), lines
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 0
    assert "stopped" in out
