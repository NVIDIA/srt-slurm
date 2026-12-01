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
    # Only the explicit list's own problem is reported: CPUs 0-1 were not asked for.
    cpus, warnings = keepawake.plan_cpus({0, 1, 2, 3}, {0, 1, 2, 3}, {2, 3, 4, 5}, set())
    assert cpus == [2, 3]
    assert len(warnings) == 1
    assert "2 requested CPUs are outside" in warnings[0]


def test_plan_explicit_subset_is_not_reported_as_uncovered():
    # --cpus 0-1 on an eight-CPU node covers what was asked for; the --whole advice would be wrong here.
    cpus, warnings = keepawake.plan_cpus(set(range(8)), set(range(8)), {0, 1}, set())
    assert cpus == [0, 1]
    assert warnings == []


# Runs the script with SYS_CPU pointed at a fake sysfs tree, so the run does not depend on the host's idle states.
_RUN_WITH_SYSFS = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("cpu_keepawake", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.SYS_CPU = sys.argv[2]
sys.exit(module.main(sys.argv[3:]))
"""


def _fake_sysfs(root: Path, cpus: set[int], with_states: bool) -> Path:
    """A /sys/devices/system/cpu tree with ``cpus`` online and, if asked, a shallow and a deep idle state each."""
    root.mkdir()
    (root / "online").write_text(",".join(map(str, sorted(cpus))) + "\n")
    for cpu in cpus if with_states else ():
        for i, (name, latency, residency) in enumerate([("shallow", 1, 2), ("deep", 500, 20000)]):
            state = root / f"cpu{cpu}" / "cpuidle" / f"state{i}"
            state.mkdir(parents=True)
            for key, value in {"name": name, "latency": latency, "residency": residency, "usage": 0}.items():
                (state / key).write_text(f"{value}\n")
    return root


def _children_of(pid: int) -> set[int]:
    """PIDs whose parent is ``pid``, from /proc/<n>/stat."""
    found = set()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        # "pid (comm) state ppid ...": comm may hold spaces and parentheses, so split after the last ")".
        if int(stat.rsplit(")", 1)[1].split()[1]) == pid:
            found.add(int(entry.name))
    return found


def _exists(pid: int) -> bool:
    """Whether ``pid`` is still a process, zombies included."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="needs Linux CPU affinity")
@pytest.mark.parametrize("with_states", [True, False], ids=["idle-states", "no-idle-states"])
def test_runs_until_sigterm_and_reaps_its_children(tmp_path, with_states):
    allowed = os.sched_getaffinity(0)
    sysfs = _fake_sysfs(tmp_path / "cpu", allowed, with_states)
    expected = len(allowed) if with_states else 0
    # A long period: a waker the parent failed to stop would still be asleep when the parent has exited.
    proc = subprocess.Popen(
        [sys.executable, "-c", _RUN_WITH_SYSFS, str(SCRIPT), str(sysfs), "--period-ms", "1000", "--report-s", "0"],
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
        # The line the example's readiness pattern ('waking \d+ CPUs') waits for, logged after the last fork.
        assert any(f"waking {expected} CPUs" in line for line in lines), lines
        if with_states:
            assert any("CPUs every 1000 ms" in line for line in lines), lines
        children = _children_of(proc.pid)
        assert len(children) == expected, (children, lines)
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=30)
        # Checked as soon as the parent is gone, before reading the rest of its output (a waker left behind
        # keeps the pipe open): it must have stopped and reaped every waker, so none is running or a zombie.
        left = [pid for pid in children if _exists(pid)]
        out = proc.stdout.read()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 0
    assert "stopped" in out
    assert left == []
