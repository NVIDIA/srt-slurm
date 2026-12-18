# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``runtime_scripts/frontend_log_buffer.py``: the ``frontend.log_buffer`` wrapper.

The end-to-end tests run the wrapper as a subprocess whose stdout is a pipe the test
leaves unread, standing in for a log file system that stops accepting writes.
"""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from srtctl.runtime_scripts import frontend_log_buffer as log_buffer

SCRIPT = Path(log_buffer.__file__)


def _wrap(tmp_path: Path, child: str, *options: str) -> tuple[subprocess.Popen[bytes], Path]:
    stats = tmp_path / "stats.json"
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPT), "--stats", str(stats), *options, "--", sys.executable, "-c", child],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return proc, stats


def _wait_for(path: Path, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} did not appear within {timeout}s"
        time.sleep(0.05)


def test_parse_args() -> None:
    argv = ["--max-mb", "16", "--stats", "/logs/s.json", "--drop", "a b", "--drop", "c", "--", "cmd", "--x"]
    assert log_buffer.parse_args(argv) == (16 << 20, "/logs/s.json", [b"a b", b"c"], ["cmd", "--x"])
    assert log_buffer.parse_args(["--", "cmd"]) == (8192 << 20, None, [], ["cmd"])


@pytest.mark.parametrize("argv", [["cmd"], ["--"], ["--max-mb", "--", "cmd"], ["--bogus", "1", "--", "cmd"]])
def test_parse_args_rejects_bad_usage(argv: list[str]) -> None:
    with pytest.raises(SystemExit, match="usage: frontend_log_buffer.py"):
        log_buffer.parse_args(argv)


def test_line_filter_drops_whole_lines_across_reads() -> None:
    stats = {"filtered_lines": 0}
    line_filter = log_buffer.LineFilter([b"route request completed"], stats)
    out = line_filter.feed(b"keep 1\nINFO route req")
    out += line_filter.feed(b"uest completed id=1\nkeep 2\npartial")
    out += line_filter.flush()
    assert out == b"keep 1\nkeep 2\npartial"
    assert stats["filtered_lines"] == 1


def test_line_filter_without_patterns_passes_data_through() -> None:
    line_filter = log_buffer.LineFilter([], {"filtered_lines": 0})
    assert line_filter.feed(b"no newline") == b"no newline"
    assert line_filter.flush() == b""


def test_drops_matching_lines_and_keeps_the_exit_code(tmp_path: Path) -> None:
    child = (
        "import sys\n"
        "for i in range(1000):\n"
        "    print(f'line {i}')\n"
        "    print(f'route request completed {i}')\n"
        "sys.stdout.flush()\n"
        "print('to stderr', file=sys.stderr)\n"
        "sys.exit(3)\n"
    )
    proc, stats_path = _wrap(tmp_path, child, "--drop", "route request completed")
    out, _ = proc.communicate(timeout=60)

    assert proc.returncode == 3
    lines = out.decode().splitlines()
    assert lines[:1000] == [f"line {i}" for i in range(1000)]
    assert "to stderr" in lines
    assert not [line for line in lines if "route request completed" in line]
    stats = json.loads(stats_path.read_text())
    assert stats["returncode"] == 3
    assert stats["filtered_lines"] == 1000
    assert stats["eof"] is True
    assert stats["dropped_bytes"] == 0


def test_child_never_waits_on_a_stalled_log(tmp_path: Path) -> None:
    """The child writes far more than a pipe holds and finishes while nobody reads the log."""
    done = tmp_path / "child-done"
    child = f"import sys\nfor i in range(64):\n    sys.stdout.write(f'{{i:04d}}' + 'x' * 65531 + '\\n')\nsys.stdout.flush()\nopen({str(done)!r}, 'w').close()\n"
    proc, stats_path = _wrap(tmp_path, child)
    _wait_for(done)  # 4 MiB written with the wrapper's stdout unread

    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 0
    assert [line[:4] for line in out.split(b"\n")[:-1]] == [f"{i:04d}".encode() for i in range(64)]
    stats = json.loads(stats_path.read_text())
    assert stats["max_backlog_bytes"] > 0
    assert stats["out_bytes"] == stats["in_bytes"] == len(out)


def test_output_past_the_cap_is_dropped_not_waited_on(tmp_path: Path) -> None:
    done = tmp_path / "child-done"
    child = f"import os\nfor _ in range(64):\n    os.write(1, b'x' * 65536)\nopen({str(done)!r}, 'w').close()\n"
    proc, stats_path = _wrap(tmp_path, child, "--max-mb", "1")
    _wait_for(done)

    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 0
    stats = json.loads(stats_path.read_text())
    assert stats["in_bytes"] == 64 * 65536
    assert stats["dropped_bytes"] > 0
    assert len(out) == stats["out_bytes"] == stats["in_bytes"] - stats["dropped_bytes"]


def test_forwards_sigterm_to_the_child(tmp_path: Path) -> None:
    ready = tmp_path / "child-ready"
    child = (
        "import signal, sys, time\n"
        "def stop(*_):\n"
        "    print('stopping', flush=True)\n"
        "    sys.exit(7)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        f"open({str(ready)!r}, 'w').close()\n"
        "time.sleep(60)\n"
    )
    proc, stats_path = _wrap(tmp_path, child)
    _wait_for(ready)
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=30)

    assert proc.returncode == 7
    assert out == b"stopping\n"
    assert json.loads(stats_path.read_text())["returncode"] == 7


def test_child_killed_by_a_signal_exits_like_a_shell(tmp_path: Path) -> None:
    child = "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n"
    proc, stats_path = _wrap(tmp_path, child)
    proc.communicate(timeout=30)

    assert proc.returncode == 128 + signal.SIGKILL
    assert json.loads(stats_path.read_text())["returncode"] == -signal.SIGKILL
