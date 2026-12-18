# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a command with its stdout and stderr buffered in memory (``frontend.log_buffer``).

Under ``srun --output`` a task's stdout and stderr are a pipe to slurmstepd, which
writes the log file. The Dynamo frontend writes its console log synchronously from
the threads that serve requests, so when the log file system stops accepting writes
for a while, the pipe fills and request handling stalls with it.

This wrapper decouples the two. A reader thread drains the child's output as soon
as it is written into an in-memory queue; a writer thread forwards the queue to this
process's stdout in large writes. A slow log only grows the queue; past ``--max-mb``
output is dropped and counted, never waited on. The log keeps its content and file
name and only lags the child while the file system is slow.

Usage: frontend_log_buffer.py [--max-mb N] [--stats PATH] [--drop TEXT ...] -- CMD [ARGS...]
  --max-mb  most buffered output in MiB (default 8192)
  --stats   JSON file with the counters below, rewritten every 5 seconds and at exit
  --drop    drop lines that contain TEXT (repeatable)
The exit code is the child's. SIGTERM, SIGINT, SIGHUP, SIGQUIT, SIGUSR1 and SIGUSR2
are forwarded to the child.
"""

from __future__ import annotations

import collections
import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time

DEFAULT_MAX_MB = 8192
READ_SIZE = 1 << 20
WRITE_SIZE = 4 << 20
STATS_INTERVAL_S = 5.0
SLOW_WRITE_S = 0.1
# Time left to flush the buffer once the child has exited: short after a signal, so the
# wrapper exits before srtctl's terminate timeout; longer after a crash, so its last lines land.
DRAIN_AFTER_SIGNAL_S = 12.0
DRAIN_AFTER_EXIT_S = 120.0
FORWARDED_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT, signal.SIGUSR1, signal.SIGUSR2)

USAGE = "usage: frontend_log_buffer.py [--max-mb N] [--stats PATH] [--drop TEXT ...] -- CMD [ARGS...]"


def parse_args(argv: list[str]) -> tuple[int, str | None, list[bytes], list[str]]:
    """Return ``(max_bytes, stats_path, drop_patterns, command)``."""
    if "--" not in argv:
        raise SystemExit(USAGE)
    split = argv.index("--")
    options, command = argv[:split], argv[split + 1 :]
    if not command or len(options) % 2:
        raise SystemExit(USAGE)
    max_bytes, stats_path, drop = DEFAULT_MAX_MB << 20, None, []
    for name, value in zip(options[::2], options[1::2], strict=True):
        if name == "--max-mb":
            max_bytes = int(value) << 20
        elif name == "--stats":
            stats_path = value
        elif name == "--drop":
            drop.append(value.encode())
        else:
            raise SystemExit(f"frontend_log_buffer.py: unknown option {name}\n{USAGE}")
    return max_bytes, stats_path, drop, command


class LineFilter:
    """Drop whole lines containing any pattern; a line split across reads is held until it ends."""

    def __init__(self, patterns: list[bytes], stats: dict) -> None:
        self.patterns = patterns
        self.stats = stats
        self.partial = b""

    def _keep(self, line: bytes) -> bool:
        if any(pattern in line for pattern in self.patterns):
            self.stats["filtered_lines"] += 1
            return False
        return True

    def feed(self, data: bytes) -> bytes:
        if not self.patterns:
            return data
        data = self.partial + data
        end = data.rfind(b"\n") + 1
        self.partial = data[end:]
        return b"".join(line for line in data[:end].splitlines(keepends=True) if self._keep(line))

    def flush(self) -> bytes:
        rest, self.partial = self.partial, b""
        return rest if rest and self._keep(rest) else b""


def main() -> int:
    max_bytes, stats_path, drop, command = parse_args(sys.argv[1:])
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
    assert child.stdout is not None
    source = child.stdout.fileno()

    signalled: list[int] = []

    def forward(signum, _frame):
        signalled.append(signum)
        with contextlib.suppress(ProcessLookupError):
            child.send_signal(signum)

    for signum in FORWARDED_SIGNALS:
        signal.signal(signum, forward)

    queue: collections.deque[bytes] = collections.deque()
    ready = threading.Condition()
    stats = {
        "started": time.time(),
        "in_bytes": 0,
        "out_bytes": 0,
        "backlog_bytes": 0,
        "max_backlog_bytes": 0,
        "dropped_bytes": 0,
        "dropped_chunks": 0,
        "filtered_lines": 0,
        "write_calls": 0,
        "max_write_s": 0.0,
        "slow_writes": 0,
        "eof": False,
    }
    line_filter = LineFilter(drop, stats)

    def read_loop():
        while True:
            try:
                data = os.read(source, READ_SIZE)
            except InterruptedError:
                continue
            except OSError:
                data = b""
            with ready:
                if not data:
                    stats["eof"] = True
                    ready.notify()
                    return
                stats["in_bytes"] += len(data)
                if stats["backlog_bytes"] + len(data) > max_bytes:
                    stats["dropped_bytes"] += len(data)
                    stats["dropped_chunks"] += 1
                    continue
                queue.append(data)
                stats["backlog_bytes"] += len(data)
                stats["max_backlog_bytes"] = max(stats["max_backlog_bytes"], stats["backlog_bytes"])
                ready.notify()

    def write_out(data: bytes):
        view = memoryview(data)
        while view:
            start = time.monotonic()
            try:
                written = os.write(1, view[:WRITE_SIZE])
            except InterruptedError:
                continue
            except BrokenPipeError:
                return
            elapsed = time.monotonic() - start
            stats["write_calls"] += 1
            stats["max_write_s"] = max(stats["max_write_s"], elapsed)
            if elapsed > SLOW_WRITE_S:
                stats["slow_writes"] += 1
            stats["out_bytes"] += written
            view = view[written:]

    def write_loop():
        while True:
            with ready:
                while not queue and not stats["eof"]:
                    ready.wait(1.0)
                if not queue:
                    break
                parts, size = [], 0
                while queue and size < WRITE_SIZE:
                    parts.append(queue.popleft())
                    size += len(parts[-1])
                stats["backlog_bytes"] -= size
            data = line_filter.feed(b"".join(parts))
            if data:
                write_out(data)
        write_out(line_filter.flush())

    def write_stats(**extra):
        if stats_path is None:
            return
        try:
            temporary = f"{stats_path}.tmp"
            with open(temporary, "w") as handle:
                json.dump({**stats, "updated": time.time(), **extra}, handle)
            os.replace(temporary, stats_path)
        except OSError:
            pass

    finished = threading.Event()

    def stats_loop():
        while not finished.wait(STATS_INTERVAL_S):
            write_stats()

    threading.Thread(target=read_loop, daemon=True).start()
    writer = threading.Thread(target=write_loop, daemon=True)
    writer.start()
    threading.Thread(target=stats_loop, daemon=True).start()

    returncode = child.wait()
    writer.join(timeout=DRAIN_AFTER_SIGNAL_S if signalled else DRAIN_AFTER_EXIT_S)
    finished.set()
    write_stats(returncode=returncode)
    # A child killed by signal N reports -N; exit like a shell would.
    return returncode if returncode >= 0 else 128 - returncode


if __name__ == "__main__":
    sys.exit(main())
