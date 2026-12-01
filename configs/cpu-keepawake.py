#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep a node's CPUs out of deep idle states, without root.

A thread that blocks on GPU work (a blocking-sync CUDA event, a socket recv, a futex) is woken through an
interrupt or another thread, and every hop lands on an idle CPU. A CPU in a deep idle state (for example a
power-gated state with an exit latency of hundreds of microseconds) delays that hop; with data parallelism
every rank then waits for the late one.

With root, configure the node instead (``cpupower idle-set -D <latency_us>``; see docs/cpu-idle.md). Without
root, this script makes the cpuidle governor stay out of deep states: it runs one SCHED_IDLE process per CPU
that wakes every ``--period-ms`` milliseconds, so no CPU expects an idle period as long as a deep state's
target residency. SCHED_IDLE yields to every normal thread, and a wake-up costs a few microseconds.

It runs until it receives SIGTERM or SIGINT. Every ``--report-s`` seconds it logs how often each idle state
was entered on the CPUs it covers (``/sys/devices/system/cpu/cpu*/cpuidle``), so the log shows whether the
deep states stopped being used. Standard library only.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import signal
import sys
import time

SYS_CPU = "/sys/devices/system/cpu"
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT)
_stop = False


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} cpu-keepawake: {msg}", flush=True)


def parse_cpus(text: str) -> set[int]:
    """CPU list syntax ("0-3,8,10-11") to a set; an empty string is an empty set."""
    cpus: set[int] = set()
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        first, last = int(lo), int(hi or lo)
        if last < first:
            raise ValueError(f"bad CPU range {part!r}")
        cpus.update(range(first, last + 1))
    return cpus


def plan_cpus(
    allowed: set[int], online: set[int], requested: set[int] | None, excluded: set[int]
) -> tuple[list[int], list[str]]:
    """The CPUs to cover and the warnings to log.

    ``requested`` None means every CPU this process may use. CPUs outside the process's affinity cannot be
    covered (a Slurm step confined to part of the node, for example) and are reported. An explicit
    ``requested`` list is taken as the intended coverage, so the rest of the online CPUs are not reported.
    """
    want = (set(allowed) if requested is None else set(requested)) - excluded
    blocked = sorted(want - allowed)
    cpus = sorted(want & allowed)
    warnings = []
    if blocked:
        warnings.append(f"{len(blocked)} requested CPUs are outside this process's affinity and stay uncovered")
    uncovered = len(online - set(cpus) - excluded)
    if requested is None and uncovered:
        warnings.append(
            f"covering {len(cpus)} of {len(online)} online CPUs ({uncovered} uncovered besides --exclude-cpus); "
            "run it with every CPU of the node, e.g. as a srt-slurm service with srun_options: {whole: ''}"
        )
    return cpus, warnings


def read_text(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def idle_states(cpu: int) -> list[tuple[str, str, str]]:
    """(name, exit latency us, target residency us) of each cpuidle state of ``cpu``."""
    states = []
    i = 0
    while True:
        base = f"{SYS_CPU}/cpu{cpu}/cpuidle/state{i}"
        name = read_text(f"{base}/name")
        if name is None:
            return states
        states.append((name, read_text(f"{base}/latency") or "?", read_text(f"{base}/residency") or "?"))
        i += 1


def idle_entries(cpus: list[int], n_states: int) -> list[int]:
    """Entries into each idle state, summed over ``cpus`` (cumulative counters)."""
    total = [0] * n_states
    for cpu in cpus:
        for i in range(n_states):
            value = read_text(f"{SYS_CPU}/cpu{cpu}/cpuidle/state{i}/usage")
            if value and value.isdigit():
                total[i] += int(value)
    return total


def keep_awake(cpu: int, period_s: float, parent: int) -> None:
    """Child process: wake on ``cpu`` every ``period_s`` until the parent is gone or a signal ends it.

    The parent forks with the stop signals blocked; a stop signal sent before the handlers are reset here
    stays pending and ends the child when they are unblocked.
    """
    for sig in STOP_SIGNALS:
        signal.signal(sig, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS)
    os.sched_setaffinity(0, {cpu})
    try:
        os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    except (OSError, AttributeError):
        os.nice(19)
    next_wake = time.monotonic()
    while os.getppid() == parent:
        next_wake += period_s
        delay = next_wake - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            next_wake = time.monotonic()


def _on_signal(*_: object) -> None:
    global _stop
    _stop = True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--period-ms", type=float, default=4.0, help="wake-up period per CPU (default 4)")
    ap.add_argument("--cpus", default=None, help="CPU list to cover (default: every CPU this process may use)")
    ap.add_argument("--exclude-cpus", default="", help="CPU list to leave alone")
    ap.add_argument("--report-s", type=float, default=60.0, help="seconds between idle-state reports (0: off)")
    args = ap.parse_args(argv)
    if args.period_ms <= 0:
        ap.error("--period-ms must be positive")

    allowed = os.sched_getaffinity(0)
    online = parse_cpus(read_text(f"{SYS_CPU}/online") or "") or set(allowed)
    requested = parse_cpus(args.cpus) if args.cpus else None
    cpus, warnings = plan_cpus(allowed, online, requested, parse_cpus(args.exclude_cpus))
    for w in warnings:
        log(f"WARNING: {w}")
    if not cpus:
        log("no CPU to cover; exiting")
        return 1
    states = idle_states(cpus[0])
    if states:
        described = ", ".join(f"{n} (exit {lat} us, residency {res} us)" for n, lat, res in states)
        log(f"idle states of CPU {cpus[0]}: {described}")
    else:
        log("no cpuidle states exposed; nothing to keep out of")

    for sig in STOP_SIGNALS:
        signal.signal(sig, _on_signal)
    parent = os.getpid()
    period_s = args.period_ms / 1000.0
    children = []
    # Fork with the stop signals blocked: a child inherits the mask and leaves it only after resetting
    # the handlers, and a signal sent to the parent meanwhile is handled once the loop is done.
    old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
    try:
        for cpu in cpus if states else []:
            pid = os.fork()
            if pid == 0:
                try:
                    keep_awake(cpu, period_s, parent)
                finally:
                    os._exit(0)
            children.append(pid)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
    if children:
        log(f"waking {len(children)} CPUs every {args.period_ms:g} ms at SCHED_IDLE")
    else:
        # Still logged so the service's readiness gate passes; it then idles until it is stopped.
        log("waking 0 CPUs: no idle state to keep them out of; waiting to be stopped")

    last_t, last = time.monotonic(), idle_entries(cpus, len(states))
    next_report = last_t + args.report_s if args.report_s > 0 and states else float("inf")
    while not _stop:
        time.sleep(min(1.0, max(0.0, next_report - time.monotonic())))
        now = time.monotonic()
        if now >= next_report:
            cur = idle_entries(cpus, len(states))
            rates = ", ".join(f"{states[i][0]} {(cur[i] - last[i]) / (now - last_t):.0f}/s" for i in range(len(states)))
            log(f"idle-state entries over {len(cpus)} CPUs: {rates}")
            last_t, last = now, cur
            next_report = now + args.report_s
    for pid in children:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGTERM)
    for pid in children:
        with contextlib.suppress(OSError):
            os.waitpid(pid, 0)
    log("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
