# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``mooncake-store`` ``options.egm``: the per-socket EGM launcher, the kind, and the launch.

The launcher runs against a fake ``/sys/devices/system/node`` tree, a ``numactl`` that
drops its options, and a fake ``mooncake.store`` that records every ``setup`` and
``close`` and fails, hangs or dies on request, so lend sizing, the 80% retry, readiness,
and supervision run without a GPU. The supervisor mostly runs in-process on a thread, with
a test-owned event standing in for SIGTERM; its stores are real child processes. One test
runs the whole launcher as a subprocess and stops it with a real SIGTERM.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from marshmallow import ValidationError

from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.core.runtime import Nodes, RuntimeContext
from srtctl.core.schema import SrtConfig
from srtctl.mock import MockOptions, run_mock_sweep
from srtctl.runtime_scripts import mooncake_egm_store as egm
from srtctl.services import ServiceLaunchContext, get_service_kind
from srtctl.services.normalize import expand_services

SCRIPT = Path(egm.__file__).resolve()
GIB_KIB = 1 << 20

# --- fake node --------------------------------------------------------------------------


def _node_tree(root: Path, nodes: dict[int, dict[str, int]], cpuless: tuple[int, ...] = ()) -> Path:
    """``nodes``: node id -> meminfo fields in GiB. ``cpuless`` nodes get an empty cpulist (GPU memory)."""
    for node, fields in nodes.items():
        path = root / f"node{node}"
        path.mkdir(parents=True)
        lines = [f"Node {node} {key}:{value * GIB_KIB:>16} kB" for key, value in fields.items()]
        lines.append(f"Node {node} HugePages_Total:     0")
        (path / "meminfo").write_text("\n".join(lines) + "\n")
        (path / "cpulist").write_text("\n" if node in cpuless else f"{node * 72}-{node * 72 + 71}\n")
    return root


FAKE_MOONCAKE = '''
import json, os, threading, time

_SETUPS = [0]


class MooncakeDistributedStore:
    def setup(self, config):
        """Setup the store with a configuration dictionary. Supported keys: enable_egm_store_pool, egm_numa_nodes."""
        self.socket = config["egm_numa_nodes"]
        _SETUPS[0] += 1
        with open(os.environ["FAKE_MOONCAKE_LOG"], "a") as log:
            log.write(json.dumps({"event": "setup", "config": config}) + "\\n")
        fail = os.environ.get("FAKE_MOONCAKE_FAIL_" + self.socket)
        if fail == "always" or (fail == "once" and _SETUPS[0] == 1):
            return -1
        hang = os.environ.get("FAKE_MOONCAKE_HANG_" + self.socket)
        if hang:
            time.sleep(float(hang))
        die = os.environ.get("FAKE_MOONCAKE_DIE_" + self.socket)
        if die:
            threading.Timer(float(die), os._exit, args=(3,)).start()
        return 0

    def close(self):
        with open(os.environ["FAKE_MOONCAKE_LOG"], "a") as log:
            log.write(json.dumps({"event": "close", "socket": self.socket}) + "\\n")
'''

FAKE_NUMACTL = """#!/bin/sh
echo "$*" >> "$FAKE_NUMACTL_LOG"
while [ $# -gt 0 ]; do case "$1" in --*) shift ;; *) break ;; esac; done
exec "$@"
"""


class FakeNode:
    """A node for the launcher: sysfs tree, numactl, mooncake, and the env srtctl sets."""

    def __init__(self, tmp_path: Path, nodes: dict[int, dict[str, int]], cpuless: tuple[int, ...] = ()) -> None:
        self.root = _node_tree(tmp_path / "sys", nodes, cpuless)
        self.bin = tmp_path / "bin"
        self.bin.mkdir()
        numactl = self.bin / "numactl"
        numactl.write_text(FAKE_NUMACTL)
        numactl.chmod(0o755)
        package = tmp_path / "py" / "mooncake"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / "store.py").write_text(FAKE_MOONCAKE)
        self.mooncake_log = tmp_path / "mooncake.jsonl"
        self.numactl_log = tmp_path / "numactl.log"
        self.overrides = {
            "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": str(tmp_path / "py"),
            "FAKE_MOONCAKE_LOG": str(self.mooncake_log),
            "FAKE_NUMACTL_LOG": str(self.numactl_log),
            "MOONCAKE_MASTER": "10.0.0.10:8700",
            "MOONCAKE_LOCAL_HOSTNAME": "10.0.0.12",
            "MOONCAKE_TE_META_DATA_SERVER": "P2PHANDSHAKE",
        }
        self.env = {**os.environ, **self.overrides}

    def run(
        self, monkeypatch: pytest.MonkeyPatch, *args: str, reclaim: bool = False, stopped: bool = False, **env: str
    ) -> InProcess:
        """``supervise`` in this process, with this node's environment (which its stores inherit)."""
        for key, value in {**self.overrides, **env}.items():
            monkeypatch.setenv(key, value)
        flags = [] if reclaim else ["--no-reclaim-page-cache"]
        return InProcess(monkeypatch, "supervise", f"--node-root={self.root}", *flags, *args, stopped=stopped)

    def supervise(self, *args: str, **env: str) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [sys.executable, str(SCRIPT), "supervise", f"--node-root={self.root}", "--no-reclaim-page-cache", *args],
            env={**self.env, **env},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def events(self) -> list[dict]:
        if not self.mooncake_log.exists():
            return []
        return [json.loads(line) for line in self.mooncake_log.read_text().splitlines()]


def _read_until(proc: subprocess.Popen[str], marker: str, timeout: float = 30.0) -> list[str]:
    """Lines up to and including the first containing ``marker``; fails if the process ends first."""
    assert proc.stdout is not None
    lines: list[str] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        lines.append(line.rstrip())
        if marker in line:
            return lines
    proc.kill()
    pytest.fail(f"no {marker!r} within {timeout}s; output:\n" + "\n".join(lines))


def _finish(proc: subprocess.Popen[str], timeout: float = 30.0) -> tuple[int, str]:
    out, _ = proc.communicate(timeout=timeout)
    return proc.returncode, out


class _Stdout:
    """A stdout that keeps every write: the launcher prints from its own thread and one thread per socket."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._parts: list[str] = []

    def write(self, text: str) -> int:
        with self._lock:
            self._parts.append(text)
        return len(text)

    def flush(self) -> None:
        pass

    def getvalue(self) -> str:
        with self._lock:
            return "".join(self._parts)


class InProcess:
    """The launcher's ``main()`` on a thread; ``stop`` stands in for SIGTERM (signal handlers need the main thread)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *argv: str, stopped: bool = False) -> None:
        self.stop = threading.Event()
        if stopped:
            self.stop.set()
        monkeypatch.setattr(egm, "_stop_event", lambda: self.stop)
        self._stdout = _Stdout()
        monkeypatch.setattr(sys, "stdout", self._stdout)
        self.code: int | None = None
        self._thread = threading.Thread(target=self._main, args=(list(argv),), daemon=True)
        self._thread.start()

    def _main(self, argv: list[str]) -> None:
        self.code = egm.main(argv)

    def output(self) -> str:
        return self._stdout.getvalue()

    def wait_for(self, marker: str, timeout: float = 30.0) -> str:
        """The output once it contains ``marker``; fails if the launcher exits or times out first."""
        deadline = time.monotonic() + timeout
        while marker not in self.output():
            if time.monotonic() > deadline or (not self._thread.is_alive() and marker not in self.output()):
                pytest.fail(f"no {marker!r} (exit {self.code}); output:\n{self.output()}")
            time.sleep(0.05)
        return self.output()

    def finish(self, timeout: float = 60.0) -> tuple[int | None, str]:
        self._thread.join(timeout)
        assert not self._thread.is_alive(), f"the launcher did not exit; output:\n{self.output()}"
        return self.code, self.output()


# --- lend sizing --------------------------------------------------------------------------


def test_available_memory_counts_page_cache_but_not_shared_memory(tmp_path: Path) -> None:
    root = _node_tree(tmp_path, {0: {"MemTotal": 480, "MemFree": 150, "FilePages": 300, "Shmem": 20}})
    assert egm.node_meminfo_kib(0, root)["MemFree"] == 150 * GIB_KIB
    assert egm.available_gib(0, root) == 150 + 300 - 20


def test_auto_sockets_are_the_numa_nodes_with_cpus(tmp_path: Path) -> None:
    root = _node_tree(tmp_path, {n: {"MemFree": 1, "FilePages": 0, "Shmem": 0} for n in (0, 1, 2, 10)}, (2, 10))
    assert egm.cpu_nodes(root) == [0, 1]


def test_lend_is_capped_by_want_and_by_available_less_reserve(tmp_path: Path) -> None:
    root = _node_tree(
        tmp_path,
        {
            0: {"MemFree": 450, "FilePages": 20, "Shmem": 0},  # plenty: lends the full 400
            1: {"MemFree": 100, "FilePages": 250, "Shmem": 10},  # 340 available - 64 reserve = 276
        },
    )
    plans = egm.plan_sockets([0, 1], lend_gib=400, reserve_gib=64, min_lend_gib=32, root=root)
    assert [(p.socket, p.available_gib, p.lend_gib) for p in plans] == [(0, 470, 400), (1, 340, 276)]
    assert plans[1].lend_bytes == 276 << 30


def test_a_socket_below_the_minimum_fails_the_plan_naming_every_short_socket(tmp_path: Path) -> None:
    root = _node_tree(
        tmp_path,
        {0: {"MemFree": 90, "FilePages": 0, "Shmem": 0}, 1: {"MemFree": 80, "FilePages": 0, "Shmem": 0}},
    )
    with pytest.raises(egm.LendError, match=r"below the 32 GiB minimum: socket 0 \(26 GiB\), socket 1 \(16 GiB\)"):
        egm.plan_sockets([0, 1], lend_gib=400, reserve_gib=64, min_lend_gib=32, root=root)
    with pytest.raises(egm.LendError, match="no NUMA node"):
        egm.plan_sockets([3], lend_gib=400, reserve_gib=64, min_lend_gib=32, root=root)


# --- mount and the 80% retry ----------------------------------------------------------------


class _Store:
    def __init__(self, results: list[int], calls: list[dict[str, str]]) -> None:
        self.results = results
        self.calls = calls

    def setup(self, config: dict[str, str]) -> int:
        self.calls.append(dict(config))
        return self.results.pop(0)


ENV = {"MOONCAKE_MASTER": "10.0.0.10:8700", "MOONCAKE_LOCAL_HOSTNAME": "10.0.0.12"}


def test_setup_config_is_an_egm_pool_on_the_socket_over_nvlink() -> None:
    assert egm.egm_setup_config(1, 400 << 30, 16 << 20, ENV) == {
        "local_hostname": "10.0.0.12",
        "metadata_server": "P2PHANDSHAKE",
        "master_server_addr": "10.0.0.10:8700",
        "global_segment_size": str(400 << 30),
        "local_buffer_size": str(16 << 20),
        "protocol": "nvlink",
        "rdma_devices": "",
        "enable_egm_store_pool": "true",
        "egm_numa_nodes": "1",
    }


def test_failed_setup_retries_once_at_80_percent_of_memfree_aligned(tmp_path: Path) -> None:
    # 147 GiB + 5 MiB free: 80% is 117.6 GiB + 4 MiB, rounded down to 16 MiB.
    root = _node_tree(tmp_path, {0: {"MemFree": 147, "FilePages": 303, "Shmem": 0}})
    meminfo = root / "node0" / "meminfo"
    meminfo.write_text(meminfo.read_text().replace(f"{147 * GIB_KIB:>16}", f"{147 * GIB_KIB + 5 * 1024:>16}"))
    calls: list[dict[str, str]] = []
    results = [-1, 0]
    store, size = egm.mount_segment(lambda: _Store(results, calls), 0, 250 << 30, 32 << 30, 16 << 20, ENV, root)
    expected = int((147 * GIB_KIB + 5 * 1024) * 1024 * 0.8) // (16 << 20) * (16 << 20)
    assert size == expected and expected % (16 << 20) == 0
    assert [int(c["global_segment_size"]) for c in calls] == [250 << 30, expected]
    assert isinstance(store, _Store)


def test_retry_never_lends_more_than_the_plan(tmp_path: Path) -> None:
    # setup() can fail before allocating anything: with 450 GiB free, 80% of MemFree (360 GiB) would eat the
    # reserve the plan kept, so the retry mounts the planned 64 GiB again.
    root = _node_tree(tmp_path, {0: {"MemFree": 450, "FilePages": 0, "Shmem": 0}})
    calls: list[dict[str, str]] = []
    results = [-1, 0]
    _, size = egm.mount_segment(lambda: _Store(results, calls), 0, 64 << 30, 32 << 30, 0, ENV, root)
    assert size == 64 << 30
    assert [int(c["global_segment_size"]) for c in calls] == [64 << 30, 64 << 30]


def test_reclaim_buffer_stays_within_half_the_reserve() -> None:
    assert egm.reclaim_bytes(400 << 30, 64) == int((400 << 30) * 1.03), "the default reserve keeps the 3% margin"
    assert egm.reclaim_bytes(400 << 30, 10) == (400 << 30) + (5 << 30)
    assert egm.reclaim_bytes(400 << 30, 0) == 400 << 30, "no reserve: never touch more than the plan"


def test_retry_below_the_minimum_or_a_second_failure_is_an_error(tmp_path: Path) -> None:
    root = _node_tree(tmp_path, {0: {"MemFree": 30, "FilePages": 0, "Shmem": 0}})
    calls: list[dict[str, str]] = []
    with pytest.raises(egm.LendError, match="below the minimum"):
        egm.mount_segment(lambda: _Store([-1], calls), 0, 64 << 30, 32 << 30, 0, ENV, root)
    assert len(calls) == 1
    root = _node_tree(tmp_path / "big", {0: {"MemFree": 300, "FilePages": 0, "Shmem": 0}})
    with pytest.raises(egm.LendError, match=r"setup failed \(ret=-1\)"):
        egm.mount_segment(lambda: _Store([-1, -1], calls), 0, 64 << 30, 32 << 30, 0, ENV, root)


def test_reclaim_touches_and_frees_the_buffer(capsys: pytest.CaptureFixture[str]) -> None:
    assert egm.main(["reclaim", "--socket=0", f"--bytes={4 << 20}"]) == 0
    assert "reclaim touched 0.0 GiB of node 0" in capsys.readouterr().out


# --- serve: one socket's store ------------------------------------------------------------------

EGM_SETUP_DOC = (
    "Setup the store with a configuration dictionary. Supported keys: enable_egm_store_pool, egm_numa_nodes."
)


def _fake_store_module(
    monkeypatch: pytest.MonkeyPatch, results: list[int], doc: str = EGM_SETUP_DOC
) -> list[tuple[str, int]]:
    """Install an in-process ``mooncake.store`` whose ``setup`` returns ``results`` in order; returns its events."""
    events: list[tuple[str, int]] = []

    class MooncakeDistributedStore:
        def setup(self, config: dict[str, str]) -> int:
            events.append(("setup", int(config["global_segment_size"])))
            return results.pop(0)

        def close(self) -> None:
            events.append(("close", 0))

    MooncakeDistributedStore.setup.__doc__ = doc
    store_module = types.ModuleType("mooncake.store")
    store_module.__dict__["MooncakeDistributedStore"] = MooncakeDistributedStore
    monkeypatch.setitem(sys.modules, "mooncake", types.ModuleType("mooncake"))
    monkeypatch.setitem(sys.modules, "mooncake.store", store_module)
    return events


def _serve(monkeypatch: pytest.MonkeyPatch, root: Path) -> int:
    """``serve`` socket 1 (64 GiB, 32 GiB minimum) in-process, with SIGTERM already received."""
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    stop = threading.Event()
    stop.set()
    monkeypatch.setattr(egm, "_stop_event", lambda: stop)
    return egm.main(
        ["serve", "--socket=1", f"--bytes={64 << 30}", f"--min-bytes={32 << 30}", "--local-buffer-size=0"]
        + [f"--node-root={root}"]
    )


def test_serve_mounts_the_segment_holds_it_and_closes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _node_tree(tmp_path, {1: {"MemFree": 300, "FilePages": 0, "Shmem": 0}})
    events = _fake_store_module(monkeypatch, [-1, 0])
    assert _serve(monkeypatch, root) == 0
    assert events == [("setup", 64 << 30), ("setup", 64 << 30), ("close", 0)], "the retry mounted and was closed"
    assert f"{egm.MOUNTED_MARKER} socket 1, {64 << 30} bytes (64.0 GiB)" in capsys.readouterr().out


def test_serve_refuses_a_mooncake_without_egm_and_reports_a_failed_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _node_tree(tmp_path, {1: {"MemFree": 300, "FilePages": 0, "Shmem": 0}})
    events = _fake_store_module(monkeypatch, [0], doc="Setup the store.")
    assert _serve(monkeypatch, root) == 1
    assert events == [], "an older setup(dict) would ignore the EGM keys and mount ordinary host memory"
    assert "does not take enable_egm_store_pool" in capsys.readouterr().out

    _fake_store_module(monkeypatch, [-1, -1])
    assert _serve(monkeypatch, root) == 1
    assert "ERROR: socket 1: setup failed (ret=-1)" in capsys.readouterr().out


def test_sigterm_and_sigint_set_the_stop_event() -> None:
    saved = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    try:
        for signum in saved:
            stop = egm._stop_event()
            signal.raise_signal(signum)
            assert stop.wait(5.0)
    finally:
        for signum, handler in saved.items():
            signal.signal(signum, handler)


# --- the supervisor -------------------------------------------------------------------------------

TWO_SOCKETS = {
    0: {"MemFree": 450, "FilePages": 20, "Shmem": 0},
    1: {"MemFree": 100, "FilePages": 250, "Shmem": 10},
}


def test_ready_after_every_socket_mounts_and_sigterm_closes_the_stores(tmp_path: Path) -> None:
    node = FakeNode(tmp_path, {**TWO_SOCKETS, 2: {"MemFree": 180, "FilePages": 0, "Shmem": 0}}, cpuless=(2,))
    proc = node.supervise("--lend-gib-per-socket=400")
    lines = _read_until(proc, egm.READY_MARKER)
    assert sum(egm.MOUNTED_MARKER in line for line in lines) == 2
    assert lines[-1] == f"{egm.READY_MARKER} 2 socket(s) mounted (socket 0 400 GiB planned, socket 1 276 GiB planned)"
    proc.send_signal(signal.SIGTERM)
    code, _ = _finish(proc)
    assert code == 0

    setups = {e["config"]["egm_numa_nodes"]: e["config"] for e in node.events() if e["event"] == "setup"}
    assert setups.keys() == {"0", "1"}, "the CPU-less node 2 lends nothing"
    assert setups["1"]["global_segment_size"] == str(276 << 30)
    assert setups["0"]["master_server_addr"] == "10.0.0.10:8700"
    assert setups["0"]["local_hostname"] == "10.0.0.12"
    assert setups["0"]["metadata_server"] == "P2PHANDSHAKE"
    assert sorted(e["socket"] for e in node.events() if e["event"] == "close") == ["0", "1"]
    # Each store is bound to its socket's CPUs (and, without reclaim, nothing binds memory).
    bindings = node.numactl_log.read_text().splitlines()
    assert sorted(line.split(" ", 1)[0] for line in bindings) == ["--cpunodebind=0", "--cpunodebind=1"]


def test_reclaim_runs_memory_bound_before_the_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    node = FakeNode(tmp_path, {0: {"MemFree": 40, "FilePages": 0, "Shmem": 0}})
    run = node.run(
        monkeypatch, "--lend-gib-per-socket=1", "--reserve-gib-per-socket=0", "--min-lend-gib=1", reclaim=True
    )
    out = run.wait_for(egm.READY_MARKER, timeout=60)
    run.stop.set()
    assert run.finish()[0] == 0
    assert "[socket 0] reclaim touched 1.0 GiB of node 0" in out
    reclaim, serve = node.numactl_log.read_text().splitlines()
    # reserve 0: the buffer is the segment itself (at most half the reserve over the plan).
    assert reclaim.startswith("--cpunodebind=0 --membind=0 ") and f"--bytes {1 << 30}" in reclaim
    assert serve.startswith("--cpunodebind=0 ") and "--membind" not in serve


def test_a_socket_that_cannot_mount_fails_the_launch_and_stops_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node = FakeNode(tmp_path, TWO_SOCKETS)
    code, out = node.run(monkeypatch, "--lend-gib-per-socket=400", FAKE_MOONCAKE_FAIL_1="always").finish()
    assert code == 1
    assert egm.READY_MARKER not in out
    assert "ERROR: socket 1 (exit 1) exited before every socket mounted" in out
    configs = [e["config"] for e in node.events() if e["event"] == "setup" and e["config"]["egm_numa_nodes"] == "1"]
    assert len(configs) == 2, "one retry at 80% of MemFree"
    assert int(configs[1]["global_segment_size"]) == int((100 << 30) * 0.8) // (16 << 20) * (16 << 20)


def test_one_failed_setup_mounts_the_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    node = FakeNode(tmp_path, {0: TWO_SOCKETS[0]})
    run = node.run(monkeypatch, "--lend-gib-per-socket=400", FAKE_MOONCAKE_FAIL_0="once")
    out = run.wait_for(egm.READY_MARKER)
    run.stop.set()
    assert run.finish()[0] == 0
    assert "(the smaller of the plan and 80% of MemFree)" in out


def test_a_store_that_dies_after_ready_fails_the_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    node = FakeNode(tmp_path, TWO_SOCKETS)
    run = node.run(monkeypatch, "--lend-gib-per-socket=400", FAKE_MOONCAKE_DIE_1="1")
    run.wait_for(egm.READY_MARKER)
    code, out = run.finish()
    assert code == 1
    assert "ERROR: store for socket 1 (exit 3) exited; stopping the rest" in out
    assert [e["socket"] for e in node.events() if e["event"] == "close"] == ["0"]


def test_a_store_that_never_mounts_times_out_and_is_killed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The hung setup outlives SIGTERM (its handler only sets an event), so stopping escalates to SIGKILL.
    monkeypatch.setattr(egm, "STOP_TIMEOUT_SECONDS", 0.5)
    node = FakeNode(tmp_path, {0: TWO_SOCKETS[0]})
    run = node.run(monkeypatch, "--lend-gib-per-socket=400", "--startup-timeout=0", FAKE_MOONCAKE_HANG_0="60")
    code, out = run.finish()
    assert code == 1
    assert "ERROR: sockets [0] did not mount within 0s" in out
    assert egm.READY_MARKER not in out


def test_sigterm_during_startup_stops_the_stores_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    node = FakeNode(tmp_path, {0: TWO_SOCKETS[0]})
    code, out = node.run(monkeypatch, "--lend-gib-per-socket=400", stopped=True).finish()
    assert code == 0
    assert egm.READY_MARKER not in out and "ERROR" not in out


def test_a_short_socket_fails_before_any_store_starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    node = FakeNode(tmp_path, {**TWO_SOCKETS, 1: {"MemFree": 60, "FilePages": 0, "Shmem": 0}})
    code, out = node.run(monkeypatch, "--lend-gib-per-socket=400").finish()
    assert code == 1
    assert "ERROR: below the 32 GiB minimum: socket 1 (-4 GiB)" in out
    assert node.events() == []


def test_explicit_sockets_and_missing_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    node = FakeNode(tmp_path, TWO_SOCKETS)
    run = node.run(monkeypatch, "--lend-gib-per-socket=100", "--sockets=1")
    run.wait_for(egm.READY_MARKER)
    run.stop.set()
    assert run.finish()[0] == 0
    assert [e["config"]["egm_numa_nodes"] for e in node.events() if e["event"] == "setup"] == ["1"]

    code, out = node.run(monkeypatch, "--lend-gib-per-socket=100", MOONCAKE_MASTER="").finish()
    assert code == 1 and "ERROR: MOONCAKE_MASTER must be set" in out


def test_supervise_needs_numactl_and_a_socket_with_cpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cpuless = FakeNode(tmp_path, {2: TWO_SOCKETS[0]}, cpuless=(2,))
    code, out = cpuless.run(monkeypatch, "--lend-gib-per-socket=400").finish()
    assert code == 1 and "ERROR: no NUMA node with CPUs under" in out

    monkeypatch.setattr(egm.shutil, "which", lambda _name: None)
    code, out = cpuless.run(monkeypatch, "--lend-gib-per-socket=400").finish()
    assert code == 1 and "ERROR: numactl is not installed" in out


def test_a_socket_stopped_between_steps_starts_no_further_step(tmp_path: Path) -> None:
    # SIGTERM during the reclaim (which exits 0 on it) must not go on to mount the store.
    armed, mounted = tmp_path / "armed", tmp_path / "mounted"
    reclaim = (
        "import pathlib, signal, sys, time\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        f"pathlib.Path({str(armed)!r}).touch()\n"
        "time.sleep(60)\n"
    )
    serve = f"import pathlib; pathlib.Path({str(mounted)!r}).touch()"
    runner = egm.SocketRunner(0, [[sys.executable, "-c", reclaim], [sys.executable, "-c", serve]], threading.Lock())
    runner.start()
    deadline = time.monotonic() + 30
    while not armed.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    egm._stop_all([runner])
    assert runner.finished.is_set() and runner.returncode == 0
    assert not mounted.exists()


def test_a_store_that_exits_after_mounting_during_startup_is_never_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Socket 1 mounts and dies while socket 0 is still mounting: its mounted flag stays set, but no READY.
    node = FakeNode(tmp_path, TWO_SOCKETS)
    run = node.run(monkeypatch, "--lend-gib-per-socket=400", FAKE_MOONCAKE_HANG_0="2", FAKE_MOONCAKE_DIE_1="0.2")
    code, out = run.finish()
    assert code == 1
    assert egm.READY_MARKER not in out
    assert "ERROR: socket 1 (exit 3) exited before every socket mounted" in out


def test_non_utf8_store_output_is_forwarded_and_the_mount_still_counts(capsys: pytest.CaptureFixture[str]) -> None:
    store = (
        "import sys\n"
        "sys.stdout.buffer.write(b'cuda: \\xff\\xfe\\n' + "
        f"{egm.MOUNTED_MARKER!r}.encode() + b' socket 0\\n')\n"
    )
    runner = egm.SocketRunner(0, [[sys.executable, "-c", store]], threading.Lock())
    runner.start()
    runner.join(30)
    assert runner.mounted.is_set() and runner.returncode == 0
    assert "[socket 0] cuda: ��" in capsys.readouterr().out


# --- the kind -------------------------------------------------------------------------------

HEAD = """
schema: 2
name: egm-test
model:
  path: /model
  container: /job.sqsh
  precision: bf16
resources:
  gpu_type: gb300
  gpus_per_node: 4
engine: sglang
roles:
  prefill:
    nodes: 1
    workers: 1
    gpus: 4
    args:
      disaggregation-transfer-backend: mooncake
      hicache-storage-backend: mooncake
  decode:
    nodes: 2
    workers: 1
    gpus: 8
    args:
      disaggregation-transfer-backend: mooncake
frontend:
  type: sglang-router
benchmark:
  type: manual
observability:
  tachometer:
    enabled: false
"""

MASTER = """
  - name: mooncake-master
    type: mooncake-master
    args: ["--allocation_strategy=free_ratio_first"]
    options:
      store_config: {metadata_server: P2PHANDSHAKE, protocol: nvlink, global_segment_size: 0gb, device_name: ""}
"""

STORE = """
  - name: decode-dram
    type: mooncake-store
    placement:
      node: decode
    options:
      egm: {egm}
"""


def _load_yaml(document: str) -> SrtConfig:
    """Load through the pre-schema normalizer, which maps the master onto engine.mooncake_kv_store."""
    return SrtConfig.Schema().load(expand_services(yaml.safe_load(document)))


def _load(egm_options: str = "{lend_gib_per_socket: 400}", master: str = MASTER, extra: str = "") -> SrtConfig:
    return _load_yaml(HEAD + "services:" + master + STORE.replace("{egm}", egm_options) + extra)


def _ctx(config: SrtConfig) -> ServiceLaunchContext:
    from types import SimpleNamespace

    runtime = SimpleNamespace(infra_node_ip="10.0.0.10", nodes=SimpleNamespace(head="n0", infra="n0"))
    return ServiceLaunchContext(
        runtime=runtime,  # type: ignore[arg-type]
        node="n2",
        node_ip="10.0.0.12",
        node_id=1,
        index=0,
        role="decode",
        config=config,
    )


def test_egm_store_command_environment_and_readiness() -> None:
    config = _load(
        "{lend_gib_per_socket: 400, reserve_gib_per_socket: 48, min_lend_gib: 16, sockets: [0, 1], "
        "reclaim_page_cache: false, local_buffer_size: 0}"
    )
    service = next(s for s in config.services if s.name == "decode-dram")
    kind = get_service_kind("mooncake-store")
    ctx = _ctx(config)
    assert kind.build_command(service, ctx) == [
        "python3",
        "/srtctl-runtime/mooncake_egm_store.py",
        "supervise",
        "--lend-gib-per-socket=400",
        "--reserve-gib-per-socket=48",
        "--min-lend-gib=16",
        "--sockets=0,1",
        "--local-buffer-size=0",
        "--startup-timeout=600",
        "--no-reclaim-page-cache",
    ]
    assert kind.default_environment(service, ctx) == {"MOONCAKE_LOCAL_HOSTNAME": "10.0.0.12"}
    assert kind.forced_environment(service, ctx) == {
        "MOONCAKE_MASTER": "10.0.0.10:8700",
        "MOONCAKE_TE_META_DATA_SERVER": "P2PHANDSHAKE",
    }
    probe = kind.readiness(service, ctx)
    assert probe is not None and probe.log is not None and probe.timeout_seconds == 660
    assert probe.describe().startswith("log matches /Mooncake\\ EGM\\ store\\ ready:/")
    assert service.effective_start == "before_workers" and service.effective_critical is True


def test_egm_defaults_and_a_recipe_readiness_timeout_bound_the_launcher() -> None:
    config = _load(extra="    readiness:\n      log: {pattern: 'store ready'}\n      timeout_seconds: 900\n")
    service = next(s for s in config.services if s.name == "decode-dram")
    command = get_service_kind("mooncake-store").build_command(service, _ctx(config))
    assert command[3:] == [
        "--lend-gib-per-socket=400",
        "--reserve-gib-per-socket=64",
        "--min-lend-gib=32",
        "--sockets=auto",
        f"--local-buffer-size={16 << 20}",
        "--startup-timeout=840",  # 60 s inside the probe's 900, so the launcher's timeout fires first
    ]


def test_a_plain_store_keeps_the_packaged_service_and_http_metadata() -> None:
    config = _load_yaml(HEAD + "services:" + MASTER + "  - name: store\n    type: mooncake-store\n")
    service = next(s for s in config.services if s.name == "store")
    kind = get_service_kind("mooncake-store")
    ctx = _ctx(config)
    assert kind.build_command(service, ctx) == ["python", "-m", "mooncake.mooncake_store_service"]
    assert kind.forced_environment(service, ctx)["MOONCAKE_TE_META_DATA_SERVER"] == "http://10.0.0.10:8701/metadata"
    assert kind.readiness(service, ctx) is None


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ("400", "must be a mapping"),
        ("{}", r"options.egm.lend_gib_per_socket is required"),
        ("{lend_gib_per_socket: 400, lend: 1}", r"unknown keys \['lend'\]"),
        ("{lend_gib_per_socket: 0}", r"lend_gib_per_socket must be an integer >= 1"),
        ("{lend_gib_per_socket: '400'}", r"lend_gib_per_socket must be an integer >= 1"),
        ("{lend_gib_per_socket: 16}", r"lend_gib_per_socket \(16\) is below min_lend_gib \(32\)"),
        ("{lend_gib_per_socket: 400, reserve_gib_per_socket: -1}", "reserve_gib_per_socket must be an integer >= 0"),
        ("{lend_gib_per_socket: 400, sockets: [0, 0]}", "sockets must be 'auto' or a list of distinct"),
        ("{lend_gib_per_socket: 400, sockets: []}", "sockets must be 'auto' or a list of distinct"),
        ("{lend_gib_per_socket: 400, sockets: all}", "sockets must be 'auto' or a list of distinct"),
        ("{lend_gib_per_socket: 400, reclaim_page_cache: 'no'}", "reclaim_page_cache must be true or false"),
        ("{lend_gib_per_socket: 400, local_buffer_size: true}", "local_buffer_size must be an integer >= 0"),
    ],
)
def test_bad_egm_options_are_refused_at_load(options: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _load(options)


@pytest.mark.parametrize(
    ("master", "message"),
    [
        ("\n  - name: mooncake-master\n    type: mooncake-master\n", r"got \{'protocol': None, 'metadata_server'"),
        (MASTER.replace("protocol: nvlink", "protocol: rdma"), r"got \{'protocol': 'rdma'\}"),
        (MASTER.replace("metadata_server: P2PHANDSHAKE", "metadata_server: http://x:8701/metadata"), "metadata_"),
    ],
)
def test_clients_must_reach_the_stores_over_nvlink_through_the_p2p_handshake(master: str, message: str) -> None:
    with pytest.raises(ValidationError, match=f"must set protocol: nvlink, metadata_server: P2PHANDSHAKE.*{message}"):
        _load(master=master)


def test_egm_builds_its_own_command_once_per_node() -> None:
    with pytest.raises(ValidationError, match="options.egm runs srtctl's EGM store launcher; drop command and args"):
        _load(extra="    args: [--port, '8800']\n")
    per_worker = STORE.replace("{egm}", "{lend_gib_per_socket: 400}").replace(
        "node: decode", "node: decode\n      per: worker"
    )
    with pytest.raises(ValidationError, match="drop placement.per: worker"):
        _load_yaml(HEAD + "services:" + MASTER + per_worker + "    readiness:\n      log: {pattern: ready}\n")


def test_a_recipe_readiness_timeout_must_leave_the_launcher_room_to_fire_first() -> None:
    with pytest.raises(ValidationError, match=r"readiness.timeout_seconds must exceed 60"):
        _load(extra="    readiness:\n      log: {pattern: 'store ready'}\n      timeout_seconds: 60\n")


# --- the launch -------------------------------------------------------------------------------


def test_one_store_per_decode_node_before_the_workers(tmp_path: Path) -> None:
    config = _load()
    runtime = RuntimeContext(
        job_id="4242",
        run_name="egm-test",
        nodes=Nodes(head="n0", bench="n0", infra="n0", worker=("n1", "n2", "n3")),
        head_node_ip="10.0.0.10",
        infra_node_ip="10.0.0.10",
        log_dir=tmp_path,
        model_path=Path("/model"),
        container_image=Path("/job.sqsh"),
        gpus_per_node=4,
        network_interface="eth0",
        container_mounts={},
        environment={},
    )
    orchestrator = SweepOrchestrator(config=config, runtime=runtime)
    ips = {"n0": "10.0.0.10", "n1": "10.0.0.11", "n2": "10.0.0.12", "n3": "10.0.0.13"}
    proc = MagicMock()
    proc.poll.return_value = None
    with (
        patch("srtctl.cli.mixins.service_stage.start_srun_process", return_value=proc) as srun,
        patch("srtctl.cli.mixins.service_stage.get_hostname_ip", side_effect=lambda node, _iface: ips[node]),
        patch("srtctl.cli.mixins.service_stage.wait_until_ready", return_value=True) as wait,
    ):
        procs = orchestrator.start_services("before_workers")

    assert [p.name for p in procs] == [
        "service_mooncake-master",
        "service_decode-dram_n2",
        "service_decode-dram_n3",
    ]
    assert srun.call_args_list[0].kwargs["command"][-1] == "--allocation_strategy=free_ratio_first"
    for call, ip in zip(srun.call_args_list[1:], ("10.0.0.12", "10.0.0.13"), strict=True):
        kwargs = call.kwargs
        assert kwargs["command"][:3] == ["python3", "/srtctl-runtime/mooncake_egm_store.py", "supervise"]
        assert "CUDA_VISIBLE_DEVICES" not in kwargs["env_to_set"], "the stores see every GPU of the node"
        assert kwargs["env_to_set"]["MOONCAKE_LOCAL_HOSTNAME"] == ip
        assert kwargs["env_to_set"]["MOONCAKE_TE_META_DATA_SERVER"] == "P2PHANDSHAKE"
    # The master's three ports, then one log probe per store.
    log_probes = [c.args[0] for c in wait.call_args_list if hasattr(c.args[0], "pattern")]
    assert [p.pattern for p in log_probes] == ["Mooncake\\ EGM\\ store\\ ready:"] * 2


def test_mock_sweep_lends_decode_dram_before_the_workers_and_points_prefill_at_it(tmp_path: Path) -> None:
    data = yaml.safe_load(HEAD + "services:" + MASTER + STORE.replace("{egm}", "{lend_gib_per_socket: 400}"))
    data["model"] = {"path": "hf:fake/model", "container": "nvcr.io/fake/sglang:latest", "precision": "bf16"}
    data["roles"]["decode"].update({"nodes": 2, "gpus": 8})
    data["benchmark"] = {"type": "custom", "command": "echo egm"}
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.dump(data))
    output_dir = tmp_path / "outputs" / "81001"
    launches: list[dict] = []

    exit_code = run_mock_sweep(
        config_path=cfg,
        output_dir=output_dir,
        job_id="81001",
        options=MockOptions(
            child_duration_s=0.1,
            phase_pause_s=0.05,
            nodelist=("m0", "m1", "m2"),
            on_srun=launches.append,
        ),
    )

    assert exit_code == 0
    names = [launch.get("step_name") or "" for launch in launches]
    stores = [i for i, name in enumerate(names) if name.startswith("service_decode-dram_")]
    workers = [i for i, launch in enumerate(launches) if "sglang" in " ".join(map(str, launch["command"]))]
    assert [names[i] for i in stores] == ["service_decode-dram_m1", "service_decode-dram_m2"]
    assert workers and max(stores) < min(workers), "the stores lend before any worker loads weights"

    client = json.loads((output_dir / "logs" / "mooncake_store_config.json").read_text())
    assert client == {
        "metadata_server": "P2PHANDSHAKE",
        "protocol": "nvlink",
        "global_segment_size": "0gb",
        "device_name": "",
        "master_server_address": "127.0.0.1:8700",
    }
    worker_env = {
        " ".join(map(str, launch["command"])): launch.get("env_to_set") or {}
        for launch in launches
        if "sglang" in " ".join(map(str, launch["command"]))
    }
    prefill = [env for cmd, env in worker_env.items() if "--disaggregation-mode prefill" in cmd]
    decode = [env for cmd, env in worker_env.items() if "--disaggregation-mode decode" in cmd]
    assert prefill and all(
        env["SGLANG_HICACHE_MOONCAKE_CONFIG_PATH"] == "/logs/mooncake_store_config.json" for env in prefill
    )
    assert decode and all("SGLANG_HICACHE_MOONCAKE_CONFIG_PATH" not in env for env in decode)
