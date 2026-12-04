# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A Mooncake store that lends each NUMA socket's host DRAM as an EGM segment (``mooncake-store`` ``options.egm``).

Extended GPU memory (EGM) is a socket's host DRAM mapped for GPUs in the NVLink
domain, so Mooncake clients on other nodes read and write it over NVLink.
Mooncake's packaged ``mooncake.mooncake_store_service`` passes a fixed
``setup()`` dict without the EGM keys (Mooncake v0.3.14,
``mooncake-wheel/mooncake/mooncake_store_service.py``), so this script calls the
``MooncakeDistributedStore.setup(dict)`` overload that takes
``enable_egm_store_pool`` and ``egm_numa_nodes``. Standard library only, plus
``mooncake`` in the ``serve`` step; ``numactl`` binds every step to its socket.

``supervise`` (one per node) sizes each socket's segment: ``min(lend, available -
reserve)`` GiB, where available is ``MemFree + FilePages - Shmem`` of that NUMA
node (page cache is reclaimable, shared memory is not). A socket below the
minimum fails the launch. Then, for every socket in parallel, ``reclaim`` touches
a socket-bound anonymous buffer 3% larger than the segment (at most half the
reserve larger) and frees it, because ``cuMemCreate`` does not evict page cache
(a socket full of cached checkpoint files fails the allocation), and ``serve``
mounts the segment from a process bound to the socket's CPUs. A failed mount is
retried once at the smaller of the planned size and 80% of the node's ``MemFree``.
``READY_MARKER`` is printed once every socket has mounted; any store exiting
afterwards stops the rest and exits 1. SIGTERM stops them and exits 0.

Environment: ``MOONCAKE_MASTER`` and ``MOONCAKE_LOCAL_HOSTNAME`` (required),
``MOONCAKE_TE_META_DATA_SERVER`` (default ``P2PHANDSHAKE``).
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import resource
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Printed by ``supervise`` once every socket has mounted; the service's readiness probe.
READY_MARKER = "Mooncake EGM store ready:"
# Printed by ``serve`` after its segment mounted; ``supervise`` waits for it.
MOUNTED_MARKER = "Mooncake EGM segment mounted:"
NODE_ROOT = "/sys/devices/system/node"
P2P_HANDSHAKE = "P2PHANDSHAKE"
GIB = 1 << 30
KIB_PER_GIB = 1 << 20
# The reclaim buffer is this much larger than the segment, and at most half the reserve larger.
RECLAIM_FACTOR = 1.03
# The retry mounts this fraction of the node's MemFree, rounded down to SEGMENT_ALIGN.
RETRY_FRACTION = 0.8
SEGMENT_ALIGN = 16 << 20
PAGE_SIZE = mmap.PAGESIZE
# How long the supervisor waits after a store exits before calling it a failure: a
# step-wide SIGTERM can reach a store before it reaches the supervisor.
EXIT_GRACE_SECONDS = 2.0
STOP_TIMEOUT_SECONDS = 20.0


class LendError(RuntimeError):
    """A socket cannot lend its segment."""


def node_meminfo_kib(node: int, root: Path) -> dict[str, int]:
    """A NUMA node's meminfo in KiB (``Node 0 MemFree:  123 kB`` lines)."""
    values: dict[str, int] = {}
    for line in (root / f"node{node}" / "meminfo").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[3].isdigit():
            values[parts[2].rstrip(":")] = int(parts[3])
    return values


def available_gib(node: int, root: Path) -> int:
    """DRAM a node can lend before the reserve: free memory plus page cache, less shared memory."""
    info = node_meminfo_kib(node, root)
    return (info["MemFree"] + info["FilePages"] - info["Shmem"]) // KIB_PER_GIB


def cpu_nodes(root: Path) -> list[int]:
    """NUMA nodes with CPUs: the sockets. GPU memory shows up as CPU-less nodes on coherent systems."""
    nodes = []
    for path in root.glob("node[0-9]*"):
        cpulist = path / "cpulist"
        if path.name[4:].isdigit() and cpulist.is_file() and cpulist.read_text().strip():
            nodes.append(int(path.name[4:]))
    return sorted(nodes)


@dataclass(frozen=True)
class SocketPlan:
    """What one socket lends."""

    socket: int
    available_gib: int
    lend_gib: int

    @property
    def lend_bytes(self) -> int:
        return self.lend_gib * GIB


def plan_sockets(
    sockets: Sequence[int], lend_gib: int, reserve_gib: int, min_lend_gib: int, root: Path
) -> list[SocketPlan]:
    """Size every socket's segment; raise ``LendError`` naming each socket below the minimum."""
    plans: list[SocketPlan] = []
    short: list[str] = []
    for socket in sockets:
        if not (root / f"node{socket}" / "meminfo").is_file():
            raise LendError(f"socket {socket}: no NUMA node at {root / f'node{socket}'}")
        available = available_gib(socket, root)
        lend = min(lend_gib, available - reserve_gib)
        print(
            f"socket {socket}: available ~{available} GiB, reserve {reserve_gib} GiB, lend {lend} GiB "
            f"(wanted {lend_gib})",
            flush=True,
        )
        if lend < min_lend_gib:
            short.append(f"socket {socket} ({lend} GiB)")
        plans.append(SocketPlan(socket=socket, available_gib=available, lend_gib=lend))
    if short:
        raise LendError(f"below the {min_lend_gib} GiB minimum: {', '.join(short)}")
    return plans


def reclaim_bytes(lend_bytes: int, reserve_gib: int) -> int:
    """The reclaim buffer: RECLAIM_FACTOR x the segment, but never past half the socket's reserve.

    The plan leaves ``reserve_gib`` unlent, so a buffer within half of it stays inside
    what the socket had; a larger one could trip the node-bound OOM killer.
    """
    return min(int(lend_bytes * RECLAIM_FACTOR), lend_bytes + reserve_gib * GIB // 2)


def egm_setup_config(socket: int, segment_bytes: int, local_buffer_size: int, env: Mapping[str, str]) -> dict[str, str]:
    """The ``MooncakeDistributedStore.setup(dict)`` config of one socket's EGM segment (values are strings)."""
    return {
        "local_hostname": env["MOONCAKE_LOCAL_HOSTNAME"],
        "metadata_server": env.get("MOONCAKE_TE_META_DATA_SERVER") or P2P_HANDSHAKE,
        "master_server_addr": env["MOONCAKE_MASTER"],
        "global_segment_size": str(segment_bytes),
        "local_buffer_size": str(local_buffer_size),
        # Mooncake's EGM pool requires the NVLink transport (egm_store_pool_config.cpp).
        "protocol": "nvlink",
        "rdma_devices": "",
        "enable_egm_store_pool": "true",
        "egm_numa_nodes": str(socket),
    }


def retry_bytes(socket: int, root: Path) -> int:
    """The retry's segment: RETRY_FRACTION of the node's MemFree, rounded down to SEGMENT_ALIGN."""
    free = node_meminfo_kib(socket, root)["MemFree"] * 1024
    return int(free * RETRY_FRACTION) // SEGMENT_ALIGN * SEGMENT_ALIGN


def mount_segment(
    store_factory: Callable[[], Any],
    socket: int,
    segment_bytes: int,
    min_bytes: int,
    local_buffer_size: int,
    env: Mapping[str, str],
    root: Path,
) -> tuple[Any, int]:
    """Mount the socket's segment, retrying once no larger; return the store and the mounted size.

    The retry mounts the smaller of the plan and RETRY_FRACTION of ``MemFree``:
    ``setup`` can fail before it allocates anything, so a failure does not mean
    the plan was too large, and the retry must never lend into the reserve.
    """
    config = egm_setup_config(socket, segment_bytes, local_buffer_size, env)
    store = store_factory()
    ret = store.setup(config)
    print(f"setup ret={ret} config={json.dumps(config)}", flush=True)
    if ret != 0:
        size = min(retry_bytes(socket, root), segment_bytes)
        if size < min_bytes:
            raise LendError(
                f"socket {socket}: setup failed (ret={ret}) and 80% of MemFree ({size >> 20} MiB) is below the minimum"
            )
        print(f"retry at {size >> 20} MiB (the smaller of the plan and 80% of MemFree)", flush=True)
        config["global_segment_size"] = str(size)
        store = store_factory()
        ret = store.setup(config)
        print(f"setup ret={ret} (retry)", flush=True)
    if ret != 0:
        raise LendError(f"socket {socket}: setup failed (ret={ret})")
    return store, int(config["global_segment_size"])


def _stop_event() -> threading.Event:
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    return stop


def reclaim(socket: int, nbytes: int) -> int:
    """Touch ``nbytes`` of anonymous memory under the caller's memory binding, then free it."""
    start = time.monotonic()
    populate = getattr(mmap, "MAP_POPULATE", 0)
    buffer = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | populate)
    if not populate:
        for offset in range(0, nbytes, PAGE_SIZE):
            buffer[offset] = 1
    peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / KIB_PER_GIB
    buffer.close()
    print(
        f"reclaim touched {nbytes / GIB:.1f} GiB of node {socket} (peak RSS {peak_gib:.1f} GiB) "
        f"in {time.monotonic() - start:.0f}s",
        flush=True,
    )
    return 0


def serve(args: argparse.Namespace) -> int:
    """Mount one socket's segment, print MOUNTED_MARKER, hold it until SIGTERM."""
    stop = _stop_event()
    from mooncake.store import MooncakeDistributedStore  # ty: ignore[unresolved-import]  # the store image ships it

    if "enable_egm_store_pool" not in (MooncakeDistributedStore.setup.__doc__ or ""):
        # setup(dict) ignores keys it does not know: an older Mooncake would mount ordinary host memory.
        print("ERROR: this Mooncake's MooncakeDistributedStore.setup does not take enable_egm_store_pool", flush=True)
        return 1
    try:
        store, size = mount_segment(
            MooncakeDistributedStore,
            args.socket,
            args.bytes,
            args.min_bytes,
            args.local_buffer_size,
            os.environ,
            Path(args.node_root),
        )
    except LendError as exc:
        print(f"ERROR: {exc}", flush=True)
        return 1
    print(f"{MOUNTED_MARKER} socket {args.socket}, {size} bytes ({size / GIB:.1f} GiB)", flush=True)
    while not stop.wait(1.0):
        pass
    store.close()
    return 0


class SocketRunner(threading.Thread):
    """Runs one socket's steps in order (reclaim, then serve), forwarding their output with a prefix."""

    def __init__(self, socket: int, commands: list[list[str]], output_lock: threading.Lock) -> None:
        super().__init__(name=f"socket-{socket}", daemon=True)
        self.socket = socket
        self.commands = commands
        self.output_lock = output_lock
        self.mounted = threading.Event()
        self.finished = threading.Event()
        self.returncode: int | None = None
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._stopping = False

    def run(self) -> None:
        try:
            for step, command in enumerate(self.commands):
                last = step == len(self.commands) - 1
                with self._lock:
                    if self._stopping:
                        return
                    # Mooncake and CUDA log from C++; a stray non-UTF-8 byte must not kill the forwarder.
                    proc = subprocess.Popen(
                        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
                    )
                    self._proc = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    with self.output_lock:
                        print(f"[socket {self.socket}] {line.rstrip()}", flush=True)
                    if last and line.startswith(MOUNTED_MARKER):
                        self.mounted.set()
                self.returncode = proc.wait()
                if self.returncode != 0:
                    return
        finally:
            self.finished.set()

    def signal(self, kill: bool = False) -> None:
        with self._lock:
            self._stopping = True
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        if kill:
            proc.kill()
        else:
            proc.terminate()


def _stop_all(runners: Sequence[SocketRunner]) -> None:
    for runner in runners:
        runner.signal()
    deadline = time.monotonic() + STOP_TIMEOUT_SECONDS
    for runner in runners:
        runner.join(max(0.0, deadline - time.monotonic()))
    for runner in runners:
        if runner.is_alive():
            runner.signal(kill=True)
            runner.join(5.0)


def _parse_sockets(value: str) -> list[int] | None:
    if value == "auto":
        return None
    return [int(part) for part in value.split(",") if part.strip()]


def supervise(args: argparse.Namespace) -> int:
    """Size the sockets, start their steps, report readiness, and supervise the stores."""
    root = Path(args.node_root)
    missing = [name for name in ("MOONCAKE_MASTER", "MOONCAKE_LOCAL_HOSTNAME") if not os.environ.get(name)]
    if missing:
        print(f"ERROR: {' and '.join(missing)} must be set", flush=True)
        return 1
    numactl = shutil.which("numactl")
    if numactl is None:
        print("ERROR: numactl is not installed in this container; it binds each socket's store", flush=True)
        return 1
    sockets = _parse_sockets(args.sockets)
    if sockets is None:
        sockets = cpu_nodes(root)
    if not sockets:
        print(f"ERROR: no NUMA node with CPUs under {root}", flush=True)
        return 1
    print(
        f"EGM store on {os.environ['MOONCAKE_LOCAL_HOSTNAME']}: sockets {sockets}, master "
        f"{os.environ['MOONCAKE_MASTER']}, metadata {os.environ.get('MOONCAKE_TE_META_DATA_SERVER') or P2P_HANDSHAKE}",
        flush=True,
    )
    try:
        plans = plan_sockets(sockets, args.lend_gib_per_socket, args.reserve_gib_per_socket, args.min_lend_gib, root)
    except LendError as exc:
        print(f"ERROR: {exc}", flush=True)
        return 1

    stop = _stop_event()
    script = [sys.executable, "-u", str(Path(__file__).resolve())]
    output_lock = threading.Lock()
    runners: list[SocketRunner] = []
    for plan in plans:
        commands: list[list[str]] = []
        if args.reclaim_page_cache:
            touch = reclaim_bytes(plan.lend_bytes, args.reserve_gib_per_socket)
            commands.append(
                [numactl, f"--cpunodebind={plan.socket}", f"--membind={plan.socket}", *script, "reclaim"]
                + ["--socket", str(plan.socket), "--bytes", str(touch)]
            )
        commands.append(
            [numactl, f"--cpunodebind={plan.socket}", *script, "serve", "--socket", str(plan.socket)]
            + ["--bytes", str(plan.lend_bytes), "--min-bytes", str(args.min_lend_gib * GIB)]
            + ["--local-buffer-size", str(args.local_buffer_size), "--node-root", str(root)]
        )
        runners.append(SocketRunner(plan.socket, commands, output_lock))
    for runner in runners:
        runner.start()

    deadline = time.monotonic() + args.startup_timeout
    # A store that mounted and then exited keeps its mounted flag, so readiness also needs every store running.
    while not all(runner.mounted.is_set() for runner in runners) or any(r.finished.is_set() for r in runners):
        if stop.wait(0.5):
            _stop_all(runners)
            return 0
        failed = [runner for runner in runners if runner.finished.is_set()]
        if failed:
            if stop.wait(EXIT_GRACE_SECONDS):
                _stop_all(runners)
                return 0
            sockets_failed = ", ".join(f"{r.socket} (exit {r.returncode})" for r in failed)
            print(f"ERROR: socket {sockets_failed} exited before every socket mounted; stopping the rest", flush=True)
            _stop_all(runners)
            return 1
        if time.monotonic() > deadline:
            pending = [runner.socket for runner in runners if not runner.mounted.is_set()]
            print(f"ERROR: sockets {pending} did not mount within {args.startup_timeout}s", flush=True)
            _stop_all(runners)
            return 1

    summary = ", ".join(f"socket {plan.socket} {plan.lend_gib} GiB planned" for plan in plans)
    print(f"{READY_MARKER} {len(plans)} socket(s) mounted ({summary})", flush=True)
    while not stop.wait(1.0):
        exited = [runner for runner in runners if runner.finished.is_set()]
        if exited and not stop.wait(EXIT_GRACE_SECONDS):
            sockets_exited = ", ".join(f"{r.socket} (exit {r.returncode})" for r in exited)
            print(f"ERROR: store for socket {sockets_exited} exited; stopping the rest", flush=True)
            _stop_all(runners)
            return 1
    _stop_all(runners)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)

    sup = commands.add_parser("supervise", help="lend every socket's DRAM and hold the stores until SIGTERM")
    sup.add_argument("--lend-gib-per-socket", type=int, required=True, help="GiB each socket lends at most")
    sup.add_argument("--reserve-gib-per-socket", type=int, default=64, help="GiB each socket keeps for the node")
    sup.add_argument("--min-lend-gib", type=int, default=32, help="fail when a socket can lend less")
    sup.add_argument("--sockets", default="auto", help="'auto' (NUMA nodes with CPUs) or a comma-separated list")
    sup.add_argument("--no-reclaim-page-cache", dest="reclaim_page_cache", action="store_false")
    sup.add_argument("--local-buffer-size", type=int, default=16 << 20, help="bytes of each store's local buffer")
    sup.add_argument("--startup-timeout", type=int, default=600, help="seconds for every socket to mount")
    sup.add_argument("--node-root", default=NODE_ROOT, help=argparse.SUPPRESS)

    rec = commands.add_parser("reclaim", help="touch and free socket-bound anonymous memory (run under numactl)")
    rec.add_argument("--socket", type=int, required=True)
    rec.add_argument("--bytes", type=int, required=True)

    srv = commands.add_parser("serve", help="mount one socket's EGM segment until SIGTERM (run under numactl)")
    srv.add_argument("--socket", type=int, required=True)
    srv.add_argument("--bytes", type=int, required=True)
    srv.add_argument("--min-bytes", type=int, required=True)
    srv.add_argument("--local-buffer-size", type=int, required=True)
    srv.add_argument("--node-root", default=NODE_ROOT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "reclaim":
        return reclaim(args.socket, args.bytes)
    if args.command == "serve":
        return serve(args)
    return supervise(args)


if __name__ == "__main__":
    sys.exit(main())
