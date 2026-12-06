#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a command bound to one NUMA node: ``numactl --cpunodebind=N --membind=N <command>``.

Usage: ``numa_exec.py [--no-membind] <node> <command> [args...]`` (``options.numa`` of the
``mooncake-master`` and ``mooncake-store`` services).

Many service images (the ROCm ATOM images among them) ship no numactl. CPU affinity
and an MPOL_BIND memory policy both survive execve, so this sets them on itself and
execs the command. A port of ROCm/ATOM ``.github/scripts/atomesh/numa_exec.py``
(6858df15e), plus ``--no-membind`` for a container that refuses set_mempolicy.

Docker's default seccomp profile refuses set_mempolicy without CAP_SYS_NICE
(srtctl's docker launcher passes ``--cap-add SYS_NICE``). A ``mooncake_client`` from
Mooncake 206d634 on keeps its RDMA segment on the bound node when its NICs allow
it. Standard library only. Every failure exits 2 with one line on stderr.
"""

from __future__ import annotations

import ctypes
import errno
import os
import platform
import sys
from typing import NoReturn

NODE_ROOT = "/sys/devices/system/node"
# linux/mempolicy.h
MPOL_BIND = 2
# set_mempolicy has no glibc wrapper and libnuma is not guaranteed (asm/unistd_64.h, asm-generic/unistd.h).
SET_MEMPOLICY_SYSCALL = {"x86_64": 238, "aarch64": 237}
ULONG_BITS = ctypes.sizeof(ctypes.c_ulong) * 8
USAGE = "usage: numa_exec.py [--no-membind] <numa-node> <command> [args...]"


def die(message: str) -> NoReturn:
    print(message, file=sys.stderr, flush=True)
    raise SystemExit(2)


def parse_cpulist(text: str) -> set[int]:
    """Parse a sysfs cpulist such as ``0-63,128-191`` into CPU ids."""
    cpus: set[int] = set()
    for part in text.strip().split(","):
        if not part:
            continue
        first, _, last = part.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def format_cpulist(cpus: set[int]) -> str:
    """The inverse of ``parse_cpulist``, for the log line."""
    ranges: list[str] = []
    for cpu in sorted(cpus):
        if ranges and cpu == int(ranges[-1].rpartition("-")[2]) + 1:
            ranges[-1] = f"{ranges[-1].partition('-')[0]}-{cpu}"
        else:
            ranges.append(str(cpu))
    return ",".join(ranges)


def node_cpus(node: int) -> set[int]:
    path = f"{NODE_ROOT}/node{node}/cpulist"
    try:
        with open(path) as f:
            return parse_cpulist(f.read())
    except FileNotFoundError:
        die(f"numa_exec: NUMA node {node} does not exist ({path})")


def bind_cpus(node: int) -> set[int]:
    """Pin this process to the node's CPUs that its cpuset allows; returns them."""
    # A container cpuset can hide part of the node; keep only allowed CPUs.
    cpus = node_cpus(node) & os.sched_getaffinity(0)
    if not cpus:
        die(f"numa_exec: node {node} has no CPUs in this process's affinity mask")
    os.sched_setaffinity(0, cpus)
    return cpus


def bind_memory(node: int) -> None:
    """Set an MPOL_BIND policy to ``node`` on this process."""
    syscall_nr = SET_MEMPOLICY_SYSCALL.get(platform.machine())
    if syscall_nr is None:
        die(f"numa_exec: unsupported architecture {platform.machine()}")
    words = node // ULONG_BITS + 1
    mask = (ctypes.c_ulong * words)()
    mask[node // ULONG_BITS] = 1 << (node % ULONG_BITS)
    libc = ctypes.CDLL(None, use_errno=True)
    # The kernel reads maxnode - 1 bits.
    maxnode = ctypes.c_ulong(words * ULONG_BITS + 1)
    if libc.syscall(syscall_nr, MPOL_BIND, mask, maxnode) == 0:
        return
    err = ctypes.get_errno()
    hint = ""
    if err == errno.EPERM:
        hint = (
            " (needs CAP_SYS_NICE under docker, which srtctl's docker launcher adds with --cap-add SYS_NICE;"
            " or set options.numa: {node: N, membind: false})"
        )
    elif err == errno.EINVAL:
        hint = " (is the node outside this container's cpuset.mems?)"
    die(f"numa_exec: set_mempolicy(MPOL_BIND, node {node}) failed: {os.strerror(err)}{hint}")


def main(argv: list[str]) -> NoReturn:
    membind = True
    if argv[:1] == ["--no-membind"]:
        membind = False
        argv = argv[1:]
    if len(argv) < 2 or not argv[0].isdigit():
        die(USAGE)
    node, command = int(argv[0]), argv[1:]
    cpus = bind_cpus(node)
    if membind:
        bind_memory(node)
    print(f"numa_exec: node {node} cpus={format_cpulist(cpus)} membind={str(membind).lower()}", flush=True)
    try:
        os.execvp(command[0], command)
    except OSError as exc:
        die(f"numa_exec: cannot exec {command[0]}: {exc.strerror}")


if __name__ == "__main__":
    main(sys.argv[1:])
