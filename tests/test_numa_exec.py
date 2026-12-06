# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``runtime_scripts/numa_exec.py``: the stdlib NUMA binder behind ``options.numa``."""

from __future__ import annotations

import ctypes
import errno
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "src" / "srtctl" / "runtime_scripts" / "numa_exec.py"


def _load() -> ModuleType:
    """By path, as the container runs it (``python3 /srtctl-runtime/numa_exec.py``)."""
    spec = importlib.util.spec_from_file_location("numa_exec_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def numa(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The module with a fake two-node sysfs, affinity calls, libc and execvp recorded."""
    module = _load()
    for node, cpus in ((0, "0-3,8-11"), (1, "4-7,12-15")):
        (tmp_path / f"node{node}").mkdir()
        (tmp_path / f"node{node}" / "cpulist").write_text(cpus + "\n")
    calls = SimpleNamespace(affinity=None, syscall=None, execvp=None, errno=0, result=0)

    class Libc:
        def syscall(self, number, mode, mask, maxnode):
            calls.syscall = (number, mode, list(mask), maxnode.value)
            return calls.result

    def execvp(file, args):
        calls.execvp = (file, list(args))
        raise SystemExit(0)

    monkeypatch.setattr(module, "NODE_ROOT", str(tmp_path))
    monkeypatch.setattr(module.os, "sched_getaffinity", lambda pid: set(range(14)))
    monkeypatch.setattr(module.os, "sched_setaffinity", lambda pid, cpus: setattr(calls, "affinity", set(cpus)))
    monkeypatch.setattr(module.os, "execvp", execvp)
    monkeypatch.setattr(module.ctypes, "CDLL", lambda name, use_errno: Libc())
    monkeypatch.setattr(module.ctypes, "get_errno", lambda: calls.errno)
    monkeypatch.setattr(module.platform, "machine", lambda: "x86_64")
    calls.module = module
    return calls


def test_parse_and_format_cpulist() -> None:
    module = _load()
    assert module.parse_cpulist("0-3,8,10-11\n") == {0, 1, 2, 3, 8, 10, 11}
    assert module.parse_cpulist("") == set()
    assert module.format_cpulist({0, 1, 2, 3, 8, 10, 11}) == "0-3,8,10-11"


def test_binds_the_allowed_cpus_and_memory_then_execs(numa, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        numa.module.main(["1", "mooncake_client", "--port=8720"])
    assert exit_info.value.code == 0
    assert numa.affinity == {4, 5, 6, 7, 12, 13}  # node 1's CPUs inside this process's mask
    bits = ctypes.sizeof(ctypes.c_ulong) * 8
    assert numa.syscall == (238, numa.module.MPOL_BIND, [1 << 1], bits + 1)
    assert numa.execvp == ("mooncake_client", ["mooncake_client", "--port=8720"])
    assert capsys.readouterr().out == "numa_exec: node 1 cpus=4-7,12-13 membind=true\n"


def test_no_membind_skips_set_mempolicy(numa) -> None:
    with pytest.raises(SystemExit):
        numa.module.main(["--no-membind", "0", "mooncake_master"])
    assert numa.affinity == {0, 1, 2, 3, 8, 9, 10, 11}
    assert numa.syscall is None
    assert numa.execvp == ("mooncake_master", ["mooncake_master"])


def test_eperm_names_cap_sys_nice(numa, capsys: pytest.CaptureFixture[str]) -> None:
    numa.result, numa.errno = -1, errno.EPERM
    with pytest.raises(SystemExit) as exit_info:
        numa.module.main(["0", "true"])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "set_mempolicy(MPOL_BIND, node 0) failed" in err and "CAP_SYS_NICE" in err and "membind: false" in err
    assert numa.execvp is None


@pytest.mark.parametrize(
    ("argv", "machine", "message"),
    [
        (["0", "true"], "riscv64", "unsupported architecture riscv64"),
        (["7", "true"], "x86_64", "NUMA node 7 does not exist"),
        (["0"], "x86_64", "usage: numa_exec.py"),
        (["zero", "true"], "x86_64", "usage: numa_exec.py"),
    ],
    ids=["arch", "node", "no-command", "not-a-node"],
)
def test_failures_exit_2(numa, capsys, monkeypatch, argv, machine, message) -> None:
    monkeypatch.setattr(numa.module.platform, "machine", lambda: machine)
    with pytest.raises(SystemExit) as exit_info:
        numa.module.main(argv)
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err
    assert numa.execvp is None


def test_cpuset_without_the_node_exits_2(numa, capsys, monkeypatch) -> None:
    monkeypatch.setattr(numa.module.os, "sched_getaffinity", lambda pid: {0, 1})
    with pytest.raises(SystemExit) as exit_info:
        numa.module.main(["1", "true"])
    assert exit_info.value.code == 2
    assert "node 1 has no CPUs in this process's affinity mask" in capsys.readouterr().err
