# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SampleTail: read a growing CSV once, and notice when it is no longer the same file."""

from dataclasses import fields
from functools import partial

import numpy as np
import pytest

from srtctl.analysis.incremental_power import SampleTail
from srtctl.analysis.power_energy_report import (
    CpuSampleAccumulator,
    GpuSampleAccumulator,
    SampleAccumulator,
    load_cpu_samples,
    load_gpu_samples,
)
from srtctl.core.power.cpu_rails import COMPONENT_RAIL_COLUMN_NAMES

ROLES = {("n0", 0): {"prefill"}, ("n1", 0): {"prefill", "decode"}}
GPU_CSV = "timestamp_unix,hostname,gpu_index,power_w,gpu_util_pct,sm_active\n" + "".join(
    f"{1000 + tick / 10},n{host},{gpu},{100 + tick * 1.1 + gpu},{'' if tick % 3 else tick},0.{tick}\n"
    for tick in range(12)
    for host in range(2)
    for gpu in range(2)
)
RAILS = ",".join(COMPONENT_RAIL_COLUMN_NAMES)
WIDE_CPU_CSV = f"timestamp_unix,hostname,source,socket_id,power_w,total_power_w,{RAILS}\n" + "".join(
    f"{1000 + tick},n0,dcgm,{socket},{50 + tick + socket},{101 + 2 * tick}{',' * len(COMPONENT_RAIL_COLUMN_NAMES)}\n"
    for tick in range(8)
    for socket in range(2)
)
LEGACY_CPU_CSV = "timestamp_unix,hostname,source,sensor,socket_id,power_w,total_power_w\n" + "".join(
    f"{1000 + tick},n0,acpi,{sensor},0,{watts + tick},\n"
    for tick in range(8)
    for sensor, watts in (("CPU Power Socket 0", 50), ("Grace Power Socket 0", 100))
)


class Rows(SampleAccumulator[list]):
    """Records the rows it is handed, so a test can see what was parsed and when."""

    def __init__(self, parsed=None):
        self.rows = []
        self.parsed = parsed if parsed is not None else []

    def add(self, reader):
        for row in reader:
            if row["a"] == "bad":
                raise ValueError("bad row")
            self.rows.append((row["a"], row["b"]))
            self.parsed.append(row["a"])

    def samples(self):
        return list(self.rows)


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "samples.csv"
    path.write_text("a,b\n1,2\n")
    return path


def append(path, text):
    with path.open("a", newline="") as handle:
        handle.write(text)


def assert_same_samples(actual, expected):
    def plain(value):
        if isinstance(value, dict):
            return {key: plain(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return tuple(plain(item) for item in value)
        return value.tolist() if isinstance(value, np.ndarray) else value

    for field in fields(expected):
        assert plain(getattr(actual, field.name)) == plain(getattr(expected, field.name)), field.name


def test_each_poll_parses_only_appended_rows(csv_file):
    parsed = []
    tail = SampleTail(csv_file, partial(Rows, parsed))

    assert tail.poll() == [("1", "2")]
    append(csv_file, "3,4\n5,6\n")
    assert tail.poll() == [("1", "2"), ("3", "4"), ("5", "6")]
    assert tail.poll() == [("1", "2"), ("3", "4"), ("5", "6")]
    assert parsed == ["1", "3", "5"]


def test_torn_final_row_is_withheld_until_it_is_complete(csv_file):
    tail = SampleTail(csv_file, Rows)

    append(csv_file, "3,")
    assert tail.poll() == [("1", "2")]
    append(csv_file, "4")
    assert tail.poll() == [("1", "2")]
    append(csv_file, "4\n5,")
    assert tail.poll() == [("1", "2"), ("3", "44")]


def test_file_with_no_newline_at_all_yields_nothing_until_the_header_completes(tmp_path):
    path = tmp_path / "samples.csv"
    path.write_text("a,")
    tail = SampleTail(path, Rows)

    assert tail.poll() == []
    append(path, "b\n")
    assert tail.poll() == []
    append(path, "1,2\n")
    assert tail.poll() == [("1", "2")]


@pytest.mark.parametrize(
    "rewritten",
    [
        "a,b\n",
        "a,b\n9,9\n",
        "a,b\n9,9\n8,8\n7,7\n6,6\n",
        "b,a\n1,2\n3,4\n5,6\n",
        "",
    ],
    ids=["truncated-to-header", "shorter", "outgrew-the-old-offset", "header-changed", "emptied"],
)
@pytest.mark.parametrize("new_inode", [False, True])
def test_a_rewritten_file_is_reloaded_in_full(csv_file, rewritten, new_inode):
    append(csv_file, "3,4\n")
    tail = SampleTail(csv_file, Rows)
    assert len(tail.poll()) == 2

    if new_inode:
        replacement = csv_file.with_name("replacement")
        replacement.write_text(rewritten)
        replacement.replace(csv_file)
    else:
        csv_file.write_text(rewritten)

    assert tail.poll() == SampleTail(csv_file, Rows).poll()
    append(csv_file, "a,b\n0,0\n" if not rewritten else "0,0\n")
    assert tail.poll() == SampleTail(csv_file, Rows).poll()


def test_a_replaced_file_with_the_same_prefix_is_reloaded(csv_file):
    parsed = []
    tail = SampleTail(csv_file, partial(Rows, parsed))
    tail.poll()
    replacement = csv_file.with_name("replacement")
    replacement.write_text("a,b\n1,2\n3,4\n")
    replacement.replace(csv_file)

    assert tail.poll() == [("1", "2"), ("3", "4")]
    assert parsed == ["1", "1", "3"]


def test_a_failed_batch_is_not_counted_twice(csv_file):
    tail = SampleTail(csv_file, Rows)
    tail.poll()
    append(csv_file, "3,4\nbad,0\n")
    for _ in range(2):
        with pytest.raises(ValueError, match="bad row"):
            tail.poll()

    csv_file.write_text("a,b\n1,2\n3,4\n5,6\n")
    assert tail.poll() == [("1", "2"), ("3", "4"), ("5", "6")]


@pytest.mark.parametrize("step", [1, 7, 64, 500])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize(
    ("text", "accumulator", "load"),
    [
        (GPU_CSV, partial(GpuSampleAccumulator, None), partial(load_gpu_samples, roles=None)),
        (GPU_CSV, partial(GpuSampleAccumulator, ROLES), partial(load_gpu_samples, roles=ROLES)),
        (WIDE_CPU_CSV, CpuSampleAccumulator, load_cpu_samples),
        (LEGACY_CPU_CSV, CpuSampleAccumulator, load_cpu_samples),
    ],
    ids=["gpu", "gpu-roles", "cpu-wide", "cpu-legacy"],
)
def test_growth_in_arbitrary_byte_steps_matches_a_full_load(tmp_path, text, accumulator, load, newline, step):
    raw = text.replace("\n", newline).encode()
    path = tmp_path / "samples.csv"
    path.write_bytes(b"")
    tail = SampleTail(path, accumulator)
    for start in range(0, len(raw), step):
        with path.open("ab") as handle:
            handle.write(raw[start : start + step])
        tail.poll()

    expected = load(path)
    assert expected.per_node or expected.per_socket
    assert_same_samples(tail.poll(), expected)
