# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from pathlib import Path

import pytest

from srtctl.core.jsonl_log import JsonlLog


def test_append_writes_line_and_prefixed_stdout_copy(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "x.jsonl"
    JsonlLog(path, prefix="SRT_X", stdout=True).append({"a": 1})
    assert path.read_text().splitlines() == ['{"a": 1}']
    assert 'SRT_X {"a": 1}' in capsys.readouterr().out


def test_file_off_writes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    JsonlLog(path, prefix="SRT_X", file=False).append({"a": 1})
    assert not path.exists()


def test_rotate_picks_next_free_index(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_text("new\n")
    (tmp_path / "x.1.jsonl").write_text("old\n")
    JsonlLog(path, prefix="SRT_X").rotate()
    assert (tmp_path / "x.2.jsonl").read_text() == "new\n"
    assert not path.exists()


def test_append_never_raises(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("")
    with caplog.at_level(logging.WARNING):
        JsonlLog(blocker / "x.jsonl", prefix="SRT_X").append({"a": 1})
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1
