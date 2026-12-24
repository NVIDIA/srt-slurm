# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``srtctl runtime``: list, inspect and gc over a cache built from local archives."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from srtctl.cli import submit
from srtctl.core.provision import MANIFEST_FILENAME, provision
from srtctl.core.schema import RuntimeConfig
from tests.test_provision import _tarball


def _build(tmp_path: Path, name: str, *, unused_days: int = 0) -> Path:
    """A cached environment providing the command ``name``, last used ``unused_days`` ago."""
    url, sha256 = _tarball(tmp_path / f"{name}.tar.gz", {name: "#!/bin/sh\n"})
    env = provision(RuntimeConfig.Schema().load({"archives": {"url": url, "sha256": sha256}}), scratch=tmp_path)
    env.release()
    manifest = json.loads((env.prefix / MANIFEST_FILENAME).read_text())
    used = datetime.now(timezone.utc) - timedelta(days=unused_days)
    manifest["last_used"] = used.strftime("%Y-%m-%dT%H:%M:%SZ")
    (env.prefix / MANIFEST_FILENAME).write_text(json.dumps(manifest))
    return env.prefix


@pytest.fixture
def srtctl(monkeypatch, capsys):
    def run(*args: str) -> tuple[int, str, str]:
        monkeypatch.setattr("sys.argv", ["srtctl", "runtime", *args])
        capsys.readouterr()
        with pytest.raises(SystemExit) as excinfo:
            submit.main()
        out, err = capsys.readouterr()
        return int(excinfo.value.code or 0), out, err

    return run


def test_list_is_newest_first(srtctl, tmp_path):
    old = _build(tmp_path, "old", unused_days=5)
    new = _build(tmp_path, "new")
    code, out, _ = srtctl("list")
    assert code == 0
    assert [line.split()[0] for line in out.splitlines()] == ["ID", new.name, old.name]
    assert "new.tar.gz" in out
    rows = json.loads(srtctl("list", "--json")[1])
    assert [(row["id"], row["source"], row["complete"]) for row in rows] == [
        (new.name, "archives", True),
        (old.name, "archives", True),
    ]


def test_an_empty_cache_lists_nothing(srtctl):
    code, out, _ = srtctl("list")
    assert code == 0 and out.startswith("No runtimes in ")


def test_inspect_takes_a_unique_prefix(srtctl, tmp_path):
    prefix = _build(tmp_path, "tool")
    code, out, _ = srtctl("inspect", prefix.name[:6])
    manifest = json.loads(out)
    assert code == 0
    assert (manifest["id"], manifest["prefix"], manifest["source"]) == (prefix.name, str(prefix), "archives")
    assert list(manifest["binaries"]) == ["tool"]
    code, _, err = srtctl("inspect", "nope")
    assert code == 1 and "matches no runtime" in err


def test_gc_deletes_what_is_unused_and_unfinished_builds(srtctl, tmp_path):
    fresh = _build(tmp_path, "fresh", unused_days=10)
    old = _build(tmp_path, "old", unused_days=40)
    broken = _build(tmp_path, "broken")
    (broken / ".complete").unlink()

    staging = old.parent / f".staging-{'a' * 16}-x1"
    staging.mkdir()
    (staging / "partial").write_text("x" * 4096)

    code, planned, _ = srtctl("gc", "--dry-run")
    assert code == 0 and planned.count("Would delete") == 3 and old.exists() and broken.exists() and staging.exists()
    assert f"archives/{staging.name} (4 KiB) (unfinished build)" in planned and "\nTotal: " in planned

    code, out, _ = srtctl("gc")
    assert code == 0 and out == planned.replace("Would delete", "Deleted")
    assert fresh.exists() and not old.exists() and not broken.exists() and not staging.exists()

    assert "Nothing to delete" in srtctl("gc", "--unused-days", "11")[1]
    srtctl("gc", "--unused-days", "9")
    assert not fresh.exists()


def test_gc_with_zero_days_ignores_age(srtctl, tmp_path):
    prefix = _build(tmp_path, "tool")
    assert srtctl("gc", "--unused-days", "0")[0] == 0
    assert not prefix.exists()
