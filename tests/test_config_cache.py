# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Repeated cluster lookups, schema reuse and plain YAML compatibility."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from srtctl.core import config, yaml_io
from srtctl.core.schema import ClusterConfig, SrtConfig, cached_schema


def test_cluster_cache_returns_independent_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "srtslurm.yaml"
    path.write_text("containers: {engine: /test.sqsh}\n")
    monkeypatch.setenv("SRTSLURM_CONFIG", str(path))

    with patch.object(config, "yaml_load", wraps=yaml_io.yaml_load) as read:
        first = config.load_cluster_config()
        assert first is not None
        first["containers"]["engine"] = "changed"
        first["cluster"] = "changed"
        second = config.load_cluster_config()
        assert second is not None and second is not first
        assert second["containers"] == {"engine": "/test.sqsh"}
        assert second["cluster"] is None
        read.assert_called_once()

        config.clear_cluster_config_cache()
        assert config.load_cluster_config() == second
        assert read.call_count == 2


def test_cluster_cache_tracks_file_metadata_and_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "srtslurm.yaml"
    monkeypatch.setattr(config, "find_cluster_config_path", lambda: path)
    path.write_text("cluster: alpha\n")
    assert config.get_srtslurm_setting("cluster") == "alpha"

    # Only the timestamp changes, then only the size.
    stamp = path.stat().st_mtime_ns + 2_000_000_000
    path.write_text("cluster: bravo\n")
    os.utime(path, ns=(stamp, stamp))
    assert config.get_srtslurm_setting("cluster") == "bravo"
    path.write_text("cluster: charlie\n")
    os.utime(path, ns=(stamp, stamp))
    assert config.get_srtslurm_setting("cluster") == "charlie"

    # A new path with identical metadata must not reuse the previous file's values.
    path = tmp_path / "other.yaml"
    path.write_text("cluster: another\n")
    os.utime(path, ns=(stamp, stamp))
    assert config.get_srtslurm_setting("cluster") == "another"
    path.unlink()
    assert config.load_cluster_config() is None


def test_cluster_cache_retries_failed_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "srtslurm.yaml"
    path.write_text("cluster: working\n")
    monkeypatch.setenv("SRTSLURM_CONFIG", str(path))
    with patch.object(config, "yaml_load", side_effect=OSError("temporary read failure")):
        assert config.load_cluster_config() is None
    assert config.get_srtslurm_setting("cluster") == "working"


def test_default_schemas_are_reused() -> None:
    for schema in (SrtConfig.Schema, ClusterConfig.Schema):
        assert cached_schema(schema) is cached_schema(schema)
        assert cached_schema(schema) is not schema()


@pytest.mark.parametrize("sort_keys", [True, False])
def test_plain_yaml_matches_python_safe_codec(sort_keys: bool) -> None:
    data = {
        "schema": 2,
        "roles": {"agg": {"env": {"X": "yes", "Y": "0123"}, "args": [1, 0.5, False, None]}},
        "command": "echo hello\necho world\n",
        "description": "café",
    }
    expected = yaml.safe_dump(data, sort_keys=sort_keys)
    assert yaml_io.yaml_dump(data, sort_keys=sort_keys) == expected
    assert yaml_io.yaml_load(expected) == yaml.safe_load(expected) == data
    with pytest.raises(yaml.constructor.ConstructorError):
        yaml_io.yaml_load("!!python/tuple [1, 2]")


def test_plain_yaml_without_libyaml(monkeypatch: pytest.MonkeyPatch) -> None:
    # Load a separate copy to leave the process-wide codec and plan dumper untouched.
    import runpy

    monkeypatch.setattr(yaml, "__with_libyaml__", False)
    fallback = runpy.run_path(yaml_io.__file__)
    assert fallback["SafeLoader"] is yaml.SafeLoader
    assert fallback["SafeDumper"] is yaml.SafeDumper
    data = {"key": ["true", 1, False]}
    assert fallback["yaml_load"](fallback["yaml_dump"](data)) == data
