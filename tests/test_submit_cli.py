# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from srtctl.cli import submit as submit_cli
from srtctl.core import config
from srtctl.core.config import load_config

MINIMAL_DRY_RUN_CONFIG = {
    "schema": 2,
    "name": "stdin-dry-run",
    "model": {
        "path": "hf:fake/mock-model",
        "container": "nvcr.io/fake:latest",
        "precision": "fp8",
    },
    "resources": {"gpu_type": "h100", "gpus_per_node": 8},
    "engine": "sglang",
    "roles": {"agg": {"nodes": 1, "workers": 1}},
    "frontend": {
        "type": "sglang-router",
        "enable_multiple_frontends": False,
    },
    "benchmark": {"type": "custom", "command": "echo stdin-dry-run"},
}


def test_dry_run_accepts_dash_stdin(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["srtctl", "dry-run", "-f", "-"],
    )
    monkeypatch.setattr(sys, "stdin", StringIO(yaml.safe_dump(MINIMAL_DRY_RUN_CONFIG)))

    submit_cli.main()

    output = capsys.readouterr().out
    assert "DRY-RUN" in output
    assert "stdin-dry-run" in output


def test_dry_run_empty_stdin_fails_cleanly(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["srtctl", "dry-run", "-f", "/dev/stdin"],
    )
    monkeypatch.setattr(sys, "stdin", StringIO(""))

    with pytest.raises(SystemExit) as exc_info:
        submit_cli.main()

    assert exc_info.value.code == 1
    error = capsys.readouterr().out
    assert "No YAML received on stdin" in error
    assert "NoneType" not in error


def test_apply_rejects_removed_bash_flag(monkeypatch, tmp_path: Path, capsys) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(MINIMAL_DRY_RUN_CONFIG))
    monkeypatch.setattr(sys, "argv", ["srtctl", "apply", "-f", str(config_path), "--bash"])

    with pytest.raises(SystemExit) as exc_info:
        submit_cli.main()

    assert exc_info.value.code == 2
    assert "unrecognized arguments: --bash" in capsys.readouterr().err


def test_load_config_rejects_empty_yaml(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("")

    with pytest.raises(ValueError, match="YAML file is empty"):
        load_config(path)


def test_render_override_uses_patchable_submit_helpers(tmp_path: Path) -> None:
    path = tmp_path / "recipe.yaml"
    base = {**MINIMAL_DRY_RUN_CONFIG, "extra_mount": [f"{tmp_path}:/data"]}
    path.write_text(yaml.safe_dump({"schema": base.pop("schema"), "base": base, "override_a": {"name": "a"}}))

    with (
        patch("srtctl.cli.submit.generate_override_configs", wraps=config.generate_override_configs) as generate,
        patch("srtctl.cli.submit.resolve_config_with_defaults", wraps=config.resolve_config_with_defaults) as resolve,
        patch("srtctl.cli.submit.cluster_port_bases", return_value={}) as ports,
        patch("srtctl.cli.submit.write_git_state_snapshot") as snapshot,
        patch("srtctl.cli.submit.validate_setup"),
        patch("srtctl.cli.submit.write_launch_plan"),
    ):
        submit_cli.submit_override(path, selector="base", render_dir=tmp_path / "out", enforce_preflight=False)

    generate.assert_called_once()
    resolve.assert_called_once()
    ports.assert_called()
    snapshot.assert_called_once()


def test_check_uses_patchable_fingerprint_helpers(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["srtctl", "check", str(tmp_path)])
    with (
        patch("srtctl.cli.submit.capture_fingerprint", return_value={}) as capture,
        patch("srtctl.cli.submit.load_lockfile_fingerprints", return_value={}) as load,
        pytest.raises(SystemExit) as exc,
    ):
        submit_cli.main()
    assert exc.value.code == 0
    load.assert_called_once_with(tmp_path)
    capture.assert_called_once_with()
