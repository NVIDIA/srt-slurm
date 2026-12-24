# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check optional dependency boundaries and the installed core wheel."""

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from srtctl._toml import tomllib
from srtctl.dsight.metrics import batches

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("package", "module", "extra"),
    [
        ("mcp", "srtctl.mcp.server", "mcp"),
        ("questionary", "srtctl.cli.interactive", "interactive"),
    ],
)
def test_missing_cli_dependency(monkeypatch: pytest.MonkeyPatch, package: str, module: str, extra: str) -> None:
    # The full test suite can already have imported the server and its submodules.
    for name in list(sys.modules):
        if name == module or name.startswith(package + "."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(ImportError) as error:
        importlib.import_module(module)
    assert f"uv pip install 'srtctl[{extra}]'" in str(error.value)
    assert f"uv sync --no-dev --extra {extra}" in str(error.value)


@pytest.mark.parametrize("suffix", [".parquet", ".arrow"])
def test_missing_pyarrow(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, suffix: str) -> None:
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    path = tmp_path / f"metrics{suffix}"
    path.touch()
    with pytest.raises(ImportError) as error:
        list(batches(path))
    assert "uv pip install 'srtctl[dsight]'" in str(error.value)
    assert "uv sync --no-dev --extra dsight" in str(error.value)


def test_toml_reader() -> None:
    assert tomllib.__name__ == ("tomllib" if sys.version_info >= (3, 11) else "tomli")
    assert tomllib.loads('[[endpoints]]\nname = "gpu"') == {"endpoints": [{"name": "gpu"}]}


@pytest.mark.packaging
def test_core_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Install the wheel in a new environment with no extras or editable imports."""
    monkeypatch.delenv("PYTHONPATH", raising=False)
    env = tmp_path / "venv"
    bin_dir = env / "bin"
    python = bin_dir / "python"
    subprocess.run(["uv", "venv", "--offline", "--python", sys.executable, env], check=True)
    subprocess.run(["uv", "pip", "install", "--python", python, "."], cwd=ROOT, check=True)

    def cli(*args: str) -> str:
        return subprocess.check_output([bin_dir / "srtctl", *args], cwd=tmp_path, text=True)

    recipe = ROOT / "examples/sglang/dynamo-agg.yaml"
    assert "dry-run" in cli("--help")
    assert "apply" in cli("apply", "--help")
    assert "#SBATCH" in cli("dry-run", "-f", str(recipe))
    assert "render" in cli("render", "--help")
    subprocess.run(
        [
            python,
            "-c",
            """
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from srtctl import SrtConfig
from srtctl.analysis.power_energy_report import windowed_energy
from srtctl.cli import do_sweep

for package in ("matplotlib", "mcp", "pyarrow", "questionary"):
    assert find_spec(package) is None, package
assert (find_spec("tomli") is not None) == (sys.version_info < (3, 11))
assert SrtConfig.from_yaml(Path(sys.argv[1])).name
assert windowed_energy("gpu", np.array([0., 1.]), np.array([2., 4.]), 0, 1).joules == 3
""",
            recipe,
        ],
        cwd=tmp_path,
        check=True,
    )

    report = tmp_path / "report"
    cli("dsight", "build", str(ROOT / "examples/dsight/fit-session"), "-o", str(report))
    assert json.loads(cli("dsight", "query", str(report), "summary"))["meta"]["duration"] > 0

    # Without a client, DSight reads raw timestamps to determine the report window.
    logs = tmp_path / "logs"
    captures = logs / "tachometer/local"
    captures.mkdir(parents=True)
    (captures / "final.parquet").touch()
    result = subprocess.run(
        [bin_dir / "srtctl", "dsight", "build", logs, "-o", tmp_path / "raw"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "srtctl[dsight]" in json.loads(result.stderr)["error"]

    for command, extra in (("srtctl", "interactive"), ("srtctl-i", "interactive"), ("srtctl-mcp", "mcp")):
        result = subprocess.run(
            [bin_dir / command], cwd=tmp_path, text=True, capture_output=True, timeout=10, check=False
        )
        assert result.returncode != 0
        assert f"srtctl[{extra}]" in result.stderr
        assert "Traceback" not in result.stderr
