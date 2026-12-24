# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import boundaries and compatibility of the command-line entry point."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize("action", ["srtctl", "srtctl.core", "srtctl.cli.submit", "--help", "--version"])
def test_lightweight_imports(action: str) -> None:
    # Check in a fresh interpreter: pytest collection already imports most of these modules.
    code = """
import importlib
import sys
if sys.argv[1].startswith("--"):
    from srtctl.cli.submit import main
    try:
        main()
    except SystemExit as exc:
        assert exc.code == 0
else:
    importlib.import_module(sys.argv[1])
heavy = {
    "requests", "pydantic", "marshmallow", "rich", "unittest.mock", "yaml",
    "srtctl.backends", "srtctl.launch_plan", "srtctl.status_server", "srtctl.core.image_bake",
    "srtctl.core.config", "srtctl.core.schema", "srtctl.core.validation", "srtctl.core.runtime", "srtctl.core.slurm",
}
assert not heavy.intersection(sys.modules), sorted(heavy.intersection(sys.modules))
"""
    result = subprocess.run([sys.executable, "-c", code, action], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_lazy_package_submodules() -> None:
    code = """
import importlib
import sys
import srtctl
assert "srtctl.core" not in sys.modules
core = srtctl.core
assert "srtctl.core.config" not in sys.modules
for package, names in (
    (core, "config schema slurm runtime processes topology health formatting ip_utils"),
    (srtctl, "core backends logging_utils version"),
):
    assert set(names.split()) <= set(dir(package))
    for name in names.split():
        assert getattr(package, name) is importlib.import_module(f"{package.__name__}.{name}")
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_lazy_exports() -> None:
    import srtctl
    import srtctl.core
    from srtctl import SrtConfig, load_config
    from srtctl.core import SrtConfig as CoreConfig
    from srtctl.core import load_config as core_load
    from srtctl.core.config import load_config as original_load
    from srtctl.core.schema import SrtConfig as original_config

    assert SrtConfig is CoreConfig is original_config
    assert load_config is core_load is original_load
    for package in (srtctl, srtctl.core):
        assert set(package.__all__) <= set(dir(package))
        for name in package.__all__:
            value = getattr(package, name)
            assert value is vars(package)[name]
            if name in srtctl.__all__ and name in srtctl.core.__all__:
                assert value is getattr(srtctl.core, name)
        with pytest.raises(AttributeError):
            _ = package.unknown_export


def test_building_parser_does_not_query_git(monkeypatch: pytest.MonkeyPatch) -> None:
    from srtctl.cli.submit import build_parser

    def unexpected_git(*args, **kwargs):
        pytest.fail("building the parser must not look up the checkout revision")

    monkeypatch.setattr(subprocess, "run", unexpected_git)
    build_parser()
