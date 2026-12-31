"""Tests for staged ai-dynamo wheel helpers."""

import subprocess
import sys
from pathlib import Path

import pytest

from srtctl.runtime_scripts import dynamo_wheels


def test_detect_target_arch_uses_make_setup_compute_arch(monkeypatch, tmp_path: Path):
    """prefetch derives target arch from bin/uv installed by make setup ARCH=..."""
    source_dir = tmp_path / "source"
    source_dir.joinpath("bin").mkdir(parents=True)
    source_dir.joinpath("bin", "uv").touch()

    monkeypatch.setattr(
        dynamo_wheels,
        "_describe_file",
        lambda _path: "ELF 64-bit LSB executable, ARM aarch64",
    )

    assert dynamo_wheels.detect_target_arch(source_dir, env={}) == "aarch64"


def test_download_command_uses_target_arch(tmp_path: Path):
    """pip download is constrained to the compute architecture."""
    command = dynamo_wheels.build_download_command(
        version="1.2.0.dev20260426",
        wheel_dir=tmp_path,
        arch="aarch64",
        python_version="3.12",
        index_url="https://pypi.org/simple",
        extra_index_url="https://pypi.nvidia.com",
    )

    assert "--platform" in command
    assert "manylinux_2_28_aarch64" in command
    assert "manylinux2014_aarch64" in command
    assert "manylinux_2_28_x86_64" not in command
    assert "--python-version" in command
    assert "3.12" in command


def test_prefetch_does_not_accept_runtime_wheel_for_wrong_arch(monkeypatch, tmp_path: Path):
    """An existing x86 runtime wheel does not satisfy an aarch64 prefetch."""
    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    version = "1.2.0.dev20260426"
    (wheel_dir / f"ai_dynamo-{version}-py3-none-any.whl").touch()
    (wheel_dir / f"ai_dynamo_runtime-{version}-cp312-abi3-manylinux_2_28_x86_64.whl").touch()

    calls = []

    def fake_run(command, check):
        assert check is True
        calls.append(command)
        (wheel_dir / f"ai_dynamo_runtime-{version}-cp312-abi3-manylinux_2_28_aarch64.whl").touch()

    monkeypatch.setattr(dynamo_wheels.subprocess, "run", fake_run)

    dynamo_wheels.prefetch(
        env={
            "DYNAMO_VERSION": version,
            "DYNAMO_WHEEL_ARCH": "aarch64",
            "DYNAMO_WHEEL_HOST_DIR": str(wheel_dir),
        }
    )

    assert calls
    assert "manylinux_2_28_aarch64" in calls[0]
    assert (wheel_dir / f"ai_dynamo_runtime-{version}-cp312-abi3-manylinux_2_28_aarch64.whl").exists()


def test_install_requires_runtime_wheel_for_compute_arch(monkeypatch, tmp_path: Path):
    """Install rejects a staged runtime wheel for the wrong compute architecture."""
    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    version = "1.2.0.dev20260426"
    (wheel_dir / f"ai_dynamo-{version}-py3-none-any.whl").touch()
    (wheel_dir / f"ai_dynamo_runtime-{version}-cp312-abi3-manylinux_2_28_x86_64.whl").touch()

    monkeypatch.setattr(dynamo_wheels, "_already_installed", lambda _version: False)

    with pytest.raises(SystemExit, match="aarch64"):
        dynamo_wheels.install(
            env={
                "DYNAMO_VERSION": version,
                "SRTCTL_COMPUTE_ARCH": "aarch64",
                "DYNAMO_WHEEL_DIRS": str(wheel_dir),
            }
        )


@pytest.mark.parametrize(
    ("index_env", "index_url", "extra_index_url"),
    [
        ({}, "https://pypi.org/simple", "https://pypi.nvidia.com"),
        (
            {"DYNAMO_INDEX_URL": "https://packages.example/simple", "DYNAMO_EXTRA_INDEX_URL": "https://gpu.example"},
            "https://packages.example/simple",
            "https://gpu.example",
        ),
    ],
)
def test_install_resolves_dependencies_with_exact_staged_files(
    monkeypatch, tmp_path: Path, index_env: dict[str, str], index_url: str, extra_index_url: str
):
    """Without a staged closure, pip fetches dependencies online and honors index overrides."""
    version = "1.2.0.dev20260426"
    dynamo_wheel = tmp_path / f"ai_dynamo-{version}-py3-none-any.whl"
    runtime_wheel = tmp_path / f"ai_dynamo_runtime-{version}-cp312-abi3-manylinux_2_28_aarch64.whl"
    dynamo_wheel.touch()
    runtime_wheel.touch()
    calls = []
    imports = []

    def fake_run(command, check, env=None):
        assert check is True
        calls.append(command)

    monkeypatch.setattr(dynamo_wheels, "_already_installed", lambda _version: False)
    monkeypatch.setattr(dynamo_wheels.subprocess, "run", fake_run)
    monkeypatch.setattr(dynamo_wheels.importlib, "import_module", imports.append)

    dynamo_wheels.install(
        env={
            "DYNAMO_VERSION": version,
            "DYNAMO_WHEEL_ARCH": "aarch64",
            "DYNAMO_WHEEL_DIRS": str(tmp_path),
            **index_env,
        }
    )

    assert len(calls) == 1
    command = calls[0]
    assert "--no-deps" not in command
    assert "--no-index" not in command
    assert command[command.index("--index-url") + 1] == index_url
    assert command[command.index("--extra-index-url") + 1] == extra_index_url
    assert command[command.index("--find-links") + 1] == str(tmp_path)
    assert "--pre" in command
    assert command[-2:] == [str(runtime_wheel), str(dynamo_wheel)]
    assert imports == ["dynamo.llm"]


VERSION = "1.2.0.dev20260426"
PY = f"{sys.version_info.major}.{sys.version_info.minor}"
DEP_WHEELS = (
    "jax-0.6.2-py3-none-any.whl",
    "tfp_nightly-0.26.0.dev20260626-py2.py3-none-any.whl",
    "Google_Vizier-0.1.24-py3-none-any.whl",
)


def _stage_wheels(wheel_dir: Path, arch: str = "aarch64") -> tuple[Path, Path]:
    wheel_dir.mkdir(parents=True, exist_ok=True)
    dynamo_wheel = wheel_dir / f"ai_dynamo-{VERSION}-py3-none-any.whl"
    runtime_wheel = wheel_dir / f"ai_dynamo_runtime-{VERSION}-cp312-abi3-manylinux_2_28_{arch}.whl"
    dynamo_wheel.touch()
    runtime_wheel.touch()
    return dynamo_wheel, runtime_wheel


def _stage_closure(wheel_dir: Path, python_version: str = PY) -> Path:
    deps_dir = dynamo_wheels.closure_dir(wheel_dir, VERSION, "aarch64", python_version)
    deps_dir.mkdir(parents=True)
    for name in DEP_WHEELS:
        (deps_dir / name).touch()
    (deps_dir / dynamo_wheels.CLOSURE_LOCK_NAME).write_text("jax==0.6.2\n")
    return deps_dir


def _arg_after(command: list[str], flag: str) -> list[str]:
    return [command[i + 1] for i, item in enumerate(command) if item == flag]


def test_prefetch_stages_dependency_closure_with_lock(monkeypatch, tmp_path: Path):
    """prefetch downloads the full closure for the compute platform and writes the resolved versions."""
    wheel_dir = tmp_path / "wheels"
    dynamo_wheel, runtime_wheel = _stage_wheels(wheel_dir)
    calls = []

    def fake_run(command, check):
        assert check is True
        calls.append(command)
        dest = Path(command[command.index("--dest") + 1])
        for name in (*DEP_WHEELS, dynamo_wheel.name, runtime_wheel.name):
            (dest / name).touch()

    monkeypatch.setattr(dynamo_wheels.subprocess, "run", fake_run)

    dynamo_wheels.prefetch(
        env={"DYNAMO_VERSION": VERSION, "DYNAMO_WHEEL_ARCH": "aarch64", "DYNAMO_WHEEL_HOST_DIR": str(wheel_dir)}
    )

    assert len(calls) == 1, "the Dynamo wheels were staged already; only the closure is downloaded"
    command = calls[0]
    assert "--no-deps" not in command
    assert "--only-binary=:all:" in command
    assert _arg_after(command, "--platform") == ["manylinux_2_28_aarch64", "manylinux2014_aarch64"]
    assert _arg_after(command, "--python-version") == ["3.12"]
    assert command[-2:] == [str(runtime_wheel), str(dynamo_wheel)]

    deps_dir = wheel_dir / "deps" / f"{VERSION}-aarch64-cp312"
    lock = (deps_dir / "requirements.lock").read_text().splitlines()
    assert lock[0].startswith("#")
    assert lock[1:] == [
        f"ai-dynamo=={VERSION}",
        f"ai-dynamo-runtime=={VERSION}",
        "google-vizier==0.1.24",
        "jax==0.6.2",
        "tfp-nightly==0.26.0.dev20260626",
    ]
    assert (deps_dir / "jax-0.6.2-py3-none-any.whl").exists()
    assert [path.name for path in deps_dir.parent.iterdir()] == [deps_dir.name], "no staging dirs left behind"


def test_prefetch_skips_when_wheels_and_closure_are_staged(monkeypatch, tmp_path: Path):
    """A complete closure is not downloaded again."""
    wheel_dir = tmp_path / "wheels"
    _stage_wheels(wheel_dir)
    _stage_closure(wheel_dir, "3.12")
    monkeypatch.setattr(dynamo_wheels.subprocess, "run", lambda *a, **k: pytest.fail("nothing to download"))

    dynamo_wheels.prefetch(
        env={"DYNAMO_VERSION": VERSION, "DYNAMO_WHEEL_ARCH": "aarch64", "DYNAMO_WHEEL_HOST_DIR": str(wheel_dir)}
    )


def test_prefetch_replaces_incomplete_closure(monkeypatch, tmp_path: Path):
    """A closure directory without its lock file is restaged, not merged into."""
    wheel_dir = tmp_path / "wheels"
    _stage_wheels(wheel_dir)
    deps_dir = wheel_dir / "deps" / f"{VERSION}-aarch64-cp312"
    deps_dir.mkdir(parents=True)
    (deps_dir / "stale-0.1-py3-none-any.whl").touch()
    calls = []

    def fake_run(command, check):
        calls.append(command)
        dest = Path(command[command.index("--dest") + 1])
        assert dest != deps_dir, "the closure is downloaded into a staging directory first"
        (dest / DEP_WHEELS[0]).touch()

    monkeypatch.setattr(dynamo_wheels.subprocess, "run", fake_run)

    dynamo_wheels.prefetch(
        env={"DYNAMO_VERSION": VERSION, "DYNAMO_WHEEL_ARCH": "aarch64", "DYNAMO_WHEEL_HOST_DIR": str(wheel_dir)}
    )

    assert len(calls) == 1
    assert sorted(path.name for path in deps_dir.iterdir()) == [DEP_WHEELS[0], "requirements.lock"]
    assert (deps_dir / "requirements.lock").read_text().splitlines()[1:] == ["jax==0.6.2"]
    assert [path.name for path in deps_dir.parent.iterdir()] == [deps_dir.name]


def test_prefetch_closure_failure_leaves_no_partial_closure(monkeypatch, tmp_path: Path, capsys):
    """A failed closure download warns and leaves nothing that install would treat as complete."""
    wheel_dir = tmp_path / "wheels"
    _stage_wheels(wheel_dir)

    def fake_run(command, check):
        dest = Path(command[command.index("--dest") + 1])
        (dest / DEP_WHEELS[0]).touch()
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(dynamo_wheels.subprocess, "run", fake_run)

    dynamo_wheels.prefetch(
        env={"DYNAMO_VERSION": VERSION, "DYNAMO_WHEEL_ARCH": "aarch64", "DYNAMO_WHEEL_HOST_DIR": str(wheel_dir)}
    )

    assert "could not stage the ai-dynamo dependency closure" in capsys.readouterr().err
    assert list((wheel_dir / "deps").iterdir()) == []


def test_install_uses_staged_closure_offline(monkeypatch, tmp_path: Path):
    """With a staged closure, install never contacts a package index."""
    wheel_dir = tmp_path / "wheels"
    dynamo_wheel, runtime_wheel = _stage_wheels(wheel_dir)
    deps_dir = _stage_closure(wheel_dir)
    calls = []
    imports = []

    def fake_run(command, check, env=None):
        assert check is True
        calls.append(command)

    monkeypatch.setattr(dynamo_wheels, "_already_installed", lambda _version: False)
    monkeypatch.setattr(dynamo_wheels.subprocess, "run", fake_run)
    monkeypatch.setattr(dynamo_wheels.importlib, "import_module", imports.append)

    dynamo_wheels.install(
        env={
            "DYNAMO_VERSION": VERSION,
            "DYNAMO_WHEEL_ARCH": "aarch64",
            "DYNAMO_WHEEL_DIRS": f"{tmp_path / 'missing'} {wheel_dir}",
        }
    )

    assert len(calls) == 1
    command = calls[0]
    assert "--no-index" in command
    assert "--index-url" not in command
    assert "--extra-index-url" not in command
    assert "--no-cache-dir" in command
    assert "--no-deps" not in command
    assert _arg_after(command, "--find-links") == [str(wheel_dir), str(deps_dir)]
    assert command[-2:] == [str(runtime_wheel), str(dynamo_wheel)]
    assert imports == ["dynamo.llm"]


def test_install_falls_back_online_when_closure_is_for_another_python(monkeypatch, tmp_path: Path, capsys):
    """A closure staged for a different CPython is not used; install says it is falling back."""
    wheel_dir = tmp_path / "wheels"
    _stage_wheels(wheel_dir)
    _stage_closure(wheel_dir, "3.9")
    calls = []

    monkeypatch.setattr(dynamo_wheels, "_already_installed", lambda _version: False)
    monkeypatch.setattr(dynamo_wheels.subprocess, "run", lambda command, check, env=None: calls.append(command))
    monkeypatch.setattr(dynamo_wheels.importlib, "import_module", lambda _name: None)

    dynamo_wheels.install(
        env={"DYNAMO_VERSION": VERSION, "DYNAMO_WHEEL_ARCH": "aarch64", "DYNAMO_WHEEL_DIRS": str(wheel_dir)}
    )

    err = capsys.readouterr().err
    assert "falling back to online dependency resolution from https://pypi.org/simple" in err
    assert f"{VERSION}-aarch64-cp{sys.version_info.major}{sys.version_info.minor}" in err
    command = calls[0]
    assert "--no-index" not in command
    assert "--no-cache-dir" in command
    assert _arg_after(command, "--index-url") == ["https://pypi.org/simple"]


def test_pip_install_retries_with_fresh_tmpdir(monkeypatch, tmp_path: Path, capsys):
    """A failed install is retried with backoff, each attempt in its own empty TMPDIR."""
    tmp_dirs = []
    sleeps = []

    def fake_run(command, check, env):
        tmp_dir = Path(env["TMPDIR"])
        assert tmp_dir.is_dir() and not any(tmp_dir.iterdir())
        (tmp_dir / "pip-unpack-x").mkdir()
        tmp_dirs.append(tmp_dir)
        if len(tmp_dirs) < 3:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(dynamo_wheels.subprocess, "run", fake_run)
    monkeypatch.setattr(dynamo_wheels.time, "sleep", sleeps.append)
    monkeypatch.setattr(dynamo_wheels.tempfile, "tempdir", str(tmp_path))

    dynamo_wheels.run_pip_with_retries(["pip", "install", "x"])

    assert len(set(tmp_dirs)) == 3
    assert not any(path.exists() for path in tmp_dirs)
    assert sleeps == [10.0, 20.0]
    err = capsys.readouterr().err
    assert "attempt 1/3 failed" in err
    assert "attempt 2/3 failed" in err


def test_pip_install_gives_up_after_three_attempts(monkeypatch, tmp_path: Path):
    """After the last attempt the install fails the worker with a clear error."""
    calls = []

    def fake_run(command, check, env):
        calls.append(command)
        raise subprocess.CalledProcessError(2, command)

    monkeypatch.setattr(dynamo_wheels.subprocess, "run", fake_run)
    monkeypatch.setattr(dynamo_wheels.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(dynamo_wheels.tempfile, "tempdir", str(tmp_path))

    with pytest.raises(SystemExit, match="failed after 3 attempts"):
        dynamo_wheels.run_pip_with_retries(["pip", "install", "x"])
    assert len(calls) == 3
