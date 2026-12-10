"""Tests for staged ai-dynamo wheel helpers."""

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
    """Staged installs allow pip to fetch dependencies and honor index overrides."""
    version = "1.2.0.dev20260426"
    dynamo_wheel = tmp_path / f"ai_dynamo-{version}-py3-none-any.whl"
    runtime_wheel = tmp_path / f"ai_dynamo_runtime-{version}-cp312-abi3-manylinux_2_28_aarch64.whl"
    dynamo_wheel.touch()
    runtime_wheel.touch()
    calls = []
    imports = []

    def fake_run(command, check):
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


@pytest.fixture
def no_sleep(monkeypatch) -> list[float]:
    """Record retry delays instead of sleeping."""
    delays: list[float] = []
    monkeypatch.setattr(dynamo_wheels.time, "sleep", delays.append)
    return delays


def _flaky_run(calls: list[list[str]], exit_codes: list[int]):
    def fake_run(command, check):
        assert check is True
        calls.append(command)
        code = exit_codes.pop(0)
        if code:
            raise dynamo_wheels.subprocess.CalledProcessError(code, command)

    return fake_run


def test_run_with_retries_retries_until_success(monkeypatch, no_sleep: list[float]):
    """A failed download or install is rerun with jittered, capped backoff."""
    calls: list[list[str]] = []
    monkeypatch.setattr(dynamo_wheels.subprocess, "run", _flaky_run(calls, [1, 1, 0]))

    dynamo_wheels.run_with_retries(["pip", "install", "x"], what="test install")

    assert len(calls) == 3
    assert len(no_sleep) == 2
    assert 0 < no_sleep[0] <= dynamo_wheels.RETRY_BASE_DELAY_SECONDS
    assert no_sleep[1] <= dynamo_wheels.RETRY_MAX_DELAY_SECONDS


def test_run_with_retries_raises_after_last_attempt(monkeypatch, no_sleep: list[float]):
    """The last failure propagates so the step still fails."""
    calls: list[list[str]] = []
    monkeypatch.setattr(dynamo_wheels.subprocess, "run", _flaky_run(calls, [2, 2, 2]))

    with pytest.raises(dynamo_wheels.subprocess.CalledProcessError):
        dynamo_wheels.run_with_retries(["pip", "download", "x"], what="test download", attempts=3)

    assert len(calls) == 3
    assert len(no_sleep) == 2


def test_download_command_raises_pip_network_tolerance(tmp_path: Path):
    """pip download retries more and waits longer than pip's defaults (5 retries, 15 s)."""
    command = dynamo_wheels.build_download_command(
        version="1.2.0.dev20260426",
        wheel_dir=tmp_path,
        arch="aarch64",
        python_version="3.12",
        index_url="https://pypi.org/simple",
        extra_index_url="https://pypi.nvidia.com",
    )

    assert command[command.index("--retries") + 1] == "10"
    assert command[command.index("--timeout") + 1] == "60"


def test_prefetch_retries_wheel_download(monkeypatch, tmp_path: Path, no_sleep: list[float]):
    """A transient index failure during prefetch is retried instead of failing the job."""
    wheel_dir = tmp_path / "wheels"
    version = "1.2.0.dev20260426"
    calls: list[list[str]] = []
    flaky = _flaky_run(calls, [1, 0])

    def fake_run(command, check):
        flaky(command, check)
        wheel_dir.joinpath(f"ai_dynamo-{version}-py3-none-any.whl").touch()
        wheel_dir.joinpath(f"ai_dynamo_runtime-{version}-cp312-abi3-manylinux_2_28_aarch64.whl").touch()

    monkeypatch.setattr(dynamo_wheels.subprocess, "run", fake_run)

    dynamo_wheels.prefetch(
        env={"DYNAMO_VERSION": version, "DYNAMO_WHEEL_ARCH": "aarch64", "DYNAMO_WHEEL_HOST_DIR": str(wheel_dir)}
    )

    assert len(calls) == 2
    assert len(no_sleep) == 1


def test_install_retries_with_pip_network_tolerance(monkeypatch, tmp_path: Path, no_sleep: list[float]):
    """A pip install that fails mid-download is rerun, with longer pip timeouts on every attempt."""
    version = "1.2.0.dev20260426"
    (tmp_path / f"ai_dynamo-{version}-py3-none-any.whl").touch()
    (tmp_path / f"ai_dynamo_runtime-{version}-cp312-abi3-manylinux_2_28_aarch64.whl").touch()
    calls: list[list[str]] = []
    imports: list[str] = []
    monkeypatch.setattr(dynamo_wheels, "_already_installed", lambda _version: False)
    monkeypatch.setattr(dynamo_wheels.subprocess, "run", _flaky_run(calls, [1, 1, 0]))
    monkeypatch.setattr(dynamo_wheels.importlib, "import_module", imports.append)

    dynamo_wheels.install(
        env={"DYNAMO_VERSION": version, "DYNAMO_WHEEL_ARCH": "aarch64", "DYNAMO_WHEEL_DIRS": str(tmp_path)}
    )

    assert len(calls) == 3
    for command in calls:
        assert command[command.index("--retries") + 1] == "10"
        assert command[command.index("--timeout") + 1] == "60"
    assert len(no_sleep) == 2
    assert imports == ["dynamo.llm"]
