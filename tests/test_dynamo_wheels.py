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


VERSION = "1.2.0.dev20260426"

# `pip config list` output, as pip 24.0 and 25.3 print it, for PIP_RETRIES=1 PIP_DEFAULT_TIMEOUT=2
# and for a config file with `[global] timeout = 7` and `[install] retries = 3`.
PIP_CONFIG_FROM_ENV = [":env:.default-timeout='2'", ":env:.retries='1'"]
PIP_CONFIG_FROM_FILE = ["global.timeout='7'", "install.retries='3'", ":env:.config-file='/etc/pip.conf'"]


@pytest.fixture(autouse=True)
def pip_config(monkeypatch) -> list[str]:
    """`pip config list` output seen by the script; empty unless a test adds settings."""
    items: list[str] = []
    monkeypatch.setattr(dynamo_wheels, "_pip_config_items", lambda: items)
    return items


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


def _stage_wheels(wheel_dir: Path) -> None:
    wheel_dir.mkdir(parents=True, exist_ok=True)
    (wheel_dir / f"ai_dynamo-{VERSION}-py3-none-any.whl").touch()
    (wheel_dir / f"ai_dynamo_runtime-{VERSION}-cp312-abi3-manylinux_2_28_aarch64.whl").touch()


def _option(command: list[str], name: str) -> str | None:
    return command[command.index(name) + 1] if name in command else None


def test_backoff_doubles_from_base_up_to_cap(monkeypatch, no_sleep: list[float]):
    """Without jitter, delays are base, 2x base, ... and stop growing at the cap."""
    calls: list[list[str]] = []
    monkeypatch.setattr(dynamo_wheels.subprocess, "run", _flaky_run(calls, [1, 1, 1, 1, 0]))
    monkeypatch.setattr(dynamo_wheels.random, "uniform", lambda low, high: high)
    monkeypatch.setattr(dynamo_wheels, "RETRY_MAX_DELAY_SECONDS", 40.0)

    dynamo_wheels.run_with_retries(["pip", "install", "x"], what="test install", attempts=5)

    assert len(calls) == 5
    assert no_sleep == [15.0, 30.0, 40.0, 40.0]


def test_backoff_jitter_scales_each_delay(monkeypatch, no_sleep: list[float]):
    """Each delay is multiplied by a factor drawn from [0.5, 1.0]."""
    bounds = []

    def low_factor(low: float, high: float) -> float:
        bounds.append((low, high))
        return low

    monkeypatch.setattr(dynamo_wheels.subprocess, "run", _flaky_run([], [1, 1, 0]))
    monkeypatch.setattr(dynamo_wheels.random, "uniform", low_factor)

    dynamo_wheels.run_with_retries(["pip", "install", "x"], what="test install")

    assert bounds == [(0.5, 1.0), (0.5, 1.0)]
    assert no_sleep == [7.5, 15.0]


def test_run_with_retries_raises_after_last_attempt(monkeypatch, no_sleep: list[float]):
    """The last failure propagates so the step still fails."""
    calls: list[list[str]] = []
    monkeypatch.setattr(dynamo_wheels.subprocess, "run", _flaky_run(calls, [2, 2, 2]))

    with pytest.raises(dynamo_wheels.subprocess.CalledProcessError):
        dynamo_wheels.run_with_retries(["pip", "download", "x"], what="test download", attempts=3)

    assert len(calls) == 3
    assert len(no_sleep) == 2


def test_run_with_retries_stops_when_retry_is_unsafe(monkeypatch, no_sleep: list[float]):
    """A failure the caller reports as unsafe to retry is raised at once."""
    calls: list[list[str]] = []
    monkeypatch.setattr(dynamo_wheels.subprocess, "run", _flaky_run(calls, [1, 0]))

    with pytest.raises(dynamo_wheels.subprocess.CalledProcessError):
        dynamo_wheels.run_with_retries(["pip", "install", "x"], what="test install", can_retry=lambda: False)

    assert len(calls) == 1
    assert no_sleep == []


@pytest.mark.parametrize(
    ("config", "pip_command", "expected"),
    [
        ([], "install", ["--retries", "10", "--timeout", "60"]),
        (PIP_CONFIG_FROM_ENV, "install", []),
        (PIP_CONFIG_FROM_ENV, "download", []),
        (PIP_CONFIG_FROM_FILE, "install", []),
        # [install] retries does not apply to `pip download`; [global] timeout does.
        (PIP_CONFIG_FROM_FILE, "download", ["--retries", "10"]),
        ([":env:.timeout='5'"], "download", ["--retries", "10"]),
    ],
)
def test_pip_network_args_only_fill_unset_options(pip_config, config, pip_command, expected):
    """The fallbacks never override retries or a timeout pip already takes from its env or config."""
    pip_config.extend(config)

    assert dynamo_wheels.pip_network_args(pip_command) == expected


def test_pip_network_args_honor_env_when_pip_cannot_list_config(monkeypatch):
    """When `pip config list` is unavailable, PIP_* variables still win over the fallbacks."""
    monkeypatch.setattr(dynamo_wheels, "_pip_config_items", lambda: None)
    monkeypatch.setenv("PIP_DEFAULT_TIMEOUT", "2")
    monkeypatch.delenv("PIP_RETRIES", raising=False)

    assert dynamo_wheels.pip_network_args("install") == ["--retries", "10"]


def test_prefetch_retries_wheel_download_with_fallbacks(monkeypatch, tmp_path: Path, no_sleep: list[float]):
    """A transient index failure during prefetch is retried, with the fallbacks on every attempt."""
    wheel_dir = tmp_path / "wheels"
    calls: list[list[str]] = []
    flaky = _flaky_run(calls, [1, 0])

    def fake_run(command, check):
        flaky(command, check)
        _stage_wheels(wheel_dir)

    monkeypatch.setattr(dynamo_wheels.subprocess, "run", fake_run)

    dynamo_wheels.prefetch(
        env={"DYNAMO_VERSION": VERSION, "DYNAMO_WHEEL_ARCH": "aarch64", "DYNAMO_WHEEL_HOST_DIR": str(wheel_dir)}
    )

    assert len(calls) == 2
    assert len(no_sleep) == 1
    for command in calls:
        assert _option(command, "--retries") == "10"
        assert _option(command, "--timeout") == "60"


def _install(monkeypatch, tmp_path: Path, exit_codes: list[int], snapshots: list[frozenset]) -> list[list[str]]:
    """Run install() with staged wheels, scripted pip exits and installed-package snapshots."""
    _stage_wheels(tmp_path)
    calls: list[list[str]] = []
    monkeypatch.setattr(dynamo_wheels, "_already_installed", lambda _version: False)
    monkeypatch.setattr(dynamo_wheels.subprocess, "run", _flaky_run(calls, exit_codes))
    monkeypatch.setattr(dynamo_wheels.importlib, "import_module", lambda _name: None)
    monkeypatch.setattr(dynamo_wheels, "_installed_distributions", lambda: snapshots.pop(0))
    dynamo_wheels.install(
        env={"DYNAMO_VERSION": VERSION, "DYNAMO_WHEEL_ARCH": "aarch64", "DYNAMO_WHEEL_DIRS": str(tmp_path)}
    )
    return calls


BEFORE = frozenset({("numpy", "1.26.4")})


def test_install_retries_failure_that_left_packages_unchanged(monkeypatch, tmp_path: Path, no_sleep: list[float]):
    """A pip install that fails before installing anything (a download error) is rerun."""
    calls = _install(monkeypatch, tmp_path, [1, 1, 0], [BEFORE, BEFORE, BEFORE])

    assert len(calls) == 3
    assert len(no_sleep) == 2
    for command in calls:
        assert _option(command, "--retries") == "10"
        assert _option(command, "--timeout") == "60"


def test_install_does_not_retry_after_packages_changed(monkeypatch, tmp_path: Path, no_sleep: list[float]):
    """A failure after pip changed installed packages (an error while installing) is not retried."""
    changed = BEFORE | {("jax", "0.4.38")}

    with pytest.raises(dynamo_wheels.subprocess.CalledProcessError):
        _install(monkeypatch, tmp_path, [1, 0], [BEFORE, changed])

    assert no_sleep == []


def test_install_keeps_pip_network_settings_from_env(monkeypatch, pip_config, tmp_path: Path):
    """Regression: PIP_RETRIES / PIP_DEFAULT_TIMEOUT are not overridden by the fallbacks."""
    pip_config.extend(PIP_CONFIG_FROM_ENV)

    calls = _install(monkeypatch, tmp_path, [0], [BEFORE])

    assert "--retries" not in calls[0]
    assert "--timeout" not in calls[0]
