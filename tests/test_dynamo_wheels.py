"""Tests for staged ai-dynamo wheel helpers."""

import json
import os
import subprocess
import venv
import zipfile
from collections.abc import Sequence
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


VERSION = "1.2.0.dev20260426"

# `pip config list` output, as pip 24.0 and 25.3 print it, for PIP_RETRIES=1 PIP_DEFAULT_TIMEOUT=2
# and for a config file with `[global] timeout = 7` and `[install] retries = 3`.
PIP_CONFIG_FROM_ENV = [":env:.default-timeout='2'", ":env:.retries='1'"]
PIP_CONFIG_FROM_FILE = ["global.timeout='7'", "install.retries='3'", ":env:.config-file='/etc/pip.conf'"]

# `install` entries of a pip installation report: a sha256 in each form pip writes, and none.
REPORT_ITEMS = [
    {
        "download_info": {
            "url": "https://files.example/jax-0.4.38-py3-none-any.whl",
            "archive_info": {"hashes": {"sha256": "aa11"}},
        }
    },
    {
        "download_info": {
            "url": f"file:///srtctl-wheels/ai_dynamo-{VERSION}-py3-none-any.whl",
            "archive_info": {"hash": "sha256=bb22"},
        }
    },
    {"download_info": {"url": "https://files.example/six-1.16.0-py2.py3-none-any.whl", "archive_info": {}}},
]
PINNED_URLS = [
    "https://files.example/jax-0.4.38-py3-none-any.whl#sha256=aa11",
    f"file:///srtctl-wheels/ai_dynamo-{VERSION}-py3-none-any.whl#sha256=bb22",
    "https://files.example/six-1.16.0-py2.py3-none-any.whl",
]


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


def _fake_pip(calls: list[list[str]], exit_codes: list[int], items: list):
    """subprocess.run stand-in: a successful dry run writes the report, a successful pip wheel the wheels."""
    flaky = _flaky_run(calls, exit_codes)

    def fake_run(command, check):
        flaky(command, check)
        if "--report" in command:
            Path(command[command.index("--report") + 1]).write_text(json.dumps({"install": items}))
        if command[3] == "wheel":
            wheel_dir = Path(command[command.index("--wheel-dir") + 1])
            wheel_dir.mkdir(exist_ok=True)
            for url in command[len(command) - len(items) :]:
                (wheel_dir / url.split("#")[0].rsplit("/", 1)[1]).touch()

    return fake_run


def _step(command: list[str]) -> str:
    return "resolve" if "--dry-run" in command else command[3]


def _install(
    monkeypatch,
    tmp_path: Path,
    calls: list[list[str]],
    exit_codes: list[int],
    *,
    items: list = REPORT_ITEMS,
    pip_version: tuple[int, ...] = (25, 3),
    env: dict[str, str] | None = None,
) -> list[str]:
    """Run install() with staged wheels and scripted pip exits; returns the modules it imported."""
    _stage_wheels(tmp_path / "wheels")
    imports: list[str] = []
    monkeypatch.setattr(dynamo_wheels, "_already_installed", lambda _version: False)
    monkeypatch.setattr(dynamo_wheels, "_pip_version", lambda: pip_version)
    monkeypatch.setattr(dynamo_wheels.subprocess, "run", _fake_pip(calls, exit_codes, items))
    monkeypatch.setattr(dynamo_wheels.importlib, "import_module", imports.append)
    dynamo_wheels.install(
        env={
            "DYNAMO_VERSION": VERSION,
            "DYNAMO_WHEEL_ARCH": "aarch64",
            "DYNAMO_WHEEL_DIRS": str(tmp_path / "wheels"),
            **(env or {}),
        }
    )
    return imports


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
def test_install_resolves_downloads_and_installs_offline(
    monkeypatch, tmp_path: Path, index_env: dict[str, str], index_url: str, extra_index_url: str
):
    """The dry run and the download use the indexes; the install uses only the downloaded wheels."""
    calls: list[list[str]] = []
    imports = _install(monkeypatch, tmp_path, calls, [0, 0, 0], env=index_env)

    resolve, download, offline = calls
    wheel_dir = tmp_path / "wheels"
    for command in (resolve, download):
        assert _option(command, "--index-url") == index_url
        assert _option(command, "--extra-index-url") == extra_index_url
        assert _option(command, "--find-links") == str(wheel_dir)
        assert "--pre" in command
    assert resolve[3] == "install"
    assert "--dry-run" in resolve
    assert resolve[-2:] == [
        str(wheel_dir / f"ai_dynamo_runtime-{VERSION}-cp312-abi3-manylinux_2_28_aarch64.whl"),
        str(wheel_dir / f"ai_dynamo-{VERSION}-py3-none-any.whl"),
    ]
    assert download[3] == "wheel"
    assert "--no-deps" in download
    assert download[-3:] == PINNED_URLS
    assert offline[3:6] == ["install", "--no-index", "--no-deps"]
    assert [Path(path).name for path in offline[6:]] == sorted(
        url.split("#")[0].rsplit("/", 1)[1] for url in PINNED_URLS
    )
    assert imports == ["dynamo.llm"]


def test_install_retries_resolution_and_download_but_not_the_install(monkeypatch, tmp_path: Path, no_sleep):
    """Resolution and download change nothing installed and are rerun; a failed install fails at once."""
    calls: list[list[str]] = []

    with pytest.raises(dynamo_wheels.subprocess.CalledProcessError):
        _install(monkeypatch, tmp_path, calls, [1, 0, 1, 0, 1])

    assert [_step(command) for command in calls] == ["resolve", "resolve", "wheel", "wheel", "install"]
    assert len(no_sleep) == 2
    for command in calls[:4]:
        assert _option(command, "--retries") == "10"
        assert _option(command, "--timeout") == "60"


def test_install_skips_download_when_nothing_is_missing(monkeypatch, tmp_path: Path):
    """An empty report means the exact wheels are already installed: nothing is downloaded or installed."""
    calls: list[list[str]] = []

    imports = _install(monkeypatch, tmp_path, calls, [0], items=[])

    assert [_step(command) for command in calls] == ["resolve"]
    assert imports == ["dynamo.llm"]


def test_install_with_pip_before_22_2_runs_one_online_attempt(monkeypatch, tmp_path: Path, no_sleep):
    """pip without --report falls back to one online install, which is not retried."""
    calls: list[list[str]] = []

    with pytest.raises(dynamo_wheels.subprocess.CalledProcessError):
        _install(monkeypatch, tmp_path, calls, [1], pip_version=(22, 0))

    (command,) = calls
    assert command[3] == "install"
    assert "--dry-run" not in command
    assert "--no-index" not in command
    assert _option(command, "--index-url") == "https://pypi.org/simple"
    assert no_sleep == []


def test_install_keeps_pip_network_settings_from_env(monkeypatch, pip_config, tmp_path: Path):
    """Regression: PIP_RETRIES / PIP_DEFAULT_TIMEOUT are not overridden by the fallbacks."""
    pip_config.extend(PIP_CONFIG_FROM_ENV)
    calls: list[list[str]] = []

    _install(monkeypatch, tmp_path, calls, [0, 0, 0])

    for command in calls:
        assert "--retries" not in command
        assert "--timeout" not in command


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


# The tests below run the script with real pip, in a virtualenv whose pip comes from ensurepip, and
# local wheels and a file:// index, so they need no network.

SCRIPT = Path(dynamo_wheels.__file__)
NETWORK_ARGS_PROBE = (
    "import importlib.util, json, sys\n"
    "spec = importlib.util.spec_from_file_location('dynamo_wheels', sys.argv[1])\n"
    "module = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(module)\n"
    "print(json.dumps([module.pip_network_args(command) for command in ('install', 'wheel', 'download')]))\n"
)


@pytest.fixture(scope="module")
def venv_python(tmp_path_factory) -> str:
    pytest.importorskip("ensurepip")
    root = tmp_path_factory.mktemp("venv")
    venv.create(root, with_pip=True)
    return str(root / "bin" / "python")


def _pip_env(tmp_path: Path, **overrides: str) -> dict[str, str]:
    """An environment without the caller's pip settings or config files."""
    env = {key: value for key, value in os.environ.items() if not key.startswith(("PIP_", "DYNAMO_", "SRTCTL_"))}
    env.update(PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_CACHE_DIR=str(tmp_path / "cache"))
    env.update(overrides)
    return env


def _write_wheel(directory: Path, name: str, version: str, files: Sequence[str], requires: Sequence[str] = ()) -> None:
    """A minimal pure-Python wheel. pip writes files in archive order, so .dist-info comes last."""
    dist_info = f"{name}-{version}.dist-info"
    metadata = "".join(
        f"{line}\n" for line in ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}"]
    ) + "".join(f"Requires-Dist: {requirement}\n" for requirement in requires)
    contents = {path: "" for path in files}
    contents[f"{dist_info}/METADATA"] = metadata
    contents[f"{dist_info}/WHEEL"] = "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    contents[f"{dist_info}/RECORD"] = "".join(f"{path},,\n" for path in [*contents, f"{dist_info}/RECORD"])
    directory.mkdir(exist_ok=True)
    with zipfile.ZipFile(directory / f"{name}-{version}-py3-none-any.whl", "w") as wheel:
        for path, text in contents.items():
            wheel.writestr(path, text)


def _stage_fake_dynamo(
    tmp_path: Path, version: str, dependency: str, dependency_files: Sequence[str]
) -> dict[str, str]:
    """Fake ai-dynamo wheels and one dependency in a wheel dir, and the environment install() reads."""
    wheels = tmp_path / "wheels"
    _write_wheel(wheels, "ai_dynamo_runtime", version, ["dynamo/__init__.py", "dynamo/llm.py"])
    _write_wheel(wheels, "ai_dynamo", version, ["dynamo_frontend.py"], requires=[dependency])
    _write_wheel(wheels, dependency, "1.0", dependency_files)
    index = tmp_path / "index"
    index.mkdir()
    return {
        "DYNAMO_VERSION": version,
        "DYNAMO_WHEEL_ARCH": "x86_64",
        "DYNAMO_RUNTIME_WHEEL_PATTERN": f"ai_dynamo_runtime-{version}-*.whl",
        "DYNAMO_WHEEL_DIRS": str(wheels),
        "DYNAMO_INDEX_URL": index.as_uri(),
        "DYNAMO_EXTRA_INDEX_URL": index.as_uri(),
        "PIP_RETRIES": "0",
        "PIP_TIMEOUT": "5",
    }


def _site_packages(venv_python: str) -> Path:
    command = [venv_python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"]
    return Path(subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip())


@pytest.mark.parametrize(
    ("network_env", "expected"),
    [({"PIP_RETRIES": "1", "PIP_TIMEOUT": "2"}, []), ({}, ["--retries", "10", "--timeout", "60"])],
)
def test_real_pip_quiet_mode_keeps_network_settings(venv_python: str, tmp_path: Path, network_env, expected):
    """Regression: PIP_QUIET=1 silences `pip config list`; the probe still sees the env settings."""
    env = _pip_env(tmp_path, PIP_QUIET="1", **network_env)

    result = subprocess.run(
        [venv_python, "-c", NETWORK_ARGS_PROBE, str(SCRIPT)], env=env, capture_output=True, text=True, check=True
    )

    assert json.loads(result.stdout) == [expected] * 3


def test_real_pip_installs_from_local_wheelhouse(venv_python: str, tmp_path: Path):
    """End to end: resolve the dependency, download it to the wheelhouse, install all three offline."""
    env = _stage_fake_dynamo(tmp_path, "1.0.1", "gooddep", ["gooddep/__init__.py"])

    result = subprocess.run(
        [venv_python, str(SCRIPT), "install"], env=_pip_env(tmp_path, **env), capture_output=True, text=True
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Installing 3 downloaded wheels offline" in result.stdout
    assert (_site_packages(venv_python) / "gooddep-1.0.dist-info").is_dir()


def test_real_pip_write_failure_before_metadata_is_not_retried(venv_python: str, tmp_path: Path):
    """pip writes the dependency's first file, fails on the second (its destination is a directory)
    before any of its metadata exists, and the install is not run again."""
    env = _stage_fake_dynamo(tmp_path, "1.0.0", "brokendep", ["brokendep/__init__.py", "brokendep/data.py"])
    site_packages = _site_packages(venv_python)
    (site_packages / "brokendep" / "data.py").mkdir(parents=True)

    result = subprocess.run(
        [venv_python, str(SCRIPT), "install"], env=_pip_env(tmp_path, **env), capture_output=True, text=True
    )

    assert result.returncode != 0
    assert (site_packages / "brokendep" / "__init__.py").is_file()
    assert not list(site_packages.glob("brokendep-*.dist-info"))
    assert result.stdout.count("Installing 3 downloaded wheels offline") == 1
    assert "retrying" not in result.stdout
