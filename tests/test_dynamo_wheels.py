"""Tests for staged ai-dynamo wheel helpers."""

import base64
import contextlib
import hashlib
import http.server
import importlib.metadata
import json
import os
import shutil
import subprocess
import tarfile
import threading
import venv
import zipfile
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from srtctl.core.fingerprint import diff_fingerprints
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
RUNTIME_WHEEL = f"ai_dynamo_runtime-{VERSION}-cp312-abi3-manylinux_2_28_aarch64.whl"
DYNAMO_WHEEL = f"ai_dynamo-{VERSION}-py3-none-any.whl"

# `pip config list` output, as pip 24.0 and 25.3 print it, for PIP_RETRIES=1 PIP_DEFAULT_TIMEOUT=2
# and for a config file with `[global] timeout = 7` and `[install] retries = 3`.
PIP_CONFIG_FROM_ENV = [":env:.default-timeout='2'", ":env:.retries='1'"]
PIP_CONFIG_FROM_FILE = ["global.timeout='7'", "install.retries='3'", ":env:.config-file='/etc/pip.conf'"]


def _report_item(name: str, version: str, url: str, archive_info: dict, *, requested=False, direct=False) -> dict:
    """One `install` entry of a pip installation report."""
    return {
        "metadata": {"name": name, "version": version},
        "requested": requested,
        "is_direct": requested or direct,
        "download_info": {"url": url, "archive_info": archive_info},
    }


STAGED_ITEMS = [
    _report_item(
        "ai-dynamo-runtime", VERSION, f"file:///w/{RUNTIME_WHEEL}", {"hashes": {"sha256": "cc"}}, requested=True
    ),
    _report_item("ai-dynamo", VERSION, f"file:///w/{DYNAMO_WHEEL}", {"hashes": {"sha256": "dd"}}, requested=True),
]
# Dependencies, with a sha256 in each form pip writes.
DEPENDENCY_ITEMS = [
    _report_item("jax", "0.4.38", "https://files.example/jax-0.4.38-py3-none-any.whl", {"hashes": {"sha256": "aa"}}),
    _report_item("PyYAML", "6.0.2", "https://files.example/PyYAML-6.0.2-cp312-none-any.whl", {"hash": "sha256=bb"}),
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
    (wheel_dir / DYNAMO_WHEEL).touch()
    (wheel_dir / RUNTIME_WHEEL).touch()


def _option(command: list[str], name: str) -> str | None:
    return command[command.index(name) + 1] if name in command else None


def _step(command: list[str]) -> str:
    return "resolve" if "--dry-run" in command else command[3]


def _install(
    monkeypatch,
    tmp_path: Path,
    calls: list[list[str]],
    exit_codes: list[int],
    *,
    items: list = STAGED_ITEMS + DEPENDENCY_ITEMS,
    pip_version: tuple[int, ...] = (25, 3),
    env: dict[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """Run install() with staged wheels and scripted pip exits.

    A successful dry run writes ``items`` as the report. Returns the modules imported and the
    requirement files pip wheel was given.
    """
    _stage_wheels(tmp_path / "wheels")
    imports: list[str] = []
    requirement_files: list[str] = []
    flaky = _flaky_run(calls, exit_codes)

    def fake_run(command, check):
        flaky(command, check)
        if "--report" in command:
            Path(command[command.index("--report") + 1]).write_text(json.dumps({"install": items}))
        if "--requirement" in command:
            requirement_files.append(Path(command[command.index("--requirement") + 1]).read_text())

    monkeypatch.setattr(dynamo_wheels, "_already_installed", lambda _version: False)
    monkeypatch.setattr(dynamo_wheels, "_pip_version", lambda: pip_version)
    monkeypatch.setattr(dynamo_wheels.subprocess, "run", fake_run)
    monkeypatch.setattr(dynamo_wheels.importlib, "import_module", imports.append)
    dynamo_wheels.install(
        env={
            "DYNAMO_VERSION": VERSION,
            "DYNAMO_WHEEL_ARCH": "aarch64",
            "DYNAMO_WHEEL_DIRS": str(tmp_path / "wheels"),
            **(env or {}),
        }
    )
    return imports, requirement_files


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
    """The dry run and the download use the indexes; the install uses only local files."""
    calls: list[list[str]] = []
    imports, requirement_files = _install(monkeypatch, tmp_path, calls, [0, 0, 0], env=index_env)

    resolve, download, offline = calls
    staged = [str(tmp_path / "wheels" / RUNTIME_WHEEL), str(tmp_path / "wheels" / DYNAMO_WHEEL)]
    for command in (resolve, download):
        assert _option(command, "--index-url") == index_url
        assert _option(command, "--extra-index-url") == extra_index_url
        assert _option(command, "--find-links") == str(tmp_path / "wheels")
        assert "--pre" in command
    assert resolve[3] == "install"
    assert "--dry-run" in resolve
    assert resolve[-2:] == staged
    # Dependencies only, by name and version, each pinned to the sha256 the dry run resolved.
    assert download[3] == "wheel"
    assert "--no-deps" in download
    assert requirement_files == ["jax==0.4.38 --hash=sha256:aa\nPyYAML==6.0.2 --hash=sha256:bb\n"]
    # Staged wheels by their stable paths, dependencies by name from the downloaded wheels.
    assert offline[3:6] == ["install", "--no-index", "--no-deps"]
    assert _option(offline, "--find-links") == _option(download, "--wheel-dir")
    assert "--index-url" not in offline
    assert offline[-4:] == [*staged, "jax==0.4.38", "PyYAML==6.0.2"]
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

    imports, _ = _install(monkeypatch, tmp_path, calls, [0], items=[])

    assert [_step(command) for command in calls] == ["resolve"]
    assert imports == ["dynamo.llm"]


def test_install_without_missing_dependencies_installs_only_staged_wheels(monkeypatch, tmp_path: Path):
    """With every dependency already present, nothing is downloaded and only the staged wheels install."""
    calls: list[list[str]] = []

    _install(monkeypatch, tmp_path, calls, [0, 0], items=STAGED_ITEMS)

    resolve, offline = calls
    assert _step(resolve) == "resolve"
    assert offline[3:] == [
        "install",
        "--no-index",
        "--no-deps",
        str(tmp_path / "wheels" / RUNTIME_WHEEL),
        str(tmp_path / "wheels" / DYNAMO_WHEEL),
    ]


@pytest.mark.parametrize(
    ("pip_version", "config"),
    [
        pytest.param((22, 0), [], id="pip-without-install-report"),
        pytest.param((25, 3), ["install.find-links='/links'"], id="install-section"),
        pytest.param((25, 3), ["wheel.no-binary=':all:'"], id="wheel-section"),
        pytest.param((25, 3), ["global.no-binary='dep'"], id="global-no-binary"),
        pytest.param((25, 3), ["global.requirement='requirements.txt'"], id="global-requirement"),
        pytest.param((25, 3), ["global.constraint='constraints.txt'"], id="global-constraint"),
        pytest.param((25, 3), None, id="no-config-listing"),
    ],
)
def test_install_runs_one_online_attempt_when_it_cannot_split(
    monkeypatch, tmp_path: Path, no_sleep, pip_version: tuple[int, ...], config: list[str] | None
):
    """Without an install report, with pip config settings that only pip install or only pip wheel
    reads, or without a config listing to check for them, the install runs online once, not retried."""
    monkeypatch.setattr(dynamo_wheels, "_pip_config_items", lambda: config)
    calls: list[list[str]] = []

    with pytest.raises(dynamo_wheels.subprocess.CalledProcessError):
        _install(monkeypatch, tmp_path, calls, [1], pip_version=pip_version)

    (command,) = calls
    assert command[3] == "install"
    assert "--dry-run" not in command
    assert "--no-index" not in command
    assert _option(command, "--index-url") == "https://pypi.org/simple"
    assert no_sleep == []


def test_install_with_dependency_declared_by_url_runs_one_online_attempt(monkeypatch, tmp_path: Path, no_sleep):
    """A missing dependency declared by URL switches to one online install of the staged wheels, not retried."""
    calls: list[list[str]] = []
    by_url = _report_item("tool", "1.0", "https://files.example/tool.whl", {"hashes": {"sha256": "ee"}}, direct=True)

    with pytest.raises(dynamo_wheels.subprocess.CalledProcessError):
        _install(monkeypatch, tmp_path, calls, [0, 1], items=[*STAGED_ITEMS, *DEPENDENCY_ITEMS, by_url])

    resolve, online = calls
    assert _step(resolve) == "resolve"
    assert online[3] == "install"
    assert "--dry-run" not in online
    assert "--no-index" not in online
    assert "--no-deps" not in online
    assert _option(online, "--index-url") == "https://pypi.org/simple"
    assert online[-2:] == [str(tmp_path / "wheels" / RUNTIME_WHEEL), str(tmp_path / "wheels" / DYNAMO_WHEEL)]
    assert no_sleep == []


def test_install_keeps_pip_network_settings_from_env(monkeypatch, pip_config, tmp_path: Path):
    """Regression: PIP_RETRIES / PIP_DEFAULT_TIMEOUT are not overridden by the fallbacks."""
    pip_config.extend(PIP_CONFIG_FROM_ENV)
    calls: list[list[str]] = []

    _install(monkeypatch, tmp_path, calls, [0, 0, 0])

    for command in calls:
        assert "--retries" not in command
        assert "--timeout" not in command


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        (DEPENDENCY_ITEMS, ["jax==0.4.38 --hash=sha256:aa", "PyYAML==6.0.2 --hash=sha256:bb"]),
        # pip requires a hash on every line once one line has one.
        (
            [*DEPENDENCY_ITEMS, _report_item("six", "1.16.0", "https://files.example/six.whl", {})],
            ["jax==0.4.38", "PyYAML==6.0.2", "six==1.16.0"],
        ),
    ],
)
def test_dependency_requirements_pin_version_and_hash(items, expected):
    assert dynamo_wheels.dependency_requirements(items) == expected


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


# The tests below run the script with real pip: this test environment's pip (a dev dependency,
# >= 22.2), copied into a fresh virtualenv, against local wheels, a file:// index or local HTTP
# servers, so they need no network.

SCRIPT = Path(dynamo_wheels.__file__)
NETWORK_ARGS_PROBE = (
    "import importlib.util, json, sys\n"
    "spec = importlib.util.spec_from_file_location('dynamo_wheels', sys.argv[1])\n"
    "module = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(module)\n"
    "print(json.dumps([module.pip_network_args(command) for command in ('install', 'wheel', 'download')]))\n"
)


def _site_packages(python: str) -> Path:
    command = [python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"]
    return Path(subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip())


def _make_venv(root: Path) -> str:
    """A virtualenv with a copy of this environment's pip; ensurepip may bundle an older pip, or fail."""
    # Symlink the interpreter as `python -m venv` does on POSIX: a copied standalone Python, such as
    # the one uv installs, cannot find its standard library.
    venv.create(root, with_pip=False, symlinks=os.name != "nt")
    python = str(root / "bin" / "python")
    site_packages = _site_packages(python)
    pip = importlib.metadata.distribution("pip")
    assert pip.files, "pip has no RECORD to copy from"
    for file in pip.files:
        if ".." in file.parts:  # console scripts live outside site-packages
            continue
        target = site_packages / file
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(str(pip.locate_file(file))), target)
    return python


@pytest.fixture
def venv_python(tmp_path: Path) -> str:
    return _make_venv(tmp_path / "venv")


def _pip_env(tmp_path: Path, **overrides: str) -> dict[str, str]:
    """An environment without the caller's pip settings, pip config files or proxies for local hosts."""
    env = {key: value for key, value in os.environ.items() if not key.startswith(("PIP_", "DYNAMO_", "SRTCTL_"))}
    env.update(
        PIP_CONFIG_FILE=os.devnull,
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PIP_NO_INPUT="1",
        PIP_CACHE_DIR=str(tmp_path / "cache"),
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
    )
    env.update(overrides)
    return env


def _write_wheel(directory: Path, name: str, version: str, files: Sequence[str], requires: Sequence[str] = ()) -> Path:
    """A minimal pure-Python wheel. pip writes files in archive order, so .dist-info comes last."""
    dist_info = f"{name}-{version}.dist-info"
    metadata = "".join(f"{line}\n" for line in ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}"])
    metadata += "".join(f"Requires-Dist: {requirement}\n" for requirement in requires)
    contents = {path: "" for path in files}
    contents[f"{dist_info}/METADATA"] = metadata
    contents[f"{dist_info}/WHEEL"] = "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    contents[f"{dist_info}/RECORD"] = "".join(f"{path},,\n" for path in [*contents, f"{dist_info}/RECORD"])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as wheel:
        for name_in_wheel, text in contents.items():
            wheel.writestr(name_in_wheel, text)
    return path


def _stage_fake_dynamo(tmp_path: Path, version: str, dependency: str) -> dict[str, str]:
    """Fake ai-dynamo wheels that need one dependency, and the environment install() reads."""
    wheels = tmp_path / "wheels"
    _write_wheel(wheels, "ai_dynamo_runtime", version, ["dynamo/__init__.py", "dynamo/llm.py"])
    _write_wheel(wheels, "ai_dynamo", version, ["dynamo_frontend.py"], requires=[dependency])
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


def _run_install(python: str, tmp_path: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [python, str(SCRIPT), "install"],
        check=False,
        env=_pip_env(tmp_path, **env),
        capture_output=True,
        text=True,
        timeout=300,
    )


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
    """End to end: resolve the dependency, download it, install it and the staged wheels offline."""
    env = _stage_fake_dynamo(tmp_path, "1.0.1", "gooddep")
    _write_wheel(tmp_path / "wheels", "gooddep", "1.0", ["gooddep/__init__.py"])

    result = _run_install(venv_python, tmp_path, env)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Installing 2 staged wheels and 1 dependencies offline" in result.stdout
    assert (_site_packages(venv_python) / "gooddep-1.0.dist-info").is_dir()


def test_real_pip_offline_install_preserves_configured_target(venv_python: str, tmp_path: Path):
    """Clearing find-links for the offline install keeps every other pip setting: `target` under
    `[global]` in a pip config file still decides where the packages go."""
    env = _stage_fake_dynamo(tmp_path, "1.0.1", "gooddep")
    _write_wheel(tmp_path / "wheels", "gooddep", "1.0", ["gooddep/__init__.py"])
    target = tmp_path / "target"
    target.mkdir()
    config = tmp_path / "pip.conf"
    config.write_text(f"[global]\ntarget = {target}\n")

    result = _run_install(venv_python, tmp_path, {**env, "PIP_CONFIG_FILE": str(config), "PYTHONPATH": str(target)})

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Installing 2 staged wheels and 1 dependencies offline" in result.stdout
    assert (target / "gooddep-1.0.dist-info").is_dir()
    assert (target / "dynamo" / "llm.py").is_file()
    assert not (_site_packages(venv_python) / "gooddep-1.0.dist-info").exists()


def test_real_pip_write_failure_before_metadata_is_not_retried(venv_python: str, tmp_path: Path):
    """pip writes the dependency's first file, fails on the second (its destination is a directory)
    before any of its metadata exists, and the install is not run again."""
    env = _stage_fake_dynamo(tmp_path, "1.0.0", "brokendep")
    _write_wheel(tmp_path / "wheels", "brokendep", "1.0", ["brokendep/__init__.py", "brokendep/data.py"])
    site_packages = _site_packages(venv_python)
    (site_packages / "brokendep" / "data.py").mkdir(parents=True)

    result = _run_install(venv_python, tmp_path, env)

    assert result.returncode != 0
    assert (site_packages / "brokendep" / "__init__.py").is_file()
    assert not list(site_packages.glob("brokendep-*.dist-info"))
    assert result.stdout.count("Installing 2 staged wheels and 1 dependencies offline") == 1
    assert "retrying" not in result.stdout


def test_real_pip_identical_installs_have_identical_package_fingerprints(tmp_path: Path):
    """Regression: no package is recorded by its temporary wheelhouse path, so two identical
    installs fingerprint the same."""
    env = _stage_fake_dynamo(tmp_path, "1.0.3", "gooddep")
    _write_wheel(tmp_path / "wheels", "gooddep", "1.0", ["gooddep/__init__.py"])
    fingerprints = []
    for name in ("node-a", "node-b"):
        python = _make_venv(tmp_path / name)
        result = _run_install(python, tmp_path, env)
        assert result.returncode == 0, result.stdout + result.stderr
        freeze = subprocess.run([python, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
        fingerprints.append({"pip_packages": {"python3": freeze.stdout.splitlines()}})

    packages = fingerprints[0]["pip_packages"]["python3"]
    assert "gooddep==1.0" in packages
    # The fake wheel's metadata spells the name ai_dynamo; the staged path is the stable one.
    staged = f"ai_dynamo @ {(tmp_path / 'wheels' / 'ai_dynamo-1.0.3-py3-none-any.whl').as_uri()}#sha256="
    assert any(line.startswith(staged) for line in packages)
    assert diff_fingerprints(fingerprints[0], fingerprints[1]).package_diffs == []


@contextlib.contextmanager
def _serve(handler: type[http.server.BaseHTTPRequestHandler]) -> Iterator[int]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


class _QuietHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def reply(self, status: int, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        for name, value in {"Content-Length": str(len(body)), "Cache-Control": "no-store", **(headers or {})}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)


def _authenticated_file_host(wheel: Path, unauthorized: list[str]) -> type[_QuietHandler]:
    """A host that serves ``wheel`` at /files/<name> only with Basic auth user:secret, and records
    the path of every request without it."""
    authorization = "Basic " + base64.b64encode(b"user:secret").decode()

    class FileHost(_QuietHandler):
        def do_GET(self):
            if self.headers.get("Authorization") != authorization:
                unauthorized.append(self.path)
                self.reply(401, headers={"WWW-Authenticate": 'Basic realm="files"'})
            elif self.path == f"/files/{wheel.name}":
                self.reply(200, wheel.read_bytes(), {"Content-Type": "application/octet-stream"})
            else:
                self.reply(404)

    return FileHost


def test_real_pip_downloads_dependency_from_authenticated_second_host(venv_python: str, tmp_path: Path):
    """Regression: the index links a dependency on a second host with credentials in the link. pip
    strips them from the report's URLs, so the download finds the dependency by name again."""
    env = _stage_fake_dynamo(tmp_path, "1.0.2", "authdep")
    wheel = _write_wheel(tmp_path / "files", "authdep", "1.0", ["authdep/__init__.py"])
    unauthorized: list[str] = []

    with _serve(_authenticated_file_host(wheel, unauthorized)) as file_port:
        sha256 = hashlib.sha256(wheel.read_bytes()).hexdigest()
        link = f"http://user:secret@127.0.0.1:{file_port}/files/{wheel.name}#sha256={sha256}"

        class Index(_QuietHandler):
            def do_GET(self):
                if self.path.rstrip("/") == "/simple/authdep":
                    page = f'<html><body><a href="{link}">{wheel.name}</a></body></html>'
                    self.reply(200, page.encode(), {"Content-Type": "text/html"})
                else:
                    self.reply(404)

        with _serve(Index) as index_port:
            index_url = f"http://127.0.0.1:{index_port}/simple"
            result = _run_install(
                venv_python, tmp_path, {**env, "DYNAMO_INDEX_URL": index_url, "DYNAMO_EXTRA_INDEX_URL": index_url}
            )

    assert result.returncode == 0, result.stdout + result.stderr
    assert unauthorized == []
    assert (_site_packages(venv_python) / "authdep-1.0.dist-info").is_dir()


def test_real_pip_installs_dependency_declared_by_authenticated_url(venv_python: str, tmp_path: Path):
    """Regression: a staged wheel declares a dependency by a URL with credentials in it. The report
    has that URL without them, so the install runs online once, from the URL as declared, and pip
    freeze records the URL as the dependency's origin."""
    wheel = _write_wheel(tmp_path / "files", "directdep", "1.0", ["directdep/__init__.py"])
    unauthorized: list[str] = []

    with _serve(_authenticated_file_host(wheel, unauthorized)) as file_port:
        url = f"http://127.0.0.1:{file_port}/files/{wheel.name}"
        declared = f"directdep @ http://user:secret@127.0.0.1:{file_port}/files/{wheel.name}"
        result = _run_install(venv_python, tmp_path, _stage_fake_dynamo(tmp_path, "1.0.4", declared))

    assert result.returncode == 0, result.stdout + result.stderr
    assert unauthorized == []
    assert "declared by URL" in result.stdout
    assert "retrying" not in result.stdout
    freeze = subprocess.run([venv_python, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    assert any(line.startswith(f"directdep @ {url}") for line in freeze.stdout.splitlines()), freeze.stdout


def test_real_pip_installs_online_with_find_links_from_install_section(venv_python: str, tmp_path: Path):
    """Regression: a dependency is only in a directory that a pip config file sets as `find-links`
    under `[install]`. The download step, pip wheel, does not read that section, so the install runs
    online in one attempt, as before the resolve, download and offline steps."""
    env = _stage_fake_dynamo(tmp_path, "1.0.5", "configdep")
    links = tmp_path / "config-links"
    _write_wheel(links, "configdep", "1.0", ["configdep/__init__.py"])
    config = tmp_path / "pip.conf"
    config.write_text(f"[install]\nfind-links = {links}\n")

    result = _run_install(venv_python, tmp_path, {**env, "PIP_CONFIG_FILE": str(config)})

    assert result.returncode == 0, result.stdout + result.stderr
    assert "pip config has settings under [install]" in result.stdout
    assert "offline" not in result.stdout
    assert "retrying" not in result.stdout
    assert (_site_packages(venv_python) / "configdep-1.0.dist-info").is_dir()


@pytest.mark.parametrize("find_links_source", ["env", "global"])
def test_real_pip_installs_online_with_remote_find_links(venv_python: str, tmp_path: Path, find_links_source: str):
    env = _stage_fake_dynamo(tmp_path, "1.0.5", "linkdep")
    wheel = _write_wheel(tmp_path / "files", "linkdep", "1.0", ["linkdep/__init__.py"])
    artifact = wheel.read_bytes()
    sha256 = hashlib.sha256(artifact).hexdigest()
    late_requests: list[str] = []

    class FindLinks(_QuietHandler):
        def do_GET(self):
            if any(tmp_path.glob(f"srtctl-dynamo-*/wheels/{wheel.name}")):
                late_requests.append(self.path)
                if self.path == f"/files/{wheel.name}":
                    self.reply(404)
                    return
            if self.path == "/links":
                page = f'<a href="/files/{wheel.name}#sha256={sha256}">{wheel.name}</a>'
                self.reply(200, page.encode(), {"Content-Type": "text/html"})
            elif self.path == f"/files/{wheel.name}":
                self.reply(200, artifact, {"Content-Type": "application/octet-stream"})
            else:
                self.reply(404)

    with _serve(FindLinks) as port:
        links = f"http://127.0.0.1:{port}/links"
        if find_links_source == "env":
            env["PIP_FIND_LINKS"] = links
        else:
            config = tmp_path / "pip.conf"
            config.write_text(f"[global]\nfind-links = {links}\n")
            env["PIP_CONFIG_FILE"] = str(config)
        result = _run_install(venv_python, tmp_path, {**env, "TMPDIR": str(tmp_path), "PIP_NO_CACHE_DIR": "true"})

    assert result.returncode == 0, result.stdout + result.stderr
    assert "pip config has package-selection settings: find-links" in result.stdout
    assert "offline" not in result.stdout
    assert late_requests == []
    assert (_site_packages(venv_python) / "linkdep-1.0.dist-info").is_dir()


def test_real_pip_installs_online_with_no_binary(venv_python: str, tmp_path: Path):
    env = _stage_fake_dynamo(tmp_path, "1.0.5", "sourcedep")
    source = tmp_path / "sourcedep-1.0"
    wheel = _write_wheel(source, "sourcedep", "1.0", ["sourcedep/__init__.py"])
    (source / "pyproject.toml").write_text(
        '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n'
    )
    (source / "backend.py").write_text(
        "from pathlib import Path\n"
        "from shutil import copyfile\n"
        "def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):\n"
        f"    name = {wheel.name!r}\n"
        "    copyfile(name, Path(wheel_directory) / name)\n"
        "    return name\n"
    )
    with tarfile.open(tmp_path / "wheels" / f"{source.name}.tar.gz", "w:gz") as archive:
        archive.add(source, arcname=source.name)

    result = _run_install(venv_python, tmp_path, {**env, "PIP_NO_BINARY": "sourcedep"})

    assert result.returncode == 0, result.stdout + result.stderr
    assert "pip config has package-selection settings: no-binary" in result.stdout
    assert "offline" not in result.stdout
    assert (_site_packages(venv_python) / "sourcedep-1.0.dist-info").is_dir()


@pytest.mark.parametrize("transitive", [True, False], ids=["hashed-download", "no-download"])
def test_real_pip_installs_online_with_requirement(venv_python: str, tmp_path: Path, transitive: bool):
    env = _stage_fake_dynamo(tmp_path, "1.0.5", "gooddep" if transitive else "ai-dynamo-runtime")
    local_wheels = tmp_path / "wheels"
    if transitive:
        _write_wheel(local_wheels, "gooddep", "1.0", ["gooddep/__init__.py"])
    _write_wheel(local_wheels, "extra", "1.0", ["extra.py"])
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("extra==1.0\n")

    result = _run_install(venv_python, tmp_path, {**env, "PIP_REQUIREMENT": str(requirements)})

    assert result.returncode == 0, result.stdout + result.stderr
    assert "pip config has package-selection settings: requirement" in result.stdout
    assert "offline" not in result.stdout
    assert (_site_packages(venv_python) / "extra-1.0.dist-info").is_dir()


def test_real_pip_installs_online_with_remote_constraint(venv_python: str, tmp_path: Path):
    env = _stage_fake_dynamo(tmp_path, "1.0.5", "gooddep")
    wheel = _write_wheel(tmp_path / "wheels", "gooddep", "1.0", ["gooddep/__init__.py"])
    requests: list[str] = []

    class Constraints(_QuietHandler):
        def do_GET(self):
            requests.append(self.path)
            if any(tmp_path.glob(f"srtctl-dynamo-*/wheels/{wheel.name}")):
                self.reply(404)
                return
            self.reply(200, b"gooddep==1.0\n")

    with _serve(Constraints) as port:
        result = _run_install(
            venv_python,
            tmp_path,
            {**env, "PIP_CONSTRAINT": f"http://127.0.0.1:{port}/constraints.txt", "TMPDIR": str(tmp_path)},
        )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "pip config has package-selection settings: constraint" in result.stdout
    assert "offline" not in result.stdout
    assert requests == ["/constraints.txt"]
    assert (_site_packages(venv_python) / "gooddep-1.0.dist-info").is_dir()
