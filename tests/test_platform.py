# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the recipe ``platform:`` block: schema, host probe, comparison, and the CLI flags."""

import copy
import dataclasses
import json

import pytest
import yaml
from marshmallow import ValidationError

from srtctl.cli import submit
from srtctl.contract.failures import FailureCode, SrtFailure
from srtctl.core import platform as host_platform
from srtctl.core.launcher import launchers
from srtctl.core.lockfile import write_lockfile
from srtctl.core.platform import (
    HostPlatformInfo,
    check_platform_compatibility,
    job_host_platform,
    probe_host_platform,
    resolve_platform_check,
)
from srtctl.core.schema import PlatformConfig, SrtConfig

GIB_KB = 1024**2
LINUX_KERNEL = "Linux version 6.8.0-generic (buildd@host) #1-Ubuntu SMP"
WSL_KERNEL = "Linux version 5.15.153.1-microsoft-standard-WSL2 (root@host) #1 SMP"

RECIPE = {
    "schema": 2,
    "name": "platform-test",
    "model": {"path": "hf:Qwen/Qwen3-0.6B", "container": "vllm/vllm-openai:v0.11.0", "precision": "bf16"},
    "resources": {"gpu_type": "l4", "gpus_per_node": 1},
    "roles": {"agg": {"nodes": 1, "workers": 1, "gpus": 1}},
    "engine": {"type": "vllm"},
    "frontend": {"type": "vllm", "enable_multiple_frontends": False},
    "benchmark": {"type": "manual"},
}

HOST = HostPlatformInfo(
    os="linux",
    execution="container",
    arch="x86_64",
    memory_type="dedicated",
    vidmem_gb=23.99,
    host_ram_gb=125.6,
    driver_version="580.105.08",
    cuda_version="12.8",
)


def _recipe(**platform) -> dict:
    return {**copy.deepcopy(RECIPE), "platform": platform}


@pytest.fixture
def fake_host(monkeypatch):
    """Pretend to be another machine at the OS seams the probe reads."""

    def install(*, system="Linux", machine="x86_64", kernel=LINUX_KERNEL, ram_gib=128, smi=None, banner=None):
        files = {"/proc/version": kernel, "/proc/meminfo": f"MemTotal:       {ram_gib * GIB_KB} kB\nMemFree: 1 kB\n"}
        commands = {
            "nvidia-smi": banner,
            "nvidia-smi --query-gpu=memory.total,driver_version --format=csv,noheader,nounits": smi,
            "sysctl -n hw.memsize": str(ram_gib * 1024**3),
        }
        monkeypatch.setattr(host_platform.platform, "system", lambda: system)
        monkeypatch.setattr(host_platform.platform, "machine", lambda: machine)
        monkeypatch.setattr(host_platform, "_read_text", lambda path: files[path] if system == "Linux" else "")
        monkeypatch.setattr(host_platform, "_run_cmd", commands.__getitem__)

    return install


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    def write(**settings):
        path = tmp_path / "srtslurm.yaml"
        path.write_text(yaml.safe_dump(settings))
        monkeypatch.setenv("SRTSLURM_CONFIG", str(path))

    write(launcher="docker")
    return write


@pytest.fixture
def run_cli(tmp_path, monkeypatch, cluster, capsys):
    """Run ``srtctl <command> -f <recipe> <flags>`` on ``HOST``; returns (exit code, output)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(host_platform, "probe_host_platform", lambda execution: HOST)

    def run(command: str, recipe: dict, *flags: str) -> tuple[int, str]:
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(recipe))
        monkeypatch.setattr("sys.argv", ["srtctl", command, "-f", str(path), *flags])
        try:
            submit.main()
            code = 0
        except SystemExit as exc:
            code = int(exc.code or 0)
        captured = capsys.readouterr()
        return code, captured.out + captured.err

    return run


class TestSchema:
    def test_every_field_loads(self):
        block = {
            "os": "linux",
            "execution": "container",
            "arch": "arm64",
            "hardware": "dgx-spark",
            "accelerator": "GB10",
            "memory_type": "unified",
            "min_vidmem_gb": 100.0,
            "min_host_ram_gb": 110.5,
            "min_driver_version": "580.0",
            "min_cuda_version": "12.8",
            "notes": "shared pool",
        }
        spec = PlatformConfig.Schema().load(block)
        assert spec.declared == block
        assert set(block) == {item.name for item in dataclasses.fields(PlatformConfig)}

    def test_block_is_optional(self):
        assert SrtConfig.Schema().load(copy.deepcopy(RECIPE)).platform is None
        assert SrtConfig.Schema().load(_recipe()).platform.declared == {}

    @pytest.mark.parametrize(
        ("field", "value"),
        [("os", "freebsd"), ("execution", "vm"), ("arch", "aarch64"), ("memory_type", "shared"), ("gpu", "L4")],
    )
    def test_unknown_names_are_rejected(self, field, value):
        with pytest.raises(ValidationError, match=field):
            SrtConfig.Schema().load(_recipe(**{field: value}))

    @pytest.mark.parametrize("field", ["min_vidmem_gb", "min_host_ram_gb"])
    @pytest.mark.parametrize("value", [0, -1, float("inf")])
    def test_memory_minimum_must_be_positive_and_finite(self, field, value):
        with pytest.raises((ValueError, ValidationError)):
            SrtConfig.Schema().load(_recipe(**{field: value}))

    @pytest.mark.parametrize("field", ["min_driver_version", "min_cuda_version"])
    @pytest.mark.parametrize("value", ["", "latest", "12.", ".8", "12.8-rc1", "v580", "12.8\n", 12.8])
    def test_versions_must_be_quoted_dotted_numbers(self, field, value):
        with pytest.raises((ValueError, ValidationError)):
            SrtConfig.Schema().load(_recipe(**{field: value}))


class TestProbe:
    def test_linux_sums_discrete_gpus(self, fake_host):
        fake_host(
            smi="81559, 580.105.08\n81559, 580.105.08",
            banner="| NVIDIA-SMI 580.105.08    Driver Version: 580.105.08    CUDA Version: 13.0     |",
        )
        assert probe_host_platform("container") == HostPlatformInfo(
            os="linux",
            execution="container",
            arch="x86_64",
            memory_type="dedicated",
            vidmem_gb=2 * 81559 / 1024,
            host_ram_gb=128,
            driver_version="580.105.08",
            cuda_version="13.0",
        )

    def test_newer_nvidia_smi_banner(self, fake_host):
        fake_host(
            smi="97887, 620.70.04",
            banner="| NVIDIA-SMI 620.70.04     KMD Version: 620.70.04     CUDA UMD Version: 13.5     |",
        )
        assert probe_host_platform().cuda_version == "13.5"

    @pytest.mark.parametrize("memory", ["[N/A]", "[Not Supported]"])
    def test_nvidia_gpu_without_its_own_memory_is_unified(self, fake_host, memory):
        fake_host(machine="aarch64", ram_gib=120, smi=f"{memory}, 580.95.05", banner="CUDA Version: 13.0")
        host = probe_host_platform()
        assert (host.arch, host.memory_type, host.vidmem_gb) == ("arm64", "unified", 120)

    def test_unreadable_gpu_memory_is_unknown_not_unified(self, fake_host):
        fake_host(smi="[Unknown Error], 580.95.05")
        host = probe_host_platform()
        assert (host.memory_type, host.vidmem_gb, host.driver_version) == (None, None, "580.95.05")

    def test_wsl2_is_not_linux(self, fake_host):
        fake_host(kernel=WSL_KERNEL)
        assert probe_host_platform().os == "wsl2"

    def test_apple_silicon_is_unified(self, fake_host):
        fake_host(system="Darwin", machine="arm64", ram_gib=64)
        assert probe_host_platform("native") == HostPlatformInfo(
            os="macos", execution="native", arch="arm64", memory_type="unified", vidmem_gb=64, host_ram_gb=64
        )

    def test_intel_mac_gpu_is_unknown(self, fake_host):
        fake_host(system="Darwin", machine="x86_64", ram_gib=32)
        host = probe_host_platform()
        assert (host.arch, host.memory_type, host.vidmem_gb, host.host_ram_gb) == ("x86_64", None, None, 32)

    def test_windows_names(self, fake_host):
        fake_host(system="Windows", machine="AMD64")
        host = probe_host_platform()
        assert (host.os, host.arch) == ("windows", "x86_64")

    @pytest.mark.parametrize("smi", [None, "", "No devices were found"])
    def test_no_usable_nvidia_smi_leaves_gpu_facts_unknown(self, fake_host, smi):
        fake_host(smi=smi)
        assert probe_host_platform() == HostPlatformInfo(os="linux", arch="x86_64", host_ram_gb=128)

    def test_missing_binary_does_not_raise(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PATH", str(tmp_path))
        host = probe_host_platform()
        assert (host.memory_type, host.vidmem_gb, host.driver_version, host.cuda_version) == (None, None, None, None)


class TestJobHost:
    def test_docker_probes_this_machine(self, fake_host, cluster):
        fake_host(machine="aarch64")
        host = job_host_platform()
        assert (host.arch, host.execution) == ("arm64", "container")

    def test_slurm_login_node_says_nothing_about_compute_nodes(self, fake_host, cluster):
        cluster(launcher="slurm")
        fake_host()
        assert job_host_platform() == HostPlatformInfo(execution="container")

    def test_every_launcher_declares_its_execution_mode(self):
        assert {cls.execution_mode for cls in launchers().values()} <= {"container", "native"}


class TestCompatibility:
    @pytest.mark.parametrize(
        ("field", "met", "unmet"),
        [
            ("os", "linux", "wsl2"),
            ("execution", "container", "native"),
            ("arch", "x86_64", "arm64"),
            ("memory_type", "dedicated", "unified"),
            ("min_vidmem_gb", 24, 25),  # 23.99 GiB is a 24 GiB card
            ("min_vidmem_gb", 23.99, 24.5),
            ("min_host_ram_gb", 125.6, 128),
            ("min_driver_version", "580.0", "580.106"),
            ("min_driver_version", "580.99", "1000"),  # numbers, not strings
            ("min_cuda_version", "12.8.0", "12.10"),
        ],
    )
    def test_each_requirement(self, field, met, unmet):
        assert check_platform_compatibility(PlatformConfig(**{field: met}), HOST) == []
        (problem,) = check_platform_compatibility(PlatformConfig(**{field: unmet}), HOST)
        assert problem.field == field
        assert problem.confirmed

        (unknown,) = check_platform_compatibility(PlatformConfig(**{field: met}), HostPlatformInfo())
        assert unknown.field == field
        assert not unknown.confirmed

    def test_labels_are_never_compared(self):
        spec = PlatformConfig(hardware="mac-studio-m4-max", accelerator="Apple M4 Max", notes="anything")
        assert check_platform_compatibility(spec, HOST) == []
        assert check_platform_compatibility(spec, HostPlatformInfo()) == []


def test_flag_wins_over_the_cluster_setting():
    assert resolve_platform_check(None, None) == "skip"
    assert resolve_platform_check(None, {}) == "skip"
    assert resolve_platform_check(None, {"platform_check": "enforce"}) == "enforce"
    assert resolve_platform_check("skip", {"platform_check": "enforce"}) == "skip"


@pytest.mark.parametrize("command", ["dry-run", "preflight"])
class TestCommands:
    def test_default_skips_without_probing(self, run_cli, monkeypatch, command):
        def probe(_execution):
            raise AssertionError("the default must not probe the host")

        monkeypatch.setattr(host_platform, "probe_host_platform", probe)
        code, output = run_cli(command, _recipe(os="macos"))
        assert code == 0
        assert "platform.os" not in output

    def test_warn_prints_and_passes(self, run_cli, command):
        code, output = run_cli(command, _recipe(os="macos"), "--platform-check", "warn")
        assert code == 0
        assert "platform.os: requires macos, found linux" in output

    @pytest.mark.parametrize("flags", [("--platform-check", "enforce"), ("--enforce-platform",)])
    def test_enforce_lists_every_mismatch(self, run_cli, command, flags):
        recipe = _recipe(
            os="windows",
            execution="native",
            arch="arm64",
            memory_type="unified",
            min_vidmem_gb=80,
            min_host_ram_gb=512,
            min_driver_version="590.0",
            min_cuda_version="13.0",
        )
        code, output = run_cli(command, recipe, *flags)
        assert code == 1
        assert "preflight_failed" in output
        for field in recipe["platform"]:
            assert f"- platform.{field}: requires" in output

    def test_enforce_passes_on_a_matching_host(self, run_cli, command):
        code, output = run_cli(command, _recipe(os="linux", min_vidmem_gb=24), "--enforce-platform")
        assert code == 0, output

    def test_enforce_only_warns_about_what_it_cannot_verify(self, run_cli, monkeypatch, command):
        monkeypatch.setattr(host_platform, "probe_host_platform", lambda execution: HostPlatformInfo(os="linux"))
        code, output = run_cli(command, _recipe(os="linux", min_driver_version="580.0"), "--enforce-platform")
        assert code == 0
        assert "platform.min_driver_version: requires at least 580.0; could not be verified" in output

    def test_cluster_default_applies_and_a_flag_overrides_it(self, run_cli, cluster, command):
        cluster(launcher="docker", platform_check="enforce")
        assert run_cli(command, _recipe(os="macos"))[0] == 1
        assert run_cli(command, _recipe(os="macos"), "--platform-check", "skip")[0] == 0

    def test_the_two_flags_exclude_each_other(self, run_cli, command):
        code, output = run_cli(command, _recipe(), "--enforce-platform", "--platform-check", "warn")
        assert code != 0
        assert "not allowed with argument" in output


def test_apply_enforce_refuses_before_submitting(run_cli, monkeypatch):
    def submit_job(**_kwargs):
        raise AssertionError("must not submit")

    monkeypatch.setattr(submit, "submit_with_orchestrator", submit_job)
    code, output = run_cli("apply", _recipe(arch="arm64"), "--enforce-platform", "--no-preflight", "--json")
    assert code != 0
    record = next(
        entry
        for entry in (json.loads(line) for line in output.splitlines() if line.startswith("{"))
        if entry["status"] == "error"
    )
    assert record["code"] == "preflight_failed"
    assert record["issues"] == [
        {"code": "platform-mismatch", "field": "platform.arch", "message": "requires arm64, found x86_64"}
    ]


def test_apply_submits_a_mismatched_recipe_by_default(run_cli, monkeypatch):
    submitted = []
    monkeypatch.setattr(submit, "submit_with_orchestrator", lambda **kwargs: submitted.append(kwargs["config"].name))
    run_cli("apply", _recipe(arch="arm64"), "--no-preflight")
    assert submitted == ["platform-test"]


def test_enforce_reaches_override_variants(run_cli):
    recipe = {
        "schema": 2,
        "base": {key: value for key, value in _recipe(os="linux").items() if key != "schema"},
        "override_mac": {"platform": {"os": "macos"}},
    }
    assert run_cli("dry-run", recipe)[0] == 0
    code, output = run_cli("dry-run", recipe, "--enforce-platform")
    assert code == 1
    assert "platform.os: requires macos, found linux" in output


def test_enforce_reaches_a_sweep_dry_run(run_cli):
    recipe = {**_recipe(os="macos"), "sweep": {"concurrency": [1, 2]}}
    assert run_cli("dry-run", recipe)[0] == 0
    code, output = run_cli("dry-run", recipe, "--enforce-platform")
    assert code == 1
    assert output.count("platform.os: requires macos, found linux") == 1


def test_submit_single_raises_srt_failure(tmp_path, monkeypatch, cluster):
    monkeypatch.setattr(host_platform, "probe_host_platform", lambda execution: HOST)
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(_recipe(min_vidmem_gb=80)))
    with pytest.raises(SrtFailure, match=r"platform.min_vidmem_gb: requires at least 80 GiB, found 24.0 GiB") as info:
        submit.submit_single(config_path=path, dry_run=True, platform_check="enforce")
    assert info.value.code is FailureCode.PREFLIGHT_FAILED


@pytest.mark.parametrize("keep_recipe", [True, False], ids=["recipe-copy", "resolved-config"])
def test_lockfile_keeps_the_block(tmp_path, keep_recipe):
    recipe = _recipe(os="linux", accelerator="L4", min_driver_version="580.0")
    if keep_recipe:
        (tmp_path / "config.yaml").write_text(yaml.safe_dump(recipe))
    config = SrtConfig.Schema().load(recipe)
    assert write_lockfile(tmp_path, config)
    locked = yaml.safe_load((tmp_path / "recipe.lock.yaml").read_text())
    locked.pop("lock")
    assert SrtConfig.Schema().load(locked).platform == config.platform
