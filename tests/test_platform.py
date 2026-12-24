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
    PlatformCheck,
    check_platform_compatibility,
    job_host_platform,
    probe_host_platform,
)
from srtctl.core.schema import PlatformConfig, SrtConfig
from srtctl.core.validation import preflight_config_variants

GIB_KB = 1024**2
LINUX_KERNEL = "Linux version 6.8.0-generic (buildd@host) #1-Ubuntu SMP"
WSL_KERNEL = "Linux version 5.15.153.1-microsoft-standard-WSL2 (root@host) #1 SMP"
EARLY_WSL2_KERNEL = "Linux version 4.19.84-microsoft-standard (oe-user@oe-host) #1 SMP"
WSL1_KERNEL = "Linux version 4.4.0-19041-Microsoft (Microsoft@Microsoft.com) (gcc version 5.4.0) #488-Microsoft"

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
            "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits": smi,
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
            smi="NVIDIA H100 80GB HBM3, 81559, 580.105.08\nNVIDIA H100 80GB HBM3, 81559, 580.105.08",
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
            smi="NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 97887, 620.70.04",
            banner="| NVIDIA-SMI 620.70.04     KMD Version: 620.70.04     CUDA UMD Version: 13.5     |",
        )
        assert probe_host_platform().cuda_version == "13.5"

    @pytest.mark.parametrize("name", ["NVIDIA GB10", "Orin (nvgpu)"])
    @pytest.mark.parametrize("memory", ["[N/A]", "[Not Supported]"])
    def test_unified_memory_soc(self, fake_host, name, memory):
        fake_host(machine="aarch64", ram_gib=120, smi=f"{name}, {memory}, 580.95.05", banner="CUDA Version: 13.0")
        host = probe_host_platform()
        assert (host.arch, host.memory_type, host.vidmem_gb) == ("arm64", "unified", 120)

    @pytest.mark.parametrize("name", ["GRID A100-10C", "NVIDIA GH200 480GB", "[N/A]"])
    @pytest.mark.parametrize("memory", ["[N/A]", "[Not Supported]", "[Unknown Error]"])
    def test_unreadable_memory_does_not_make_a_gpu_unified(self, fake_host, name, memory):
        fake_host(smi=f"{name}, {memory}, 580.95.05")
        host = probe_host_platform()
        assert (host.memory_type, host.vidmem_gb, host.driver_version) == (None, None, "580.95.05")

    @pytest.mark.parametrize(
        "second_gpu",
        [
            "NVIDIA L4, [Unknown Error], 580.95.05",
            "NVIDIA L4, [N/A], 580.95.05",
            "Unable to determine the device handle for GPU0: 0000:02:00.0: Unknown Error",
        ],
    )
    def test_one_unreadable_gpu_leaves_the_total_unverified(self, fake_host, second_gpu):
        fake_host(smi=f"NVIDIA L4, 24576, 580.95.05\n{second_gpu}")
        host = probe_host_platform()
        assert (host.memory_type, host.vidmem_gb, host.driver_version) == (None, None, "580.95.05")

        (problem,) = check_platform_compatibility(PlatformConfig(min_vidmem_gb=32), host)
        assert not problem.confirmed

    @pytest.mark.parametrize("kernel", [WSL_KERNEL, EARLY_WSL2_KERNEL])
    def test_wsl2_is_not_linux(self, fake_host, kernel):
        fake_host(kernel=kernel)
        assert probe_host_platform().os == "wsl2"

    def test_wsl1_is_neither_wsl2_nor_linux(self, fake_host):
        fake_host(kernel=WSL1_KERNEL)
        assert probe_host_platform().os is None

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
        host = job_host_platform({"launcher": "docker"})
        assert (host.arch, host.execution) == ("arm64", "container")

    def test_slurm_login_node_says_nothing_about_compute_nodes(self, fake_host, cluster):
        fake_host()
        for cluster_config in (None, {}, {"launcher": "slurm"}):
            assert job_host_platform(cluster_config) == HostPlatformInfo(execution="container")

    @pytest.mark.parametrize("launcher", launchers().values(), ids=launchers())
    def test_every_launcher_declares_where_and_how_it_runs(self, launcher):
        assert launcher.execution_mode in ("container", "native")
        assert isinstance(launcher.runs_on_submit_host, bool)

    @pytest.mark.parametrize(
        ("explicit", "ambient", "code"),
        [("docker", "slurm", "platform-mismatch"), ("slurm", "docker", "platform-unverified")],
    )
    def test_preflight_takes_the_launcher_from_the_given_cluster_config(
        self, fake_host, cluster, explicit, ambient, code
    ):
        cluster(launcher=ambient, platform_check="skip")
        fake_host(machine="x86_64")
        (result,) = preflight_config_variants(
            _recipe(arch="arm64"), cluster_config={"launcher": explicit, "platform_check": "warn"}
        )
        assert [issue.code for issue in result.warnings] == [code]


class TestPlatformCheck:
    """``cluster_config`` is read, and the host probed, only when there is something to compare."""

    SPEC = PlatformConfig(os="macos")

    @staticmethod
    def _unreadable():
        raise AssertionError("must not load the cluster config")

    def test_flag_wins_over_the_cluster_setting(self):
        assert PlatformCheck(None, lambda: None).mode == "skip"
        assert PlatformCheck(None, dict).mode == "skip"
        assert PlatformCheck(None, lambda: {"platform_check": "enforce"}).mode == "enforce"
        assert PlatformCheck("skip", lambda: {"platform_check": "enforce"}).mode == "skip"

    @pytest.mark.parametrize(
        ("flag", "spec"),
        [("enforce", None), ("enforce", PlatformConfig()), (None, None), ("skip", SPEC)],
        ids=["no-block", "empty-block", "no-block-no-flag", "skip"],
    )
    def test_nothing_to_check_reads_nothing(self, flag, spec):
        assert PlatformCheck(flag, self._unreadable).mismatches(spec) == []

    def test_cluster_and_host_are_read_once(self, monkeypatch):
        reads = []
        monkeypatch.setattr(host_platform, "probe_host_platform", lambda execution: reads.append("host") or HOST)
        check = PlatformCheck(None, lambda: reads.append("cluster") or {"launcher": "docker", "platform_check": "warn"})
        for _ in range(3):
            assert [problem.field for problem in check.mismatches(self.SPEC)] == ["os"]
        assert reads == ["cluster", "host"]


class TestCompatibility:
    @pytest.mark.parametrize(
        ("field", "met", "unmet"),
        [
            ("os", "linux", "wsl2"),
            ("execution", "container", "native"),
            ("arch", "x86_64", "arm64"),
            ("memory_type", "dedicated", "unified"),
            ("min_vidmem_gb", 24, 25),  # 23.99 GiB is a 24 GiB card
            ("min_vidmem_gb", 23.99, 23.995),  # a fractional minimum is not rounded up to
            ("min_vidmem_gb", 23.84, 24.5),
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

    @pytest.mark.parametrize(
        ("size", "minimum", "message"),
        [
            (23.46, 23.5, "requires at least 23.5 GiB, found 23.46 GiB"),
            (24564 / 1024, 23.99, "requires at least 23.99 GiB, found 23.988 GiB"),
            (23.8, 23.84, "requires at least 23.84 GiB, found 23.8 GiB"),
            (95.6, 200, "requires at least 200 GiB, found 95.6 GiB"),
        ],
    )
    def test_found_memory_always_reads_as_less_than_required(self, size, minimum, message):
        (problem,) = check_platform_compatibility(
            PlatformConfig(min_vidmem_gb=minimum), HostPlatformInfo(vidmem_gb=size)
        )
        assert problem.message == message

    def test_labels_are_never_compared(self):
        spec = PlatformConfig(hardware="mac-studio-m4-max", accelerator="Apple M4 Max", notes="anything")
        assert check_platform_compatibility(spec, HOST) == []
        assert check_platform_compatibility(spec, HostPlatformInfo()) == []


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


class TestPreflightOutput:
    """The status marks of ``srtctl preflight``."""

    def test_pass(self, run_cli):
        code, output = run_cli("preflight", _recipe(os="linux"), "--enforce-platform")
        assert code == 0
        assert output.splitlines() == [
            "✅ base",
            "  ✅ model.path: HuggingFace model ID: Qwen/Qwen3-0.6B",
            "  ✅ model.container: Container image URI: vllm/vllm-openai:v0.11.0",
            "  ✅ platform: every checked requirement is met",
            output.splitlines()[-1],
        ]
        assert output.splitlines()[-1].startswith("✅ Preflight passed for ")

    def test_warn(self, run_cli):
        code, output = run_cli("preflight", _recipe(os="macos"), "--platform-check", "warn")
        assert code == 0
        assert "✅ base" in output
        assert "  ⚠️  platform.os: requires macos, found linux" in output
        assert output.splitlines()[-1].startswith("✅ Preflight passed for ")
        assert output.splitlines()[-1].endswith(" with 1 warning")
        assert "✅ platform" not in output
        assert "❌" not in output

    def test_fail(self, run_cli):
        recipe = _recipe(os="macos")
        recipe["model"]["path"] = "/absent/model"
        code, output = run_cli("preflight", recipe, "--enforce-platform")
        assert code == 1
        assert output.startswith("❌ base\n")
        assert "  ❌ model.path: Model '/absent/model' is not a local model path" in output
        assert "  ❌ platform.os: requires macos, found linux" in output
        assert "  ✅ model.container: " in output
        assert "\n❌ Error [preflight_failed]: Preflight failed for " in output
        assert "Preflight passed" not in output

    def test_invalid_recipe_is_reported_once(self, run_cli):
        code, output = run_cli("preflight", _recipe(os="beos"))
        assert code == 1
        marked = [line for line in output.splitlines() if line.startswith("  ")]
        assert [line[:11] for line in marked if "❌" in line] == ["  ❌ schema:"]

    def test_skipped_check_is_visible_only_with_a_block(self, run_cli):
        assert "  ⏭️  platform: not checked" in run_cli("preflight", _recipe(os="macos"))[1]
        assert "platform" not in run_cli("preflight", copy.deepcopy(RECIPE))[1].replace("platform-test", "")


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


def test_every_command_probes_once(run_cli, monkeypatch):
    probes = []
    monkeypatch.setattr(host_platform, "probe_host_platform", lambda execution: probes.append(1) or HOST)
    submitted = []
    monkeypatch.setattr(submit, "submit_with_orchestrator", lambda **kwargs: submitted.append(1))
    base = {key: value for key, value in _recipe(os="macos").items() if key != "schema"}
    override = {"schema": 2, "base": base, "override_a": {"name": "a"}, "override_b": {"name": "b"}}
    sweep = {**_recipe(os="macos"), "sweep": {"concurrency": [1, 2, 3]}}

    for command, recipe, variants, jobs in (
        ("preflight", override, 2, 0),
        ("dry-run", override, 2, 2),
        ("apply", sweep, 3, 3),
    ):
        probes.clear()
        submitted.clear()
        output = run_cli(command, recipe, "--platform-check", "warn")[1]
        assert output.count("platform.os: requires macos") == variants
        assert (command, len(probes), len(submitted)) == (command, 1, jobs)


def test_render_takes_the_flag(run_cli, monkeypatch, tmp_path):
    rendered = []
    monkeypatch.setattr(submit, "submit_with_orchestrator", lambda **kwargs: rendered.append(kwargs["render_dir"]))
    flags = ("--to", str(tmp_path / "rendered"), "--no-preflight")

    code, output = run_cli("render", _recipe(os="macos"), *flags, "--enforce-platform")
    assert code == 1
    assert "platform.os: requires macos, found linux" in output
    assert rendered == []

    code, output = run_cli("render", _recipe(os="macos"), *flags, "--platform-check", "warn")
    assert code == 0
    assert "platform.os: requires macos, found linux" in output
    assert rendered == [tmp_path / "rendered"]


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
        submit.submit_single(
            config_path=path, dry_run=True, platform_check=PlatformCheck("enforce", lambda: {"launcher": "docker"})
        )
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
