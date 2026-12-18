# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The NVIDIA power default: CPU and GPU power telemetry on by default for NVIDIA gpu_types.

``apply_nvidia_power_default`` (core/config.py) adds the block during cluster-default
resolution, marked ``nvidia_default_pending``; ``decide_power_default``
(core/power_default.py) decides once what of it can run: a whole-run blocker turns it off,
a GPU- or CPU-only blocker drops that leg, each with a warning. Setup, preflight and the
launch read that decision. tests/test_power_default_persist.py covers how submit writes it
into the job's runtime config.
"""

import copy
import dataclasses
import logging
from pathlib import Path

import pytest
import yaml
from marshmallow import ValidationError

import srtctl.core.config as core_config
from srtctl.cli.submit import validate_setup
from srtctl.core import setup_checks
from srtctl.core.config import (
    NVIDIA_POWER_DEFAULT,
    generate_override_configs,
    resolve_config_with_defaults,
)
from srtctl.core.power_default import decide_power_default, describe_power_default, require_power_default_decided
from srtctl.core.schema import DEFAULT_DCGM_EXPORTER, ClusterConfig, SrtConfig, power_telemetry_runs
from srtctl.core.validation import preflight_config_variants
from srtctl.services.implicit import DCGM_EXPORTER_SERVICE_NAME, effective_services

SKIP_WARNING = "NVIDIA power default skipped"
GPU_SKIP_WARNING = "NVIDIA power default: GPU power skipped"
CPU_SKIP_WARNING = "NVIDIA power default: CPU power skipped"

# The two blocks InferenceX merges into every recipe that measures power
# (inferencex-e2e/configs/srt-recipes/telemetry-dcgm.yaml and telemetry-native.yaml).
INFERENCEX_DCGM_BLOCK = {
    "enabled": True,
    "collect_interval_ms": 1000,
    "storage_subdir": "power",
    "startup_timeout_seconds": 120,
    "request_timeout_seconds": 2,
    "required": False,
    "dcgm_exporter": {
        "container_image": "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.0-4.8.3-distroless",
        "port": 19401,
        "command": "dcgm-exporter --collect-interval=1000 --address :19401 -f /configs/dcgm-counters-noprof.csv",
    },
}
INFERENCEX_NATIVE_BLOCK = {"enabled": True, "storage_subdir": "power", "startup_timeout_seconds": 300, "required": True}


def _checkout(root: Path, *, cpu_power_exporter: bool) -> Path:
    """A srtctl checkout after make setup, with or without the optional CPU power exporter."""
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "nats-server").touch()
    (root / "configs" / "etcd").touch()
    (root / "bin").mkdir()
    (root / "bin" / "uv").touch()
    (root / "bin" / "tachometer-scraper").touch()
    if cpu_power_exporter:
        exporter = root / "bin" / "cpu-power-exporter"
        exporter.write_text("#!/bin/sh\n")  # not an ELF, so no architecture is claimed
        exporter.chmod(0o755)
    return root


@pytest.fixture
def srtslurm(monkeypatch, tmp_path):
    """Set the srtslurm.yaml settings srtctl reads at load (srtctl_root, port_bases).

    By default the checkout has bin/cpu-power-exporter installed; tests of a checkout
    without it call ``srtslurm(srtctl_root=<tree without it>)``.
    """
    settings = {"srtctl_root": str(_checkout(tmp_path / "srtctl", cpu_power_exporter=True))}

    def configure(**overrides):
        settings.update(overrides)

    monkeypatch.setattr(core_config, "get_srtslurm_setting", lambda key, default=None: settings.get(key, default))
    return configure


@pytest.fixture(autouse=True)
def _installed_checkout(srtslurm):
    """Every test loads against a checkout with the exporter installed unless it says otherwise."""


def _cluster(**settings):
    """A cluster config as load_cluster_config returns it: srtslurm.yaml loaded and dumped back."""
    schema = ClusterConfig.Schema()
    return schema.dump(schema.load(settings))


def _recipe(gpu_type="gb300", telemetry=None, benchmark=None, **extra):
    recipe = {
        "schema": 2,
        "name": "test",
        "model": {"path": "/model", "container": "/image", "precision": "bf16"},
        "resources": {"gpu_type": gpu_type} if gpu_type else {},
        "roles": {"agg": {"nodes": 1}},
        "benchmark": benchmark or {"type": "sa-bench", "isl": 1024, "osl": 1024, "concurrencies": [8]},
        **extra,
    }
    if telemetry is not None:
        recipe["telemetry"] = telemetry
    return recipe


def _load(recipe, cluster, *, preflight=True):
    """Load the recipe and decide its power default, as ``srtctl apply`` does."""
    loaded = SrtConfig.Schema().load(resolve_config_with_defaults(recipe, cluster))
    return decide_power_default(loaded, preflight=preflight)[0]


DECISION_LOGGER = "srtctl.core.power_default"


class TestDetection:
    @pytest.mark.parametrize(
        "gpu_type", ["gb300", "gb200", "b200", "b300", "h100", "h200", "vr200", "GB300", " h100 ", "VR200"]
    )
    def test_an_nvidia_gpu_type_without_telemetry_gets_the_default(self, gpu_type):
        resolved = resolve_config_with_defaults(_recipe(gpu_type), _cluster())
        assert resolved["telemetry"] == {
            **NVIDIA_POWER_DEFAULT,
            "origin": "nvidia_default_pending",
            "dcgm_exporter": ClusterConfig.Schema().dump(ClusterConfig())["default_gpu_exporter"],
        }
        loaded = SrtConfig.Schema().load(resolved)
        # Loading reads nothing from the host for the default; the decision does.
        assert loaded.telemetry.power_default_pending
        telemetry = decide_power_default(loaded, preflight=True)[0].telemetry
        assert telemetry.enabled
        assert telemetry.origin == "nvidia_default"
        assert (telemetry.cpu_power_exporter.port, telemetry.cpu_power_exporter.source) == (9405, "auto")
        assert (telemetry.collect_interval_ms, telemetry.startup_timeout_seconds) == (1000, 180.0)
        assert (telemetry.storage_subdir, telemetry.required) == ("power", False)

    def test_the_cluster_default_gpu_type_counts_when_the_recipe_sets_none(self):
        telemetry = _load(_recipe(gpu_type=None), _cluster(default_gpu_type="gb200")).telemetry
        assert telemetry.enabled and telemetry.origin == "nvidia_default"

    @pytest.mark.parametrize("gpu_type", ["mi355x", "mi300x", "not-a-gpu", None])
    def test_amd_unknown_or_unset_gpu_types_get_nothing(self, gpu_type, caplog):
        with caplog.at_level(logging.INFO, logger="srtctl.core.config"):
            resolved = resolve_config_with_defaults(_recipe(gpu_type), _cluster())
        assert "telemetry" not in resolved
        assert not _load(_recipe(gpu_type), _cluster()).telemetry.enabled
        if gpu_type:
            assert "is not an NVIDIA gpu_type" in caplog.text

    def test_no_srtslurm_yaml_means_no_default(self):
        resolved = resolve_config_with_defaults(_recipe("gb300"), None)
        assert "telemetry" not in resolved

    def test_cluster_key_enabled_forces_the_default_on_any_gpu_type(self):
        for gpu_type in ("mi355x", None):
            telemetry = _load(_recipe(gpu_type), _cluster(default_power_telemetry="enabled")).telemetry
            assert telemetry.enabled and telemetry.origin == "nvidia_default"

    def test_cluster_key_disabled_turns_the_default_off_for_nvidia(self):
        resolved = resolve_config_with_defaults(_recipe("gb300"), _cluster(default_power_telemetry="disabled"))
        assert "telemetry" not in resolved

    def test_cluster_key_rejects_unknown_values(self):
        with pytest.raises(ValidationError):
            ClusterConfig.Schema().load({"default_power_telemetry": "on"})

    def test_a_gpu_type_inside_variants_base_is_detected_after_expansion(self):
        base = _recipe("gb300")
        del base["schema"]  # declared beside `base`, not inside it
        raw = {
            "schema": 2,
            "base": base,
            "override_c16": {"benchmark": {"concurrencies": [16]}},
            "override_c32": {"benchmark": {"concurrencies": [32]}},
        }
        variants = generate_override_configs(raw)
        assert [suffix for suffix, _ in variants] == ["c16", "c32"]
        for _suffix, variant in variants:
            telemetry = _load(variant, _cluster()).telemetry
            assert telemetry.enabled and telemetry.origin == "nvidia_default"


class TestRecipeTelemetryWins:
    @pytest.mark.parametrize(
        "block",
        [
            {"enabled": False},
            {"enabled": True},
            {"enabled": True, "dcgm_exporter": None, "cpu_power_exporter": {"port": 9405}},
            {"cpu_power": {"enabled": False}},
            INFERENCEX_DCGM_BLOCK,
            INFERENCEX_NATIVE_BLOCK,
        ],
        ids=["enabled-false", "enabled-true", "cpu-only", "cpu_power", "inferencex-dcgm", "inferencex-native"],
    )
    def test_a_block_that_makes_a_power_choice_is_left_as_written(self, block):
        recipe = _recipe("gb300", telemetry=copy.deepcopy(block))
        resolved = resolve_config_with_defaults(recipe, _cluster(default_gpu_exporter=None))
        assert resolved["telemetry"] == block
        assert "origin" not in resolved["telemetry"]

    def test_a_tuning_only_block_is_merged_and_keeps_its_values(self):
        # The 16 InferenceX kimik3.1/vllm AgentX recipes carry exactly this block.
        telemetry = _load(_recipe("gb300", telemetry={"collector_join_timeout_seconds": 12}), _cluster()).telemetry
        assert telemetry.enabled and telemetry.origin == "nvidia_default"
        assert telemetry.collector_join_timeout_seconds == 12
        assert telemetry.cpu_power_exporter.port == 9405

    def test_merged_tuning_values_beat_the_default(self):
        block = {"startup_timeout_seconds": 300, "storage_subdir": "watts", "required": True}
        telemetry = _load(_recipe("gb300", telemetry=block), _cluster()).telemetry
        assert (telemetry.startup_timeout_seconds, telemetry.storage_subdir, telemetry.required) == (300, "watts", True)

    @pytest.mark.parametrize(
        ("block", "key"),
        [
            ({"collector_join_timeout_seconds": 5}, "collector_join_timeout_seconds"),
            ({"collect_interval_ms": 60000}, "collect_interval_ms=60000"),
            ({"startup_timeout_seconds": -1}, "startup_timeout_seconds"),
            ({"storage_subdir": "../out"}, "storage_subdir"),
        ],
        ids=["join-timeout", "interval", "startup-timeout", "storage-subdir"],
    )
    def test_a_bad_tuning_value_skips_the_default_and_keeps_the_value(self, block, key, caplog):
        """Base never validated these with telemetry off; the default must not start failing them."""
        with caplog.at_level(logging.WARNING, logger=DECISION_LOGGER):
            telemetry = _load(_recipe("gb300", telemetry=copy.deepcopy(block)), _cluster()).telemetry
        assert not telemetry.enabled
        assert SKIP_WARNING in caplog.text and key in caplog.text
        for name, value in block.items():
            assert getattr(telemetry, name) == value

    def test_a_bad_tuning_value_with_enabled_written_by_the_user_still_raises(self):
        block = {"enabled": True, "collector_join_timeout_seconds": 5, "cpu_power_exporter": {"port": 9405}}
        with pytest.raises(ValidationError, match="collector_join_timeout_seconds"):
            _load(_recipe("gb300", telemetry=block), _cluster())


class TestGpuExporter:
    def test_unset_cluster_exporter_falls_back_to_the_built_in_one(self):
        exporter = _load(_recipe("gb300"), _cluster()).telemetry.dcgm_exporter
        assert (exporter.container_image, exporter.port) == (DEFAULT_DCGM_EXPORTER.container_image, 9401)

    def test_a_cluster_exporter_set_in_srtslurm_yaml_is_used(self):
        image = "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.0-4.8.3-distroless"
        cluster = _cluster(default_gpu_exporter={"container_image": image, "port": 9401})
        assert _load(_recipe("gb300"), cluster).telemetry.dcgm_exporter.container_image == image

    def test_a_null_cluster_exporter_gives_a_cpu_only_run(self):
        telemetry = _load(_recipe("gb300"), _cluster(default_gpu_exporter=None)).telemetry
        assert telemetry.enabled
        assert telemetry.dcgm_exporter is None
        assert telemetry.cpu_power_exporter.port == 9405


class TestBlockedDefaultWarnsAndTurnsOff:
    """Whole-run blockers: neither leg can run."""

    def test_a_shared_storage_subdir_skips_the_default_and_the_recipe_loads(self, caplog):
        recipe = _recipe("gb300", observability={"tachometer": {"storage_subdir": "power"}})
        with caplog.at_level(logging.WARNING, logger=DECISION_LOGGER):
            telemetry = _load(recipe, _cluster()).telemetry
        assert not telemetry.enabled
        # Off clears both legs, so the block cannot read as a configured exporter.
        assert telemetry.cpu_power_exporter is None
        assert telemetry.dcgm_exporter is None
        assert telemetry.origin == "nvidia_default"
        assert SKIP_WARNING in caplog.text and "storage_subdir" in caplog.text

    @pytest.mark.parametrize(
        "overrides",
        [
            {"benchmark": {"type": "sglang-bench"}},
            {"observability": {"tachometer": {"storage_subdir": "power"}}},
        ],
        ids=["benchmark-type", "tachometer-subdir"],
    )
    def test_the_same_recipe_with_telemetry_written_by_the_user_still_raises(self, overrides):
        block = {**copy.deepcopy(NVIDIA_POWER_DEFAULT)}
        with pytest.raises(ValidationError):
            _load(_recipe("gb300", telemetry=block) | overrides, _cluster())


class TestResolvedConfigRoundTrip:
    @pytest.mark.parametrize("benchmark_type", ["sa-bench", "sglang-bench"])
    def test_a_dumped_resolved_config_reloads_to_the_same_telemetry(self, benchmark_type, caplog):
        benchmark = {"type": benchmark_type}
        if benchmark_type == "sa-bench":
            benchmark |= {"isl": 1024, "osl": 1024, "concurrencies": [8]}
        first = _load(_recipe("gb300", benchmark=benchmark), _cluster())
        # submit.py / lockfile.py resubmit a dump of the resolved config.
        dumped = yaml.safe_load(yaml.safe_dump(SrtConfig.Schema().dump(first)))
        with caplog.at_level(logging.WARNING, logger=DECISION_LOGGER):
            second = _load(dumped, _cluster())
        assert second.telemetry == first.telemetry


class TestOneLegDropped:
    """A blocker that only one leg hits drops that leg; the other keeps running."""

    @pytest.mark.parametrize(
        ("overrides", "reason"),
        [
            ({"benchmark": {"type": "sglang-bench"}}, "benchmark.type"),
            ({"benchmark": {"type": "sa-bench", "isl": 1024, "osl": 1024, "concurrencies": []}}, "concurrencies"),
            (
                {"services": [{"name": "etcd", "type": "etcd", "placement": {"node": "dedicated"}}]},
                "discovery plane",
            ),
        ],
        ids=["benchmark-type", "no-concurrencies", "dedicated-infra"],
    )
    def test_a_benchmark_or_deployment_gpu_power_cannot_measure_keeps_cpu_power(self, overrides, reason, caplog):
        """As on base, these checks are GPU power's: a CPU-only block loads with any benchmark."""
        recipe = _recipe("gb300") | overrides
        with caplog.at_level(logging.WARNING, logger=DECISION_LOGGER):
            telemetry = _load(recipe, _cluster()).telemetry
        assert telemetry.enabled and telemetry.dcgm_exporter is None
        assert telemetry.cpu_power_exporter is not None and telemetry.cpu_power_exporter.port == 9405
        assert GPU_SKIP_WARNING in caplog.text and reason in caplog.text
        assert SKIP_WARNING not in caplog.text

    def test_a_cpu_only_cluster_keeps_cpu_power_on_an_unsupported_benchmark(self):
        """Review finding 2: whole-run benchmark checks used to turn a CPU-only default off."""
        recipe = _recipe("gb300", benchmark={"type": "sglang-bench"})
        telemetry = _load(recipe, _cluster(default_gpu_exporter=None)).telemetry
        assert telemetry.enabled and telemetry.dcgm_exporter is None
        assert telemetry.cpu_power_exporter.port == 9405

    def test_a_checkout_without_the_cpu_exporter_keeps_gpu_power(self, srtslurm, tmp_path, caplog):
        srtslurm(srtctl_root=str(_checkout(tmp_path / "bare", cpu_power_exporter=False)))
        with caplog.at_level(logging.WARNING, logger=DECISION_LOGGER):
            telemetry = _load(_recipe("gb300"), _cluster()).telemetry
        assert telemetry.enabled
        assert telemetry.cpu_power_exporter is None
        assert telemetry.dcgm_exporter is not None
        assert CPU_SKIP_WARNING in caplog.text and "bin/cpu-power-exporter" in caplog.text

    def test_setup_then_passes_on_that_checkout(self, srtslurm, tmp_path):
        """Review finding: srtctl apply failed setup_incomplete on the optional binary."""
        bare = _checkout(tmp_path / "bare", cpu_power_exporter=False)
        srtslurm(srtctl_root=str(bare))
        validate_setup(bare, _load(_recipe("gb300"), _cluster()))

    @pytest.mark.parametrize(
        "exporter",
        [
            {"container_image": "", "binary": "configs/dcgm-exporter", "port": 9401},
            {"container_image": "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.0-4.8.3-distroless", "port": 0},
        ],
        ids=["host-native", "port-0"],
    )
    def test_a_cluster_gpu_exporter_power_cannot_use_keeps_cpu_power(self, exporter, caplog):
        """Review finding: every NVIDIA recipe failed to load on such a cluster."""
        with caplog.at_level(logging.WARNING, logger=DECISION_LOGGER):
            telemetry = _load(_recipe("gb300"), _cluster(default_gpu_exporter=exporter)).telemetry
        assert telemetry.enabled
        assert telemetry.dcgm_exporter is None
        assert telemetry.cpu_power_exporter.port == 9405
        assert GPU_SKIP_WARNING in caplog.text

    def test_a_tachometer_dcgm_exporter_keeps_cpu_power(self, caplog):
        tachometer = {"dcgm_exporter": {"container_image": "x#dcgm:1", "port": 9401}}
        recipe = _recipe("gb300", observability={"tachometer": tachometer})
        with caplog.at_level(logging.WARNING, logger=DECISION_LOGGER):
            telemetry = _load(recipe, _cluster()).telemetry
        assert telemetry.enabled and telemetry.dcgm_exporter is None and telemetry.cpu_power_exporter is not None
        assert GPU_SKIP_WARNING in caplog.text and "shared DCGM exporter" in caplog.text

    @pytest.mark.parametrize(
        "exporter", ["node_exporter", "process_exporter"], ids=["node-exporter", "process-exporter"]
    )
    def test_a_tachometer_exporter_on_9405_keeps_gpu_power(self, exporter, caplog):
        """Review finding (process exporter): the CPU exporter shared its port without a warning."""
        tachometer = {exporter: {"container_image": "x#exporter:1", "port": 9405}}
        recipe = _recipe("gb300", observability={"tachometer": tachometer})
        with caplog.at_level(logging.WARNING, logger=DECISION_LOGGER):
            telemetry = _load(recipe, _cluster()).telemetry
        assert telemetry.enabled and telemetry.cpu_power_exporter is None and telemetry.dcgm_exporter is not None
        assert CPU_SKIP_WARNING in caplog.text and f"tachometer.{exporter}" in caplog.text

    def test_worker_ports_moved_onto_9405_keep_gpu_power(self, srtslurm, caplog):
        """Review finding: port_bases moved the worker HTTP port onto the CPU exporter's."""
        srtslurm(port_bases={"http": 9405})
        recipe = _recipe("gb300", roles={"agg": {"nodes": 1, "workers": 1, "gpus": 4}})
        with caplog.at_level(logging.WARNING, logger=DECISION_LOGGER):
            telemetry = _load(recipe, _cluster(port_bases={"http": 9405})).telemetry
        assert telemetry.enabled and telemetry.cpu_power_exporter is None and telemetry.dcgm_exporter is not None
        assert CPU_SKIP_WARNING in caplog.text and "worker http ports" in caplog.text

    def test_a_dynamo_system_port_collision_is_reported_once(self, caplog):
        """Review finding 3: the system port showed up twice, from both port checks."""
        recipe = _recipe("gb300", roles={"agg": {"nodes": 1, "workers": 1, "gpus": 4}})
        (system_port,) = _load(recipe, _cluster(default_power_telemetry="disabled"))._dynamo_system_ports()
        # The default block with its CPU exporter moved onto that port, as srtctl would add it.
        resolved = resolve_config_with_defaults(recipe, _cluster())
        resolved["telemetry"]["cpu_power_exporter"]["port"] = system_port
        with caplog.at_level(logging.WARNING, logger=DECISION_LOGGER):
            telemetry = decide_power_default(SrtConfig.Schema().load(resolved), preflight=True)[0].telemetry
        assert telemetry.cpu_power_exporter is None
        assert caplog.text.count(f"cpu_power_exporter.port={system_port}") == 1

    def test_worker_ports_elsewhere_leave_the_cpu_exporter_alone(self, srtslurm):
        srtslurm(port_bases={"http": 12000})
        recipe = _recipe("gb300", roles={"agg": {"nodes": 1, "workers": 1, "gpus": 4}})
        telemetry = _load(recipe, _cluster(port_bases={"http": 12000})).telemetry
        assert telemetry.cpu_power_exporter is not None and telemetry.cpu_power_exporter.port == 9405

    def test_with_both_legs_dropped_the_default_is_off(self, srtslurm, tmp_path, caplog):
        srtslurm(srtctl_root=str(_checkout(tmp_path / "bare", cpu_power_exporter=False)))
        with caplog.at_level(logging.WARNING, logger=DECISION_LOGGER):
            telemetry = _load(_recipe("gb300"), _cluster(default_gpu_exporter=None)).telemetry
        assert not telemetry.enabled
        assert (telemetry.dcgm_exporter, telemetry.cpu_power_exporter) == (None, None)
        assert "neither GPU nor CPU power can run" in caplog.text

    def test_a_recipe_written_block_with_the_same_problem_still_raises(self):
        """The leg drops are the default's; a user who asked for GPU power gets the error."""
        exporter = {"container_image": "", "binary": "configs/dcgm-exporter", "port": 9401}
        block = {"enabled": True, "cpu_power_exporter": {"port": 9405}}
        with pytest.raises(ValidationError, match="container_image must be non-empty"):
            _load(_recipe("gb300", telemetry=block), _cluster(default_gpu_exporter=exporter))


class TestValidatorOrder:
    def test_a_colocated_recipe_that_does_not_fit_keeps_its_own_error(self):
        """Review finding: the default's port check packed the workers first and raised IndexError."""
        recipe = {
            "schema": 2,
            "name": "roles-test",
            "model": {"path": "/m", "container": "/c.sqsh", "precision": "fp8"},
            "resources": {"gpu_type": "h100", "gpus_per_node": 8},
            "engine": "sglang",
            "roles": {
                "prefill": {"nodes": 1, "workers": 1, "gpus": 6, "args": {"tensor-parallel-size": 6}},
                "decode": {"nodes": "colocate", "workers": 1, "gpus": 4, "args": {"tensor-parallel-size": 4}},
            },
            "frontend": {"type": "dynamo"},
            "benchmark": {"type": "sa-bench", "isl": 128, "osl": 128, "concurrencies": "4"},
        }
        with pytest.raises(ValidationError, match="colocated decode workers do not fit on the prefill nodes"):
            _load(recipe, _cluster())


class TestEvalOnly:
    """Review finding: EVAL_ONLY runs lost the Tachometer DCGM exporter to a power stage that never starts."""

    @pytest.mark.parametrize("written_by", ["default", "recipe"])
    def test_the_tachometer_keeps_its_dcgm_exporter_under_eval_only(self, written_by, monkeypatch):
        block = None if written_by == "default" else {"enabled": True, "cpu_power_exporter": {"port": 9405}}
        config = _load(_recipe("gb300", telemetry=block), _cluster())
        assert config.telemetry.enabled and config.telemetry.dcgm_exporter is not None

        monkeypatch.setenv("EVAL_ONLY", "true")
        assert not power_telemetry_runs(config)
        assert DCGM_EXPORTER_SERVICE_NAME in [entry.service.name for entry in effective_services(config)]

        monkeypatch.setenv("EVAL_ONLY", "false")
        assert power_telemetry_runs(config)
        assert DCGM_EXPORTER_SERVICE_NAME not in [entry.service.name for entry in effective_services(config)]


class TestPreflight:
    """Review finding: preflight checked the image of a default the schema had already turned off."""

    @staticmethod
    def _telemetry_issues(recipe, cluster):
        (result,) = preflight_config_variants(recipe, cluster_config=cluster)
        return [issue for issue in result.errors if issue.field.startswith("telemetry")]

    def test_a_skipped_default_has_no_image_to_check(self):
        cluster = _cluster(default_gpu_exporter={"container_image": "/missing/dcgm-exporter.sqsh", "port": 9401})
        recipe = _recipe("gb300", benchmark={"type": "sglang-bench"})
        assert self._telemetry_issues(recipe, cluster) == []

    def test_a_dropped_gpu_leg_has_no_image_to_check(self):
        cluster = _cluster(default_gpu_exporter={"container_image": "/missing/dcgm-exporter.sqsh", "port": 0})
        assert self._telemetry_issues(_recipe("gb300"), cluster) == []

    def test_a_missing_local_gpu_image_drops_the_gpu_leg_and_preflight_passes(self, caplog):
        """Review finding: preflight failed a recipe that never asked for telemetry on the cluster's image."""
        cluster = _cluster(default_gpu_exporter={"container_image": "/missing/dcgm-exporter.sqsh", "port": 9401})
        with caplog.at_level(logging.WARNING, logger=DECISION_LOGGER):
            telemetry = _load(_recipe("gb300"), cluster).telemetry
        assert telemetry.enabled and telemetry.dcgm_exporter is None and telemetry.cpu_power_exporter is not None
        assert GPU_SKIP_WARNING in caplog.text and "does not exist on this host" in caplog.text
        assert self._telemetry_issues(_recipe("gb300"), cluster) == []

    def test_a_local_gpu_image_that_exists_keeps_the_gpu_leg(self, tmp_path):
        image = tmp_path / "dcgm-exporter.sqsh"
        image.touch()
        cluster = _cluster(default_gpu_exporter={"container_image": str(image), "port": 9401})
        assert _load(_recipe("gb300"), cluster).telemetry.dcgm_exporter.container_image == str(image)
        assert self._telemetry_issues(_recipe("gb300"), cluster) == []

    def test_with_preflight_off_a_missing_local_gpu_image_is_left_to_the_compute_node(self, caplog):
        """Clusters with ``preflight: false`` keep images on the compute nodes only."""
        cluster = _cluster(default_gpu_exporter={"container_image": "/missing/dcgm-exporter.sqsh", "port": 9401})
        with caplog.at_level(logging.WARNING, logger=DECISION_LOGGER):
            telemetry = _load(_recipe("gb300"), cluster, preflight=False).telemetry
        assert telemetry.enabled and telemetry.cpu_power_exporter is not None
        assert telemetry.dcgm_exporter.container_image == "/missing/dcgm-exporter.sqsh"
        assert GPU_SKIP_WARNING not in caplog.text

    def test_every_override_variant_is_decided_and_checked(self):
        cluster = _cluster(default_gpu_exporter={"container_image": "/missing/dcgm-exporter.sqsh", "port": 9401})
        base = {key: value for key, value in _recipe("gb300").items() if key != "schema"}
        raw = {"schema": 2, "base": base, "override_a": {"name": "a"}, "override_b": {"name": "b"}}
        results = preflight_config_variants(raw, cluster_config=cluster)
        assert [result.variant for result in results] == ["a", "b"]
        assert all(not [i for i in r.errors if i.field.startswith("telemetry")] for r in results)

    def test_a_recipe_written_block_with_a_missing_image_is_still_reported(self):
        block = {"enabled": True, "dcgm_exporter": {"container_image": "/missing/dcgm-exporter.sqsh", "port": 9401}}
        issues = self._telemetry_issues(_recipe("gb300", telemetry=block), _cluster())
        assert [issue.field for issue in issues] == ["telemetry.dcgm_exporter.container_image"]


class TestCheckoutCheckCache:
    """Review finding 4: the binary check is cached, but never past a change to the checkout."""

    def test_repeated_loads_run_the_check_once(self, monkeypatch):
        calls = []
        real = setup_checks.arch_from_binary
        monkeypatch.setattr(setup_checks, "arch_from_binary", lambda path: calls.append(path) or real(path))
        for _ in range(3):
            assert _load(_recipe("gb300"), _cluster()).telemetry.cpu_power_exporter is not None
        assert len(calls) <= 1

    def test_a_chmod_after_a_load_is_seen(self, srtslurm, tmp_path, caplog):
        root = _checkout(tmp_path / "tree", cpu_power_exporter=True)
        srtslurm(srtctl_root=str(root))
        assert _load(_recipe("gb300"), _cluster()).telemetry.cpu_power_exporter is not None
        (root / "bin" / "cpu-power-exporter").chmod(0o644)
        with caplog.at_level(logging.WARNING, logger=DECISION_LOGGER):
            assert _load(_recipe("gb300"), _cluster()).telemetry.cpu_power_exporter is None
        assert "present but not executable" in caplog.text


class TestDecidedOnce:
    """Loading never decides; decide_power_default is the only place, and marks the block decided."""

    def test_loading_reads_nothing_from_the_host(self, srtslurm, tmp_path, caplog):
        srtslurm(srtctl_root=str(_checkout(tmp_path / "bare", cpu_power_exporter=False)))
        cluster = _cluster(default_gpu_exporter={"container_image": "/missing/dcgm-exporter.sqsh", "port": 9401})
        with caplog.at_level(logging.WARNING):
            loaded = SrtConfig.Schema().load(resolve_config_with_defaults(_recipe("gb300"), cluster))
            replaced = dataclasses.replace(loaded, setup_script="x.sh")
        for config in (loaded, replaced):
            assert config.telemetry.power_default_pending
            assert config.telemetry.dcgm_exporter is not None and config.telemetry.cpu_power_exporter is not None
        assert "NVIDIA power default" not in caplog.text

    def test_a_decided_block_is_not_decided_again(self, srtslurm, tmp_path):
        decided = _load(_recipe("gb300"), _cluster())
        # Another host: no exporter binary. The decided block keeps both legs.
        srtslurm(srtctl_root=str(_checkout(tmp_path / "bare", cpu_power_exporter=False)))
        again, decision = decide_power_default(decided, preflight=True)
        assert again is decided
        assert (decision.applied, decision.gpu, decision.cpu) == (True, True, True)

    @pytest.mark.parametrize("where", ["recipe", "override-variant"])
    def test_the_pending_origin_in_a_yaml_file_is_rejected(self, where, tmp_path):
        block = {"collect_interval_ms": 1000, "origin": "nvidia_default_pending"}
        recipe = _recipe("gb300", telemetry=block)
        if where == "override-variant":
            base = {key: value for key, value in recipe.items() if key != "schema"}
            recipe = {"schema": 2, "base": base, "override_x": {"benchmark": {"concurrencies": [4]}}}
            recipe = generate_override_configs(recipe)[0][1]
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(recipe))
        with pytest.raises(ValueError, match="nvidia_default_pending is internal"):
            core_config.load_config(path)
        with pytest.raises(ValueError, match="nvidia_default_pending is internal"):
            resolve_config_with_defaults(recipe, None)

    def test_a_hand_written_decided_origin_is_validated_like_the_recipe_s_own(self):
        """Writing origin: nvidia_default opts into nothing: it is already decided."""
        block = {**NVIDIA_POWER_DEFAULT, "origin": "nvidia_default"}
        with pytest.raises(ValidationError, match="benchmark.type"):
            _load(_recipe("gb300", telemetry=block, benchmark={"type": "sglang-bench"}), _cluster())

    def test_a_pending_default_reaching_job_code_raises(self):
        loaded = SrtConfig.Schema().load(resolve_config_with_defaults(_recipe("gb300"), _cluster()))
        with pytest.raises(RuntimeError, match="never decided"):
            require_power_default_decided(loaded)
        with pytest.raises(RuntimeError, match="never decided"):
            describe_power_default(loaded)
