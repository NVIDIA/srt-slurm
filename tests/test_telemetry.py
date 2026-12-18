# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Tachometer and DCGM power telemetry."""

import json
import re
import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from marshmallow import ValidationError

from srtctl.backends import SGLangBackend, TRTLLMBackend, VLLMBackend
from srtctl.cli.mixins.frontend_stage import FrontendTopology
from srtctl.cli.mixins.telemetry_stage import NodeProbe, NodeProbesStopped, TelemetryStageMixin
from srtctl.contract.failures import FailureCode, SrtFailure
from srtctl.core.power.contract import Reason
from srtctl.core.power.device_order import GPU_INDEX_ORDER_STEP_PREFIX
from srtctl.core.power.topology import build_expected_devices
from srtctl.core.power.validate_artifacts import validate_power_artifacts
from srtctl.core.processes import ManagedProcess, ProcessRegistry
from srtctl.core.schema import (
    BenchmarkConfig,
    CpuPowerConfig,
    CpuPowerExporterConfig,
    FrontendConfig,
    GpuLabelsConfig,
    GpuMetricsConfig,
    GpuPowerMetricConfig,
    ModelConfig,
    ObservabilityConfig,
    PlacementConfig,
    ReportingConfig,
    ReportingStatusConfig,
    ResourceConfig,
    RoleConfig,
    SrtConfig,
    TachometerConfig,
    TelemetryConfig,
    TelemetryExporterConfig,
)
from srtctl.core.telemetry import ServiceMetricsTarget, generate_tachometer_config
from srtctl.core.topology import Process
from srtctl.frontends import get_frontend
from srtctl.services import ServiceConfig, ServicePlacementConfig
from tests.test_power_device_order import MI355X_EXPORTER_INDEX, MI355X_KFD_BUSES, MI355X_PROBE_OUTPUT


def _make_config(
    *,
    tachometer: TachometerConfig | None = None,
    telemetry: TelemetryConfig | None = None,
    benchmark: BenchmarkConfig | None = None,
) -> SrtConfig:
    tachometer = tachometer or TachometerConfig(enabled=False)
    return SrtConfig(
        name="test",
        model=ModelConfig(path="/model", container="/image", precision="fp4"),
        resources=ResourceConfig(gpu_type="h100"),
        benchmark=benchmark or BenchmarkConfig(type="manual"),
        observability=ObservabilityConfig(enabled=bool(tachometer.enabled), tachometer=tachometer),
        telemetry=telemetry or TelemetryConfig(),
    )


def _sa_bench(**overrides) -> BenchmarkConfig:
    return BenchmarkConfig(type="sa-bench", concurrencies=[4], placement=PlacementConfig(node="head"), **overrides)


def _dcgm_power(**overrides) -> TelemetryConfig:
    fields: dict = {
        "enabled": True,
        "collect_interval_ms": 1000,
        "storage_subdir": "power",
        "required": True,
        "startup_timeout_seconds": 30.0,
        "request_timeout_seconds": 2.0,
        "dcgm_exporter": TelemetryExporterConfig(container_image="dcgm-exporter", port=9401),
    }
    fields.update(overrides)
    return TelemetryConfig(**fields)


class TestTachometerConfig:
    """Tachometer schema validation."""

    def test_scraper_does_not_require_container_image(self):
        config = _make_config(
            tachometer=TachometerConfig(
                enabled=True,
                dcgm_exporter=TelemetryExporterConfig(container_image="dcgm:latest", port=9401),
                node_exporter=TelemetryExporterConfig(container_image="node:latest", port=9101),
            )
        )

        assert config.observability.tachometer.binary_path == "tachometer-scraper"

    def test_scraper_exporters_are_optional(self):
        config = _make_config(tachometer=TachometerConfig(enabled=True))

        assert config.observability.tachometer.dcgm_exporter is None
        assert config.observability.tachometer.node_exporter is None

    def test_exporters_resolve_to_built_in_defaults(self):
        """No exporter blocks needed: pinned multi-arch registry defaults."""
        tachometer = TachometerConfig()
        assert tachometer.dcgm_exporter is None  # raw stays None (power/--bash gates)
        assert tachometer.resolved_dcgm_exporter.port == 9401
        assert "dcgm-exporter" in tachometer.resolved_dcgm_exporter.container_image
        assert tachometer.resolved_node_exporter.port == 9101
        assert "node-exporter" in tachometer.resolved_node_exporter.container_image
        assert tachometer.process_exporter is None
        assert tachometer.resolved_process_exporter.port == 9256
        # Host-native by default: the upstream image is FROM scratch and some
        # enroot deployments cannot start it (no /root, no /bin/sh).
        assert tachometer.resolved_process_exporter.binary == "configs/process-exporter"
        assert tachometer.resolved_process_exporter.container_image == ""

    def test_process_exporter_requires_binary_or_container_image(self):
        with pytest.raises(ValidationError, match="observability.tachometer.process_exporter"):
            _make_config(
                tachometer=TachometerConfig(
                    enabled=True,
                    process_exporter=TelemetryExporterConfig(container_image="", port=9256),
                )
            )

    def test_process_exporter_container_override_is_accepted(self):
        custom = TelemetryExporterConfig(container_image="/containers/process-exporter.sqsh", port=9300)
        config = _make_config(tachometer=TachometerConfig(enabled=True, process_exporter=custom))
        assert config.observability.tachometer.resolved_process_exporter is custom
        assert config.observability.tachometer.resolved_process_exporter.binary is None

    def test_process_exporter_groups_name_every_srtctl_process_class(self):
        """The process-exporter config must isolate the frontend in its own group
        (its CPU is the signal the Prometheus surface cannot carry) and expose
        thread-name breakdowns; first match wins, so the launcher precedes the
        module it wraps."""
        from srtctl.services.config import ServiceConfig
        from srtctl.services.exporters import ProcessExporterService, process_exporter_config_yaml
        from srtctl.services.registry import ServiceLaunchContext

        text = process_exporter_config_yaml((TRTLLMBackend(), SGLangBackend(), VLLMBackend()))
        names = [line.split("name:", 1)[1].strip() for line in text.splitlines() if "name:" in line]
        assert names[0] == "frontend"
        assert names.index("trtllm_llmapi_launch") < names.index("dynamo_trtllm")
        for expected in (
            "dynamo_trtllm",
            "dynamo_sglang",
            "sglang_scheduler",
            "sglang_dp_controller",
            "sglang_detokenizer",
            "dynamo_vllm",
            "vllm_engine_core",
            "vllm_worker",
            "vllm_api_server",
            "vllm_dp_coordinator",
            "vllm_serve",
            "vllm_router",
            "aiperf",
            "etcd",
            "nats",
        ):
            assert expected in names
        assert names.index("sglang_scheduler") < names.index("dynamo_sglang")
        assert names.index("vllm_engine_core") < names.index("dynamo_vllm")
        assert names.index("vllm_worker") < names.index("dynamo_vllm")
        assert "dynamo\\.frontend" in text

        # The container launch (a declared container) reaches the group file through /logs.
        service = ServiceConfig(name="process-exporter", type="process-exporter", container="pe:latest")
        cmd = ProcessExporterService().build_command(service, ServiceLaunchContext.preview())
        assert cmd[:3] == ["/bin/process-exporter", "-config.path", "/logs/process-exporter.yml"]
        assert "-threads=true" in cmd
        assert "-children=false" in cmd
        # smaps_rollup walks every page table each scrape; seconds per scrape on hosts with large resident pools.
        assert "-gather-smaps=false" in cmd
        assert "-web.listen-address=:9256" in cmd

        # A recipe opts back into PSS through args, which follow the defaults (Go flags keep the last value).
        service = ServiceConfig(name="process-exporter", type="process-exporter", args=["-gather-smaps=true"])
        cmd = ProcessExporterService().build_command(service, ServiceLaunchContext.preview())
        assert cmd.index("-gather-smaps=true") > cmd.index("-gather-smaps=false")

    @pytest.mark.parametrize(
        ("cmdline", "expected"),
        [
            ("trtllm-llmapi-launch python3 -m dynamo.trtllm", "trtllm_llmapi_launch"),
            ("/opt/bin/trtllm-llmapi-launch python3 -m dynamo.trtllm", "trtllm_llmapi_launch"),
            ("/bin/bash /opt/bin/trtllm-llmapi-launch python3 -m dynamo.trtllm", "trtllm_llmapi_launch"),
            ("python3 -m tensorrt_llm.llmapi.mgmn_worker_node --rank 0", "trtllm_engine"),
            ("python3 -m dynamo.trtllm --disaggregation-mode decode", "dynamo_trtllm"),
            ("python3 -m dynamo.frontend", "frontend"),
            ("python3 -m dynamo.sglang --disaggregation-mode prefill", "dynamo_sglang"),
            ("sglang::scheduler_DP1_TP1_EP1", "sglang_scheduler"),
            ("sglang::data_parallel_controller", "sglang_dp_controller"),
            ("sglang::detokenizer", "sglang_detokenizer"),
            ("python3 -m dynamo.vllm --disaggregation-mode decode", "dynamo_vllm"),
            # The TileRT Dynamo pairing's prefill runs the release's entry, which runs
            # dynamo.vllm's worker in-process; the TileRT decode server stays unmatched.
            ("python3 -m tilert.pd_vllm.dynamo_prefill --disaggregation-mode prefill", "dynamo_vllm"),
            ("env TILERT_PD_NNODES=1 python -m tilert.pd_vllm.decode_server", None),
            ("VLLM::EngineCore", "vllm_engine_core"),
            ("VLLM::EngineCore_DP3", "vllm_engine_core"),
            ("VLLM::Worker_DP0_TP1_EP1", "vllm_worker"),
            ("VLLM::APIServer_DP2", "vllm_api_server"),
            ("VLLM::DPCoordinator", "vllm_dp_coordinator"),
            ("/usr/bin/python3 /usr/local/bin/vllm serve /model --port 8000", "vllm_serve"),
            ("vllm-rs serve /model --grpc-port 50051", "vllm_serve"),
            ("python3 -m vllm.entrypoints.cli.main serve /model --headless", "vllm_serve"),
            ("python3 -m vllm.entrypoints.openai.api_server", None),
            ('srun --overlap bash -c "export A=1 && exec vllm serve /model --port 8000"', None),
            ("python3 /srtctl-runtime/nsys_window.py worker --spec {} -- vllm serve /model", None),
            ("/opt/nvidia/nsys/bin/nsys launch --trace=nvtx vllm serve /model", None),
            ("trtllm-llmapi-launch-other", None),
            ("python3 -m tensorrt_llm.llmapi.mgmn_worker_node_extra", None),
        ],
    )
    def test_process_exporter_matches_full_command_lines(self, cmdline, expected):
        """Match full argv, including interpreter prefixes and separate engine children."""
        from srtctl.services.exporters import process_exporter_config_yaml

        engines = (TRTLLMBackend(), SGLangBackend(), VLLMBackend())
        groups = yaml.safe_load(process_exporter_config_yaml(engines))["process_names"]
        matched = next(
            (
                group["name"]
                for group in groups
                if group.get("cmdline") and all(re.search(pattern, cmdline) for pattern in group["cmdline"])
            ),
            None,
        )
        assert matched == expected

    @pytest.mark.parametrize("engine", [TRTLLMBackend(), SGLangBackend(), VLLMBackend()], ids=lambda b: b.type)
    def test_process_exporter_groups_come_from_the_recipe_engine(self, engine):
        """An engine contributes its own groups between the frontend and the shared
        client/infra groups; other engines' groups are not written."""
        from srtctl.services.exporters import process_exporter_config_yaml

        names = [group["name"] for group in yaml.safe_load(process_exporter_config_yaml((engine,)))["process_names"]]
        own = [group.name for group in engine.process_exporter_groups]
        assert own and names[1 : 1 + len(own)] == own
        assert names[0] == "frontend" and names[-1] == "dcgm_exporter"
        others = {
            group.name
            for other in (TRTLLMBackend(), SGLangBackend(), VLLMBackend())
            if other.type != engine.type
            for group in other.process_exporter_groups
        }
        assert not others & set(names)

    def test_process_exporter_host_command_uses_host_paths(self):
        """Host-native launch: no /logs mount exists, so the binary and the
        group file are both addressed by their host paths."""
        from types import SimpleNamespace

        from srtctl.services.config import ServiceConfig
        from srtctl.services.exporters import ProcessExporterService
        from srtctl.services.registry import ServiceLaunchContext

        ctx = ServiceLaunchContext.preview()
        ctx.runtime.log_dir = Path("/lustre/out/logs")
        service = ServiceConfig(
            name="process-exporter", type="process-exporter", options={"binary": "/srt/configs/process-exporter"}
        )
        with patch("srtctl.services.exporters.resolve_host_binary", return_value=Path("/srt/configs/process-exporter")):
            cmd = ProcessExporterService().build_command(service, ctx)
        assert cmd[:3] == ["/srt/configs/process-exporter", "-config.path", "/lustre/out/logs/process-exporter.yml"]
        assert "-web.listen-address=:9256" in cmd
        assert "-threads=true" in cmd
        del SimpleNamespace

    def test_dcgm_sampling_follows_the_scrape_knob(self):
        """One knob rules both cadences: the tachometer-owned DCGM exporter
        samples NVML exactly as often as tachometer scrapes it. It must NOT
        inherit the power template's 100ms — 10 Hz NVML sampling measured
        ~2% ITL p50 overhead on GB300 decode (isolation runs, 2026-09-06);
        the power path keeps 100ms because dense sampling is its purpose."""
        from srtctl.core.power.mapping import DCGM_EXPORTER_COMMAND_TEMPLATE
        from srtctl.services.implicit import find_service
        from srtctl.services.registry import ServiceLaunchContext, get_service_kind

        def command(config):
            service = find_service(config, "dcgm-exporter")
            return get_service_kind(service.type).build_command(service, ServiceLaunchContext.preview())

        assert command(_make_config(tachometer=TachometerConfig(enabled=True))) == [
            "dcgm-exporter",
            "--collect-interval=1000",
            "--address",
            ":9401",
        ]
        slow = _make_config(tachometer=TachometerConfig(enabled=True, collect_interval_ms=5000))
        assert "--collect-interval=5000" in command(slow)

        # An explicit recipe command must still win over the derived template.
        custom = _make_config(
            tachometer=TachometerConfig(
                enabled=True,
                dcgm_exporter=TelemetryExporterConfig(
                    container_image="dcgm:latest", port=9401, command="dcgm-exporter --custom --address :{port}"
                ),
            )
        )
        assert command(custom) == ["dcgm-exporter", "--custom", "--address", ":9401"]

        assert "--collect-interval=100 " in DCGM_EXPORTER_COMMAND_TEMPLATE

    def test_node_exporter_enables_host_scheduler_collectors(self):
        """The tachometer node_exporter must collect the host scheduler-pressure
        family (PSI, procs/context-switch counters, memory-reclaim, per-NUMA free)
        on top of cpu/infiniband/meminfo -- the steady_probe.sh signal set that was
        otherwise uncollected. An explicit recipe command still wins."""
        from srtctl.services.exporters import NODE_EXPORTER_COLLECTORS
        from srtctl.services.implicit import find_service
        from srtctl.services.registry import ServiceLaunchContext, get_service_kind

        def command(config):
            service = find_service(config, "node-exporter")
            return get_service_kind(service.type).build_command(service, ServiceLaunchContext.preview())

        cmd = command(_make_config(tachometer=TachometerConfig(enabled=True)))
        assert "--collector.disable-defaults" in cmd
        for collector in ("cpu", "infiniband", "meminfo", "processes", "stat", "vmstat", "pressure", "meminfo_numa"):
            assert f"--collector.{collector}" in cmd, collector
        assert set(NODE_EXPORTER_COLLECTORS) >= {"stat", "vmstat", "pressure", "meminfo_numa"}
        # vmstat's default field set omits pgsteal (page-reclaim); the override
        # must add it while keeping pgmajfault. Verified against node-exporter v1.8.2.
        vmstat_fields = next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("--collector.vmstat.fields="))
        assert re.search(vmstat_fields, "pgmajfault")
        assert re.search(vmstat_fields, "pgsteal_kswapd")
        assert "--web.listen-address=:9101" in cmd

        # An explicit recipe command must still win over the derived template.
        custom = _make_config(
            tachometer=TachometerConfig(
                enabled=True,
                node_exporter=TelemetryExporterConfig(
                    container_image="node:latest", port=9101, command="/bin/node_exporter --custom :{port}"
                ),
            )
        )
        assert command(custom) == ["/bin/node_exporter", "--custom", ":9101"]

    def test_host_sampler_follows_the_scrape_knob(self, tmp_path):
        """The host sampler's cadence derives from the same single knob."""
        import threading

        from srtctl.analysis.host_sampler import try_start_host_sampler

        config = _make_config(tachometer=TachometerConfig(enabled=True, collect_interval_ms=4000))
        sampler = try_start_host_sampler(tmp_path, config.observability, threading.Event())
        try:
            assert sampler is not None
            assert sampler.interval_seconds == 4.0
        finally:
            if sampler is not None:
                sampler.stop()

    def test_default_exporters_false_disables_built_ins(self):
        tachometer = TachometerConfig(default_exporters=False)
        assert tachometer.resolved_dcgm_exporter is None
        assert tachometer.resolved_node_exporter is None
        assert tachometer.resolved_process_exporter is None

    def test_explicit_exporter_block_wins_over_default(self):
        custom = TelemetryExporterConfig(container_image="/containers/dcgm.sqsh", port=9500)
        tachometer = TachometerConfig(dcgm_exporter=custom)
        assert tachometer.resolved_dcgm_exporter is custom
        assert tachometer.resolved_node_exporter.port == 9101

    def test_default_collect_interval_is_one_second(self):
        """1000ms matches the retired RAW scraper's cadence; 200ms produced ~9M
        rows in a 25-minute run with no analysis consuming the extra
        resolution, and scrape load on worker endpoints is not free."""
        config = _make_config(tachometer=TachometerConfig(enabled=True))

        assert config.observability.tachometer.collect_interval_ms == 1000

    def test_scraper_requires_nonempty_binary_path(self):
        with pytest.raises(ValidationError, match="observability.tachometer.binary_path"):
            _make_config(
                tachometer=TachometerConfig(
                    enabled=True,
                    binary_path="",
                    dcgm_exporter=TelemetryExporterConfig(container_image="dcgm:latest", port=9401),
                    node_exporter=TelemetryExporterConfig(container_image="node:latest", port=9101),
                )
            )


class TestDcgmPowerConfig:
    """DCGM power telemetry validation is independent of Tachometer."""

    def test_accepts_dcgm_exporter_only(self):
        config = _make_config(telemetry=_dcgm_power(), benchmark=_sa_bench())

        assert config.telemetry.dcgm_exporter is not None

    def test_defaults_are_stable(self):
        defaults = TelemetryConfig()

        assert defaults.collect_interval_ms == 1000
        assert defaults.required is False
        assert defaults.startup_timeout_seconds == 30.0
        assert defaults.request_timeout_seconds == 2.0
        assert defaults.collector_join_timeout_seconds is None
        assert defaults.resolved_collector_join_timeout_seconds == 12.0
        assert defaults.cpu_power_exporter is None
        assert defaults.cpu_power.enabled is False
        assert defaults.cpu_power.source == "auto"
        assert defaults.cpu_power.storage_subdir == "cpu_power"

    def test_join_timeout_default_tracks_request_timeout(self):
        config = _make_config(
            telemetry=_dcgm_power(
                request_timeout_seconds=3.0,
            ),
            benchmark=_sa_bench(),
        )

        assert config.telemetry.resolved_collector_join_timeout_seconds == 16.0

    def test_explicit_join_timeout_still_has_to_clear_the_derived_floor(self):
        with pytest.raises(ValidationError, match="collector_join_timeout_seconds"):
            _make_config(
                telemetry=_dcgm_power(
                    request_timeout_seconds=3.0,
                    collector_join_timeout_seconds=14.0,
                ),
                benchmark=_sa_bench(),
            )

    @pytest.mark.parametrize(
        ("field_name", "exporter", "match"),
        [
            ("dcgm_exporter", TelemetryExporterConfig(container_image="", port=9401), "container_image"),
            ("node_exporter", TelemetryExporterConfig(container_image="node", port=0), "port"),
        ],
    )
    def test_configured_tachometer_exporters_are_validated(self, field_name, exporter, match):
        with pytest.raises(ValidationError, match=match):
            _make_config(tachometer=TachometerConfig(enabled=True, **{field_name: exporter}))

    @pytest.mark.parametrize(
        ("telemetry_overrides", "benchmark", "match"),
        [
            ({"dcgm_exporter": None}, None, "telemetry.dcgm_exporter"),
            (
                {"dcgm_exporter": TelemetryExporterConfig(container_image="", port=9401)},
                None,
                "container_image",
            ),
            (
                {"dcgm_exporter": TelemetryExporterConfig(container_image="dcgm", port=0)},
                None,
                "port",
            ),
            (
                {"dcgm_exporter": TelemetryExporterConfig(container_image="dcgm", port=70000)},
                None,
                "port",
            ),
            ({"collect_interval_ms": 0}, None, "collect_interval_ms"),
            ({"collect_interval_ms": -1}, None, "collect_interval_ms"),
            ({"collect_interval_ms": 3500}, None, "sample_gap_exceeded"),
            ({"startup_timeout_seconds": 0.0}, None, "startup_timeout_seconds"),
            ({"request_timeout_seconds": -1.0}, None, "request_timeout_seconds"),
            ({"collector_join_timeout_seconds": 2.0}, None, "collector_join_timeout_seconds"),
            ({"collector_join_timeout_seconds": 10.0}, None, "collector_join_timeout_seconds"),
            ({"storage_subdir": "/abs"}, None, "storage_subdir"),
            ({"storage_subdir": "../escape"}, None, "storage_subdir"),
            ({"storage_subdir": ""}, None, "storage_subdir"),
            ({}, BenchmarkConfig(type="mmlu"), "benchmark.type"),
            ({}, BenchmarkConfig(type="sa-bench", concurrencies=None), "benchmark.concurrencies"),
            ({}, BenchmarkConfig(type="sa-bench", concurrencies=[4, 4]), "benchmark.concurrencies"),
            ({}, BenchmarkConfig(type="sa-bench", concurrencies=[0]), "benchmark.concurrencies"),
        ],
    )
    def test_invalid_configurations_are_rejected(self, telemetry_overrides, benchmark, match):
        with pytest.raises(ValidationError, match=match):
            _make_config(
                telemetry=_dcgm_power(**telemetry_overrides),
                benchmark=benchmark or _sa_bench(),
            )

    @pytest.mark.parametrize("node", ["head", "first_decode", "last_decode"])
    def test_any_client_placement_is_accepted(self, node):
        """Clocks are assumed NTP-synchronised across the allocation, so the client may run anywhere."""
        config = _make_config(
            telemetry=_dcgm_power(),
            benchmark=BenchmarkConfig(type="sa-bench", concurrencies=[4], placement=PlacementConfig(node=node)),
        )

        assert config.benchmark.placement.node == node

    def test_a_dedicated_client_node_is_accepted(self):
        config = _make_config(
            telemetry=_dcgm_power(),
            benchmark=BenchmarkConfig(type="sa-bench", concurrencies=[4], placement=PlacementConfig(node="dedicated")),
        )

        assert config.benchmark.placement.dedicated is True

    def test_dcgm_power_rejects_a_sample_interval_above_the_contract_limit(self):
        telemetry = TelemetryConfig(
            enabled=True,
            collect_interval_ms=5000,
            storage_subdir="power",
            required=True,
            startup_timeout_seconds=30.0,
            request_timeout_seconds=2.0,
            collector_join_timeout_seconds=10.0,
            dcgm_exporter=TelemetryExporterConfig(container_image="dcgm-exporter", port=9401),
        )
        with pytest.raises(ValidationError, match="sample_gap_exceeded"):
            _make_config(telemetry=telemetry, benchmark=_sa_bench())

    def test_schema_constant_copies_match_the_power_contract(self):
        from srtctl.core import schema as schema_module
        from srtctl.core.power import contract

        assert schema_module._BENCHMARK_TYPE_SA_BENCH == contract.BENCHMARK_TYPE_SA_BENCH
        assert schema_module._DCGM_POWER_MAX_SAMPLE_GAP_SECONDS == contract.MAX_SAMPLE_GAP_SECONDS
        assert (
            schema_module._DCGM_POWER_COLLECT_CYCLE_TIMEOUT_GRACE_SECONDS
            == contract.COLLECT_CYCLE_TIMEOUT_GRACE_SECONDS
        )

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("power", True),
            ("nested/power", True),
            ("./power", True),
            ("power//samples", True),
            ("", False),
            (".", False),
            ("/power", False),
            ("~", False),
            ("~/power", False),
            ("../power", False),
            ("power/../escape", False),
        ],
    )
    def test_schema_path_copy_matches_the_power_contract(self, value, expected):
        from srtctl.core import schema as schema_module
        from srtctl.core.power import contract

        assert schema_module._is_safe_relative_subpath(value) is expected
        assert contract.is_safe_relative_subpath(value) is expected

    @pytest.mark.parametrize(
        ("telemetry", "dedicated", "rejected"),
        [
            (_dcgm_power(), True, True),
            (_dcgm_power(), False, False),
        ],
        ids=["dcgm-power-dedicated", "dcgm-power-shared"],
    )
    def test_a_dedicated_infra_node_is_rejected_for_dcgm_power(self, telemetry, dedicated, rejected):
        def build():
            return SrtConfig(
                name="test",
                model=ModelConfig(path="/model", container="/image", precision="fp4"),
                resources=ResourceConfig(gpu_type="h100"),
                benchmark=_sa_bench(),
                telemetry=telemetry,
                services=(
                    [ServiceConfig(name="etcd", type="etcd", placement=ServicePlacementConfig(node="dedicated"))]
                    if dedicated
                    else []
                ),
            )

        if rejected:
            with pytest.raises(ValidationError, match="placement.node: dedicated"):
                build()
            return

        assert build().infra_dedicated_node is dedicated


class TestCpuPowerExporterConfig:
    """The CPU power exporter leg is independent, best-effort, and off by default."""

    def test_absent_by_default(self):
        config = _make_config(telemetry=_dcgm_power(), benchmark=_sa_bench())

        assert config.telemetry.cpu_power_exporter is None

    def test_accepted_alongside_dcgm_power(self):
        config = _make_config(
            telemetry=_dcgm_power(cpu_power_exporter=CpuPowerExporterConfig(port=9405)),
            benchmark=_sa_bench(),
        )

        assert config.telemetry.cpu_power_exporter.port == 9405

    def test_rejected_for_an_out_of_range_port(self):
        with pytest.raises(ValidationError, match="telemetry.cpu_power_exporter.port"):
            _make_config(
                telemetry=_dcgm_power(cpu_power_exporter=CpuPowerExporterConfig(port=0)),
                benchmark=_sa_bench(),
            )

    def test_cpu_power_exporter_alone_is_sufficient_for_telemetry_enabled(self):
        """A recipe may enable telemetry for CPU power alone, with no dcgm_exporter at all."""
        config = SrtConfig(
            name="test",
            model=ModelConfig(path="/model", container="/image", precision="fp4"),
            resources=ResourceConfig(gpu_type="h100"),
            benchmark=BenchmarkConfig(type="manual"),
            telemetry=TelemetryConfig(enabled=True, cpu_power_exporter=CpuPowerExporterConfig(port=9405)),
        )

        assert config.telemetry.dcgm_exporter is None
        assert config.telemetry.cpu_power_exporter.port == 9405

    def test_rejected_for_an_invalid_source(self):
        with pytest.raises(ValidationError, match="telemetry.cpu_power_exporter.source"):
            _make_config(
                telemetry=_dcgm_power(cpu_power_exporter=CpuPowerExporterConfig(port=9405, source="nvml")),
                benchmark=_sa_bench(),
            )

    def test_accepts_each_valid_source(self):
        for source in ("auto", "acpi", "dcgm", "rapl"):
            config = _make_config(
                telemetry=_dcgm_power(cpu_power_exporter=CpuPowerExporterConfig(port=9405, source=source)),
                benchmark=_sa_bench(),
            )
            assert config.telemetry.cpu_power_exporter.source == source

    def test_rejected_for_colliding_with_dcgm_exporter_port(self):
        with pytest.raises(ValidationError, match="telemetry.cpu_power_exporter.port=9401"):
            _make_config(
                telemetry=_dcgm_power(cpu_power_exporter=CpuPowerExporterConfig(port=9401)),
                benchmark=_sa_bench(),
            )

    @pytest.mark.parametrize(
        ("port", "default_name"),
        [(9401, "dcgm_exporter"), (9101, "node_exporter")],
    )
    def test_rejected_for_colliding_with_a_built_in_tachometer_exporter_port(self, port, default_name):
        """#358 launches DCGM (9401) and node (9101) exporters by default with no
        explicit tachometer block; the collision check must see those resolved
        defaults, not just the raw (None) fields."""
        with pytest.raises(ValidationError, match=f"telemetry.cpu_power_exporter.port={port}.*{default_name}"):
            SrtConfig(
                name="test",
                model=ModelConfig(path="/model", container="/image", precision="fp4"),
                resources=ResourceConfig(gpu_type="h100"),
                benchmark=_sa_bench(),
                observability=ObservabilityConfig(
                    enabled=True,
                    tachometer=TachometerConfig(enabled=True, storage_subdir="tachometer"),
                ),
                telemetry=TelemetryConfig(
                    enabled=True,
                    storage_subdir="power",
                    cpu_power_exporter=CpuPowerExporterConfig(port=port),
                ),
            )

    def test_rejected_for_colliding_with_tachometer_dcgm_exporter_port(self):
        with pytest.raises(ValidationError, match="telemetry.cpu_power_exporter.port=9411"):
            SrtConfig(
                name="test",
                model=ModelConfig(path="/model", container="/image", precision="fp4"),
                resources=ResourceConfig(gpu_type="h100"),
                benchmark=_sa_bench(),
                observability=ObservabilityConfig(
                    enabled=True,
                    tachometer=TachometerConfig(
                        enabled=True,
                        dcgm_exporter=TelemetryExporterConfig(container_image="dcgm:latest", port=9411),
                        storage_subdir="tachometer",
                    ),
                ),
                telemetry=TelemetryConfig(
                    enabled=True,
                    storage_subdir="power",
                    cpu_power_exporter=CpuPowerExporterConfig(port=9411),
                ),
            )

    def test_rejected_for_colliding_with_tachometer_node_exporter_port(self):
        with pytest.raises(ValidationError, match="telemetry.cpu_power_exporter.port=9101"):
            SrtConfig(
                name="test",
                model=ModelConfig(path="/model", container="/image", precision="fp4"),
                resources=ResourceConfig(gpu_type="h100"),
                benchmark=_sa_bench(),
                observability=ObservabilityConfig(
                    enabled=True,
                    tachometer=TachometerConfig(
                        enabled=True,
                        node_exporter=TelemetryExporterConfig(container_image="node:latest", port=9101),
                        storage_subdir="tachometer",
                    ),
                ),
                telemetry=TelemetryConfig(
                    enabled=True,
                    storage_subdir="power",
                    cpu_power_exporter=CpuPowerExporterConfig(port=9101),
                ),
            )

    def test_rejected_for_colliding_with_a_dynamo_system_port(self):
        """Dynamo backend processes bind DYN_SYSTEM_PORT (base 7500) on every worker node."""
        with pytest.raises(ValidationError, match="telemetry.cpu_power_exporter.port=7500"):
            SrtConfig(
                name="test",
                model=ModelConfig(path="/model", container="/image", precision="fp4"),
                resources=ResourceConfig(gpu_type="h100", gpus_per_node=8),
                roles={"agg": RoleConfig(nodes=1, workers=1)},
                benchmark=_sa_bench(),
                frontend=FrontendConfig(type="dynamo"),
                telemetry=TelemetryConfig(
                    enabled=True,
                    storage_subdir="power",
                    cpu_power_exporter=CpuPowerExporterConfig(port=7500),
                ),
            )


class TestCpuPowerHostConfig:
    """The host-side Python collector is its own block, independent of cpu_power_exporter."""

    def test_accepts_cpu_power_collection(self):
        config = _make_config(
            telemetry=_dcgm_power(
                cpu_power=CpuPowerConfig(
                    enabled=True,
                    source="acpi",
                    sample_interval_seconds=0.1,
                    startup_timeout_seconds=10.0,
                    required=True,
                )
            ),
            benchmark=_sa_bench(),
        )

        assert config.telemetry.cpu_power.enabled is True
        assert config.telemetry.cpu_power.required is True

    def test_cpu_power_alone_is_sufficient_for_telemetry_enabled(self):
        config = _make_config(
            telemetry=TelemetryConfig(enabled=True, cpu_power=CpuPowerConfig(enabled=True)),
            benchmark=_sa_bench(),
        )

        assert config.telemetry.dcgm_exporter is None
        assert config.telemetry.cpu_power.enabled is True

    def test_both_cpu_legs_may_be_configured_together(self):
        config = _make_config(
            telemetry=_dcgm_power(
                cpu_power=CpuPowerConfig(enabled=True),
                cpu_power_exporter=CpuPowerExporterConfig(port=9405),
            ),
            benchmark=_sa_bench(),
        )

        assert config.telemetry.cpu_power.enabled is True
        assert config.telemetry.cpu_power_exporter is not None

    def test_cpu_power_requires_telemetry(self):
        with pytest.raises(ValidationError, match="telemetry.cpu_power.enabled requires telemetry.enabled"):
            _make_config(telemetry=TelemetryConfig(cpu_power=CpuPowerConfig(enabled=True)))

    def test_required_without_enabled_is_rejected(self):
        with pytest.raises(ValidationError, match="telemetry.cpu_power.required has no effect"):
            _make_config(telemetry=_dcgm_power(cpu_power=CpuPowerConfig(required=True)), benchmark=_sa_bench())

    @pytest.mark.parametrize("source", ["acpi", "dcgm"])
    def test_explicit_source_without_enabled_is_rejected(self, source):
        with pytest.raises(ValidationError, match="telemetry.cpu_power.source"):
            _make_config(telemetry=_dcgm_power(cpu_power=CpuPowerConfig(source=source)), benchmark=_sa_bench())

    @pytest.mark.parametrize("field_name", ["sample_interval_seconds", "startup_timeout_seconds"])
    def test_cpu_power_intervals_must_be_positive(self, field_name):
        with pytest.raises(ValidationError, match=f"telemetry.cpu_power.{field_name}"):
            _make_config(
                telemetry=_dcgm_power(cpu_power=CpuPowerConfig(enabled=True, **{field_name: 0.0})),
                benchmark=_sa_bench(),
            )

    def test_sample_interval_must_not_exceed_max_gap(self):
        with pytest.raises(ValidationError, match="telemetry.cpu_power.sample_interval_seconds=5.0 exceeds"):
            _make_config(
                telemetry=_dcgm_power(cpu_power=CpuPowerConfig(enabled=True, sample_interval_seconds=5.0)),
                benchmark=_sa_bench(),
            )

    def test_storage_subdir_must_differ_from_gpu_leg(self):
        with pytest.raises(ValidationError, match="telemetry.cpu_power.storage_subdir must differ"):
            _make_config(
                telemetry=_dcgm_power(cpu_power=CpuPowerConfig(enabled=True, storage_subdir="power")),
                benchmark=_sa_bench(),
            )

    def test_storage_subdir_must_be_safe_relative_path(self):
        with pytest.raises(ValidationError, match="telemetry.cpu_power.storage_subdir must be a safe"):
            _make_config(
                telemetry=_dcgm_power(cpu_power=CpuPowerConfig(enabled=True, storage_subdir="../escape")),
                benchmark=_sa_bench(),
            )


class TestTachometerConfigGeneration:
    """Topology-to-config generation."""

    @patch("srtctl.core.telemetry.get_hostname_ip")
    def test_generate_tachometer_config(self, mock_get_hostname_ip):
        mock_get_hostname_ip.side_effect = lambda host, interface=None: {"node-a": "10.0.0.1", "node-b": "10.0.0.2"}[
            host
        ]

        tachometer = TachometerConfig(
            enabled=True,
            extra_metadata={"cluster": "pdx"},
            dcgm_exporter=TelemetryExporterConfig(container_image="dcgm:latest", port=9401),
            node_exporter=TelemetryExporterConfig(container_image="node:latest", port=9101),
        )
        runtime = MagicMock()
        runtime.job_id = "12345"
        runtime.run_name = "test_12345"
        runtime.network_interface = "eth0"
        runtime.log_dir = Path("/runs/12345/logs")
        processes = [
            Process(
                node="node-a",
                gpu_indices=frozenset({0, 1}),
                sys_port=8081,
                http_port=30000,
                endpoint_mode="prefill",
                endpoint_index=0,
                node_rank=0,
            ),
            Process(
                node="node-b",
                gpu_indices=frozenset({0, 1}),
                sys_port=8082,
                http_port=30000,
                endpoint_mode="decode",
                endpoint_index=0,
                node_rank=0,
            ),
        ]
        topology = FrontendTopology(
            nginx_node=None,
            frontend_nodes=["node-a"],
            frontend_port=8000,
            public_port=8000,
        )

        config_text = generate_tachometer_config(
            processes=processes,
            frontend_topology=topology,
            runtime=runtime,
            tachometer=tachometer,
            # The exporters are services; the stage resolves them to one target per node.
            service_targets=[
                ServiceMetricsTarget("dcgm-exporter", node, f"http://{node}:9401/metrics", "dcgm", "dcgm", True)
                for node in ("node-a", "node-b")
            ],
        )

        # The storage leaf must NOT be a directory srtctl has already created --
        # tachometer-scraper aborts on a pre-existing storage dir.
        assert 'storage = "/runs/12345/logs/tachometer/raw/scrape"' in config_text
        assert 'name = "dcgm_node-a"' in config_text
        assert 'url = "http://10.0.0.1:8081/metrics"' in config_text
        assert '"cluster" = "pdx"' in config_text
        assert 'name = "frontend0"' in config_text

    @patch("srtctl.core.telemetry.get_hostname_ip", return_value="10.0.0.1")
    def test_no_worker_metrics_path_adds_no_worker_targets(self, _mock_get_hostname_ip):
        """A mode with no metrics path (gRPC workers, or a job with no workers) gets no worker target."""
        runtime = MagicMock()
        runtime.log_dir = Path("/runs/12345/logs")
        process = Process(
            node="node-a",
            gpu_indices=frozenset({0}),
            sys_port=8081,
            http_port=30000,
            endpoint_mode="agg",
            endpoint_index=0,
            node_rank=0,
        )
        topology = FrontendTopology(nginx_node=None, frontend_nodes=["node-a"], frontend_port=8000, public_port=8000)

        config_text = generate_tachometer_config(
            processes=[process],
            frontend_topology=topology,
            runtime=runtime,
            tachometer=TachometerConfig(enabled=True),
            worker_metrics_paths={"agg": None},
        )

        assert "backend_" not in config_text

    @patch("srtctl.core.telemetry.get_hostname_ip", return_value="10.0.0.1")
    def test_storage_leaf_is_never_pre_created(self, _mock_get_hostname_ip, tmp_path):
        """Regression guard for the pre-existing-storage-dir abort.

        tachometer-scraper refuses to start when its storage path already exists
        as a directory (main.rs ``parse_storage``). srtctl must create only the
        PARENT of the storage path. Before the fix, telemetry_stage.py mkdir'd
        the leaf itself and the scraper exited 1 on every sweep-mode run.
        """
        from srtctl.core.telemetry import TACHOMETER_STORAGE_PARENT

        tachometer = TachometerConfig(enabled=True)
        runtime = MagicMock(job_id="12345", run_name="test_12345", network_interface="eth0")
        runtime.log_dir = tmp_path
        processes = [
            Process(
                node="node-a",
                gpu_indices=frozenset({0}),
                sys_port=8081,
                http_port=30000,
                endpoint_mode="agg",
                endpoint_index=0,
                node_rank=0,
            )
        ]
        topology = FrontendTopology(nginx_node=None, frontend_nodes=["node-a"], frontend_port=8000, public_port=8000)

        config_text = generate_tachometer_config(
            processes=processes, frontend_topology=topology, runtime=runtime, tachometer=tachometer
        )

        # Recreate exactly the directories the stage pre-creates.
        tachometer_dir = tmp_path / tachometer.storage_subdir
        (tachometer_dir / TACHOMETER_STORAGE_PARENT).mkdir(parents=True, exist_ok=True)
        (tachometer_dir / "local").mkdir(parents=True, exist_ok=True)

        storage_line = next(line for line in config_text.splitlines() if line.startswith("storage = "))
        storage_path = Path(json.loads(storage_line.removeprefix("storage = ")))
        assert not storage_path.exists(), "the storage leaf must be left for tachometer-scraper to create"
        # local/ must stay a SIBLING of the storage tree, never nested inside it.
        local_dir = (tachometer_dir / "local").resolve()
        assert not local_dir.is_relative_to(storage_path)

    @patch("srtctl.core.telemetry.get_hostname_ip", return_value="10.0.0.1")
    def test_client_polled_urls_are_still_scraped(self, _mock_get_hostname_ip):
        """Tachometer scrapes every endpoint, including URLs the benchmark
        client also polls — double-polling has been validated as harmless."""
        tachometer = TachometerConfig(enabled=True)
        runtime = MagicMock(job_id="12345", run_name="test_12345", network_interface="eth0")
        runtime.log_dir = Path("/runs/12345/logs")
        processes = [
            Process(
                node="node-a",
                gpu_indices=frozenset({0}),
                sys_port=8081,
                http_port=30000,
                endpoint_mode="prefill",
                endpoint_index=0,
                node_rank=0,
            ),
            Process(
                node="node-a",
                gpu_indices=frozenset({1}),
                sys_port=8082,
                http_port=30000,
                endpoint_mode="decode",
                endpoint_index=0,
                node_rank=0,
            ),
        ]
        topology = FrontendTopology(nginx_node=None, frontend_nodes=["node-a"], frontend_port=8000, public_port=8000)

        config_text = generate_tachometer_config(
            processes=processes,
            frontend_topology=topology,
            runtime=runtime,
            tachometer=tachometer,
        )

        # Both worker endpoints appear even though a benchmark client would
        # poll the same sys-port URLs via AIPERF_SERVER_METRICS_URLS.
        assert 'url = "http://10.0.0.1:8081/metrics"' in config_text
        assert 'url = "http://10.0.0.1:8082/metrics"' in config_text
        assert 'url = "http://10.0.0.1:8000/metrics"' in config_text

    @patch("srtctl.core.telemetry.get_hostname_ip", return_value="2001:db8::1")
    def test_ipv6_backend_and_frontend_targets_are_bracketed(self, _mock_get_hostname_ip):
        tachometer = TachometerConfig(enabled=True)
        runtime = MagicMock(job_id="12345", run_name="test_12345", network_interface="eth0")
        runtime.log_dir = Path("/runs/12345/logs")
        process = Process(
            node="node-a",
            gpu_indices=frozenset({0}),
            sys_port=8081,
            http_port=30000,
            endpoint_mode="prefill",
            endpoint_index=0,
            node_rank=0,
        )
        topology = FrontendTopology(nginx_node=None, frontend_nodes=["node-a"], frontend_port=8000, public_port=8000)

        config_text = generate_tachometer_config(
            processes=[process], frontend_topology=topology, runtime=runtime, tachometer=tachometer
        )

        assert 'url = "http://[2001:db8::1]:8081/metrics"' in config_text
        assert 'url = "http://[2001:db8::1]:8000/metrics"' in config_text

    @patch("srtctl.core.telemetry.get_hostname_ip", return_value="10.0.0.1")
    def test_backend_targets_cover_every_rank(self, _mock_get_hostname_ip):
        """Every worker rank is a scrape target (vLLM agg followers excepted);
        follower metadata keeps rows distinguishable."""
        tachometer = TachometerConfig(enabled=True)
        runtime = MagicMock(job_id="12345", run_name="test_12345", network_interface="eth0")
        runtime.log_dir = Path("/runs/12345/logs")
        processes = [
            Process(
                node="node-a",
                gpu_indices=frozenset({0}),
                sys_port=8081,
                http_port=30000,
                endpoint_mode="prefill",
                endpoint_index=0,
                node_rank=0,
            ),
            Process(
                node="node-b",
                gpu_indices=frozenset({0}),
                sys_port=8082,
                http_port=0,
                endpoint_mode="prefill",
                endpoint_index=0,
                node_rank=1,
            ),
        ]
        topology = FrontendTopology(nginx_node=None, frontend_nodes=["node-a"], frontend_port=8000, public_port=8000)

        config_text = generate_tachometer_config(
            processes=processes, frontend_topology=topology, runtime=runtime, tachometer=tachometer
        )

        assert 'name = "backend_prefill0_rank0"' in config_text
        assert 'name = "backend_prefill0_rank1"' in config_text

    @patch("srtctl.core.telemetry.get_hostname_ip", side_effect=lambda node, interface: f"ip-{node}")
    def test_trtllm_serve_targets_worker_prometheus_endpoints(self, _mock_get_hostname_ip):
        """frontend_type=trtllm_serve scrapes worker leaders on their OpenAI
        http_port and the disagg orchestrator on the frontend port, both at
        /prometheus/metrics (the worker /metrics route is JSON iteration
        stats; the orchestrator registers no /metrics route). sys-ports are
        never bound in this mode and follower ranks serve nothing, so neither
        is targeted. Endpoint names keep the Dynamo pattern."""
        tachometer = TachometerConfig(enabled=True)
        runtime = MagicMock(job_id="12345", run_name="test_12345", network_interface="eth0")
        runtime.log_dir = Path("/runs/12345/logs")
        processes = [
            Process(
                node="node-a",
                gpu_indices=frozenset({0}),
                sys_port=7500,
                http_port=6100,
                endpoint_mode="prefill",
                endpoint_index=0,
                node_rank=0,
            ),
            Process(
                node="node-b",
                gpu_indices=frozenset({0}),
                sys_port=7501,
                http_port=0,
                endpoint_mode="prefill",
                endpoint_index=0,
                node_rank=1,
            ),
            Process(
                node="node-c",
                gpu_indices=frozenset({0}),
                sys_port=7502,
                http_port=6100,
                endpoint_mode="decode",
                endpoint_index=0,
                node_rank=0,
            ),
        ]
        topology = FrontendTopology(nginx_node=None, frontend_nodes=["head"], frontend_port=8000, public_port=8000)

        config_text = generate_tachometer_config(
            processes=processes,
            frontend_topology=topology,
            runtime=runtime,
            tachometer=tachometer,
            frontend_type="trtllm_serve",
            worker_metrics_paths={
                mode: get_frontend("trtllm_serve").worker_metrics_path(TRTLLMBackend(), mode)
                for mode in ("prefill", "decode", "agg")
            },
        )

        # Worker leaders: OpenAI http_port at the Prometheus mount.
        assert 'url = "http://ip-node-a:6100/prometheus/metrics"' in config_text
        assert 'url = "http://ip-node-c:6100/prometheus/metrics"' in config_text
        # Disagg orchestrator: frontend port at the Prometheus mount.
        assert 'url = "http://ip-head:8000/prometheus/metrics"' in config_text
        # Dead sys-ports and follower ranks are not targeted.
        assert ":7500" not in config_text
        assert ":7501" not in config_text
        assert ":7502" not in config_text
        assert "ip-node-b" not in config_text
        # Naming stays aligned with the Dynamo frontend for downstream grouping.
        assert 'name = "backend_prefill0_rank0"' in config_text
        assert 'name = "backend_decode0_rank0"' in config_text
        assert 'name = "frontend0"' in config_text

    @patch("srtctl.core.telemetry.get_hostname_ip", return_value="10.0.0.1")
    def test_generate_config_without_exporters_targets_servers_only(self, _mock_get_hostname_ip):
        tachometer = TachometerConfig(enabled=True, default_exporters=False)
        runtime = MagicMock(job_id="12345", run_name="test_12345", network_interface="eth0")
        runtime.log_dir = Path("/runs/12345/logs")
        processes = [
            Process(
                node="node-a",
                gpu_indices=frozenset({0}),
                sys_port=8081,
                http_port=30000,
                endpoint_mode="agg",
                endpoint_index=0,
                node_rank=0,
            )
        ]
        topology = FrontendTopology(
            nginx_node=None,
            frontend_nodes=["node-a"],
            frontend_port=8000,
            public_port=8000,
        )

        config_text = generate_tachometer_config(
            processes=processes,
            frontend_topology=topology,
            runtime=runtime,
            tachometer=tachometer,
        )

        assert 'name = "backend_agg0_rank0"' in config_text
        assert 'name = "frontend0"' in config_text
        assert "dcgm_" not in config_text
        assert "node_exporter_" not in config_text
        assert "process_exporter_" not in config_text

    @patch("srtctl.core.telemetry.get_hostname_ip", return_value="10.0.0.1")
    def test_process_exporter_targets_frontend_node_even_without_backend(self, _mock_get_hostname_ip):
        """A head-placed or dedicated frontend node hosts no backend process, yet it is
        where frontend CPU lives. The process exporter service runs on `all`, so its
        targets cover the frontend node too, preserving groupname/threadname labels
        and host metadata."""
        tachometer = TachometerConfig(enabled=True, extra_metadata={"study": "process-monitoring"})
        runtime = MagicMock(job_id="12345", run_name="test_12345", network_interface="eth0")
        runtime.log_dir = Path("/runs/12345/logs")
        processes = [
            Process(
                node="node-a",
                gpu_indices=frozenset({0}),
                sys_port=8081,
                http_port=30000,
                endpoint_mode="agg",
                endpoint_index=0,
                node_rank=0,
            )
        ]
        topology = FrontendTopology(
            nginx_node=None,
            frontend_nodes=["fe-node"],
            frontend_port=8000,
            public_port=8000,
        )

        config_text = generate_tachometer_config(
            processes=processes,
            frontend_topology=topology,
            runtime=runtime,
            tachometer=tachometer,
            # The process exporter service is placed on `all`, so the stage hands the
            # generator both the backend node and the frontend node.
            service_targets=[
                ServiceMetricsTarget(
                    "process-exporter", node, f"http://{node}:9256/metrics", endpoint="process_exporter"
                )
                for node in ("node-a", "fe-node")
            ],
        )

        assert 'name = "process_exporter_node-a"' in config_text
        assert 'name = "process_exporter_fe-node"' in config_text
        assert 'url = "http://fe-node:9256/metrics"' in config_text
        # DCGM/node exporters keep their backend-node scope.
        assert 'name = "node_exporter_fe-node"' not in config_text
        block = config_text.split('name = "process_exporter_fe-node"', 1)[1].split("[[endpoints]]", 1)[0]
        assert 'filter = "passthrough"' in block
        assert '"hostname" = "fe-node"' in block
        assert '"job_id" = "12345"' in block
        assert '"run_name" = "test_12345"' in block
        assert '"study" = "process-monitoring"' in block

    @patch("srtctl.core.telemetry.get_hostname_ip")
    def test_vllm_frontend_targets_only_agg_leader_metrics(self, mock_get_hostname_ip):
        mock_get_hostname_ip.side_effect = lambda host, interface=None: {
            "head": "10.0.0.10",
            "node-a": "10.0.0.1",
            "node-b": "10.0.0.2",
        }[host]

        tachometer = TachometerConfig(
            enabled=True,
            dcgm_exporter=TelemetryExporterConfig(container_image="dcgm:latest", port=9401),
            node_exporter=TelemetryExporterConfig(container_image="node:latest", port=9101),
        )
        runtime = MagicMock()
        runtime.job_id = "12345"
        runtime.run_name = "test_12345"
        runtime.network_interface = "eth0"
        # The direct worker binds the public frontend port itself.
        runtime.frontend_port = 8000
        processes = [
            Process(
                node="node-a",
                gpu_indices=frozenset(range(8)),
                sys_port=8081,
                http_port=0,
                endpoint_mode="agg",
                endpoint_index=0,
                node_rank=0,
            ),
            Process(
                node="node-b",
                gpu_indices=frozenset(range(8)),
                sys_port=8082,
                http_port=0,
                endpoint_mode="agg",
                endpoint_index=0,
                node_rank=1,
            ),
        ]
        topology = FrontendTopology(
            nginx_node=None,
            frontend_nodes=["head"],
            frontend_port=8000,
            public_port=8000,
        )

        config_text = generate_tachometer_config(
            processes=processes,
            frontend_topology=topology,
            runtime=runtime,
            tachometer=tachometer,
            frontend_type="vllm",
        )

        assert 'name = "backend_agg0_rank0"' in config_text
        assert 'url = "http://10.0.0.1:8000/metrics"' in config_text
        assert 'name = "frontend0"' in config_text
        assert config_text.count('url = "http://10.0.0.1:8000/metrics"') == 2
        assert "10.0.0.10:8000" not in config_text
        assert "backend_agg0_rank1" not in config_text
        assert "10.0.0.2:8000" not in config_text


class TestTachometerStageMixin:
    """Tachometer stage startup."""

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    @patch("srtctl.cli.mixins.telemetry_stage.generate_tachometer_config", return_value='storage = "/run/tachometer"\n')
    def test_start_tachometer_starts_only_the_scraper(self, _mock_config, mock_srun, tmp_path):
        class Harness(TelemetryStageMixin):
            def __init__(self):
                self.config = _make_config(
                    tachometer=TachometerConfig(
                        enabled=True,
                        dcgm_exporter=TelemetryExporterConfig(container_image="dcgm:latest", port=9401),
                        node_exporter=TelemetryExporterConfig(container_image="node:latest", port=9101),
                    )
                )
                self.runtime = MagicMock()
                self.runtime.log_dir = tmp_path
                self.runtime.job_id = "12345"
                self.runtime.run_name = "test_12345"
                self.runtime.network_interface = "eth0"
                self.runtime.nodes.head = "node-a"
                self.runtime.nodes.het = False
                self.runtime.srun_options = {}
                self.runtime.container_mounts = {Path(tmp_path): Path("/logs")}
                self._backend_processes = [
                    Process(
                        node="node-a",
                        gpu_indices=frozenset({0}),
                        sys_port=8081,
                        http_port=30000,
                        endpoint_mode="agg",
                        endpoint_index=0,
                        node_rank=0,
                    )
                ]

            @property
            def backend_processes(self):
                return self._backend_processes

            def service_nodes(self, service):
                # The implied exporters run on the compute nodes; here that is the one backend node.
                return ["node-a"]

            def _compute_frontend_topology(self):
                return FrontendTopology(
                    nginx_node=None,
                    frontend_nodes=["node-a"],
                    frontend_port=8000,
                    public_port=8000,
                )

        mock_srun.return_value = _running_exporter()
        harness = Harness()
        # Pin the default-name PATH fallback so the assertion below does not
        # depend on whether the developer's checkout has bin/tachometer-scraper.
        harness._resolve_tachometer_binary = lambda binary_path: binary_path
        # Likewise pin the host-native process-exporter binary (installed by make setup).

        procs = harness.start_tachometer()

        # The DCGM and node exporters are services now (see test_services.py);
        # this stage launches exactly one thing: the scraper.
        assert len(procs) == 1
        assert (tmp_path / "tachometer_config.toml").exists()
        assert (tmp_path / "tachometer" / "local").exists()
        assert mock_srun.call_count == 1
        scraper_call = mock_srun.call_args_list[-1]
        assert scraper_call.kwargs["command"] == [
            "tachometer-scraper",
            "--config",
            str(tmp_path / "tachometer_config.toml"),
            "--local-dir",
            str(tmp_path / "tachometer" / "local"),
            "--sync-interval",
            "120",
        ]
        assert "container_image" not in scraper_call.kwargs
        assert "container_mounts" not in scraper_call.kwargs
        # Shell-less launch is load-bearing for graceful shutdown: srun
        # forwards SIGTERM to the task it launched, and the scraper only
        # compacts final.parquet if IT is that task. Under the bash wrapper
        # the signal dies with bash and the capture is lost to step SIGKILL
        # (hecate job 487539). Env must ride --export, not a bash `export`.
        assert scraper_call.kwargs["use_bash_wrapper"] is False
        assert scraper_call.kwargs["srun_export_env"] == {"POLARS_MAX_THREADS": "4"}
        assert "env_to_set" not in scraper_call.kwargs
        # Telemetry is best-effort by contract: a dead scraper must never
        # tear down the benchmark via the critical-process check.
        assert procs[-1].name == "tachometer"
        assert procs[-1].critical is False

        # Live streaming seals immutable segments into an outbox outside the log tree.
        harness.config = replace(
            harness.config,
            reporting=ReportingConfig(
                status=ReportingStatusConfig(endpoint="http://collector:8080", logging_stream_interval=5)
            ),
        )
        harness.start_tachometer()
        assert mock_srun.call_args_list[-1].kwargs["command"][-2:] == [
            "--outbox-dir",
            str(tmp_path.parent / "tachometer-outbox"),
        ]

    def test_resolve_tachometer_binary(self, tmp_path, monkeypatch):
        """Explicit paths are respected verbatim; the default bare name
        prefers the checkout's bin/ (where make setup installs it)."""
        stage = TelemetryStageMixin()

        assert stage._resolve_tachometer_binary("/opt/custom/tachometer-scraper") == "/opt/custom/tachometer-scraper"

        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        binary = bin_dir / "tachometer-scraper"
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)
        monkeypatch.setenv("SRTCTL_SOURCE_DIR", str(tmp_path))
        assert stage._resolve_tachometer_binary("tachometer-scraper") == str(binary)

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_tachometer_auto_starts_under_observability_enabled(self, mock_srun, tmp_path):
        """observability.enabled alone starts Tachometer — no tachometer: block needed."""
        import dataclasses

        class Harness(TelemetryStageMixin):
            def __init__(self):
                base = _make_config()
                self.config = dataclasses.replace(base, observability=ObservabilityConfig(enabled=True))
                self.runtime = MagicMock()
                self.runtime.log_dir = tmp_path
                self.runtime.job_id = "12345"
                self.runtime.run_name = "test_12345"
                self.runtime.network_interface = "eth0"
                self.runtime.nodes.head = "node-a"
                self.runtime.nodes.het = False
                self.runtime.srun_options = {}
                self.runtime.container_mounts = {Path(tmp_path): Path("/logs")}
                self._backend_processes = [
                    Process(
                        node="node-a",
                        gpu_indices=frozenset({0}),
                        sys_port=8081,
                        http_port=30000,
                        endpoint_mode="agg",
                        endpoint_index=0,
                        node_rank=0,
                    )
                ]

            @property
            def backend_processes(self):
                return self._backend_processes

            def service_nodes(self, service):
                # The implied exporters run on the compute nodes; here that is the one backend node.
                return ["node-a"]

            def _compute_frontend_topology(self):
                return FrontendTopology(
                    nginx_node=None,
                    frontend_nodes=["node-a"],
                    frontend_port=8000,
                    public_port=8000,
                )

        mock_srun.return_value = _running_exporter()
        harness = Harness()
        harness._resolve_tachometer_binary = lambda binary_path: binary_path

        procs = harness.start_tachometer()

        # The built-in exporters are implied services (launched by the service
        # stage, which also writes the process-exporter group file); this stage
        # starts the scraper alone and scrapes all three.
        assert [proc.name for proc in procs] == ["tachometer"]
        config_text = (tmp_path / "tachometer_config.toml").read_text()
        assert 'name = "dcgm_node-a"' in config_text
        assert 'name = "process_exporter_node-a"' in config_text

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_tachometer_explicit_false_opts_out(self, mock_srun, tmp_path):
        """An explicit tachometer.enabled: false wins over observability.enabled."""
        import dataclasses

        class Harness(TelemetryStageMixin):
            def __init__(self):
                base = _make_config()
                self.config = dataclasses.replace(
                    base,
                    observability=ObservabilityConfig(enabled=True, tachometer=TachometerConfig(enabled=False)),
                )
                self.runtime = MagicMock()

        procs = Harness().start_tachometer()

        assert procs == []
        assert mock_srun.call_count == 0

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_start_tachometer_reuses_the_power_dcgm_exporter(self, mock_srun, tmp_path):
        class Harness(TelemetryStageMixin):
            def __init__(self):
                self.config = _make_config(
                    tachometer=TachometerConfig(enabled=True),
                    telemetry=_dcgm_power(),
                    benchmark=_sa_bench(),
                )
                self.runtime = MagicMock()
                self.runtime.log_dir = tmp_path
                self.runtime.job_id = "12345"
                self.runtime.run_name = "test_12345"
                self.runtime.network_interface = "eth0"
                self.runtime.nodes.head = "node-a"
                self.runtime.nodes.het = False
                self.runtime.srun_options = {}
                self._backend_processes = [
                    Process(
                        node="node-a",
                        gpu_indices=frozenset({0}),
                        sys_port=8081,
                        http_port=30000,
                        endpoint_mode="agg",
                        endpoint_index=0,
                        node_rank=0,
                    )
                ]

            @property
            def backend_processes(self):
                return self._backend_processes

            def service_nodes(self, service):
                # The implied exporters run on the compute nodes; here that is the one backend node.
                return ["node-a"]

            def _compute_frontend_topology(self):
                return FrontendTopology(
                    nginx_node=None,
                    frontend_nodes=["node-a"],
                    frontend_port=8000,
                    public_port=8000,
                )

        mock_srun.return_value = _running_exporter()
        harness = Harness()

        processes = harness.start_tachometer()

        # The power path owns the DCGM exporter; tachometer only scrapes it.
        assert [process.name for process in processes] == ["tachometer"]
        assert mock_srun.call_count == 1
        assert 'name = "dcgm_node-a"' in (tmp_path / "tachometer_config.toml").read_text()

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_cpu_only_telemetry_leaves_tachometers_dcgm_exporter_running(self, mock_srun, tmp_path):
        """The CPU leg configures no DCGM exporter, so there is nothing to reuse."""

        class Harness(TelemetryStageMixin):
            def __init__(self):
                self.config = _make_config(
                    tachometer=TachometerConfig(
                        enabled=True,
                        dcgm_exporter=TelemetryExporterConfig(container_image="dcgm:latest", port=9400),
                    ),
                    telemetry=TelemetryConfig(enabled=True, cpu_power_exporter=CpuPowerExporterConfig(port=9405)),
                )
                self.runtime = MagicMock()
                self.runtime.log_dir = tmp_path
                self.runtime.job_id = "12345"
                self.runtime.run_name = "test_12345"
                self.runtime.network_interface = "eth0"
                self.runtime.nodes.head = "node-a"
                self.runtime.nodes.het = False
                self.runtime.srun_options = {}
                self.runtime.container_mounts = {Path(tmp_path): Path("/logs")}
                self._backend_processes = [
                    Process(
                        node="node-a",
                        gpu_indices=frozenset({0}),
                        sys_port=8081,
                        http_port=30000,
                        endpoint_mode="agg",
                        endpoint_index=0,
                        node_rank=0,
                    )
                ]

            @property
            def backend_processes(self):
                return self._backend_processes

            def service_nodes(self, service):
                # The implied exporters run on the compute nodes; here that is the one backend node.
                return ["node-a"]

            def _compute_frontend_topology(self):
                return FrontendTopology(
                    nginx_node=None,
                    frontend_nodes=["node-a"],
                    frontend_port=8000,
                    public_port=8000,
                )

        mock_srun.return_value = _running_exporter()
        harness = Harness()
        harness._resolve_tachometer_binary = lambda binary_path: binary_path

        processes = harness.start_tachometer()

        # The exporters are services; this stage still launches only the scraper,
        # and the explicit DCGM exporter is a scrape target in its config.
        assert [process.name for process in processes] == ["tachometer"]
        assert 'name = "dcgm_node-a"' in (tmp_path / "tachometer_config.toml").read_text()


class TestStopTachometer:
    """Graceful shutdown: SIGTERM through the Slurm step, with the scraper's compaction grace."""

    @staticmethod
    def _stage(grace: float = 120.0) -> TelemetryStageMixin:
        stage = TelemetryStageMixin()
        stage.config = _make_config(tachometer=TachometerConfig(enabled=True, shutdown_grace_secs=grace))
        return stage

    def test_scraper_gets_the_shutdown_grace_and_sidecars_do_not(self):
        from srtctl.core.processes import ManagedProcess

        sidecar = ManagedProcess(name="tachometer_sidecar", popen=_running_exporter(), critical=False)
        scraper = ManagedProcess(name="tachometer", popen=_running_exporter(), critical=False, step_name="tachometer")
        with patch.object(ManagedProcess, "terminate") as terminate:
            self._stage(grace=45.0).stop_tachometer([sidecar, scraper])

        # The scraper compacts final.parquet after SIGTERM and needs the
        # configured grace; anything else launched beside it is a plain daemon.
        assert [call.kwargs["timeout"] for call in terminate.call_args_list] == [10.0, 45.0]

    def test_already_exited_processes_are_skipped(self):
        from srtctl.core.processes import ManagedProcess

        popen = MagicMock()
        popen.poll.return_value = 0
        with patch.object(ManagedProcess, "terminate") as terminate:
            self._stage().stop_tachometer([ManagedProcess(name="tachometer", popen=popen, critical=False)])

        terminate.assert_not_called()


class TestBenchmarkWindowTachometerLifecycle:
    """run_benchmark brackets the load with the Tachometer capture.

    Starting with the other telemetry (before the health gate) records only
    dead-endpoint noise while workers load; leaving the stop to the registry's
    hard teardown SIGKILLs the scraper mid-write and strands the capture in
    the arrow WAL (hecate job 487539). The window contract mirrors the
    client's own AIPERF polling: scrape while the load runs.
    """

    @staticmethod
    def _harness(tmp_path, calls):
        from srtctl.cli.mixins.benchmark_stage import BenchmarkStageMixin
        from srtctl.core.event_log import EventLog
        from srtctl.core.processes import ManagedProcess

        class Stage(BenchmarkStageMixin):
            pass

        stage = Stage()
        stage.events = EventLog.disabled()
        stage.config = _make_config(benchmark=BenchmarkConfig(type="custom", command="echo load", concurrencies=[1]))
        stage.runtime = MagicMock()
        stage.runtime.log_dir = tmp_path
        stage._wait_for_service_ready = lambda stop_event, registry=None: True
        scraper = ManagedProcess(name="tachometer", popen=_running_exporter(), critical=False)
        stage.start_tachometer = MagicMock(side_effect=lambda: (calls.append("start"), [scraper])[1])
        stage.stop_tachometer = MagicMock(side_effect=lambda procs: calls.append("stop"))
        return stage, scraper

    def test_capture_brackets_the_benchmark_script(self, tmp_path):
        import threading

        calls: list[str] = []
        stage, scraper = self._harness(tmp_path, calls)
        stage._run_benchmark_script = MagicMock(side_effect=lambda *a, **k: (calls.append("script"), 0)[1])
        registry = MagicMock()

        exit_code = stage.run_benchmark(registry, threading.Event(), reporter=None)

        assert exit_code == 0
        assert calls == ["start", "script", "stop"]
        registry.add_process.assert_called_once_with(scraper)
        stage.stop_tachometer.assert_called_once_with([scraper])

    def test_capture_stops_even_when_the_script_raises(self, tmp_path):
        import threading

        calls: list[str] = []
        stage, _ = self._harness(tmp_path, calls)
        stage._run_benchmark_script = MagicMock(side_effect=RuntimeError("client crashed"))

        with pytest.raises(RuntimeError, match="client crashed"):
            stage.run_benchmark(MagicMock(), threading.Event(), reporter=None)

        assert calls == ["start", "stop"]


def _running_exporter():
    """A just-launched srun process: still running, so poll() is None."""
    proc = MagicMock()
    proc.poll.return_value = None
    return proc


def _power_harness(tmp_path, processes, *, het=False, het_groups=None, pools=None, gpus_per_node=8):
    class Harness(TelemetryStageMixin):
        def __init__(self):
            # NOTE: srun is mocked so no exporter answers; a short deadline avoids a 30s stall per test.
            self.config = _make_config(
                telemetry=_dcgm_power(
                    startup_timeout_seconds=0.2,
                    request_timeout_seconds=0.1,
                    collector_join_timeout_seconds=3.0,
                ),
                benchmark=_sa_bench(),
            )
            self.runtime = MagicMock()
            self.runtime.log_dir = tmp_path
            self.runtime.job_id = "12345"
            self.runtime.run_name = "recipe_12345"
            self.runtime.network_interface = "eth0"
            self.runtime.nodes.head = "node-a"
            self.runtime.nodes.het = het
            self.runtime.nodes.het_group_for.side_effect = lambda node: (het_groups or {}).get(node)
            self.runtime.nodes.pools = pools or {}
            self.runtime.nodes.compute = tuple(
                dict.fromkeys([*(p.node for p in processes), *(n for nodes in (pools or {}).values() for n in nodes)])
            )
            self.runtime.gpus_per_node = gpus_per_node
            self.runtime.srun_options = {}
            self.runtime.container_mounts = {Path(tmp_path): Path("/logs")}
            self._backend_processes = processes

        @property
        def backend_processes(self):
            return self._backend_processes

        def _compute_frontend_topology(self):
            raise AssertionError("dcgm-power must not build a scraper topology")

    return Harness()


def _worker(node, gpus, mode="agg", index=0, het_group=None):
    return Process(
        node=node,
        gpu_indices=frozenset(gpus),
        sys_port=8081,
        http_port=30000,
        endpoint_mode=mode,
        endpoint_index=index,
        node_rank=0,
        het_group=het_group,
    )


class TestDcgmPowerExporterLaunch:
    """One exporter task per allocated physical node, owned before the next launch."""

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_single_node_launches_one_task_without_a_bash_wrapper(self, mock_srun, tmp_path):
        mock_srun.return_value = _running_exporter()
        harness = _power_harness(tmp_path, [_worker("node-a", range(4))])
        registry = ProcessRegistry(job_id="12345")

        session = harness.start_power_telemetry(registry)

        assert mock_srun.call_count == 1
        kwargs = mock_srun.call_args.kwargs
        assert kwargs["nodes"] == 1
        assert kwargs["ntasks"] == 1
        assert kwargs["nodelist"] == ["node-a"]
        assert kwargs["use_bash_wrapper"] is False
        assert kwargs["container_image"] == "dcgm-exporter"
        assert "--address :9401" in " ".join(kwargs["command"])
        assert registry.process_count == 1
        assert all(proc.critical is False for proc in registry.get_all_processes().values())
        session.stop_and_finalize()

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_manifest_records_the_command_that_actually_ran(self, mock_srun, tmp_path):
        """A custom exporter command must not be misreported as the default."""
        mock_srun.return_value = _running_exporter()
        harness = _power_harness(tmp_path, [_worker("node-a", range(4))])
        harness.config = _make_config(
            telemetry=_dcgm_power(
                startup_timeout_seconds=0.2,
                request_timeout_seconds=0.1,
                collector_join_timeout_seconds=3.0,
                dcgm_exporter=TelemetryExporterConfig(
                    container_image="dcgm-exporter",
                    port=9401,
                    command="dcgm-exporter --collect-interval=50 --address :{port} --kubernetes=false",
                ),
            ),
            benchmark=_sa_bench(),
        )

        session = harness.start_power_telemetry(ProcessRegistry(job_id="12345"))
        session.stop_and_finalize()

        launched = " ".join(mock_srun.call_args.kwargs["command"])
        recorded = json.loads((tmp_path / "power" / "manifest.json").read_text())["dcgm_exporter"]["command"]
        assert launched == recorded
        assert "--collect-interval=50" in recorded
        assert "--address :9401" in recorded

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_two_nodes_launch_two_tasks_in_one_srun(self, mock_srun, tmp_path):
        mock_srun.return_value = _running_exporter()
        harness = _power_harness(tmp_path, [_worker("node-a", range(4)), _worker("node-b", range(4), index=1)])

        session = harness.start_power_telemetry(ProcessRegistry(job_id="12345"))

        kwargs = mock_srun.call_args.kwargs
        assert mock_srun.call_count == 1
        assert kwargs["nodes"] == 2
        assert kwargs["ntasks"] == 2
        assert kwargs["nodelist"] == ["node-a", "node-b"]
        session.stop_and_finalize()

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_duplicate_processes_on_one_node_launch_one_exporter(self, mock_srun, tmp_path):
        mock_srun.return_value = _running_exporter()
        harness = _power_harness(
            tmp_path,
            [_worker("node-a", [0, 1], index=0), _worker("node-a", [2, 3], index=1)],
        )

        session = harness.start_power_telemetry(ProcessRegistry(job_id="12345"))

        assert mock_srun.call_count == 1
        assert mock_srun.call_args.kwargs["nodelist"] == ["node-a"]
        session.stop_and_finalize()

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_heterogeneous_groups_launch_once_per_group(self, mock_srun, tmp_path):
        mock_srun.return_value = _running_exporter()
        harness = _power_harness(
            tmp_path,
            [
                _worker("node-a", range(4), mode="prefill", het_group=0),
                _worker("node-b", range(4), mode="decode", het_group=1),
            ],
            het=True,
            het_groups={"node-a": 0, "node-b": 1},
        )
        registry = ProcessRegistry(job_id="12345")

        session = harness.start_power_telemetry(registry)

        assert mock_srun.call_count == 2
        launched = [(call.kwargs["nodelist"], call.kwargs["het_group"]) for call in mock_srun.call_args_list]
        assert launched == [(["node-a"], 0), (["node-b"], 1)]
        assert registry.process_count == 2
        session.stop_and_finalize()

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_second_group_failure_leaves_the_first_group_owned(self, mock_srun, tmp_path):
        registry = ProcessRegistry(job_id="12345")
        owned_at_launch = []

        def record(*_args, **_kwargs):
            owned_at_launch.append(registry.process_count)
            if len(owned_at_launch) > 1:
                raise RuntimeError("srun refused")
            return _running_exporter()

        mock_srun.side_effect = record
        harness = _power_harness(
            tmp_path,
            [
                _worker("node-a", range(4), mode="prefill", het_group=0),
                _worker("node-b", range(4), mode="decode", het_group=1),
            ],
            het=True,
            het_groups={"node-a": 0, "node-b": 1},
        )

        session = harness.start_power_telemetry(registry)
        outcome = session.stop_and_finalize()

        assert owned_at_launch == [0, 1]
        assert registry.process_count == 1
        assert Reason.EXPORTER_LAUNCH_FAILED in outcome.reason_codes
        assert outcome.status == "failed"
        assert outcome.exit_nonzero is True


class TestPoolExpectedDevices:
    """A service pool node is planned whole under its service's name; engine-only manifests do not change."""

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_a_services_only_job_plans_its_pool_gpus_and_samples_the_pool(self, mock_srun, tmp_path):
        mock_srun.return_value = _running_exporter()
        harness = _power_harness(tmp_path, [], pools={"sim": ("node-a", "node-b")}, gpus_per_node=2)

        session = harness.start_power_telemetry(ProcessRegistry(job_id="12345"))
        session.stop_and_finalize()

        assert mock_srun.call_args.kwargs["nodelist"] == ["node-a", "node-b"]
        manifest = json.loads((tmp_path / "power" / "manifest.json").read_text())
        assert manifest["expected_devices"] == [
            {
                "hostname": node,
                "gpu_index": gpu,
                "assignments": [
                    {
                        "worker_role": "sim",
                        "worker_index": ordinal,
                        "worker_process": 0,
                        "het_group": None,
                        "kind": "pool",
                    }
                ],
            }
            for ordinal, node in enumerate(("node-a", "node-b"))
            for gpu in range(2)
        ]

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_an_engine_only_job_plans_exactly_its_worker_gpus(self, mock_srun, tmp_path):
        mock_srun.return_value = _running_exporter()
        processes = [_worker("node-a", range(4)), _worker("node-b", range(4), index=1)]
        harness = _power_harness(tmp_path, processes, pools={})

        session = harness.start_power_telemetry(ProcessRegistry(job_id="12345"))
        session.stop_and_finalize()

        manifest = json.loads((tmp_path / "power" / "manifest.json").read_text())
        assert manifest["expected_devices"] == [device.to_dict() for device in build_expected_devices(processes)]

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_a_services_only_job_records_that_no_worker_was_probed(self, mock_srun, tmp_path):
        mock_srun.return_value = _running_exporter()
        harness = _power_harness(tmp_path, [], pools={"sim": ("node-a",)}, gpus_per_node=2)
        registry = ProcessRegistry(job_id="12345")
        session = harness.start_power_telemetry(registry)

        with patch.object(TelemetryStageMixin, "probe_worker_gpus", side_effect=AssertionError("nothing to probe")):
            harness.capture_power_worker_identity(registry)
        session.stop_and_finalize()

        proof = json.loads((tmp_path / "power" / "manifest.json").read_text())["worker_identity_proof"]
        assert proof["error"] == "no engine workers to probe"
        assert proof["workers"] == []

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_a_mixed_engine_and_pool_job_plans_and_samples_both(self, mock_srun, tmp_path):
        mock_srun.return_value = _running_exporter()
        processes = [_worker("node-a", range(2))]
        harness = _power_harness(tmp_path, processes, pools={"trainer": ("node-b",)}, gpus_per_node=2)

        session = harness.start_power_telemetry(ProcessRegistry(job_id="12345"))
        session.stop_and_finalize()

        assert mock_srun.call_args.kwargs["nodelist"] == ["node-a", "node-b"]
        manifest = json.loads((tmp_path / "power" / "manifest.json").read_text())
        assert manifest["expected_devices"] == [
            *(device.to_dict() for device in build_expected_devices(processes)),
            {
                "hostname": "node-b",
                "gpu_index": 0,
                "assignments": [
                    {
                        "worker_role": "trainer",
                        "worker_index": 0,
                        "worker_process": 0,
                        "het_group": None,
                        "kind": "pool",
                    }
                ],
            },
            {
                "hostname": "node-b",
                "gpu_index": 1,
                "assignments": [
                    {
                        "worker_role": "trainer",
                        "worker_index": 0,
                        "worker_process": 0,
                        "het_group": None,
                        "kind": "pool",
                    }
                ],
            },
        ]


# rocm/device-metrics-exporter numbers GPUs by PCI bus; KFD (HIP) order differs on MI355X.
AMD_PCI_BUS_EXPORTER = TelemetryExporterConfig(
    container_image="amd-exporter",
    port=19500,
    command="/home/amd/tools/entrypoint.sh",
    kind="custom",
    gpu_labels=GpuLabelsConfig(index="gpu_id", identity="serial_number", index_order="pci_bus"),
    gpu_metrics=GpuMetricsConfig(power=GpuPowerMetricConfig(metric="gpu_power_usage", scope="amd")),
)
PREFILL_3XDEP2 = [_worker("node-a", (2 * k, 2 * k + 1), mode="prefill", index=k) for k in range(3)]
DECODE_DEP8 = _worker("node-b", range(8), mode="decode")
PROBE_FAILURES = [
    ({"node-a": MI355X_PROBE_OUTPUT}, {"node-a": 127}, "GPU index order probe exited 127"),
    ({"node-a": "[]\n"}, None, "no KFD GPU nodes reported"),
    ({"node-a": json.dumps([[0, 0x7500, "SN75"]])}, None, "node-a reports 1 GPUs; GPU 1 is planned"),
]
PROBE_FAILURE_IDS = ["probe-exited", "no-kfd-gpus", "fewer-gpus-than-planned"]


def _pci_bus_harness(tmp_path, processes, *, required=True):
    harness = _power_harness(tmp_path, processes)
    harness.config = _make_config(
        telemetry=_dcgm_power(
            startup_timeout_seconds=0.2,
            request_timeout_seconds=0.1,
            collector_join_timeout_seconds=3.0,
            required=required,
            dcgm_exporter=AMD_PCI_BUS_EXPORTER,
        ),
        benchmark=_sa_bench(),
    )
    return harness


def _probe_srun(outputs, *, exit_codes=None):
    """Order probes write ``outputs[node]`` and exit with ``exit_codes[node]`` (0); the exporter keeps running."""

    def srun(**kwargs):
        if not (kwargs.get("step_name") or "").startswith(GPU_INDEX_ORDER_STEP_PREFIX):
            return _running_exporter()
        node = kwargs["nodelist"][0]
        Path(kwargs["output"]).write_text(outputs[node])
        exit_code = (exit_codes or {}).get(node, 0)
        probe = MagicMock()
        probe.wait.return_value = exit_code
        probe.poll.return_value = exit_code
        return probe

    return srun


def _launched(srun):
    return [(call.kwargs.get("step_name"), call.kwargs["nodelist"]) for call in srun.call_args_list]


@pytest.fixture(autouse=False)
def no_eval_only(monkeypatch):
    monkeypatch.delenv("EVAL_ONLY", raising=False)


@pytest.mark.usefixtures("no_eval_only")
class TestGpuIndexOrderPreflight:
    """A pci_bus exporter's indices are read before servers start, only where the plan depends on them."""

    def test_only_the_partly_used_node_is_probed_and_keyed_by_exporter_index(self, tmp_path):
        harness = _pci_bus_harness(tmp_path, [*PREFILL_3XDEP2, DECODE_DEP8])
        registry = ProcessRegistry(job_id="12345")

        with patch(
            "srtctl.cli.mixins.telemetry_stage.start_srun_process",
            side_effect=_probe_srun({"node-a": MI355X_PROBE_OUTPUT}),
        ) as srun:
            harness.check_gpu_index_order(registry)
            session = harness.start_power_telemetry(registry)
        session.stop_and_finalize()

        assert _launched(srun) == [("power_gpu_index_order_node-a", ["node-a"]), (None, ["node-a", "node-b"])]
        assert srun.call_args_list[0].kwargs["container_image"] is None
        manifest = json.loads((tmp_path / "power" / "manifest.json").read_text())
        planned = [
            (device["hostname"], device["gpu_index"], device["assignments"][0]["worker_index"])
            for device in manifest["expected_devices"]
        ]
        # Ordinal 5 (worker 2) is exporter GPU 4; exporter GPU 5 is no worker's. The whole decode node keeps its ordinals.
        assert planned == [
            *[("node-a", index, worker) for index, worker in ((0, 0), (1, 1), (2, 1), (3, 0), (4, 2), (7, 2))],
            *[("node-b", index, 0) for index in range(8)],
        ]
        assert manifest["gpu_index_order"] == {
            "order": "pci_bus",
            "nodes": {
                "node-a": [
                    {"exporter_index": index, "identity": f"SN{bus:02x}"}
                    for index, bus in zip(MI355X_EXPORTER_INDEX, MI355X_KFD_BUSES, strict=True)
                ]
            },
            "errors": {},
        }
        ordinals = {
            device["gpu_index"]: device.get("device_ordinal")
            for device in manifest["expected_devices"]
            if device["hostname"] == "node-a"
        }
        assert [ordinals[index] for index in (0, 1, 2, 3, 4, 7)] == [1, 3, 2, 0, 5, 4]
        assert not any("device_ordinal" in device for device in manifest["expected_devices"][6:])

    def test_one_failed_node_keeps_the_others_order_and_every_error(self, tmp_path):
        harness = _pci_bus_harness(
            tmp_path,
            [*PREFILL_3XDEP2, *[_worker(node, (0, 1), mode="prefill", index=3) for node in ("node-c", "node-d")]],
            required=False,
        )
        outputs = {"node-a": MI355X_PROBE_OUTPUT, "node-c": "[]\n", "node-d": MI355X_PROBE_OUTPUT}

        with patch(
            "srtctl.cli.mixins.telemetry_stage.start_srun_process",
            side_effect=_probe_srun(outputs, exit_codes={"node-d": 1}),
        ) as srun:
            harness.check_gpu_index_order(ProcessRegistry(job_id="12345"))

        assert [name for name, _ in _launched(srun)] == [
            f"power_gpu_index_order_{n}" for n in ("node-a", "node-c", "node-d")
        ]
        order = harness._gpu_index_order
        assert order.exporter_index_by_ordinal == {"node-a": MI355X_EXPORTER_INDEX}
        assert order.errors == {"node-c": "no KFD GPU nodes reported", "node-d": "GPU index order probe exited 1"}

    def test_required_mode_names_every_failed_node(self, tmp_path):
        harness = _pci_bus_harness(tmp_path, [_worker(node, (0, 1), mode="prefill") for node in ("node-a", "node-b")])

        with (
            patch(
                "srtctl.cli.mixins.telemetry_stage.start_srun_process",
                side_effect=_probe_srun({"node-a": "[]\n", "node-b": ""}, exit_codes={"node-b": 2}),
            ),
            pytest.raises(SrtFailure) as raised,
        ):
            harness.check_gpu_index_order(ProcessRegistry(job_id="12345"))

        assert str(raised.value) == (
            "gpu_index_order: node-a: no KFD GPU nodes reported; node-b: GPU index order probe exited 2"
        )

    def test_a_node_one_worker_fills_is_not_probed(self, tmp_path):
        harness = _pci_bus_harness(tmp_path, [DECODE_DEP8])
        registry = ProcessRegistry(job_id="12345")

        with patch("srtctl.cli.mixins.telemetry_stage.start_srun_process", side_effect=_probe_srun({})) as srun:
            harness.check_gpu_index_order(registry)
            session = harness.start_power_telemetry(registry)
        session.stop_and_finalize()

        assert _launched(srun) == [(None, ["node-b"])]
        manifest = json.loads((tmp_path / "power" / "manifest.json").read_text())
        assert manifest["gpu_index_order"] == {"order": "pci_bus", "nodes": {}, "errors": {}}

    @pytest.mark.parametrize(("outputs", "exit_codes", "error"), PROBE_FAILURES, ids=PROBE_FAILURE_IDS)
    def test_required_mode_fails_the_preflight(self, tmp_path, outputs, exit_codes, error):
        harness = _pci_bus_harness(tmp_path, [_worker("node-a", (0, 1), mode="prefill")])

        with (
            patch(
                "srtctl.cli.mixins.telemetry_stage.start_srun_process",
                side_effect=_probe_srun(outputs, exit_codes=exit_codes),
            ),
            pytest.raises(SrtFailure, match=f"^gpu_index_order: node-a: {re.escape(error)}$") as raised,
        ):
            harness.check_gpu_index_order(ProcessRegistry(job_id="12345"))

        assert raised.value.code is FailureCode.TELEMETRY_REQUIRED_FAILED

    @pytest.mark.parametrize(("outputs", "exit_codes", "error"), PROBE_FAILURES, ids=PROBE_FAILURE_IDS)
    def test_best_effort_mode_still_samples_but_blocks_publication(self, tmp_path, outputs, exit_codes, error):
        harness = _pci_bus_harness(tmp_path, [_worker("node-a", (0, 1), mode="prefill")], required=False)
        registry = ProcessRegistry(job_id="12345")

        with patch(
            "srtctl.cli.mixins.telemetry_stage.start_srun_process",
            side_effect=_probe_srun(outputs, exit_codes=exit_codes),
        ) as srun:
            harness.check_gpu_index_order(registry)
            session = harness.start_power_telemetry(registry)
        outcome = session.stop_and_finalize()

        assert _launched(srun) == [("power_gpu_index_order_node-a", ["node-a"]), (None, ["node-a"])]
        assert Reason.GPU_INDEX_ORDER_UNKNOWN in outcome.reason_codes
        assert outcome.publication_valid is False
        assert outcome.exit_nonzero is False
        manifest = json.loads((tmp_path / "power" / "manifest.json").read_text())
        assert manifest["gpu_index_order"] == {"order": "pci_bus", "nodes": {}, "errors": {"node-a": error}}
        report = validate_power_artifacts(power_dir=tmp_path / "power", result_root=tmp_path)
        assert f"{Reason.GPU_INDEX_ORDER_UNKNOWN} (device identity/topology)" in report.failures

    def test_a_signal_during_the_probe_terminates_it_and_leaves_no_power_dir(self, tmp_path):
        """The probe runs before any power session exists, like the clock-sync check."""
        interrupted = MagicMock()
        interrupted.wait.side_effect = KeyboardInterrupt
        interrupted.poll.return_value = None
        harness = _pci_bus_harness(tmp_path, [_worker("node-a", (0, 1), mode="prefill")])

        with (
            patch("srtctl.cli.mixins.telemetry_stage.start_srun_process", return_value=interrupted),
            patch.object(ManagedProcess, "terminate") as terminate,
            pytest.raises(KeyboardInterrupt),
        ):
            harness.check_gpu_index_order(ProcessRegistry(job_id="12345"))

        terminate.assert_called_once_with(timeout=5)
        assert not (tmp_path / "power").exists()

    def test_telemetry_without_the_preflight_records_the_order_as_unread(self, tmp_path):
        harness = _pci_bus_harness(tmp_path, [_worker("node-a", (0, 1), mode="prefill")], required=False)

        with patch("srtctl.cli.mixins.telemetry_stage.start_srun_process", side_effect=_probe_srun({})) as srun:
            session = harness.start_power_telemetry(ProcessRegistry(job_id="12345"))
        outcome = session.stop_and_finalize()

        assert _launched(srun) == [(None, ["node-a"])]
        assert Reason.GPU_INDEX_ORDER_UNKNOWN in outcome.reason_codes
        manifest = json.loads((tmp_path / "power" / "manifest.json").read_text())
        assert manifest["gpu_index_order"]["errors"] == {"node-a": "the preflight did not read the GPU index order"}

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_a_runtime_order_exporter_runs_no_probe_and_records_no_order(self, mock_srun, tmp_path):
        mock_srun.return_value = _running_exporter()
        harness = _power_harness(tmp_path, [_worker("node-a", (0, 1))])
        registry = ProcessRegistry(job_id="12345")

        harness.check_gpu_index_order(registry)
        session = harness.start_power_telemetry(registry)
        session.stop_and_finalize()

        assert _launched(mock_srun) == [(None, ["node-a"])]
        assert "gpu_index_order" not in json.loads((tmp_path / "power" / "manifest.json").read_text())

    def test_an_eval_only_run_reads_no_order(self, tmp_path, monkeypatch):
        monkeypatch.setenv("EVAL_ONLY", "true")
        harness = _pci_bus_harness(tmp_path, PREFILL_3XDEP2)

        with patch("srtctl.cli.mixins.telemetry_stage.start_srun_process") as srun:
            harness.check_gpu_index_order(ProcessRegistry(job_id="12345"))

        srun.assert_not_called()
        assert harness.gpu_index_order_to_read() is None


class TestNodeProbes:
    """The worker GPU identity and GPU index order probes share one runner."""

    @staticmethod
    def _probes(tmp_path):
        return [
            NodeProbe(hostname=node, step_name=f"probe_{node}", command=["true"], log_path=tmp_path / f"{node}.out")
            for node in ("node-a", "node-b")
        ]

    @staticmethod
    def _hung():
        child = MagicMock()

        def wait(timeout):
            time.sleep(timeout)
            raise subprocess.TimeoutExpired("probe", timeout)

        child.wait.side_effect = wait
        child.poll.return_value = None
        return child

    def test_a_failed_probe_does_not_stop_the_others(self, tmp_path):
        failed, answered = MagicMock(), MagicMock()
        failed.wait.return_value = failed.poll.return_value = 1
        answered.wait.return_value = answered.poll.return_value = 0
        (tmp_path / "node-b.out").write_text("node-b answer\n")
        harness = _power_harness(tmp_path, [])

        with (
            patch("srtctl.cli.mixins.telemetry_stage.start_srun_process", side_effect=[failed, answered]),
            patch.object(ManagedProcess, "terminate") as terminate,
        ):
            outputs, errors = harness.run_node_probes(
                ProcessRegistry(job_id="12345"), self._probes(tmp_path), what="test probe", timeout_seconds=60.0
            )

        assert outputs == {"node-b": "node-b answer\n"}
        assert errors == {"node-a": "test probe exited 1"}
        terminate.assert_not_called()

    def test_probes_share_one_deadline_and_late_ones_are_terminated(self, tmp_path):
        harness = _power_harness(tmp_path, [])
        started = time.monotonic()

        with (
            patch("srtctl.cli.mixins.telemetry_stage.start_srun_process", side_effect=[self._hung(), self._hung()]),
            patch.object(ManagedProcess, "terminate") as terminate,
        ):
            outputs, errors = harness.run_node_probes(
                ProcessRegistry(job_id="12345"), self._probes(tmp_path), what="test probe", timeout_seconds=1.0
            )

        # Two hung probes on one 1 s budget, not 1 s each.
        assert time.monotonic() - started < 1.8
        assert outputs == {}
        assert errors == {node: "test probe timed out after 1s" for node in ("node-a", "node-b")}
        assert terminate.call_count == 2

    def test_a_stopping_job_ends_the_wait_and_terminates_every_probe(self, tmp_path):
        stop_event = threading.Event()
        threading.Timer(0.2, stop_event.set).start()
        harness = _power_harness(tmp_path, [])
        started = time.monotonic()

        with (
            patch("srtctl.cli.mixins.telemetry_stage.start_srun_process", side_effect=[self._hung(), self._hung()]),
            patch.object(ManagedProcess, "terminate") as terminate,
            pytest.raises(NodeProbesStopped),
        ):
            harness.run_node_probes(
                ProcessRegistry(job_id="12345"),
                self._probes(tmp_path),
                what="test probe",
                timeout_seconds=60.0,
                stop_event=stop_event,
            )

        assert time.monotonic() - started < 2.0
        assert terminate.call_count == 2

    def test_a_stopping_job_leaves_the_order_unread_instead_of_failing_telemetry(self, tmp_path):
        stop_event = threading.Event()
        stop_event.set()
        harness = _pci_bus_harness(tmp_path, [_worker("node-a", (0, 1), mode="prefill")])

        with (
            patch("srtctl.cli.mixins.telemetry_stage.start_srun_process", side_effect=[self._hung()]),
            patch.object(ManagedProcess, "terminate"),
        ):
            harness.check_gpu_index_order(ProcessRegistry(job_id="12345"), stop_event)

        assert harness._gpu_index_order.errors == {"node-a": "stopped before it was read"}


class TestCpuPowerExporterLaunch:
    """Independent, best-effort CPU power exporter: bundled binary with a Python fallback."""

    def _with_cpu_power_exporter(self, tmp_path, port=9405):
        harness = _power_harness(tmp_path, [_worker("node-a", range(4)), _worker("node-b", range(4), index=1)])
        harness.config = _make_config(
            telemetry=_dcgm_power(
                startup_timeout_seconds=0.2,
                request_timeout_seconds=0.1,
                collector_join_timeout_seconds=3.0,
                cpu_power_exporter=CpuPowerExporterConfig(port=port),
            ),
            benchmark=_sa_bench(),
        )
        return harness

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_none_returned_when_not_configured(self, mock_srun, tmp_path):
        harness = _power_harness(tmp_path, [_worker("node-a", range(4))])
        registry = ProcessRegistry(job_id="12345")

        collector = harness.start_cpu_power_telemetry(registry)

        assert collector is None
        mock_srun.assert_not_called()

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_uses_the_bundled_binary_when_present_and_executable(self, mock_srun, tmp_path):
        mock_srun.return_value = _running_exporter()
        harness = self._with_cpu_power_exporter(tmp_path)
        resolved = tmp_path / "cpu-power-exporter"
        resolved.write_text("#!/bin/sh\n")
        resolved.chmod(0o755)
        harness._resolve_bundled_binary = lambda name: str(resolved)
        registry = ProcessRegistry(job_id="12345")

        collector = harness.start_cpu_power_telemetry(registry)

        assert collector is not None
        kwargs = mock_srun.call_args.kwargs
        assert kwargs["command"] == [str(resolved), "--port", "9405", "--source", "auto"]
        assert kwargs["use_bash_wrapper"] is False
        collector.stop_and_finalize()

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_passes_source_through_to_the_bundled_binary(self, mock_srun, tmp_path):
        mock_srun.return_value = _running_exporter()
        harness = _power_harness(tmp_path, [_worker("node-a", range(4)), _worker("node-b", range(4), index=1)])
        harness.config = _make_config(
            telemetry=_dcgm_power(
                startup_timeout_seconds=0.2,
                request_timeout_seconds=0.1,
                collector_join_timeout_seconds=3.0,
                cpu_power_exporter=CpuPowerExporterConfig(port=9405, source="acpi"),
            ),
            benchmark=_sa_bench(),
        )
        resolved = tmp_path / "cpu-power-exporter"
        resolved.write_text("#!/bin/sh\n")
        resolved.chmod(0o755)
        harness._resolve_bundled_binary = lambda name: str(resolved)
        registry = ProcessRegistry(job_id="12345")

        collector = harness.start_cpu_power_telemetry(registry)

        assert collector is not None
        kwargs = mock_srun.call_args.kwargs
        assert kwargs["command"] == [str(resolved), "--port", "9405", "--source", "acpi"]
        collector.stop_and_finalize()

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_warns_when_a_non_auto_source_cannot_be_honored_by_the_fallback(self, mock_srun, tmp_path, caplog):
        import logging

        mock_srun.return_value = _running_exporter()
        harness = _power_harness(tmp_path, [_worker("node-a", range(4)), _worker("node-b", range(4), index=1)])
        harness.config = _make_config(
            telemetry=_dcgm_power(
                startup_timeout_seconds=0.2,
                request_timeout_seconds=0.1,
                collector_join_timeout_seconds=3.0,
                cpu_power_exporter=CpuPowerExporterConfig(port=9405, source="acpi"),
            ),
            benchmark=_sa_bench(),
        )
        harness._resolve_bundled_binary = lambda name: name  # bare name: not a file, triggers fallback
        registry = ProcessRegistry(job_id="12345")

        with caplog.at_level(logging.WARNING, logger="srtctl.cli.mixins.telemetry_stage"):
            collector = harness.start_cpu_power_telemetry(registry)

        assert collector is not None
        kwargs = mock_srun.call_args.kwargs
        assert kwargs["command"] == ["python3", "-m", "srtctl.core.cpu_power_exporter", "--port", "9405"]
        assert "cannot be honored" in caplog.text
        collector.stop_and_finalize()

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_falls_back_to_the_python_exporter_when_the_binary_is_absent(self, mock_srun, tmp_path):
        mock_srun.return_value = _running_exporter()
        harness = self._with_cpu_power_exporter(tmp_path)
        harness._resolve_bundled_binary = lambda name: name  # bare name: not a file
        registry = ProcessRegistry(job_id="12345")

        collector = harness.start_cpu_power_telemetry(registry)

        assert collector is not None
        kwargs = mock_srun.call_args.kwargs
        assert kwargs["command"] == ["python3", "-m", "srtctl.core.cpu_power_exporter", "--port", "9405"]
        collector.stop_and_finalize()

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_launch_failure_is_absorbed_not_raised(self, mock_srun, tmp_path):
        mock_srun.side_effect = RuntimeError("srun refused")
        harness = self._with_cpu_power_exporter(tmp_path)
        harness._resolve_bundled_binary = lambda name: name
        registry = ProcessRegistry(job_id="12345")

        collector = harness.start_cpu_power_telemetry(registry)

        assert collector is not None
        assert registry.process_count == 0

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_unresolvable_het_node_is_absorbed_not_raised(self, mock_srun, tmp_path):
        """Regression: het-group resolution failures must not escape as an unabsorbed RuntimeError."""
        harness = _power_harness(
            tmp_path,
            [_worker("node-a", range(4)), _worker("node-b", range(4), index=1)],
            het=True,
            het_groups={},  # node-a/node-b resolve to no het component
        )
        harness.config = _make_config(
            telemetry=_dcgm_power(
                startup_timeout_seconds=0.2,
                request_timeout_seconds=0.1,
                collector_join_timeout_seconds=3.0,
                cpu_power_exporter=CpuPowerExporterConfig(port=9405),
            ),
            benchmark=_sa_bench(),
        )
        harness._resolve_bundled_binary = lambda name: name
        registry = ProcessRegistry(job_id="12345")

        collector = harness.start_cpu_power_telemetry(registry)

        assert collector is not None
        assert registry.process_count == 0
        mock_srun.assert_not_called()


class TestCpuPowerHostCollectorLaunch:
    """The host-side Python collector runs once per backend node on the bare host."""

    @patch("srtctl.cli.mixins.telemetry_stage.CpuPowerTelemetrySession.wait_for_readiness", return_value=True)
    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_multinode_launches_native_collectors(self, mock_srun, _mock_ready, tmp_path):
        mock_srun.return_value = _running_exporter()
        harness = _power_harness(
            tmp_path,
            [_worker("node-a", range(4)), _worker("node-b", range(4), index=1)],
        )
        harness.config = _make_config(
            telemetry=_dcgm_power(
                startup_timeout_seconds=0.2,
                request_timeout_seconds=0.1,
                collector_join_timeout_seconds=3.0,
                cpu_power=CpuPowerConfig(enabled=True, source="auto", required=True),
            ),
            benchmark=_sa_bench(),
        )
        registry = ProcessRegistry(job_id="12345")

        session = harness.start_cpu_power_host_telemetry(registry)

        assert session is not None
        assert mock_srun.call_count == 1
        kwargs = mock_srun.call_args.kwargs
        assert kwargs["nodes"] == 2
        assert kwargs["ntasks"] == 2
        assert kwargs["nodelist"] == ["node-a", "node-b"]
        assert kwargs["use_bash_wrapper"] is False
        assert "container_image" not in kwargs
        assert kwargs["command"][1:3] == ["-m", "srtctl.core.cpu_power"]
        assert "--source" in kwargs["command"]
        assert registry.process_count == 1
        assert all(proc.critical is False for proc in registry.get_all_processes().values())
        assert (tmp_path / "cpu_power" / "manifest.json").is_file()

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_disabled_block_is_a_noop(self, mock_srun, tmp_path):
        harness = _power_harness(tmp_path, [_worker("node-a", range(4))])
        harness.config = _make_config(
            telemetry=_dcgm_power(cpu_power_exporter=CpuPowerExporterConfig(port=9405)),
            benchmark=_sa_bench(),
        )
        registry = ProcessRegistry(job_id="12345")

        assert harness.start_cpu_power_host_telemetry(registry) is None
        assert mock_srun.call_count == 0
        assert harness.finalize_cpu_power_host_telemetry(0) == 0

    def test_required_cpu_power_failure_blocks_benchmark(self, tmp_path):
        harness = _power_harness(tmp_path, [_worker("node-a", range(4))])
        harness.config = _make_config(
            telemetry=_dcgm_power(cpu_power=CpuPowerConfig(enabled=True, required=True)),
            benchmark=_sa_bench(),
        )
        harness._cpu_power_host_session = MagicMock()
        harness._cpu_power_host_ready = False
        harness._power_session = MagicMock()
        harness._power_telemetry_ready = True

        assert harness.power_telemetry_blocks_benchmark() is True

    def test_best_effort_cpu_power_failure_does_not_block_benchmark(self, tmp_path):
        harness = _power_harness(tmp_path, [_worker("node-a", range(4))])
        harness.config = _make_config(
            telemetry=_dcgm_power(required=False, cpu_power=CpuPowerConfig(enabled=True, required=False)),
            benchmark=_sa_bench(),
        )
        harness._cpu_power_host_session = MagicMock()
        harness._cpu_power_host_ready = False

        assert harness.power_telemetry_blocks_benchmark() is False

    def test_required_finalize_failure_sets_nonzero_exit(self, tmp_path):
        harness = _power_harness(tmp_path, [_worker("node-a", range(4))])
        harness.config = _make_config(
            telemetry=_dcgm_power(cpu_power=CpuPowerConfig(enabled=True, required=True)),
            benchmark=_sa_bench(),
        )
        session = MagicMock()
        session.stop_and_finalize.return_value = MagicMock(
            status="incomplete", publication_valid=False, reason_codes=("cpu_samples_empty",), exit_nonzero=True
        )
        harness._cpu_power_host_session = session

        assert harness.finalize_cpu_power_host_telemetry(0) == 1
        assert harness.finalize_cpu_power_host_telemetry(3) == 3


class TestTelemetryNodes:
    def test_pool_nodes_are_sampled_alongside_engine_nodes(self) -> None:
        from types import SimpleNamespace

        class Harness(TelemetryStageMixin):
            def __init__(self) -> None:
                self.runtime = SimpleNamespace(nodes=SimpleNamespace(compute=("n1", "pool-a", "pool-b")))

            @property
            def backend_processes(self):
                return [SimpleNamespace(node="n1"), SimpleNamespace(node="n2")]

        assert Harness()._telemetry_nodes() == ["n1", "n2", "pool-a", "pool-b"]

    def test_a_services_only_job_still_samples_its_pool(self) -> None:
        from types import SimpleNamespace

        class Harness(TelemetryStageMixin):
            def __init__(self) -> None:
                self.runtime = SimpleNamespace(nodes=SimpleNamespace(compute=("pool-a",)))

            @property
            def backend_processes(self):
                return []

        assert Harness()._telemetry_nodes() == ["pool-a"]
