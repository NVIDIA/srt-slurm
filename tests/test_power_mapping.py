# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU power metric mappings: the exporter config that makes the power collector exporter-agnostic.

The DCGM default must reproduce the pre-mapping contract byte for byte on the
wire keys it owns; an AMD (rocm/device-metrics-exporter) ``power`` block
exercises every place that used to hard-code a DCGM metric or label.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from marshmallow import ValidationError

from srtctl.cli.mixins.telemetry_stage import TelemetryStageMixin, resolve_exporter_command
from srtctl.core.config import resolve_config_with_defaults
from srtctl.core.power.contract import MANIFEST_FILENAME, UTILIZATION_METRICS, Reason
from srtctl.core.power.device_order import GpuIndexOrder, OrderedGpu
from srtctl.core.power.manifest import DcgmExporterIdentity, ExpectedWindow, PowerManifest
from srtctl.core.power.mapping import DCGM_EXPORTER_COMMAND_TEMPLATE, DCGM_POWER_MAPPING, TACHOMETER_SCRAPE
from srtctl.core.power.parser import parse_power_scrape
from srtctl.core.power.samples import read_samples
from srtctl.core.power.session import PowerEndpoint, PowerSessionSettings, PowerTelemetrySession
from srtctl.core.power.topology import build_expected_devices
from srtctl.core.power.validate_artifacts import validate_power_artifacts
from srtctl.core.processes import ProcessRegistry
from srtctl.core.schema import (
    DCGM_GPU_LABELS,
    DCGM_GPU_METRICS,
    BenchmarkConfig,
    ModelConfig,
    PlacementConfig,
    ResourceConfig,
    SrtConfig,
    TelemetryConfig,
    TelemetryExporterConfig,
)
from srtctl.core.topology import Process

AMD_IMAGE = "docker://rocm/device-metrics-exporter:v1.5.2"
AMD_SCOPE = "gpu_device_power_as_reported_by_amd_device_metrics_exporter"
AMD_GPU_CONFIG = {
    "kind": "custom",
    "gpu_labels": {"index": "gpu_id", "identity": "serial_number"},
    "gpu_metrics": {
        "power": {"metric": "gpu_power_usage", "scope": AMD_SCOPE},
        "gpu_util": {"metric": "gpu_gfx_activity"},
    },
}
AMD_EXPORTER = TelemetryExporterConfig.Schema().load(
    {"container_image": AMD_IMAGE, "port": 5000, "command": "/home/amd/tools/entrypoint.sh", **AMD_GPU_CONFIG}
)
AMD = AMD_EXPORTER.power_mapping


def _amd_body(count=4, watts=500.0, *, utilization=False, serial="SN", partition="NA"):
    """One rocm/device-metrics-exporter scrape: lowercase names, default label set, no gpu_uuid."""
    lines = ["# HELP gpu_power_usage GPU Power usage in Watts", "# TYPE gpu_power_usage gauge"]
    for index in range(count):
        lines.append(
            f'gpu_power_usage{{gpu_id="{index}",serial_number="{serial}{index}",card_model="MI355X",'
            f'gpu_partition_id="{partition}",gpu_compute_partition_type="SPX",hostname="exporter-lies"}} '
            f"{watts + index}"
        )
    if utilization:
        lines.append("# TYPE gpu_gfx_activity gauge")
        for index in range(count):
            lines.append(f'gpu_gfx_activity{{gpu_id="{index}",serial_number="{serial}{index}"}} {10 * index}')
    return "\n".join(lines) + "\n"


def _dcgm_body(count=4, watts=400.0):
    lines = ["# TYPE DCGM_FI_DEV_POWER_USAGE gauge"]
    for index in range(count):
        lines.append(
            f'DCGM_FI_DEV_POWER_USAGE{{gpu="{index}",UUID="GPU-{index}",device="nvidia{index}"}} {watts + index}'
        )
    return "\n".join(lines) + "\n"


def _worker(node="node-a", gpus=range(4), mode="agg", index=0):
    return Process(
        node=node,
        gpu_indices=frozenset(gpus),
        sys_port=8081,
        http_port=30000,
        endpoint_mode=mode,
        endpoint_index=index,
        node_rank=0,
        het_group=None,
    )


class TestMapping:
    def test_dcgm_default_pins_the_pre_mapping_contract(self):
        """The NVIDIA path must be unchanged: same metric, labels, riders and launch command."""
        assert TelemetryExporterConfig(container_image="dcgm-exporter", port=9401).power_mapping == DCGM_POWER_MAPPING
        assert DCGM_POWER_MAPPING.power_metric == "DCGM_FI_DEV_POWER_USAGE"
        assert DCGM_POWER_MAPPING.power_scope == "gpu_device_board_as_reported_by_dcgm"
        assert (DCGM_POWER_MAPPING.gpu_index_label, DCGM_POWER_MAPPING.gpu_identity_label) == ("gpu", "UUID")
        assert DCGM_POWER_MAPPING.utilization_metrics == UTILIZATION_METRICS
        assert DCGM_POWER_MAPPING.instance_labels == ("GPU_I_ID", "GPU_I_PROFILE")
        assert DCGM_EXPORTER_COMMAND_TEMPLATE == "dcgm-exporter --collect-interval=100 --address :{port}"

    def test_amd_power_block_resolves_with_contract_units(self):
        assert AMD.power_metric == "gpu_power_usage"
        assert AMD.power_scope == AMD_SCOPE
        assert (AMD.gpu_index_label, AMD.gpu_identity_label) == ("gpu_id", "serial_number")
        assert [(m.column, m.metric, m.unit, m.max_value) for m in AMD.utilization_metrics] == [
            ("gpu_util_pct", "gpu_gfx_activity", "percent", 100.0)
        ]
        assert AMD.instance_labels == ()


class TestParsingByMapping:
    def test_amd_scrape_yields_serial_identified_readings_with_gfx_activity(self):
        scrape = parse_power_scrape(_amd_body(count=2, utilization=True), AMD)

        assert scrape.reason_codes == ()
        assert [(r.gpu_index, r.gpu_uuid, r.power_w, r.gpu_util_pct, r.sm_active) for r in scrape.readings] == [
            (0, "SN0", 500.0, 0.0, None),
            (1, "SN1", 501.0, 10.0, None),
        ]

    def test_amd_scrape_without_utilization_leaves_the_riders_empty(self):
        scrape = parse_power_scrape(_amd_body(count=1), AMD)
        assert scrape.readings[0].gpu_util_pct is None and scrape.readings[0].sm_active is None

    @pytest.mark.parametrize(
        ("body", "mapping"),
        [(_dcgm_body(), AMD), (_amd_body(), DCGM_POWER_MAPPING)],
        ids=["dcgm-body-under-amd-mapping", "amd-body-under-dcgm-mapping"],
    )
    def test_a_body_from_another_exporter_is_a_missing_power_metric_not_a_reading(self, body, mapping):
        scrape = parse_power_scrape(body, mapping)
        assert scrape.readings == ()
        assert scrape.reason_codes == (Reason.POWER_METRIC_MISSING,)

    def test_default_mapping_still_parses_dcgm(self):
        scrape = parse_power_scrape(_dcgm_body(count=2))
        assert [(r.gpu_index, r.gpu_uuid) for r in scrape.readings] == [(0, "GPU-0"), (1, "GPU-1")]

    def test_missing_identity_label_is_reported_under_the_uuid_reason(self):
        body = '# TYPE gpu_power_usage gauge\ngpu_power_usage{gpu_id="0",serial_number=""} 500\n'
        scrape = parse_power_scrape(body, AMD)
        assert scrape.readings == () and Reason.GPU_UUID_MISSING in scrape.reason_codes

    def test_instance_labels_are_the_dcgm_mappings_concern(self):
        """A MIG label means nothing to a mapping that declares no instance labels."""
        body = '# TYPE gpu_power_usage gauge\ngpu_power_usage{gpu_id="0",serial_number="SN0",GPU_I_ID="1"} 500\n'
        assert parse_power_scrape(body, AMD).readings[0].gpu_uuid == "SN0"
        dcgm = '# TYPE DCGM_FI_DEV_POWER_USAGE gauge\nDCGM_FI_DEV_POWER_USAGE{gpu="0",UUID="GPU-0",GPU_I_ID="1"} 500\n'
        assert Reason.MIG_INSTANCE_UNSUPPORTED in parse_power_scrape(dcgm).reason_codes


def _manifest(mapping=None):
    fields = {
        "job_id": "12345",
        "run_name": "recipe_12345",
        "sample_interval_seconds": 1.0,
        "request_timeout_seconds": 2.0,
        "required": True,
        "started_at_unix": 1785168000.0,
        "dcgm_exporter": DcgmExporterIdentity(AMD_IMAGE, None, 5000, "/home/amd/tools/entrypoint.sh"),
        "expected_devices": build_expected_devices([_worker(gpus=[0])]),
        "expected_windows": [ExpectedWindow("sa-bench", 4)],
    }
    if mapping is not None:
        fields["mapping"] = mapping
    return PowerManifest(**fields)


class TestManifestProvenance:
    def test_default_manifest_keeps_the_dcgm_wire_values(self):
        payload = _manifest().to_dict()
        assert payload["source_metric"] == "DCGM_FI_DEV_POWER_USAGE"
        assert payload["power_scope"] == "gpu_device_board_as_reported_by_dcgm"
        assert [m["source_metric"] for m in payload["utilization_metrics"]] == [
            "DCGM_FI_DEV_GPU_UTIL",
            "DCGM_FI_PROF_SM_ACTIVE",
        ]

    def test_amd_manifest_describes_the_amd_measurement(self):
        payload = _manifest(AMD).to_dict()
        assert payload["producer"] == "srt-slurm.dcgm-power"  # the artifact producer, not the exporter
        assert payload["source_metric"] == "gpu_power_usage"
        assert payload["power_scope"] == AMD_SCOPE
        assert payload["utilization_metrics"] == [
            {"column": "gpu_util_pct", "source_metric": "gpu_gfx_activity", "unit": "percent"}
        ]
        assert payload["dcgm_exporter"]["container_image_resolved"] == AMD_IMAGE


class _FakeResponse:
    status_code = 200

    def __init__(self, body):
        self.text = body

    def raise_for_status(self):
        return None


class TestSessionWithAmdExporter:
    def _session(self, tmp_path, body, *, expected_devices=None, gpu_index_order=None):
        settings = PowerSessionSettings(
            power_dir=tmp_path / "logs" / "power",
            log_dir=tmp_path / "logs",
            job_id="12345",
            run_name="recipe_12345",
            sample_interval_seconds=0.05,
            startup_timeout_seconds=2.0,
            request_timeout_seconds=0.5,
            collector_join_timeout_seconds=5.0,
            required=True,
            exporter_port=5000,
            exporter_image=AMD_IMAGE,
            exporter_command="/home/amd/tools/entrypoint.sh",
            mapping=AMD,
        )
        session = PowerTelemetrySession(
            settings=settings,
            expected_devices=expected_devices or build_expected_devices([_worker(gpus=range(2))]),
            expected_windows=[ExpectedWindow("sa-bench", 4)],
            nodes=["node-a"],
            endpoints=[PowerEndpoint("node-a", "http://node-a:5000/metrics")],
            gpu_index_order=gpu_index_order,
        )
        session.initialize()
        with patch("srtctl.core.power.session.requests.get", return_value=_FakeResponse(body)):
            session.collect_once()
        return session

    def test_samples_carry_the_serial_as_identity_and_the_manifest_names_the_metric(self, tmp_path):
        session = self._session(tmp_path, _amd_body(count=2, utilization=True))
        session.stop_and_finalize()

        rows, reasons = read_samples(session.samples_path)
        assert reasons == ()
        assert [(r.hostname, r.gpu_index, r.gpu_uuid, r.power_w, r.gpu_util_pct, r.sm_active) for r in rows] == [
            ("node-a", 0, "SN0", 500.0, 0.0, None),
            ("node-a", 1, "SN1", 501.0, 10.0, None),
        ]
        manifest = json.loads((session.power_dir / MANIFEST_FILENAME).read_text())
        assert manifest["source_metric"] == "gpu_power_usage"
        assert [d["gpu_uuids"] for d in manifest["observed_devices"]] == [["SN0"], ["SN1"]]
        assert Reason.GPU_UUID_CHANGED not in manifest["reason_codes"]

    def test_partitioned_gpus_sharing_a_serial_fail_device_identity(self, tmp_path):
        """Compute partitions report the parent's serial, so identity is no longer 1:1 with the index."""
        session = self._session(tmp_path, _amd_body(count=2, serial="SN", partition="0").replace("SN1", "SN0"))
        outcome = session.stop_and_finalize()
        assert Reason.GPU_UUID_CHANGED in outcome.reason_codes
        assert outcome.publication_valid is False

    def _pci_bus_session(self, tmp_path, probed_serials):
        """Ordinals 0-3 sit at gpu_id 2, 0, 3, 1; the probe read ``probed_serials`` at those indices."""
        order = GpuIndexOrder(
            order="pci_bus",
            nodes={"node-a": tuple(OrderedGpu(index, probed_serials[index]) for index in (2, 0, 3, 1))},
        )
        workers = [_worker(gpus=(0, 1), mode="prefill", index=0), _worker(gpus=(2, 3), mode="prefill", index=1)]
        return self._session(
            tmp_path,
            _amd_body(count=4),
            expected_devices=build_expected_devices(workers, order.exporter_index_by_ordinal),
            gpu_index_order=order,
        )

    def test_a_pci_bus_plan_joins_each_worker_to_the_serial_of_its_gpu(self, tmp_path):
        session = self._pci_bus_session(tmp_path, {index: f"SN{index}" for index in range(4)})
        outcome = session.stop_and_finalize()

        manifest = json.loads((session.power_dir / MANIFEST_FILENAME).read_text())
        serial = {d["gpu_index"]: d["gpu_uuids"][0] for d in manifest["observed_devices"]}
        worker_serials = sorted(
            (d["assignments"][0]["worker_index"], serial[d["gpu_index"]]) for d in manifest["expected_devices"]
        )
        assert worker_serials == [(0, "SN0"), (0, "SN2"), (1, "SN1"), (1, "SN3")]
        device_reasons = {
            Reason.UNEXPECTED_DEVICE,
            Reason.EXPECTED_DEVICE_MISSING,
            Reason.GPU_UUID_CHANGED,
            Reason.GPU_INDEX_ORDER_MISMATCH,
            Reason.GPU_INDEX_ORDER_UNKNOWN,
        }
        assert not device_reasons & set(outcome.reason_codes)
        report = validate_power_artifacts(power_dir=session.power_dir, result_root=tmp_path / "logs")
        assert not [failure for failure in report.failures if "device identity/topology" in failure]

    def test_a_serial_the_probe_did_not_read_at_that_index_blocks_publication_offline_too(self, tmp_path):
        """An exporter that numbered GPUs differently would put another GPU's serial at a planned index."""
        session = self._pci_bus_session(tmp_path, {0: "SN0", 1: "SN1", 2: "SN3", 3: "SN2"})
        outcome = session.stop_and_finalize()

        assert Reason.GPU_INDEX_ORDER_MISMATCH in outcome.reason_codes
        assert outcome.publication_valid is False
        report = validate_power_artifacts(power_dir=session.power_dir, result_root=tmp_path / "logs")
        assert f"{Reason.GPU_INDEX_ORDER_MISMATCH} (device identity/topology)" in report.failures
        assert not [failure for failure in report.failures if "reason_codes mismatch" in failure]

    @staticmethod
    def _tamper(session, change):
        manifest_path = session.power_dir / MANIFEST_FILENAME
        manifest = json.loads(manifest_path.read_text())
        change(manifest)
        manifest_path.write_text(json.dumps(manifest))

    @pytest.mark.parametrize(
        ("change", "failure"),
        [
            (
                lambda m: m["expected_devices"][0].update(device_ordinal=0),
                "expected device node-a/0 (ordinal 0) disagrees with gpu_index_order, which places that ordinal at 2",
            ),
            (
                lambda m: m["expected_devices"][0].pop("device_ordinal"),
                "expected device node-a/0 has no device_ordinal on a node the index order read",
            ),
            (
                lambda m: m["gpu_index_order"]["nodes"].update(
                    {"node-a": m["gpu_index_order"]["nodes"]["node-a"][::-1]}
                ),
                "expected device node-a/0 (ordinal 1) disagrees with gpu_index_order, which places that ordinal at 3",
            ),
        ],
        ids=["device-ordinal", "missing-ordinal", "reordered-record"],
    )
    def test_offline_validator_requires_planned_devices_to_agree_with_the_order(self, tmp_path, change, failure):
        session = self._pci_bus_session(tmp_path, {index: f"SN{index}" for index in range(4)})
        session.stop_and_finalize()
        self._tamper(session, change)

        report = validate_power_artifacts(power_dir=session.power_dir, result_root=tmp_path / "logs")

        assert failure in report.failures

    def test_offline_validator_rejects_a_runtime_order_record(self, tmp_path):
        session = self._pci_bus_session(tmp_path, {index: f"SN{index}" for index in range(4)})
        session.stop_and_finalize()
        self._tamper(session, lambda m: m["gpu_index_order"].update(order="runtime"))

        report = validate_power_artifacts(power_dir=session.power_dir, result_root=tmp_path / "logs")

        assert any("gpu_index_order names no probed order" in failure for failure in report.failures)

    def test_an_unread_node_needs_the_unknown_reason_on_record(self, tmp_path):
        """A record with errors is gpu_index_order_unknown; dropping the reason from the manifest is caught offline."""
        session = self._session(
            tmp_path,
            _amd_body(count=2),
            gpu_index_order=GpuIndexOrder(order="pci_bus", errors={"node-a": "GPU index order probe exited 127"}),
        )
        outcome = session.stop_and_finalize()
        assert Reason.GPU_INDEX_ORDER_UNKNOWN in outcome.reason_codes
        self._tamper(
            session,
            lambda m: m.update(reason_codes=[r for r in m["reason_codes"] if r != Reason.GPU_INDEX_ORDER_UNKNOWN]),
        )

        report = validate_power_artifacts(power_dir=session.power_dir, result_root=tmp_path / "logs")

        assert any(
            "disk-derived reason_codes mismatch" in failure and Reason.GPU_INDEX_ORDER_UNKNOWN in failure
            for failure in report.failures
        )

    def test_offline_validator_accepts_the_recorded_metric_and_requires_one(self, tmp_path):
        session = self._session(tmp_path, _amd_body(count=2))
        session.stop_and_finalize()

        report = validate_power_artifacts(power_dir=session.power_dir, result_root=tmp_path / "logs")
        assert not [f for f in report.failures if f.startswith(("source_metric", "power_scope"))], report.failures

        manifest_path = session.power_dir / MANIFEST_FILENAME
        manifest = json.loads(manifest_path.read_text())
        manifest["source_metric"] = ""
        manifest_path.write_text(json.dumps(manifest))
        report = validate_power_artifacts(power_dir=session.power_dir, result_root=tmp_path / "logs")
        assert "source_metric is not a non-empty string" in report.failures


def _srt_config(exporter: TelemetryExporterConfig) -> SrtConfig:
    return SrtConfig(
        name="test",
        model=ModelConfig(path="/model", container="/image", precision="fp8"),
        resources=ResourceConfig(gpu_type="mi355x"),
        benchmark=BenchmarkConfig(type="sa-bench", concurrencies=[4], placement=PlacementConfig(node="head")),
        telemetry=TelemetryConfig(enabled=True, dcgm_exporter=exporter),
    )


class TestSchema:
    def test_exporter_block_accepts_gpu_labels_and_metrics(self):
        config = _srt_config(AMD_EXPORTER)
        assert config.telemetry.dcgm_exporter.power_mapping == AMD

    def test_unset_blocks_are_dcgm(self):
        exporter = TelemetryExporterConfig.Schema().load({"container_image": "dcgm-exporter", "port": 9401})
        assert (exporter.gpu_labels, exporter.gpu_metrics) == (None, None)
        assert exporter.power_mapping == DCGM_POWER_MAPPING

    def test_dcgm_written_out_resolves_to_the_default(self):
        explicit = TelemetryExporterConfig(container_image="dcgm-exporter", port=9401, gpu_metrics=DCGM_GPU_METRICS)
        assert explicit.power_mapping == DCGM_POWER_MAPPING
        assert DCGM_GPU_LABELS.index == DCGM_POWER_MAPPING.gpu_index_label

    def test_gpu_labels_need_kind_custom(self):
        """An AMD block that forgets `kind: custom` fails at load instead of being scraped as DCGM."""
        fields = {"container_image": AMD_IMAGE, "port": 5000, "command": "x", **AMD_GPU_CONFIG}
        del fields["kind"]
        with pytest.raises(ValidationError, match="`gpu_labels` needs `kind: custom`"):
            TelemetryExporterConfig.Schema().load(fields)

    def test_index_order_defaults_to_the_runtime_and_pci_bus_reaches_the_mapping(self):
        assert AMD.gpu_index_order == DCGM_POWER_MAPPING.gpu_index_order == "runtime"
        labels = {**AMD_GPU_CONFIG["gpu_labels"], "index_order": "pci_bus"}
        exporter = TelemetryExporterConfig.Schema().load(
            {**AMD_GPU_CONFIG, "container_image": AMD_IMAGE, "port": 5000, "command": "x", "gpu_labels": labels}
        )
        assert exporter.power_mapping.gpu_index_order == "pci_bus"

    def test_an_unknown_index_order_is_rejected_at_load(self):
        labels = {**AMD_GPU_CONFIG["gpu_labels"], "index_order": "hip"}
        with pytest.raises(ValidationError, match="index_order"):
            TelemetryExporterConfig.Schema().load(
                {**AMD_GPU_CONFIG, "container_image": AMD_IMAGE, "port": 5000, "command": "x", "gpu_labels": labels}
            )

    def test_unset_optional_metrics_leave_their_columns_empty(self):
        exporter = TelemetryExporterConfig.Schema().load(
            {
                **AMD_GPU_CONFIG,
                "container_image": AMD_IMAGE,
                "port": 5000,
                "command": "x",
                "gpu_metrics": {"power": {"metric": "gpu_power_usage", "scope": AMD_SCOPE}},
            }
        )
        assert exporter.power_mapping.utilization_metrics == ()

    def test_unknown_metric_is_rejected_at_load(self):
        with pytest.raises(ValidationError, match="gpu_temp"):
            TelemetryExporterConfig.Schema().load(
                {
                    **AMD_GPU_CONFIG,
                    "container_image": AMD_IMAGE,
                    "port": 5000,
                    "gpu_metrics": {
                        "power": {"metric": "gpu_power_usage", "scope": AMD_SCOPE},
                        "gpu_temp": {"metric": "gpu_edge_temperature"},
                    },
                }
            )

    @pytest.mark.parametrize("drop", ["command", "gpu_labels", "gpu_metrics"])
    def test_a_custom_exporter_states_command_labels_and_metrics(self, drop):
        fields = {"container_image": AMD_IMAGE, "port": 5000, "command": "x", **AMD_GPU_CONFIG}
        del fields[drop]
        with pytest.raises(ValidationError, match="`kind: custom` GPU exporter needs"):
            TelemetryExporterConfig.Schema().load(fields)

    def test_an_unknown_kind_is_rejected(self):
        with pytest.raises(ValidationError, match="kind"):
            TelemetryExporterConfig.Schema().load({"container_image": "x", "port": 1, "kind": "amd"})

    def test_kind_not_the_metric_name_decides_dcgm(self):
        """Another DCGM power field stays DCGM: the default command and DCGM labels still apply."""
        exporter = TelemetryExporterConfig.Schema().load(
            {
                "container_image": "dcgm-exporter",
                "port": 9401,
                "gpu_metrics": {"power": {"metric": "DCGM_FI_DEV_POWER_USAGE_INSTANT", "scope": "board"}},
            }
        )
        assert exporter.kind == "dcgm" and exporter.command is None
        assert exporter.power_mapping.gpu_index_label == "gpu"
        assert TACHOMETER_SCRAPE[exporter.kind] == TACHOMETER_SCRAPE["dcgm"]


AMD_CLUSTER_EXPORTER = {
    "container_image": "amd-exporter",
    "command": "/home/amd/tools/entrypoint.sh",
    "port": 5000,
    **AMD_GPU_CONFIG,
}


def _recipe(telemetry):
    return {
        "schema": 2,
        "name": "test",
        "model": {"path": "/model", "container": "/image", "precision": "bf16"},
        "resources": {"gpu_type": "mi355x"},
        "roles": {"agg": {"nodes": 1}},
        "benchmark": {"type": "sa-bench", "concurrencies": [4]},
        "telemetry": telemetry,
    }


class TestClusterDefaultFlowsIntoPowerTelemetry:
    def test_enabling_telemetry_alone_inherits_the_cluster_exporter_with_its_power_block(self):
        resolved = resolve_config_with_defaults(
            _recipe({"enabled": True}),
            {"default_gpu_exporter": AMD_CLUSTER_EXPORTER, "containers": {"amd-exporter": AMD_IMAGE}},
        )
        config = SrtConfig.Schema().load(resolved)
        exporter = config.telemetry.dcgm_exporter
        assert (exporter.container_image, exporter.port, exporter.command, exporter.power_mapping) == (
            AMD_IMAGE,  # the alias resolved, exactly like a recipe exporter
            5000,
            "/home/amd/tools/entrypoint.sh",
            AMD,
        )
        # The tachometer copy is the same block, untouched by the power copy.
        assert config.observability.tachometer.default_gpu_exporter.power_mapping == AMD

    def test_a_recipe_exporter_wins(self):
        recipe_exporter = {"container_image": "dcgm-exporter", "port": 9401}
        resolved = resolve_config_with_defaults(
            _recipe({"enabled": True, "dcgm_exporter": recipe_exporter}),
            {"default_gpu_exporter": AMD_CLUSTER_EXPORTER},
        )
        assert resolved["telemetry"]["dcgm_exporter"] == recipe_exporter

    def test_disabled_telemetry_is_untouched(self):
        resolved = resolve_config_with_defaults(
            _recipe({"enabled": False}), {"default_gpu_exporter": AMD_CLUSTER_EXPORTER}
        )
        assert "dcgm_exporter" not in resolved["telemetry"]

    @pytest.mark.parametrize(
        "telemetry",
        [
            {"enabled": True, "cpu_power_exporter": {"port": 9405, "source": "rapl"}},
            {"enabled": True, "cpu_power": {"enabled": True}},
            {"enabled": True, "cpu_power": {"enabled": False}},
        ],
        ids=["cpu-exporter-leg", "cpu-host-leg", "cpu-host-leg-off"],
    )
    def test_a_cpu_leg_still_inherits_the_gpu_exporter(self, telemetry):
        resolved = resolve_config_with_defaults(_recipe(telemetry), {"default_gpu_exporter": AMD_CLUSTER_EXPORTER})
        assert resolved["telemetry"]["dcgm_exporter"]["kind"] == "custom"
        config = SrtConfig.Schema().load(resolved)
        assert config.telemetry.dcgm_exporter is not None

    def test_an_explicit_null_exporter_keeps_a_cpu_only_recipe(self):
        resolved = resolve_config_with_defaults(
            _recipe({"enabled": True, "dcgm_exporter": None, "cpu_power_exporter": {"port": 9405}}),
            {"default_gpu_exporter": AMD_CLUSTER_EXPORTER},
        )
        config = SrtConfig.Schema().load(resolved)
        assert config.telemetry.dcgm_exporter is None
        assert config.telemetry.cpu_power_exporter.port == 9405

    def test_a_cpu_only_recipe_failing_a_gpu_check_names_the_null_opt_out(self):
        recipe = _recipe({"enabled": True, "cpu_power_exporter": {"port": 9405}})
        recipe["benchmark"] = {"type": "trace-replay", "trace_file": "/trace.jsonl", "concurrencies": [8]}
        cluster = {"default_gpu_exporter": AMD_CLUSTER_EXPORTER}
        with pytest.raises(
            ValidationError, match=r"benchmark\.type .*inherits the cluster default_gpu_exporter.*dcgm_exporter: null"
        ):
            SrtConfig.Schema().load(resolve_config_with_defaults(recipe, cluster))

        recipe["telemetry"]["dcgm_exporter"] = None
        config = SrtConfig.Schema().load(resolve_config_with_defaults(recipe, cluster))
        assert config.telemetry.dcgm_exporter is None

    def test_gpu_only_telemetry_errors_do_not_offer_the_cpu_only_fix(self):
        recipe = _recipe({"enabled": True})
        recipe["benchmark"] = {"type": "trace-replay", "trace_file": "/trace.jsonl", "concurrencies": [8]}
        resolved = resolve_config_with_defaults(recipe, {"default_gpu_exporter": AMD_CLUSTER_EXPORTER})
        with pytest.raises(ValidationError, match=r"benchmark\.type") as excinfo:
            SrtConfig.Schema().load(resolved)
        assert "dcgm_exporter: null" not in str(excinfo.value)

    def test_a_cluster_without_a_gpu_exporter_leaves_the_original_validation_error(self):
        resolved = resolve_config_with_defaults(_recipe({"enabled": True}), {"default_gpu_exporter": None})
        with pytest.raises(ValidationError, match="nothing to collect"):
            SrtConfig.Schema().load(resolved)


def _harness(tmp_path, exporter, processes):
    class Harness(TelemetryStageMixin):
        def __init__(self):
            self.config = SrtConfig(
                name="test",
                model=ModelConfig(path="/model", container="/image", precision="fp8"),
                resources=ResourceConfig(gpu_type="mi355x"),
                benchmark=BenchmarkConfig(type="sa-bench", concurrencies=[4], placement=PlacementConfig(node="head")),
                telemetry=TelemetryConfig(
                    enabled=True,
                    dcgm_exporter=exporter,
                    startup_timeout_seconds=0.2,
                    request_timeout_seconds=0.1,
                    collector_join_timeout_seconds=3.0,
                ),
            )
            self.runtime = MagicMock()
            self.runtime.log_dir = Path(tmp_path)
            self.runtime.job_id = "12345"
            self.runtime.run_name = "recipe_12345"
            self.runtime.network_interface = "eth0"
            self.runtime.nodes.head = "node-a"
            self.runtime.nodes.het = False
            self.runtime.nodes.compute = ()
            self.runtime.srun_options = {}
            self.runtime.container_mounts = {Path(tmp_path): Path("/logs")}

        @property
        def backend_processes(self):
            return processes

    return Harness()


class TestTelemetryStage:
    def test_dcgm_is_the_default_command_and_a_power_block_brings_its_own(self):
        dcgm = TelemetryExporterConfig(container_image="dcgm-exporter", port=9401)
        assert resolve_exporter_command(dcgm, DCGM_EXPORTER_COMMAND_TEMPLATE) == (
            "dcgm-exporter --collect-interval=100 --address :9401"
        )
        assert resolve_exporter_command(AMD_EXPORTER, DCGM_EXPORTER_COMMAND_TEMPLATE) == "/home/amd/tools/entrypoint.sh"

    @patch("srtctl.cli.mixins.telemetry_stage.start_srun_process")
    def test_amd_exporter_launches_with_its_command_and_the_session_parses_its_metric(self, mock_srun, tmp_path):
        popen = MagicMock()
        popen.poll.return_value = None
        mock_srun.return_value = popen
        harness = _harness(tmp_path, AMD_EXPORTER, [_worker(gpus=range(2))])

        # A real lookup of "node-a" can outlast the 0.2 s startup budget.
        with (
            patch("srtctl.core.power.session.get_hostname_ip", return_value="10.0.0.1"),
            patch("srtctl.core.power.session.requests.get", return_value=_FakeResponse(_amd_body(count=2))),
        ):
            session = harness.start_power_telemetry(ProcessRegistry(job_id="12345"))
            assert session is not None
            ready = harness._power_telemetry_ready
            session.stop_and_finalize()

        kwargs = mock_srun.call_args.kwargs
        assert kwargs["command"] == ["/home/amd/tools/entrypoint.sh"]
        assert kwargs["container_image"] == AMD_IMAGE
        assert ready is True, "readiness needs every expected GPU parsed from the AMD metric"
        manifest = json.loads((tmp_path / "power" / MANIFEST_FILENAME).read_text())
        assert manifest["source_metric"] == "gpu_power_usage"
        assert manifest["dcgm_exporter"]["command"] == "/home/amd/tools/entrypoint.sh"
        rows, _ = read_samples(tmp_path / "power" / "samples.csv")
        assert {row.gpu_uuid for row in rows} == {"SN0", "SN1"}

    def test_tachometer_target_filter_follows_the_mapping(self, tmp_path):
        processes = [_worker(gpus=range(2))]
        amd = _harness(tmp_path, AMD_EXPORTER, processes)
        dcgm = _harness(tmp_path, TelemetryExporterConfig(container_image="dcgm-exporter", port=9401), processes)

        (amd_target,) = amd._power_exporter_targets()
        (dcgm_target,) = dcgm._power_exporter_targets()
        assert (amd_target.endpoint_name, amd_target.url, amd_target.filter, amd_target.gpu_metadata) == (
            "gpu-power_node-a",
            "http://node-a:5000/metrics",
            "passthrough",
            False,
        )
        assert (dcgm_target.endpoint_name, dcgm_target.filter, dcgm_target.gpu_metadata) == (
            "dcgm_node-a",
            "dcgm",
            True,
        )


def test_dry_run_names_the_power_metric(capsys):
    from srtctl.cli.submit import show_config_details

    show_config_details(_srt_config(AMD_EXPORTER))
    out = capsys.readouterr().out
    assert "power_metric" in out and "gpu_power_usage" in out
    show_config_details(_srt_config(TelemetryExporterConfig(container_image="dcgm-exporter", port=9401)))
    assert "DCGM_FI_DEV_POWER_USAGE" in capsys.readouterr().out


class TestTemperature:
    def test_dcgm_records_gpu_temp_by_default(self):
        assert DCGM_POWER_MAPPING.temperature_metric == "DCGM_FI_DEV_GPU_TEMP"
        payload = _manifest().to_dict()
        assert payload["temperature_metric"] == "DCGM_FI_DEV_GPU_TEMP"

    def test_configured_temperature_metric_fills_the_column_by_the_mapping_labels(self):
        exporter = TelemetryExporterConfig.Schema().load(
            {
                **AMD_GPU_CONFIG,
                "container_image": AMD_IMAGE,
                "port": 5000,
                "command": "x",
                "gpu_metrics": {
                    **AMD_GPU_CONFIG["gpu_metrics"],
                    "temperature": {"metric": "gpu_junction_temperature"},
                },
            }
        )
        mapping = exporter.power_mapping
        body = _amd_body(count=1) + (
            "# TYPE gpu_junction_temperature gauge\n"
            'gpu_junction_temperature{gpu_id="0",serial_number="SN0"} 61.0\n'
            # DCGM's temperature means nothing to this mapping.
            'DCGM_FI_DEV_GPU_TEMP{gpu_id="0",serial_number="SN0"} 99.0\n'
        )
        assert [r.temperature_c for r in parse_power_scrape(body, mapping).readings] == [61.0]
        assert _manifest(mapping).to_dict()["temperature_metric"] == "gpu_junction_temperature"

    def test_unset_temperature_leaves_the_column_empty(self):
        assert AMD.temperature_metric is None
        body = _amd_body(count=1) + 'gpu_junction_temperature{gpu_id="0",serial_number="SN0"} 61.0\n'
        assert [r.temperature_c for r in parse_power_scrape(body, AMD).readings] == [None]
