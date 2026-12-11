import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from marshmallow import ValidationError

from srtctl.cli.mixins.postprocess_stage import PostProcessStageMixin
from srtctl.core.schema import ProfilingConfig


@pytest.mark.parametrize(
    "settings,flags,name",
    [
        (ProfilingConfig(), ["--tables=^StringIds$,^CUPTI_ACTIVITY_KIND_KERNEL$"], "good.nsys-extract.sqlite"),
        (
            ProfilingConfig(nsys_extract_tables="", nsys_extract_output_file="custom/{stem}.db"),
            [],
            "good.db",
        ),
        (ProfilingConfig(nsys_extract_tables="^NVTX_EVENTS$"), ["--tables=^NVTX_EVENTS$"], "good.nsys-extract.sqlite"),
    ],
)
def test_partial_failure_preserves_other_reports(tmp_path, settings, flags, name):
    stage = PostProcessStageMixin()
    stage.config = MagicMock(roles={"agg": object()}, role_containers={})
    stage.runtime = MagicMock(log_dir=tmp_path, container_log_dir=Path("/logs"), container_prepare_timeout_seconds=1800)
    stage.config.setup_script = "install-nsys-cli.sh"
    stage.config.frontend.type = "sglang"
    stage.config.profiling.nsys_binary = "/opt/nsys"
    stage.config.profiling.nsys_extract_tables = settings.nsys_extract_tables
    stage.config.profiling.nsys_extract_output_file = settings.nsys_extract_output_file
    directory = tmp_path / "profiles/agg"
    directory.mkdir(parents=True)
    for stem in ("bad", "unlaunchable", "good"):
        (directory / f"{stem}.nsys-rep").touch()

    def launch(command, **kwargs):
        assert "install-nsys-cli.sh" in kwargs["bash_preamble"]
        assert command[:-2] == [
            "/opt/nsys",
            "export",
            "--type=sqlite",
            *flags,
            "-o",
        ]
        output, report = map(Path, command[-2:])
        assert (tmp_path / report.relative_to("/logs")).is_file()
        if report.stem == "unlaunchable":
            raise OSError("cannot launch export")
        (tmp_path / output.relative_to("/logs")).write_bytes(b"export")
        proc = MagicMock()
        proc.wait.return_value = int(report.stem == "bad")
        return proc

    with (
        patch.object(stage, "_postprocess_node", return_value=("node", None)),
        patch("srtctl.cli.mixins.postprocess_stage.start_srun_process", side_effect=launch) as srun,
    ):
        stage._dump_nsys_extract()
    assert (directory / name).is_file()
    assert srun.call_count == 3
    assert sorted(p.name for p in directory.rglob("*") if p.is_file() and p.suffix != ".nsys-rep") == [name]


def test_reports_share_one_timeout(tmp_path, caplog):
    stage = PostProcessStageMixin()
    stage.config = MagicMock(roles={"agg": object()}, profiling=ProfilingConfig(), setup_script=None)
    stage.config.frontend.type = "sglang"
    stage.runtime = MagicMock(log_dir=tmp_path, container_log_dir=Path("/logs"), container_prepare_timeout_seconds=1800)
    directory = tmp_path / "profiles/agg"
    directory.mkdir(parents=True)
    for name in ("first", "second", "third"):
        (directory / f"{name}.nsys-rep").touch()
    first, second = MagicMock(), MagicMock()
    first.wait.return_value = 1
    second.wait.side_effect = subprocess.TimeoutExpired("nsys", 100)
    module = "srtctl.cli.mixins.postprocess_stage"
    with (
        patch.object(stage, "_postprocess_node", return_value=("node", None)),
        patch(f"{module}.time.monotonic", side_effect=[0, 0, 0, 0, 800, 800, 800]),
        patch(f"{module}.start_srun_process", side_effect=[first, second]) as launch,
        patch(f"{module}.terminate_and_reap") as stop,
    ):
        stage._dump_nsys_extract()
    first.wait.assert_called_once_with(timeout=900)
    second.wait.assert_called_once_with(timeout=100)
    stop.assert_called_once_with(second, step_name="nsys-export-agg")
    assert launch.call_count == 2
    assert "skipping remaining reports" in caplog.text


def test_expired_budget_skips_launch(tmp_path, caplog):
    stage = PostProcessStageMixin()
    stage.config = MagicMock(roles={"agg": object()}, profiling=ProfilingConfig())
    stage.runtime = MagicMock(log_dir=tmp_path)
    directory = tmp_path / "profiles/agg"
    directory.mkdir(parents=True)
    (directory / "worker.nsys-rep").touch()
    module = "srtctl.cli.mixins.postprocess_stage"
    with (
        patch.object(stage, "_postprocess_node", return_value=("node", None)),
        patch(f"{module}.time.monotonic", side_effect=[0, 901]),
        patch(f"{module}.start_srun_process") as launch,
    ):
        stage._dump_nsys_extract()
    launch.assert_not_called()
    assert "900s budget" in caplog.text


def test_null_skips_export():
    stage = PostProcessStageMixin()
    stage.config = MagicMock(profiling=ProfilingConfig.Schema().load({"nsys_extract_tables": None}))
    with patch.object(stage, "_postprocess_node") as node:
        stage._dump_nsys_extract()
    node.assert_not_called()


def test_reject_whitespace_table_filter():
    with pytest.raises(ValidationError, match="nsys_extract_tables"):
        ProfilingConfig.Schema().load({"nsys_extract_tables": "   "})


@pytest.mark.parametrize(
    "filename,stems",
    [
        ("shared.sqlite", ("worker", "another")),
        ("{stem}.nsys-rep", ("worker",)),
        ("", ("worker",)),
        ("{stem}.sqlite", ()),
    ],
)
def test_extract_skips_unusable_destinations_or_missing_reports(tmp_path, filename, stems):
    stage = PostProcessStageMixin()
    stage.config = MagicMock(roles={"prefill": object(), "decode": object()})
    stage.config.profiling.nsys_extract_output_file = filename
    stage.runtime = MagicMock(log_dir=tmp_path)
    for role in stage.config.roles:
        directory = tmp_path / "profiles" / role
        directory.mkdir(parents=True)
        for stem in stems:
            (directory / f"{stem}.nsys-rep").touch()
    with (
        patch.object(stage, "_postprocess_node", return_value=("node", None)),
        patch("srtctl.cli.mixins.postprocess_stage.start_srun_process") as launch,
    ):
        stage._dump_nsys_extract()
    launch.assert_not_called()
