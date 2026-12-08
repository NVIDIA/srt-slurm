from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from marshmallow import ValidationError

from srtctl.cli.mixins.postprocess_stage import PostProcessStageMixin
from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.core.schema import ProfilingConfig


@pytest.mark.parametrize(
    "settings,flags,name",
    [
        (ProfilingConfig(), ["--tables=^StringIds$,^CUPTI_ACTIVITY_KIND_KERNEL$"], "good.nsys-extract.sqlite"),
        (
            ProfilingConfig(nsys_extract_tables=None, nsys_extract_output_file="custom/{stem}.db"),
            [],
            "good.db",
        ),
        (ProfilingConfig(nsys_extract_tables="^NVTX_EVENTS$"), ["--tables=^NVTX_EVENTS$"], "good.nsys-extract.sqlite"),
    ],
)
def test_partial_failure_preserves_other_reports(tmp_path, settings, flags, name):
    stage = object.__new__(SweepOrchestrator)
    stage.config = MagicMock(roles={"agg": object()}, role_containers={})
    stage.runtime = MagicMock(log_dir=tmp_path, container_log_dir=Path("/logs"))
    stage.config.setup_script = "install-nsys-cli.sh"
    stage.config.profiling.nsys_binary = "/opt/nsys"
    stage.config.profiling.nsys_extract_tables = settings.nsys_extract_tables
    stage.config.profiling.nsys_extract_output_file = settings.nsys_extract_output_file
    directory = tmp_path / "profiles/agg"
    directory.mkdir(parents=True)
    for stem in ("bad", "good"):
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
    assert srun.call_count == 2
    assert sorted(p.name for p in directory.rglob("*") if p.is_file() and p.suffix != ".nsys-rep") == [name]


@pytest.mark.parametrize("tables", ["", "   "])
def test_reject_empty_table_filter(tables):
    with pytest.raises(ValidationError, match="nsys_extract_tables"):
        ProfilingConfig.Schema().load({"nsys_extract_tables": tables})


@pytest.mark.parametrize("filename", ["shared.sqlite", "{stem}.nsys-rep"])
def test_extract_preserves_reports_on_destination_collision(tmp_path, filename):
    stage = PostProcessStageMixin()
    stage.config = MagicMock(roles={"prefill": object(), "decode": object()})
    stage.config.profiling.nsys_extract_output_file = filename
    stage.runtime = MagicMock(log_dir=tmp_path)
    for role in stage.config.roles:
        directory = tmp_path / "profiles" / role
        directory.mkdir(parents=True)
        (directory / "worker.nsys-rep").touch()
        (directory / "another.nsys-rep").touch()
    with (
        patch.object(stage, "_postprocess_node", return_value=("node", None)),
        patch("srtctl.cli.mixins.postprocess_stage.start_srun_process") as launch,
    ):
        stage._dump_nsys_extract()
    launch.assert_not_called()
