from pathlib import Path
from unittest.mock import MagicMock, patch

from srtctl.cli.mixins.postprocess_stage import PostProcessStageMixin


def test_partial_failure_preserves_other_reports(tmp_path):
    stage = PostProcessStageMixin()
    stage.config = MagicMock(roles={"agg": object()}, role_containers={})
    stage.runtime = MagicMock(log_dir=tmp_path, container_log_dir=Path("/logs"))
    stage.config.profiling.nsys_binary = "/opt/nsys"
    directory = tmp_path / "profiles/agg"
    directory.mkdir(parents=True)
    for name in ("bad", "good"):
        (directory / f"{name}.nsys-rep").touch()

    def launch(command, **kwargs):
        assert command[:5] == [
            "/opt/nsys",
            "export",
            "--type=sqlite",
            "--tables=^StringIds$,^CUPTI_ACTIVITY_KIND_KERNEL$",
            "-o",
        ]
        output, report = map(Path, command[5:])
        assert (tmp_path / report.relative_to("/logs")).is_file()
        (tmp_path / output.relative_to("/logs")).write_bytes(b"export")
        proc = MagicMock()
        proc.wait.return_value = int(report.stem == "bad")
        return proc

    with (
        patch.object(stage, "_postprocess_node", return_value=("node", None)),
        patch("srtctl.cli.mixins.postprocess_stage.start_srun_process", side_effect=launch) as srun,
    ):
        stage._export_nsys_kernels()
    assert srun.call_count == 2
    assert sorted(p.name for p in directory.rglob("*.sqlite")) == ["good.nsys-extract.sqlite"]
