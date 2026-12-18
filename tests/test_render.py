# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`srtctl render`: the sbatch script `apply` would submit, written out for someone else to submit."""

import json
import logging
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from srtctl.cli import do_sweep, submit
from srtctl.core.runtime import Nodes, RuntimeContext
from srtctl.core.schema import SrtConfig
from srtctl.launch_plan import LaunchPlanError

RECIPE = {
    "schema": 2,
    "name": "render-me",
    "model": {"path": "/models/test-model", "container": "/containers/test.sqsh", "precision": "fp8"},
    "resources": {"gpu_type": "h100", "gpus_per_node": 8},
    "engine": "sglang",
    "roles": {"prefill": {"nodes": 1, "workers": 1}, "decode": {"nodes": 1, "workers": 1}},
    "benchmark": {"type": "manual"},
}


@pytest.fixture
def recipe(tmp_path: Path) -> Path:
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(RECIPE))
    return path


def test_render_writes_a_self_contained_script(
    recipe: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    render_dir = tmp_path / "rendered"
    with patch.object(submit, "validate_setup"):
        returned = submit.submit_single(config_path=recipe, render_dir=render_dir, enforce_preflight=False)

    script = render_dir / "sbatch_script.sh"
    assert returned == str(script.resolve())
    assert capsys.readouterr().out.rstrip().splitlines()[-1] == str(script.resolve())
    assert script.stat().st_mode & stat.S_IXUSR

    body = script.read_text()
    assert "#SBATCH --nodes=2" in body
    # The job stages the recipe itself, right after it creates OUTPUT_DIR: apply's
    # post-sbatch copy never runs for a rendered script.
    mkdir_at = body.index('mkdir -p "${LOG_DIR}"')
    copy_at = body.index(f'cp "{render_dir.resolve()}"/*.yaml "${{OUTPUT_DIR}}/"')
    assert mkdir_at < copy_at < body.index("srtctl.cli.do_sweep")
    assert yaml.safe_load((render_dir / "config.yaml").read_text())["name"] == "render-me"


def test_render_stages_the_resolved_override_variant(recipe: Path, tmp_path: Path) -> None:
    render_dir = tmp_path / "rendered"
    resolved = dict(RECIPE, name="render-me-variant")
    with patch.object(submit, "validate_setup"):
        submit.submit_single(
            config_path=recipe,
            config=SrtConfig.from_yaml(recipe),
            render_dir=render_dir,
            variant_suffix="variant",
            source_config_path=recipe,
            runtime_config_text=yaml.safe_dump(resolved),
            enforce_preflight=False,
        )

    assert (render_dir / "config.yaml").exists()
    assert yaml.safe_load((render_dir / "config_variant.yaml").read_text())["name"] == "render-me-variant"
    assert 'do_sweep "${OUTPUT_DIR}/config_variant.yaml"' in (render_dir / "sbatch_script.sh").read_text()


def test_render_writes_the_placement_sidecar(recipe: Path, tmp_path: Path) -> None:
    import json

    render_dir = tmp_path / "rendered"
    with patch.object(submit, "validate_setup"):
        submit.submit_single(config_path=recipe, render_dir=render_dir, enforce_preflight=False)
    placement = json.loads((render_dir / "render.json").read_text())
    assert placement["total_nodes"] == 2
    assert placement["frontend_node_index"] == 0
    assert placement["client_node_index"] == 0
    assert placement["frontend_port"] == 8000
    assert placement["served_model_name"] == "test-model"
    assert placement["benchmark_type"] == "manual"
    assert placement["script"] == str((render_dir / "sbatch_script.sh").resolve())


def test_render_writes_the_launch_plan(recipe: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    render_dir = tmp_path / "rendered"
    with patch.object(submit, "validate_setup"):
        returned = submit.submit_single(config_path=recipe, render_dir=render_dir, enforce_preflight=False)

    plan = yaml.safe_load((render_dir / "launch_plan.yaml").read_text())
    assert plan["schema_version"] == 1
    assert plan["job"] == {"name": "render-me", "total_nodes": 2}
    assert {"prefill/0/0", "decode/0/0", "frontend/0/0"} <= set(plan["processes"])
    assert plan["processes"]["decode/0/0"]["node"] == "node1"
    # Recording the plan prints nothing: the last line of stdout is still the script path.
    assert capsys.readouterr().out.rstrip().splitlines()[-1] == returned


def test_render_writes_no_launch_plan_for_a_heterogeneous_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recipe = tmp_path / "het.yaml"
    recipe.write_text(yaml.safe_dump({**RECIPE, "resources": {**RECIPE["resources"], "het_jobs": True}}))
    render_dir = tmp_path / "rendered"
    render_dir.mkdir()
    (render_dir / "launch_plan.yaml").write_text("schema_version: 1  # an earlier render's plan\n")
    with patch.object(submit, "validate_setup"):
        submit.submit_single(config_path=recipe, render_dir=render_dir, enforce_preflight=False)

    assert not (render_dir / "launch_plan.yaml").exists()
    assert "#SBATCH hetjob" in (render_dir / "sbatch_script.sh").read_text()
    captured = capsys.readouterr()
    assert "launch_plan.yaml: not written for a heterogeneous job" in captured.out + captured.err


@pytest.mark.parametrize("failure", [LaunchPlanError("frontend never became healthy"), SystemExit(1)])
def test_render_warns_and_continues_when_the_launch_plan_fails(
    recipe: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], failure: BaseException
) -> None:
    render_dir = tmp_path / "rendered"
    with patch.object(submit, "validate_setup"), patch.object(submit, "write_launch_plan", side_effect=failure):
        returned = submit.submit_single(config_path=recipe, render_dir=render_dir, enforce_preflight=False)

    assert returned == str((render_dir / "sbatch_script.sh").resolve())
    assert (render_dir / "render.json").exists()
    assert not (render_dir / "launch_plan.yaml").exists()
    captured = capsys.readouterr()
    assert "launch_plan.yaml not written" in captured.out + captured.err


def test_render_passes_serve_only_to_the_launch_plan(recipe: Path, tmp_path: Path) -> None:
    with patch.object(submit, "validate_setup"), patch.object(submit, "write_launch_plan") as write:
        submit.submit_single(
            config_path=recipe, render_dir=tmp_path / "rendered", enforce_preflight=False, serve_only=True
        )
    assert write.call_args.kwargs["serve_only"] is True


@pytest.mark.parametrize("frontend", [False, True])
@pytest.mark.parametrize("client", [False, True])
@pytest.mark.parametrize("infra", [False, True])
@pytest.mark.parametrize("colocate", [False, True])
def test_planned_role_indices_match_from_slurm(frontend: bool, client: bool, infra: bool, colocate: bool) -> None:
    nodelist = [f"n{i}" for i in range(6)]
    with (
        patch("srtctl.core.runtime.get_slurm_nodelist", return_value=nodelist),
        patch("srtctl.core.runtime.get_slurm_het_nodelists", return_value=None),
    ):
        nodes = Nodes.from_slurm(
            frontend_dedicated_node=frontend,
            client_dedicated_node=client,
            etcd_nats_dedicated_node=infra,
            colocate_dedicated_nodes=colocate,
        )
    head, bench = Nodes.planned_role_indices(
        len(nodelist),
        frontend_dedicated_node=frontend,
        client_dedicated_node=client,
        etcd_nats_dedicated_node=infra,
        colocate_dedicated_nodes=colocate,
    )
    assert nodelist[head] == nodes.head
    assert nodelist[bench] == nodes.bench


def test_apply_script_does_not_stage_a_recipe(recipe: Path) -> None:
    body = submit.generate_minimal_sbatch_script(config=SrtConfig.from_yaml(recipe), config_path=recipe)
    assert "srtctl render" not in body
    assert '*.yaml "${OUTPUT_DIR}/"' not in body


def test_render_cli_rejects_sweeps_and_directories(recipe: Path, tmp_path: Path) -> None:
    sweep = tmp_path / "sweep.yaml"
    sweep.write_text(yaml.safe_dump(dict(RECIPE, sweep={"parameters": {}})))
    with (
        patch.object(submit, "validate_setup"),
        patch.object(submit.sys, "argv", ["srtctl", "render", "-f", str(sweep), "--to", str(tmp_path / "out")]),
        pytest.raises(SystemExit) as exit_info,
    ):
        submit.main()
    assert exit_info.value.code == 1

    with (
        patch.object(submit, "validate_setup"),
        patch.object(submit.sys, "argv", ["srtctl", "render", "-f", str(tmp_path), "--to", str(tmp_path / "out")]),
        pytest.raises(SystemExit) as exit_info,
    ):
        submit.main()
    assert exit_info.value.code == 1


def test_render_cli_prints_only_the_script_path_on_stdout(
    recipe: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    render_dir = tmp_path / "out"
    argv = ["srtctl", "render", "-f", str(recipe), "--to", str(render_dir), "--no-preflight"]
    with patch.object(submit, "validate_setup"), patch.object(submit.sys, "argv", argv):
        submit.main()
    out = capsys.readouterr().out.strip().splitlines()
    assert out == [str((render_dir / "sbatch_script.sh").resolve())]


def test_telemetry_accepts_a_manual_benchmark(recipe: Path, tmp_path: Path) -> None:
    data = dict(RECIPE)
    data["telemetry"] = {"enabled": True, "cpu_power": {"enabled": True, "source": "dcgm"}}
    path = tmp_path / "manual-telemetry.yaml"
    path.write_text(yaml.safe_dump(data))
    config = SrtConfig.from_yaml(path)
    assert config.benchmark.type == "manual"
    assert config.telemetry.cpu_power.enabled


def test_colliding_extra_mounts_are_reported(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real)
    model = tmp_path / "model"
    model.mkdir()
    image = tmp_path / "image.sqsh"
    image.write_text("")
    data = dict(RECIPE, model={"path": str(model), "container": str(image), "precision": "fp8"})
    data["extra_mount"] = [f"{alias}:/alias", f"{real}:/real"]
    path = tmp_path / "mounts.yaml"
    path.write_text(yaml.safe_dump(data))

    with (
        caplog.at_level(logging.WARNING, logger="srtctl.core.runtime"),
        patch("srtctl.core.runtime.get_slurm_nodelist", return_value=["n0", "n1"]),
        patch("srtctl.core.runtime.get_slurm_het_nodelists", return_value=None),
        patch("srtctl.core.runtime.get_hostname_ip", side_effect=lambda node, *_: node),
        patch.dict("os.environ", {"SLURM_JOB_ID": "1", "SLURM_NODELIST": "n[0-1]"}, clear=False),
    ):
        context = RuntimeContext.from_config(SrtConfig.from_yaml(path), job_id="1", log_dir_base=tmp_path / "logs")

    assert context.container_mounts[real.resolve()] == Path("/real")
    assert any("resolves to" in record.getMessage() for record in caplog.records)


def test_render_refuses_an_override_file_without_a_selector(recipe: Path, tmp_path: Path) -> None:
    override = tmp_path / "override.yaml"
    override.write_text(yaml.safe_dump({"base": RECIPE, "override_a": {"name": "a"}, "override_b": {"name": "b"}}))
    with patch.object(submit, "validate_setup"), pytest.raises(ValueError, match="exactly one variant"):
        submit.submit_override(override, render_dir=tmp_path / "out", enforce_preflight=False)


def test_render_into_the_recipe_directory_does_not_copy_onto_itself(tmp_path: Path) -> None:
    recipe = tmp_path / "config.yaml"
    recipe.write_text(yaml.safe_dump(RECIPE))
    with patch.object(submit, "validate_setup"):
        submit.submit_single(config_path=recipe, render_dir=tmp_path, enforce_preflight=False)
    assert (tmp_path / "sbatch_script.sh").exists()
    assert yaml.safe_load(recipe.read_text())["name"] == "render-me"


def test_the_ready_marker_records_the_health_gate(tmp_path: Path) -> None:
    import json

    from srtctl.cli.mixins.benchmark_stage import SERVER_READY_FILENAME, write_server_ready_marker

    marker = write_server_ready_marker(tmp_path)
    assert marker == tmp_path / SERVER_READY_FILENAME
    assert json.loads(marker.read_text())["ready_at_unix"] > 0
    assert write_server_ready_marker(tmp_path / "missing" / "dir") is None


@pytest.mark.parametrize(
    ("env", "venv"),
    [({"SLURM_JOB_ID": "123"}, ".venv-compute"), ({"SRTCTL_JOB_ID": "docker-1"}, ".venv")],
)
def test_job_script_picks_the_venv_for_the_launcher(recipe: Path, env: dict[str, str], venv: str) -> None:
    body = submit.generate_minimal_sbatch_script(config=SrtConfig.from_yaml(recipe), config_path=recipe)
    start = body.index('if [ -n "${SRTCTL_JOB_ID:-}" ]')
    block = body[start : body.index("\nfi\n", start) + 4]
    result = subprocess.run(
        ["bash", "-c", block + 'echo "$UV_PROJECT_ENVIRONMENT"'],
        env={"PATH": "/usr/bin:/bin", "SRTCTL_SOURCE": "/src", **env},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == f"/src/{venv}"


_STUB_COORDINATOR = """\
import pathlib, signal, sys, time
marker = pathlib.Path(sys.argv[1])
signal.signal(signal.SIGTERM, lambda *_: (marker.write_text("SIGTERM"), sys.exit(7)))
marker.write_text("started")
time.sleep(30)
"""


def test_batch_script_forwards_sigterm_to_the_coordinator(recipe: Path, tmp_path: Path) -> None:
    """scancel signals only the batch shell; the coordinator must still get SIGTERM to record it."""
    marker = tmp_path / "marker"
    (tmp_path / "coordinator.py").write_text(_STUB_COORDINATOR)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "uv": f'[ "$1" = run ] && exec {sys.executable} {tmp_path}/coordinator.py {marker}\necho uv-stub',
        "flock": "true",
    }
    for name, body in stubs.items():
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    with patch(
        "srtctl.cli.submit.get_srtslurm_setting", lambda key, *_: str(tmp_path) if key == "srtctl_root" else None
    ):
        script = submit.generate_minimal_sbatch_script(
            config=SrtConfig.from_yaml(recipe), config_path=recipe, output_dir=tmp_path / "out"
        )
    (tmp_path / "job.sh").write_text(script)

    job = subprocess.Popen(
        ["bash", str(tmp_path / "job.sh")],
        env={**os.environ, "SLURM_JOB_ID": "1"},
        stdout=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 10
    while not (marker.exists() and marker.read_text()) and time.monotonic() < deadline:
        time.sleep(0.05)
    job.send_signal(signal.SIGTERM)
    out, _ = job.communicate(timeout=10)

    assert marker.read_text() == "SIGTERM"
    assert job.returncode == 7
    assert "Sweep failed (exit code: 7)" in out


@pytest.mark.parametrize("reaped", [True, False])
def test_shared_render_binds_the_inherited_job(
    recipe: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reaped: bool
) -> None:
    cluster = tmp_path / "cluster.yaml"
    cluster.write_text("default_partition: gpu\ndefault_sbatch_directives: {mem: '0'}\n")
    monkeypatch.setenv("SRTSLURM_CONFIG", str(cluster))
    out = tmp_path / "render"
    argv = ["srtctl", "render", "-f", str(recipe), "--to", str(out), "--shared-allocation", "--no-preflight"]
    with patch.object(submit, "validate_setup"), patch.object(sys, "argv", argv):
        submit.main()
    manifest = json.loads((out / "render.json").read_text())
    assert manifest["schema_version"] == 2
    assert manifest["allocation"]["partition"] == "gpu"
    assert manifest["allocation"]["directives"] == {"mem": "0"}
    assert manifest["metadata"]["resources"]["prefill_workers"] == 1
    assert manifest["metadata"]["job_id"] is None
    assert "--shared-render" in (out / "sbatch_script.sh").read_text()

    job = tmp_path / "123"
    job.mkdir()
    (job / "config.yaml").write_bytes((out / "config.yaml").read_bytes())
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "2")
    monkeypatch.setattr(sys, "argv", ["do_sweep", str(job / "config.yaml"), "--shared-render", str(out)])

    def run(sweep):
        assert json.loads((job / "123.json").read_text()) == {**manifest["metadata"], "job_id": "123"}
        sweep.cleanup_complete = reaped
        return 0

    with (
        patch.object(RuntimeContext, "from_config"),
        patch.object(do_sweep.SweepOrchestrator, "run", run),
        pytest.raises(SystemExit) as exit_info,
    ):
        do_sweep.main()
    assert exit_info.value.code == (0 if reaped else 1)
    assert json.loads((job / "cleanup.json").read_text()) == {"job_id": "123", "reaped": reaped}


@pytest.mark.parametrize(
    "setting",
    [
        "default_reuse_container: true",
        "release_nodes_before_postprocess: true",
        "use_het_jobs: true",
        "reporting: {status: {endpoint: 'https://example.org'}}",
    ],
)
def test_shared_render_refuses_unsafe_cluster_defaults(
    recipe: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    cluster = tmp_path / "cluster.yaml"
    cluster.write_text(setting)
    monkeypatch.setenv("SRTSLURM_CONFIG", str(cluster))
    with patch.object(submit, "validate_setup"), pytest.raises(ValueError):
        submit.submit_single(
            config_path=recipe, render_dir=tmp_path / "out", shared_allocation=True, enforce_preflight=False
        )


@pytest.mark.parametrize(
    "extra, message",
    [
        ({"output": {"spool_dir": "/tmp/spool"}}, "spool_dir"),
        ({"environment": {"SLURM_JOB_ID": "123"}}, "job identity"),
    ],
)
def test_shared_render_rejects_output_collisions(recipe, tmp_path, monkeypatch, extra, message):
    cluster = tmp_path / "cluster.yaml"
    cluster.write_text("default_partition: gpu\n")
    monkeypatch.setenv("SRTSLURM_CONFIG", str(cluster))
    recipe.write_text(yaml.safe_dump({**RECIPE, **extra}))
    with patch.object(submit, "validate_setup"), pytest.raises(ValueError, match=message):
        submit.submit_single(
            config_path=recipe, render_dir=tmp_path / "out", shared_allocation=True, enforce_preflight=False
        )


@pytest.mark.parametrize("version,nodes", [(1, 2), (2, 1)])
def test_shared_sweep_rejects_mismatched_contract_before_startup(recipe, tmp_path, monkeypatch, capsys, version, nodes):
    (tmp_path / "render.json").write_text(json.dumps({"schema_version": version, "total_nodes": 2, "metadata": {}}))
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", str(nodes))
    monkeypatch.setattr(sys, "argv", ["do_sweep", str(recipe), "--shared-render", str(tmp_path)])
    with patch.object(RuntimeContext, "from_config") as start, pytest.raises(SystemExit) as exit_info:
        do_sweep.main()
    assert exit_info.value.code == 1
    start.assert_not_called()
    expected = "Expected a shared render" if version == 1 else "Inherited allocation size differs"
    assert expected in capsys.readouterr().out
    assert not (tmp_path / "123.json").exists()


def test_shared_render_rejects_serve_only(recipe: Path, tmp_path: Path) -> None:
    argv = ["srtctl", "render", "-f", str(recipe), "--to", str(tmp_path), "--shared-allocation", "--serve-only"]
    with (
        patch.object(submit, "validate_setup"),
        patch.object(sys, "argv", argv),
        pytest.raises(SystemExit) as exit_info,
    ):
        submit.main()
    assert exit_info.value.code == 1
    assert not (tmp_path / "sbatch_script.sh").exists()


def test_apply_retains_optional_job_metadata(recipe: Path, tmp_path: Path) -> None:
    recipe.write_text(yaml.safe_dump(dict(RECIPE, setup_script="prepare.sh")))
    with (
        patch.object(submit, "validate_setup"),
        patch.object(submit, "create_job_record"),
        patch.object(submit, "get_launcher") as launcher,
    ):
        launcher.return_value.validate.return_value = []
        launcher.return_value.submit.return_value = "456"
        launcher.return_value.start.return_value = None
        submit.submit_single(
            config_path=recipe, serve_only=True, tags=["baseline"], output_dir=tmp_path, enforce_preflight=False
        )
    metadata = json.loads((tmp_path / "456" / "456.json").read_text())
    assert metadata["job_id"] == "456"
    assert metadata["serve_only"] is True
    assert metadata["tags"] == ["baseline"]
    assert metadata["setup_script"] == "prepare.sh"


def test_shared_render_cannot_submit_directly(recipe: Path) -> None:
    with pytest.raises(ValueError, match="plain rendered benchmark"):
        submit.submit_single(config_path=recipe, shared_allocation=True, enforce_preflight=False)


def test_shared_render_requires_pinned_sources(tmp_path: Path) -> None:
    path = tmp_path / "source.yaml"
    path.write_text("dynamo: {source: {rev: v1.0.0}}")
    with (
        pytest.raises(ValueError, match="full commit SHA"),
        submit.materialize_config_path(path, pin_sources=True, strict_sources=True),
    ):
        pass
