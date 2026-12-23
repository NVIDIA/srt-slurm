# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Golden srun launch plans for every runnable recipe under ``examples/``.

Each example runs through the real ``SweepOrchestrator`` under
``srtctl.mock.run_mock_sweep``; every ``start_srun_process`` call is recorded and
rendered with run-specific paths replaced by placeholders. The rendered plans
live in ``tests/snapshots/launch/`` and ``tests/test_launch_snapshots.py``
fails when one drifts.

The ``launch_plan.yaml`` that ``srtctl render`` writes for each example lives in
``tests/snapshots/launch_plan/``, checked by ``tests/test_launch_plan.py``.

Those render with no srtslurm.yaml. A few examples (``POWER_DEFAULT_EXAMPLES``) are rendered a
second time with a cluster config, where the power telemetry default applies, into
``tests/snapshots/launch-default/``, checked by ``tests/test_launch_default_snapshots.py``.
Regenerate all three after an intended change with::

    make snapshots
"""

from __future__ import annotations

import dataclasses
import logging
import os
import re
import shlex
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"
SNAPSHOT_DIR = Path(__file__).resolve().parent / "snapshots" / "launch"
PLAN_SNAPSHOT_DIR = Path(__file__).resolve().parent / "snapshots" / "launch_plan"
DEFAULT_SNAPSHOT_DIR = Path(__file__).resolve().parent / "snapshots" / "launch-default"
JOB_ID = "4242"

# Recipes that are not a single runnable job: overrides and sweeps expand into several.
NOT_A_JOB = {"examples/features/override.yaml", "examples/features/sweep.yaml"}

# Examples rendered a second time with an srtslurm.yaml (``power_default_cluster``), so the
# exporters the power telemetry default launches show in a golden file.
# Every example here sets its own resources.gpu_type, so each picks its table row from the recipe;
# the cluster's default_gpu_type (POWER_DEFAULT_GPU_TYPE) is never the one that decides. That
# fallback is covered in tests/test_power_default.py
# (test_the_cluster_default_gpu_type_counts_when_the_recipe_sets_none).
POWER_DEFAULT_EXAMPLES = (
    # `nvidia` row, all three legs (GPU, NVSwitch, CPU): h100, h100, gb300.
    "examples/vllm/dynamo-agg.yaml",
    "examples/sglang/dynamo-disagg.yaml",
    "examples/trtllm/dynamo-sidecar-disagg.yaml",
    # `nvidia` row (h100), custom benchmark with no concurrencies: GPU power is dropped with a
    # warning, NVSwitch and CPU power run.
    "examples/features/file-readiness.yaml",
    # `nvidia-pcie` row (l4): no NVSwitch exporter, GPU and CPU power run.
    "examples/docker/vllm-agg-1gpu.yaml",
)
# The GPU type the stand-in srtslurm.yaml gives a recipe that names none (none of the above).
POWER_DEFAULT_GPU_TYPE = "h100"

# Environment required to exercise an example's documented launch mode.
EXAMPLE_ENV = {"examples/trtllm/trtllm-serve-disagg-eval-only.yaml": {"EVAL_ONLY": "true"}}

# The worker fingerprint script (core/fingerprint.py) is inlined into every worker preamble; keep one line.
_FINGERPRINT_SCRIPT = re.compile(r"(<<'__FINGERPRINT_EOF__'\n).*?(__FINGERPRINT_EOF__\n)", re.DOTALL)

_RECORDED_KEYS = (
    "nodes",
    "ntasks",
    "cpus_per_task",
    "nodelist",
    "output",
    "container_image",
    "container_mounts",
    "reuse_container",
    "container_prepare_nodes",
    "container_prepare_timeout_seconds",
    "env_to_pass_through",
    "env_to_set",
    "env_to_unset",
    "srun_options",
    "srun_export_env",
    "overlap",
    "use_bash_wrapper",
    "mpi",
    "oversubscribe",
    "cpu_bind",
    "het_group",
)


def example_recipes() -> list[Path]:
    """Every example recipe that describes one job."""
    return sorted(p for p in EXAMPLES_DIR.rglob("*.yaml") if p.relative_to(REPO_ROOT).as_posix() not in NOT_A_JOB)


def _snapshot_name(recipe: Path) -> str:
    return recipe.relative_to(EXAMPLES_DIR).with_suffix("").as_posix().replace("/", "__")


def snapshot_path(recipe: Path) -> Path:
    return SNAPSHOT_DIR / f"{_snapshot_name(recipe)}.txt"


def plan_snapshot_path(recipe: Path) -> Path:
    return PLAN_SNAPSHOT_DIR / f"{_snapshot_name(recipe)}.yaml"


def power_default_recipes() -> list[Path]:
    """The examples rendered with a cluster config, where the power telemetry default applies."""
    return [REPO_ROOT / relative for relative in POWER_DEFAULT_EXAMPLES]


def default_snapshot_path(recipe: Path) -> Path:
    return DEFAULT_SNAPSHOT_DIR / f"{_snapshot_name(recipe)}.txt"


@contextmanager
def _example_environment(recipe: Path, passthrough_env: list[str]) -> Iterator[None]:
    """Keep eval workflow inputs out of snapshots unless the example selects them."""
    from srtctl.cli.do_sweep import POST_EVAL_PASSTHROUGH_ENV

    eval_inputs = {*POST_EVAL_PASSTHROUGH_ENV, *passthrough_env, "EVAL_CONC"}
    environment = {key: value for key, value in os.environ.items() if key not in eval_inputs}
    environment.update(EXAMPLE_ENV.get(recipe.relative_to(REPO_ROOT).as_posix(), {}))
    with patch.dict(os.environ, environment, clear=True):
        yield


@contextmanager
def clean_checkout(cluster_config: dict[str, Any] | None = None, checkout: Path | None = None) -> Iterator[None]:
    """No srtslurm.yaml (or only ``cluster_config``) and no `make setup` binaries.

    Snapshots describe a clean checkout, so a locally installed ``configs/process-exporter`` or
    ``bin/tachometer-scraper`` must not add or rewrite srun calls. With ``checkout``, a stand-in
    srtctl checkout, the job finds the binaries in its ``bin/`` (and only those), as a job does
    through ``SRTCTL_SOURCE_DIR``.
    """
    from srtctl.cli.mixins.telemetry_stage import TelemetryStageMixin
    from srtctl.core import config as config_module

    def _bundled_binary(self: Any, name: str) -> str:
        installed = checkout / "bin" / name if checkout is not None else None
        return str(installed) if installed is not None and os.access(installed, os.X_OK) else name

    with (
        patch.object(config_module, "load_cluster_config", lambda: cluster_config),
        patch("srtctl.services.exporters.resolve_host_binary", lambda binary: None),
        patch.object(TelemetryStageMixin, "_resolve_bundled_binary", _bundled_binary),
    ):
        yield


@contextmanager
def _isolated_cluster(
    model_dir: Path,
    container_file: Path,
    cluster_config: dict[str, Any] | None = None,
    checkout: Path | None = None,
) -> Iterator[None]:
    """A clean checkout (see ``clean_checkout``) where the recipe's model and container-file paths
    resolve to existing placeholders.
    """
    from srtctl.core import config as config_module

    original_load = config_module.load_config

    def _load_with_fake_model(path: Path | str):
        cfg = original_load(path)
        container = cfg.model.container
        if container.startswith(("/", "./")):
            container = str(container_file)
        # Pinned HF examples must retain the ID and snapshot so the launch plan
        # captures the actual engine and tokenizer arguments.
        model_path = cfg.model.path if cfg.model.hf_snapshot_path else str(model_dir)
        return dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, path=model_path, container=container))

    with clean_checkout(cluster_config, checkout), patch.object(config_module, "load_config", _load_with_fake_model):
        yield


def _render_value(value: Any) -> str:
    if isinstance(value, dict):
        if not value:
            return " {}"
        return "".join(f"\n    {k}: {v}".rstrip() for k, v in sorted((str(k), str(v)) for k, v in value.items()))
    if isinstance(value, list | tuple):
        return " " + " ".join(str(v) for v in value)
    return f" {value}"


def _render_call(call: dict[str, Any]) -> str:
    lines = [f"## {call.get('step_name') or '<unnamed>'}"]
    for key in _RECORDED_KEYS:
        value = call.get(key)
        if key == "reuse_container" and not value:
            continue
        if key == "container_prepare_timeout_seconds" and not call.get("reuse_container"):
            continue
        if value is None or value == [] or value == {} or value == ():
            continue
        lines.append(f"{key}:{_render_value(value)}")
    preamble = call.get("bash_preamble")
    if preamble:
        preamble = _FINGERPRINT_SCRIPT.sub(r"\1<fingerprint script>\n\2", str(preamble))
        lines.append("bash_preamble: |")
        lines.extend(f"    {line}" for line in str(preamble).splitlines())
    lines.append("command: |")
    lines.extend(f"    {line}" for line in shlex.join(str(c) for c in call["command"]).splitlines())
    return "\n".join(lines)


def _normalize_call(value: Any, replacements: dict[str, str]) -> Any:
    """``value`` (a recorded srun call, or part of one) with every path in it already a placeholder.

    ``_render_call`` sorts mounts and environment by their text. Sorting the placeholders, not the
    real paths, gives one order wherever the checkout and the temporary directory live.
    """
    if isinstance(value, dict):
        return {_normalize_call(k, replacements): _normalize_call(v, replacements) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_normalize_call(v, replacements) for v in value]
    if isinstance(value, str | Path):
        return _normalize(str(value), replacements)
    return value


def _normalize(text: str, replacements: dict[str, str]) -> str:
    for needle, placeholder in sorted(replacements.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(needle, placeholder)
    from srtctl.launch_plan import RANDOM_VALUES

    for pattern in RANDOM_VALUES:
        text = pattern.sub("<random>", text)
    return re.sub(r"(/profiles/[^\s/]+/)tmp[a-z0-9_]+(/extract\.sqlite)", r"\1<tmp>\2", text)


def render_launch_plan(
    recipe: Path, cluster_config: dict[str, Any] | None = None, *, checkout: Path | None = None
) -> str:
    """Run ``recipe`` through the mock orchestrator and render its srun calls.

    ``cluster_config`` stands in for a loaded srtslurm.yaml; the ``tests/snapshots/launch/``
    snapshots use none. ``checkout`` is a stand-in srtctl checkout (``power_default_cluster``):
    the job runs the binaries in its ``bin/``, its path reads ``<checkout>``, and every path is
    replaced before mounts and environment are sorted (``_normalize_call``), so the text does not
    depend on where the checkout or TMPDIR live. Without it the real paths are sorted, as the
    ``launch/`` snapshots were recorded.
    """
    from srtctl.core.config import load_config
    from srtctl.mock import MOCK_NODE_LOCAL, MockOptions, run_mock_sweep

    calls: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="srt-launch-") as tmp:
        tmp_path = Path(tmp).resolve()
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        container_file = tmp_path / "container.sqsh"
        container_file.touch()
        output_dir = tmp_path / "output"
        prior_cwd = Path.cwd()
        os.chdir(tmp_path)
        try:
            # Capture exporter launches without polling metrics from nonexistent containers.
            with (
                _isolated_cluster(model_dir, container_file, cluster_config, checkout),
                patch(
                    "srtctl.core.power.session.PowerTelemetrySession.start_and_wait_for_readiness", return_value=True
                ),
            ):
                config = load_config(recipe)
                if recipe == EXAMPLES_DIR / "features/nsys-extract.yaml":
                    # Mock workers do not write the native report consumed by postprocessing.
                    report = output_dir / "logs/profiles/agg/node-01_agg_w0_profile_gpu0.nsys-rep"
                    report.parent.mkdir(parents=True)
                    report.touch()
                with _example_environment(recipe, config.post_eval.passthrough_env):
                    nodes = config.total_nodes
                    options = MockOptions(
                        child_duration_s=0.0,
                        phase_pause_s=0.0,
                        nodelist=tuple(f"node-{i:02d}" for i in range(1, nodes + 3)),
                        on_srun=calls.append,
                        end_manual_hold=True,
                    )
                    exit_code = run_mock_sweep(
                        config_path=recipe, output_dir=output_dir, job_id=JOB_ID, options=options
                    )
        finally:
            os.chdir(prior_cwd)
        replacements = {
            **({str(checkout): "<checkout>"} if checkout is not None else {}),
            str(model_dir): "<model>",
            str(container_file): "<container>",
            # output.spool_dir: the mock's stand-in for the orchestrator node's root, printed as the real path.
            str(output_dir / MOCK_NODE_LOCAL): "",
            str(output_dir): "<output>",
            str(tmp_path): "<tmp>",
            str(REPO_ROOT): "<repo>",
            # /root is also a literal container path in recipes and
            # install scripts; it must not depend on the test user's home.
            **({f"{Path.home()}/": "<home>/"} if Path.home() != Path("/root") else {}),
        }
        if checkout is not None:
            calls = [_normalize_call(call, replacements) for call in calls]
        body = _normalize("\n\n".join(_render_call(c) for c in calls), replacements)
    header = f"# {recipe.relative_to(REPO_ROOT).as_posix()}\n# exit_code: {exit_code}\n# srun calls: {len(calls)}\n"
    return header + "\n" + body + "\n"


@contextmanager
def power_default_cluster() -> Iterator[tuple[dict[str, Any], Path]]:
    """A cluster config where the power telemetry default applies, and the srtctl checkout it names.

    The config is built as ``load_cluster_config`` builds one from an srtslurm.yaml holding
    ``default_gpu_type`` and ``srtctl_root`` (``cluster_config_from_raw``), so the keys the file
    left out read as left out: the default's exporters come from the table row, not from a
    built-in cluster fallback. The checkout is a stand-in for one after ``make setup``: this
    repo's ``configs/telemetry-defaults.yaml`` and an executable ``bin/cpu-power-exporter``. That
    file is a shell script, which passes the real submit-host check
    (``cpu_power_exporter_problem``: present, executable, and no architecture claimed for a file
    that is not an ELF binary); nothing is patched to let it through.
    """
    from srtctl.core.config import cluster_config_from_raw
    from srtctl.core.telemetry_defaults import TABLE_RELATIVE_PATH

    with tempfile.TemporaryDirectory(prefix="srt-checkout-") as tmp:
        checkout = Path(tmp).resolve() / "srt-slurm"
        table = checkout / TABLE_RELATIVE_PATH
        table.parent.mkdir(parents=True)
        table.write_text((REPO_ROOT / TABLE_RELATIVE_PATH).read_text())
        exporter = checkout / "bin" / "cpu-power-exporter"
        exporter.parent.mkdir()
        exporter.write_text("#!/bin/sh\n")
        exporter.chmod(0o755)
        cluster_config = cluster_config_from_raw(
            {"default_gpu_type": POWER_DEFAULT_GPU_TYPE, "srtctl_root": str(checkout)}
        )
        yield cluster_config, checkout


def render_power_default_launch_plan(recipe: Path) -> str:
    """``render_launch_plan`` for ``recipe`` on a cluster where the power telemetry default applies."""
    with power_default_cluster() as (cluster_config, checkout):
        plan = render_launch_plan(recipe, cluster_config, checkout=checkout)
    title, rest = plan.split("\n", 1)
    cluster_line = f"# srtslurm.yaml: default_gpu_type: {POWER_DEFAULT_GPU_TYPE}, srtctl_root: <checkout>"
    return f"{title}\n{cluster_line}\n{rest}"


# The directories of a clean checkout that the job mounts when they exist (configs/, the
# benchmark scripts, the Dynamo wheelhouse).
_CHECKOUT_DIRS = ("configs", "benchmarks", "wheelhouse/dynamo")


def render_launch_plan_yaml(recipe: Path) -> str | None:
    """The ``launch_plan.yaml`` ``srtctl render`` writes for ``recipe``; None for a heterogeneous job.

    The srtctl source directory is an empty stand-in with a clean checkout's directories,
    so files installed in this checkout (``make setup``) do not change the plan, and the
    ``srtctl:`` line reads ``<version>`` so a new commit does not either.
    """
    from srtctl.cli.submit import render_placement
    from srtctl.core.config import load_config
    from srtctl.launch_plan import dump_launch_plan, generate_launch_plan

    with tempfile.TemporaryDirectory(prefix="srt-plan-") as tmp, clean_checkout():
        source = Path(tmp).resolve() / "srt-slurm"
        for name in _CHECKOUT_DIRS:
            (source / name).mkdir(parents=True)
        config = load_config(recipe)
        if render_placement(config)["heterogeneous"]:
            return None
        with _example_environment(recipe, config.post_eval.passthrough_env):
            plan = generate_launch_plan(recipe, srtctl_source=source)
    return dump_launch_plan({**plan, "srtctl": "<version>"})


def expected_snapshots() -> dict[Path, str]:
    """Every snapshot file (srun calls, launch plans, srun calls with the power default) and its text."""
    expected: dict[Path, str] = {}
    for recipe in example_recipes():
        expected[snapshot_path(recipe)] = render_launch_plan(recipe)
        plan = render_launch_plan_yaml(recipe)
        if plan is not None:
            expected[plan_snapshot_path(recipe)] = plan
    for recipe in power_default_recipes():
        expected[default_snapshot_path(recipe)] = render_power_default_launch_plan(recipe)
    return expected


def main(argv: list[str]) -> int:
    """Write (default) or ``--check`` every snapshot."""
    logging.disable(logging.CRITICAL)
    check = "--check" in argv
    expected = expected_snapshots()
    stale = [p for p, text in expected.items() if not p.exists() or p.read_text() != text]
    existing = {*SNAPSHOT_DIR.glob("*.txt"), *PLAN_SNAPSHOT_DIR.glob("*.yaml"), *DEFAULT_SNAPSHOT_DIR.glob("*.txt")}
    orphans = sorted(existing - set(expected))
    if check:
        for p in [*stale, *orphans]:
            print(f"stale snapshot: {p.relative_to(REPO_ROOT)}")
        return 1 if stale or orphans else 0
    for p in stale:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(expected[p])
    for p in orphans:
        p.unlink()
    print(f"{len(stale)} snapshot(s) written, {len(orphans)} removed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
