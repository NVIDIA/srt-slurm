# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A few examples' srun launch plans on a cluster, where the power telemetry default applies.

``tests/snapshots/launch/`` renders every example with no srtslurm.yaml, and the power telemetry
default (docs/power-telemetry.md) needs one, so it never shows there. These golden files render a
handful of examples a second time with a cluster config (``power_default_cluster`` in
tests/launch_snapshots.py) and live in ``tests/snapshots/launch-default/``. A failure means the
exporters a default-filled recipe launches changed; if intended, run ``make snapshots`` and commit
the result.
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path

import pytest

from tests.launch_snapshots import (
    DEFAULT_SNAPSHOT_DIR,
    REPO_ROOT,
    default_snapshot_path,
    power_default_recipes,
    render_power_default_launch_plan,
    snapshot_path,
)

RECIPES = power_default_recipes()
ROW_IMAGE = "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.1-4.8.4-distroless"
BUILT_IN_IMAGE = "nvcr.io#nvidia/k8s/dcgm-exporter:3.3.9-3.6.1-ubuntu22.04"
# The stand-in checkout's binary, as the rendered command quotes it.
CPU_EXPORTER = "'<checkout>/bin/cpu-power-exporter'"

# What each example shows, by the srun steps of the legs it launches.
ALL_LEGS = (
    "examples/vllm/dynamo-agg.yaml",
    "examples/sglang/dynamo-disagg.yaml",
    "examples/trtllm/dynamo-sidecar-disagg.yaml",
)
GPU_LEG_DROPPED = "examples/features/file-readiness.yaml"
NO_NVSWITCH = "examples/docker/vllm-agg-1gpu.yaml"


def _relative(recipe: Path) -> str:
    return recipe.relative_to(REPO_ROOT).as_posix()


def _steps(text: str) -> list[str]:
    """The snapshot's srun steps, one block of text each."""
    return re.split(r"\n\n(?=## )", text)


def _steps_with(text: str, needle: str) -> list[str]:
    return [step for step in _steps(text) if needle in step]


def _golden(relative: str) -> str:
    return default_snapshot_path(REPO_ROOT / relative).read_text()


@pytest.mark.parametrize("recipe", RECIPES, ids=_relative)
def test_launch_plan_with_the_power_default_matches_snapshot(recipe: Path):
    golden = default_snapshot_path(recipe)
    actual = render_power_default_launch_plan(recipe)
    assert golden.exists(), f"No launch snapshot for {recipe.name}; run `make snapshots` and commit {golden.name}"
    expected = golden.read_text()
    if actual != expected:
        diff = "".join(
            difflib.unified_diff(
                expected.splitlines(keepends=True), actual.splitlines(keepends=True), "snapshot", "actual", n=2
            )
        )
        pytest.fail(
            f"Launch plan for {_relative(recipe)} with the power telemetry default changed. If intended, run "
            f"`make snapshots` and commit the result.\n{diff[:6000]}"
        )


def test_the_examples_are_the_ones_these_tests_describe():
    assert sorted(map(_relative, RECIPES)) == sorted([*ALL_LEGS, GPU_LEG_DROPPED, NO_NVSWITCH])


@pytest.mark.parametrize("recipe", RECIPES, ids=_relative)
def test_every_example_runs_to_completion(recipe: Path):
    assert "# exit_code: 0" in default_snapshot_path(recipe).read_text().splitlines()[:4]


@pytest.mark.parametrize("relative", ALL_LEGS)
def test_a_default_filled_recipe_launches_the_three_exporters(relative: str):
    text = _golden(relative)
    (gpu,) = _steps_with(text, "--address :9401")
    assert f"container_image: {ROW_IMAGE}" in gpu
    (nvswitch,) = _steps_with(text, "--address :9403")
    assert f"container_image: {ROW_IMAGE}" in nvswitch
    assert "-r localhost:5555" in nvswitch
    (cpu,) = _steps_with(text, CPU_EXPORTER)
    # The binary of the checkout srtslurm.yaml names, not the Python fallback.
    assert f"    {CPU_EXPORTER} --port 9405 --source auto" in cpu.splitlines()
    # The default's GPU exporter replaces the built-in one; nothing starts the 3.3.9 image.
    assert BUILT_IN_IMAGE not in text
    # None of it is in the snapshot of the same recipe without a cluster config.
    plain = snapshot_path(REPO_ROOT / relative).read_text()
    assert ROW_IMAGE not in plain and ":9403" not in plain and "cpu-power-exporter" not in plain


def test_a_recipe_that_cannot_measure_gpu_power_keeps_cpu_and_nvswitch_power():
    text = _golden(GPU_LEG_DROPPED)
    assert _steps_with(text, "--address :9403") and _steps_with(text, f"{CPU_EXPORTER} --port 9405")
    # No power GPU exporter: the only one left is the Tachometer's own, the built-in image.
    assert all(f"container_image: {BUILT_IN_IMAGE}" in step for step in _steps_with(text, "--address :9401"))


def test_a_pcie_only_gpu_type_launches_no_nvswitch_exporter():
    text = _golden(NO_NVSWITCH)
    (gpu,) = _steps_with(text, "--address :9401")
    assert f"container_image: {ROW_IMAGE}" in gpu
    assert _steps_with(text, f"{CPU_EXPORTER} --port 9405")
    assert ":9403" not in text


def test_mounts_are_sorted_by_placeholder_not_by_real_path():
    """The ``launch/`` snapshots sort real paths, so their mount order follows where the checkout
    and TMPDIR live; these sort the placeholders, so one text is right on every machine.
    """
    from tests.launch_snapshots import _normalize_call, _render_call

    def render(model: str, repo: str) -> str:
        call = {"step_name": "worker", "container_mounts": {f"{repo}/scripts": "/s", model: "/model"}, "command": ["x"]}
        replacements = {model: "<model>", repo: "<repo>"}
        return _render_call(_normalize_call(call, replacements))

    one = render("/tmp/run/model", "/home/user/srt-slurm")  # the repo sorts first
    other = render("/aaa/run/model", "/zzz/srt-slurm")  # the model sorts first
    assert one == other
    assert one.index("<model>: /model") < one.index("<repo>/scripts: /s")


def test_the_snapshots_do_not_depend_on_the_temporary_directory(tmp_path, monkeypatch):
    import tempfile

    recipe = REPO_ROOT / ALL_LEGS[0]
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    assert render_power_default_launch_plan(recipe) == default_snapshot_path(recipe).read_text()


def test_no_orphan_snapshots():
    expected = {default_snapshot_path(recipe) for recipe in RECIPES}
    orphans = sorted(p.name for p in DEFAULT_SNAPSHOT_DIR.glob("*.txt") if p not in expected)
    assert not orphans, f"Snapshots without a recipe: {orphans}; run `make snapshots`"
