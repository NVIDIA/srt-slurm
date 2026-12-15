# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``roles.<role>.kv_events`` for TensorRT-LLM Dynamo sidecars, without Slurm or GPUs."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml
from marshmallow import ValidationError

from srtctl.backends import TRTLLMBackend
from srtctl.core.config import resolve_config_with_defaults
from srtctl.core.schema import SrtConfig
from srtctl.core.topology import NodePortAllocator
from srtctl.frontends.dynamo import dynamo_sidecar_health_entries
from srtctl.mock import MockOptions, run_mock_sweep
from srtctl.ports import KV_EVENTS_PORTS

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "trtllm"


def _agg_recipe() -> dict[str, Any]:
    recipe = yaml.safe_load((EXAMPLES / "dynamo-agg.yaml").read_text())
    recipe["model"].update(path="hf:Qwen/Qwen3-0.6B", container="trtllm.sqsh")
    return recipe


def _load(recipe: dict[str, Any]) -> SrtConfig:
    return SrtConfig.Schema().load(resolve_config_with_defaults(recipe, None))


def _sweep(
    recipe: dict[str, Any], tmp_path: Path, nodelist: tuple[str, ...] = ("node-01",)
) -> tuple[list[dict[str, Any]], Path]:
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe))
    launches: list[dict[str, Any]] = []
    exit_code = run_mock_sweep(
        config_path=path,
        output_dir=tmp_path / "outputs" / "4401",
        job_id="4401",
        options=MockOptions(child_duration_s=0.05, phase_pause_s=0.01, nodelist=nodelist, on_srun=launches.append),
    )
    assert exit_code == 0
    return launches, tmp_path / "outputs"


def test_colocated_trtllm_sidecars_write_distinct_kv_event_configs(tmp_path: Path) -> None:
    launches, outputs = _sweep(_agg_recipe(), tmp_path)
    workers = [launch for launch in launches if launch.get("step_name", "").startswith("agg_")]
    assert len(workers) == 2

    endpoints: list[str] = []
    for idx, worker in enumerate(workers):
        expected_cfg = f"/logs/trtllm_config_agg_w{idx}.yaml"
        assert expected_cfg in " ".join(worker["command"])
        (written_path,) = outputs.rglob(f"trtllm_config_agg_w{idx}.yaml")
        engine_cfg = yaml.safe_load(written_path.read_text())
        kv_cache = engine_cfg["kv_cache_config"]
        assert kv_cache["use_kv_cache_manager_v2"] is True
        assert kv_cache["enable_block_reuse"] is True
        kv_events = kv_cache["kv_events_config"]
        assert kv_events["enable_kv_cache_events"] is True
        assert kv_events["publisher"] == "zmq"
        assert kv_events["endpoint"] == f"tcp://127.0.0.1:{KV_EVENTS_PORTS.base + idx}"
        endpoints.append(kv_events["endpoint"])

    assert len(set(endpoints)) == 2


def test_kv_events_dict_overrides_merge_over_defaults(tmp_path: Path) -> None:
    recipe = _agg_recipe()
    recipe["roles"]["agg"]["workers"] = 1
    recipe["roles"]["agg"]["kv_events"] = {"topic": "trtllm-kv", "buffer_steps": 2048}

    _, outputs = _sweep(recipe, tmp_path)
    (written_path,) = outputs.rglob("trtllm_config_agg_w0.yaml")
    kv_events = yaml.safe_load(written_path.read_text())["kv_cache_config"]["kv_events_config"]
    assert kv_events == {
        "enable_kv_cache_events": True,
        "publisher": "zmq",
        "topic": "trtllm-kv",
        "buffer_steps": 2048,
        "endpoint": f"tcp://127.0.0.1:{KV_EVENTS_PORTS.base}",
    }


def test_attention_dp_workers_reserve_disjoint_kv_events_port_blocks() -> None:
    recipe = _agg_recipe()
    recipe["roles"]["agg"]["gpus"] = 4
    recipe["roles"]["agg"]["args"]["tensor_parallel_size"] = 4
    recipe["roles"]["agg"]["args"]["enable_attention_dp"] = True
    config = _load(recipe)

    backend = config.backend
    assert isinstance(backend, TRTLLMBackend)
    endpoints = backend.allocate_endpoints(0, 0, 2, 0, 0, 4, 8, ("node-01",))
    processes = backend.endpoints_to_processes(endpoints, port_allocator=NodePortAllocator(), dynamo_sidecar=True)
    assert len(processes) == 2
    assert backend.num_kv_events_publishers("agg") == 4

    bound: Counter[int] = Counter()
    for process in processes:
        assert process.kv_events_port is not None
        for rank in range(4):
            bound[process.kv_events_port + rank] += 1
    assert all(count == 1 for count in bound.values())
    assert processes[1].kv_events_port == processes[0].kv_events_port + 4


@pytest.mark.parametrize(
    ("attention_dp", "kv_events", "expected_guard"),
    [
        pytest.param(True, True, "SLURM_LOCALID", id="attention-dp-zmq"),
        pytest.param(True, {"publisher": None}, "SLURM_LOCALID", id="attention-dp-default-publisher"),
        pytest.param(True, {"enable_kv_cache_events": "true"}, "SLURM_LOCALID", id="attention-dp-events-quoted-true"),
        pytest.param(True, {"enable_kv_cache_events": False}, "SLURM_PROCID", id="attention-dp-events-disabled"),
        pytest.param(True, {"enable_kv_cache_events": "false"}, "SLURM_PROCID", id="attention-dp-events-quoted-false"),
        pytest.param(True, {"publisher": "null"}, "SLURM_PROCID", id="attention-dp-null-publisher"),
        pytest.param(False, True, "SLURM_PROCID", id="tp-only-zmq"),
    ],
)
def test_multinode_kv_events_selects_sidecar_rank_guard(
    tmp_path: Path, attention_dp: bool, kv_events: Any, expected_guard: str
) -> None:
    recipe = _agg_recipe()
    recipe["roles"]["agg"].update(nodes=2, workers=1, gpus=16, kv_events=kv_events)
    recipe["roles"]["agg"]["args"].update(tensor_parallel_size=16, enable_attention_dp=attention_dp)

    launches, _ = _sweep(recipe, tmp_path, nodelist=("node-01", "node-02"))
    (worker,) = [launch for launch in launches if launch.get("step_name", "").startswith("agg_")]
    command = " ".join(worker["command"])
    assert f'if [[ "${{{expected_guard}:-0}}" != "0" ]]' in command

    config = _load(recipe)
    backend = config.backend
    assert isinstance(backend, TRTLLMBackend)
    endpoints = backend.allocate_endpoints(0, 0, 1, 0, 0, 16, 8, ("node-01", "node-02"))
    processes = backend.endpoints_to_processes(endpoints, port_allocator=NodePortAllocator(), dynamo_sidecar=True)
    # Follower sidecars relay local KV events without registering an extra generate endpoint.
    assert dynamo_sidecar_health_entries(config, processes) == (0, 1)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r["roles"]["agg"].pop("sidecar"), "requires Dynamo sidecar mode"),
        (
            lambda r: r["roles"]["agg"].update(kv_events={"endpoint": "tcp://127.0.0.1:5557"}),
            "sets endpoint, which srtctl allocates",
        ),
        (
            lambda r: r["roles"]["agg"]["args"]["kv_cache_config"].update(
                kv_events_config={"enable_kv_cache_events": True}
            ),
            "cannot be combined with roles.agg.args.kv_cache_config.kv_events_config",
        ),
        (
            lambda r: r["roles"]["agg"]["args"]["kv_cache_config"].update(use_kv_cache_manager_v2=False),
            "requires KV cache manager V2",
        ),
        (
            lambda r: r["roles"]["agg"]["args"]["kv_cache_config"].update(enable_block_reuse=False),
            "requires block reuse",
        ),
        (
            lambda r: (
                r["roles"]["agg"].pop("kv_events", None),
                r["roles"]["agg"]["env"].update(DYN_TRTLLM_PUBLISH_KV_EVENTS="true"),
            ),
            "DYN_TRTLLM_PUBLISH_KV_EVENTS is only read by the Python dynamo.trtllm worker",
        ),
        (
            lambda r: (
                r["roles"]["agg"].pop("kv_events", None),
                r.setdefault("environment", {}).update(DYN_TRTLLM_PUBLISH_KV_EVENTS="1"),
            ),
            "DYN_TRTLLM_PUBLISH_KV_EVENTS is only read by the Python dynamo.trtllm worker",
        ),
    ],
)
def test_invalid_trtllm_kv_events_recipes_fail_at_load(mutate, message: str) -> None:
    recipe = _agg_recipe()
    mutate(recipe)
    with pytest.raises(ValidationError, match=message):
        _load(recipe)
