# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for check_port.py. Run: uv run pytest .agents/skills/trtllm-serve-to-dynamo/scripts"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from check_port import check

SOURCE = {
    "model": {"path": "m", "container": "img"},
    "resources": {"gpu_type": "gb300"},
    "frontend": {
        "type": "trtllm_serve",
        "ctx_router": {"type": "conversation"},
        "gen_router": {"type": "conversation", "late_bind": True},
        "server_config_extra": {"gen_strip_message_history": True},
    },
    "roles": {
        "prefill": {
            "workers": 1,
            "nodes": 1,
            "gpus": 4,
            "env": {"TRTLLM_ENABLE_PDL": "1"},
            "args": {"max_batch_size": 8, "cache_transceiver_config": {"backend": "NIXL"}},
            "extra_args": ["--tool_parser", "deepseek_v3"],
        },
        "decode": {
            "workers": 1,
            "nodes": 1,
            "gpus": 4,
            "env": {"TRTLLM_ENABLE_PDL": "1"},
            "args": {"max_batch_size": 1},
        },
    },
    "benchmark": {"type": "agentperf"},
}

GOOD = {
    "model": {"path": "m", "container": "img"},
    "resources": {"gpu_type": "gb300"},
    "dynamo": {"install": True, "source": {"wheel": "1.7.0.dev20261120"}},
    "engine": {"type": "trtllm"},
    "frontend": {
        "type": "dynamo",
        "args": {
            "router-mode": "kv",
            "no-kv-events": True,
            "router-session-affinity-ttl-secs": "14400",
            "no-router-track-prefill-tokens": True,
        },
    },
    "roles": {
        "prefill": {
            "workers": 1,
            "nodes": 1,
            "gpus": 4,
            "sidecar": True,
            "env": {"TRTLLM_ENABLE_PDL": "1", "DYN_TOOL_CALL_PARSER": "deepseek_v3"},
            "args": {
                "max_batch_size": 8,
                "cache_transceiver_config": {"backend": "NIXL", "max_tokens_in_buffer": 1048576},
            },
        },
        "decode": {
            "workers": 1,
            "nodes": 1,
            "gpus": 4,
            "sidecar": True,
            "env": {"TRTLLM_ENABLE_PDL": "1"},
            "args": {"max_batch_size": 1},
        },
    },
    "benchmark": {"type": "agentperf", "env": {"AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID": "true"}},
}


def findings(dst, src=SOURCE):
    return {(level, chk) for level, chk, _ in check(src, dst, None, None).items}


def messages(dst, src=SOURCE):
    return [m for _, _, m in check(src, dst, None, None).items]


def test_good_port_has_no_errors_and_flags_unported_orchestrator_keys():
    f = findings(GOOD)
    assert not any(level == "ERROR" for level, _ in f)
    msgs = messages(GOOD)
    assert any("late_bind" in m for m in msgs)
    assert any("gen_strip_message_history" in m for m in msgs)


def test_missing_frontend_ttl_is_an_error_in_sidecar_mode():
    dst = copy.deepcopy(GOOD)
    del dst["frontend"]["args"]["router-session-affinity-ttl-secs"]
    dst["roles"]["prefill"]["env"]["DYN_ROUTER_SESSION_AFFINITY_TTL_SECS"] = "14400"
    f = findings(dst)
    assert ("ERROR", "routing") in f
    assert ("WARN", "sidecar-env") in f


def test_python_worker_only_env_flagged_in_sidecar_mode():
    dst = copy.deepcopy(GOOD)
    dst["roles"]["prefill"]["env"]["DYN_ENGINE_CONV_AFFINITY"] = "1"
    assert any("read only by the Python worker" in m for m in messages(dst))


def test_prefill_token_tracking_warning():
    dst = copy.deepcopy(GOOD)
    del dst["frontend"]["args"]["no-router-track-prefill-tokens"]
    assert any("no-router-track-prefill-tokens" in m for m in messages(dst))


def test_parser_mismatch_and_extra_parser():
    dst = copy.deepcopy(GOOD)
    dst["roles"]["prefill"]["env"]["DYN_TOOL_CALL_PARSER"] = "other"
    dst["roles"]["decode"]["env"]["DYN_REASONING_PARSER"] = "deepseek_v3"
    f = findings(dst)
    assert ("ERROR", "parsers") in f
    assert ("WARN", "parsers") in f


def test_engine_arg_drift_and_allowed_changes():
    dst = copy.deepcopy(GOOD)
    dst["roles"]["decode"]["args"]["max_batch_size"] = 4
    msgs = messages(dst)
    assert any("roles.decode.args.max_batch_size" in m for m in msgs)
    assert not any("max_tokens_in_buffer" in m for m in msgs)


def test_topology_and_image_must_match():
    dst = copy.deepcopy(GOOD)
    dst["roles"]["decode"]["workers"] = 2
    dst["model"]["container"] = "other"
    f = findings(dst)
    assert ("ERROR", "topology") in f
    assert ("ERROR", "same-setup") in f


def test_overhead_and_kv_event_hash():
    dst = copy.deepcopy(GOOD)
    dst["engine"]["publish_events_and_metrics"] = True
    dst["roles"]["prefill"]["kv_events"] = True
    msgs = messages(dst)
    assert any("iteration stats" in m for m in msgs)
    assert any("v2_sha256" in m for m in msgs)


def test_version_gates():
    dst = copy.deepcopy(GOOD)
    dst["dynamo"]["source"]["wheel"] = "1.6.0.dev20261010"
    assert ("ERROR", "versions") in findings(dst)
    dst["dynamo"]["source"]["wheel"] = "1.7.0.dev20261028"
    assert any("529" in m for m in messages(dst))
    for r in ("prefill", "decode"):
        dst["roles"][r].pop("sidecar")
    assert any("per-request perf metrics" in m for m in messages(dst))


def test_extra_args_dropped_on_dynamo():
    dst = copy.deepcopy(GOOD)
    dst["roles"]["prefill"]["extra_args"] = ["--tool_parser", "deepseek_v3"]
    assert ("ERROR", "extra-args") in findings(dst)


def test_single_prefill_with_load_balanced_decode_warns_on_ttl():
    src = copy.deepcopy(SOURCE)
    src["frontend"]["gen_router"] = {"type": "load_balancing"}
    assert any("least-loaded without a TTL" in m for m in messages(GOOD, src))


def test_single_prefill_rule_suppresses_conversation_errors():
    src = copy.deepcopy(SOURCE)
    src["frontend"]["gen_router"] = {"type": "load_balancing"}
    dst = copy.deepcopy(GOOD)
    dst["frontend"]["args"] = {"router-mode": "least-loaded"}
    f = findings(dst, src)
    assert ("ERROR", "routing") not in f


def test_mapped_orchestrator_keys_are_info_and_session_table_size_warns():
    src = copy.deepcopy(SOURCE)
    src["roles"]["prefill"]["workers"] = 2
    src["frontend"]["server_config_extra"]["gen_tokids_ctxbytes"] = True
    dst = copy.deepcopy(GOOD)
    dst["roles"]["prefill"]["workers"] = 2
    items = check(src, dst, None, None).items
    assert any(lvl == "INFO" and "gen_tokids_ctxbytes" in m for lvl, _, m in items)
    assert any("Dynamo rejects new sessions" in m for _, _, m in items)
    dst["frontend"]["args"]["router-session-affinity-max-entries"] = "100000"
    assert not any("Dynamo rejects new sessions" in m for m in messages(dst, src))


def test_subagent_affinity_needs_sidecar_auth_key():
    src = copy.deepcopy(SOURCE)
    src["frontend"]["server_config_extra"]["conversation_affinity_header_for_subagents"] = "X-Dynamo-Parent-Session-ID"
    assert ("WARN", "subagents") in findings(GOOD, src)
    dst = copy.deepcopy(GOOD)
    dst["roles"]["prefill"]["env"]["TRTLLM_SUBAGENT_AFFINITY_AUTH_KEY"] = "<KEY>"
    dst["roles"]["prefill"]["args"]["internal_request_auth_key"] = "<KEY>"
    assert ("WARN", "subagents") not in findings(dst, src)


def test_source_without_request_timeout_warns():
    assert ("WARN", "source") in findings(GOOD)
    src = copy.deepcopy(SOURCE)
    src["frontend"]["args"] = {"request_timeout": 7200}
    assert ("WARN", "source") not in findings(GOOD, src)


def test_python_worker_rejects_auth_key_arg():
    dst = copy.deepcopy(GOOD)
    dst["roles"]["prefill"]["args"]["internal_request_auth_key"] = "<KEY>"
    assert ("ERROR", "engine-args") not in findings(dst)
    for r in ("prefill", "decode"):
        dst["roles"][r].pop("sidecar")
    assert ("ERROR", "engine-args") in findings(dst)


def test_sticky_prefill_balanced_decode_needs_decode_policy():
    src = copy.deepcopy(SOURCE)
    src["roles"]["prefill"]["workers"] = 2
    src["frontend"]["gen_router"] = {"type": "load_balancing"}
    dst = copy.deepcopy(GOOD)
    dst["roles"]["prefill"]["workers"] = 2
    assert any("pins decode too" in m for m in messages(dst, src))
    dst["frontend"]["env"] = {"DYN_ROUTER_SESSION_AFFINITY_MODE": "soft"}
    dst["frontend"]["router_policy_config"] = {"worker_selection": {"decode": "least-loaded"}}
    msgs = messages(dst, src)
    assert not any("pins decode too" in m for m in msgs)
    assert any("prefill policy is" in m for m in msgs)
    dst["frontend"]["router_policy_config"]["worker_selection"]["prefill"] = "default"
    msgs = messages(dst, src)
    assert not any("pins decode too" in m or "prefill policy is" in m for m in msgs)


def test_python_worker_split_affinity_moved_to_sidecar():
    dst = copy.deepcopy(GOOD)
    dst["roles"]["prefill"]["env"]["DYN_ROUTER_SESSION_AFFINITY_TTL_SECS"] = "14400"
    dst["roles"]["decode"]["env"]["DYN_ROUTER_MODE"] = "least-loaded"
    assert any("route differently" in m for m in messages(dst))
    dst["frontend"]["env"] = {"DYN_ROUTER_SESSION_AFFINITY_MODE": "soft"}
    dst["frontend"]["router_policy_config"] = {"worker_selection": {"prefill": "default", "decode": "least-loaded"}}
    assert not any("route differently" in m for m in messages(dst))


def test_swapped_role_policies_are_flagged():
    dst = copy.deepcopy(GOOD)
    dst["roles"]["prefill"]["env"]["DYN_ROUTER_SESSION_AFFINITY_TTL_SECS"] = "14400"
    dst["frontend"]["env"] = {"DYN_ROUTER_SESSION_AFFINITY_MODE": "soft"}
    dst["frontend"]["router_policy_config"] = {
        "worker_selection": {
            "prefill": "two-tier",
            "decode": "default",
            "instances": [{"name": "two-tier", "type": "dynamo-two-tier-cost-fn"}],
        }
    }
    msgs = messages(dst)
    assert any("pins decode too" in m for m in msgs)
    assert any("prefill policy is 'dynamo-two-tier-cost-fn'" in m for m in msgs)


def test_split_detected_from_python_worker_source():
    src = copy.deepcopy(GOOD)
    for r in ("prefill", "decode"):
        src["roles"][r].pop("sidecar")
    src["roles"]["prefill"]["env"]["DYN_ROUTER_SESSION_AFFINITY_TTL_SECS"] = "14400"
    src["roles"]["decode"]["env"]["DYN_ROUTER_MODE"] = "least-loaded"
    msgs = messages(GOOD, src)
    assert any("route differently" in m for m in msgs)
    assert not any("expected 'trtllm_serve'" in m for m in msgs)


def test_split_detected_when_python_source_uses_default_frontend_type():
    src = copy.deepcopy(GOOD)
    del src["frontend"]["type"]
    for role in src["roles"].values():
        role.pop("sidecar")
    src["roles"]["prefill"]["env"]["DYN_ROUTER_SESSION_AFFINITY_TTL_SECS"] = "14400"
    msgs = messages(GOOD, src)
    assert any("route differently" in m for m in msgs)
    assert not any("expected 'trtllm_serve'" in m for m in msgs)


def test_split_python_worker_source_requires_ttl_on_sidecar_frontend():
    src = copy.deepcopy(GOOD)
    for role in src["roles"].values():
        role.pop("sidecar")
    src["roles"]["prefill"]["env"]["DYN_ROUTER_SESSION_AFFINITY_TTL_SECS"] = "14400"
    dst = copy.deepcopy(GOOD)
    del dst["frontend"]["args"]["router-session-affinity-ttl-secs"]
    assert ("ERROR", "routing") in findings(dst, src)
    assert any("set a session affinity TTL" in m for m in messages(dst, src))

    dst["environment"] = {"DYN_ROUTER_SESSION_AFFINITY_TTL_SECS": "14400"}
    assert ("ERROR", "routing") not in findings(dst, src)


def test_sensitive_values_are_redacted():
    src = copy.deepcopy(SOURCE)
    src["roles"]["prefill"]["args"]["internal_request_auth_key"] = "SRC-SECRET"
    src["roles"]["prefill"]["env"]["TRTLLM_INTERNAL_REQUEST_AUTH_KEY"] = "SRC-SECRET"
    src["frontend"]["server_config_extra"]["some_auth_key"] = "SRC-SECRET"
    dst = copy.deepcopy(GOOD)
    dst["roles"]["prefill"]["env"]["TRTLLM_INTERNAL_REQUEST_AUTH_KEY"] = "DST-SECRET"
    msgs = messages(dst, src)
    assert any("internal_request_auth_key" in m for m in msgs)
    assert any("TRTLLM_INTERNAL_REQUEST_AUTH_KEY" in m for m in msgs)
    assert not any("SECRET" in m for m in msgs)


def test_agentperf_concurrency_is_compared():
    src = copy.deepcopy(SOURCE)
    src["benchmark"]["concurrency"] = 140
    dst = copy.deepcopy(GOOD)
    dst["benchmark"]["concurrency"] = 7000
    assert any("concurrency differs" in m for m in messages(dst, src))


def test_equivalent_agentperf_concurrency_forms_match():
    src = copy.deepcopy(SOURCE)
    src["benchmark"].update(concurrency=140, concurrencies="8x16")
    dst = copy.deepcopy(GOOD)
    for levels in ([140], "140"):
        dst["benchmark"]["concurrencies"] = levels
        assert ("ERROR", "same-setup") not in findings(dst, src)


def test_sidecar_on_one_role_makes_the_job_sidecar():
    dst = copy.deepcopy(GOOD)
    dst["roles"]["decode"].pop("sidecar")
    assert any("target worker mode: sidecar" in m for m in messages(dst))
