# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the TRT-LLM to Dynamo migration skill's port checker."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".agents/skills/trtllm-serve-to-dynamo/scripts/check_port.py"
SPEC = importlib.util.spec_from_file_location("check_port", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
CHECK_PORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK_PORT)
check = CHECK_PORT.check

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


def token_weighted_pair():
    src, dst = copy.deepcopy(SOURCE), copy.deepcopy(GOOD)
    src["frontend"]["ctx_router"] = {"type": "load_balancing", "use_tokens": True}
    src["frontend"]["gen_router"] = {"type": "load_balancing"}
    src["roles"]["prefill"]["workers"] = dst["roles"]["prefill"]["workers"] = 2
    dst["frontend"]["args"] = {"router-mode": "kv"}
    for role in dst["roles"].values():
        role.pop("sidecar")
    dst["roles"]["prefill"]["env"].update(DYN_ROUTER_MODE="kv", DYN_ROUTER_LOAD_AWARE="1")
    dst["roles"]["decode"]["env"]["DYN_ROUTER_MODE"] = "least-loaded"
    return src, dst


def test_token_weighted_prefill_keeps_load_tracking_and_request_count_decode():
    src, dst = token_weighted_pair()
    assert ("ERROR", "routing") not in findings(dst, src)
    assert not any("no-router-track-prefill-tokens" in m or "use_tokens=True has no" in m for m in messages(dst, src))


@pytest.mark.parametrize("load_aware", [None, False, "0"])
def test_token_weighted_prefill_requires_effective_load_aware_preset(load_aware):
    src, dst = token_weighted_pair()
    dst["roles"]["prefill"]["env"]["DYN_ROUTER_LOAD_AWARE"] = load_aware
    assert ("ERROR", "routing") in findings(dst, src)
    assert any("needs DYN_ROUTER_LOAD_AWARE=1" in m for m in messages(dst, src))


@pytest.mark.parametrize("worker_mode", ["kv", "least-loaded"])
def test_frontend_preset_does_not_replace_python_worker_advertisement(worker_mode):
    src, dst = token_weighted_pair()
    dst["frontend"]["env"] = {"DYN_ROUTER_LOAD_AWARE": "1"}
    dst["roles"]["prefill"]["env"].pop("DYN_ROUTER_LOAD_AWARE")
    dst["roles"]["prefill"]["env"]["DYN_ROUTER_MODE"] = worker_mode
    assert ("ERROR", "routing") in findings(dst, src)


def test_worker_preset_without_advertised_mode_inherits_decode_routing():
    src, dst = token_weighted_pair()
    dst["roles"]["prefill"]["env"].pop("DYN_ROUTER_MODE")
    assert ("ERROR", "routing") in findings(dst, src)
    dst["frontend"]["env"] = {"DYN_ROUTER_LOAD_AWARE": "1"}
    assert any("prefill:" in m and "target mode is 'least-loaded'" in m for m in messages(dst, src))
    dst["roles"]["decode"]["env"].pop("DYN_ROUTER_MODE")
    assert ("ERROR", "routing") not in findings(dst, src)


def test_token_weighted_sidecar_uses_frontend_preset():
    src, dst = token_weighted_pair()
    for role in dst["roles"].values():
        role["sidecar"] = True
    assert ("ERROR", "routing") in findings(dst, src)
    dst["frontend"]["args"]["load-aware"] = True
    assert ("ERROR", "routing") not in findings(dst, src)
    assert ("WARN", "sidecar-env") in findings(dst, src)


def test_token_weighted_routing_accepts_job_environment_preset():
    src, dst = token_weighted_pair()
    dst["roles"]["prefill"]["env"].pop("DYN_ROUTER_LOAD_AWARE")
    dst["environment"] = {"DYN_ROUTER_LOAD_AWARE": "1"}
    assert ("ERROR", "routing") not in findings(dst, src)


def test_token_weighted_routing_flags_policy_tracking_override():
    src, dst = token_weighted_pair()
    dst["roles"]["prefill"]["env"].pop("DYN_ROUTER_MODE")
    dst["roles"]["decode"]["env"].pop("DYN_ROUTER_MODE")
    dst["frontend"]["env"] = {"DYN_ROUTER_LOAD_AWARE": "1"}
    dst["frontend"]["router_policy_config"] = {"router": {"router_track_prefill_tokens": False}}
    assert ("ERROR", "routing") in findings(dst, src)
    assert any("keep router_track_prefill_tokens enabled" in m for m in messages(dst, src))


def test_frontend_tracking_scalar_does_not_override_worker_advertisement():
    src, dst = token_weighted_pair()
    dst["frontend"]["router_policy_config"] = {"router": {"router_track_prefill_tokens": False}}
    assert ("ERROR", "routing") not in findings(dst, src)
    assert not any("keep router_track_prefill_tokens enabled" in m for m in messages(dst, src))


@pytest.mark.parametrize("selector", [None, "round-robin", "least-loaded"])
def test_mixed_sidecar_routing_needs_request_count_selector(selector):
    src, dst = token_weighted_pair()
    for role in dst["roles"].values():
        role["sidecar"] = True
        role["env"] = {k: v for k, v in role["env"].items() if not k.startswith("DYN_ROUTER_")}
    dst["frontend"]["args"]["load-aware"] = True
    if selector is not None:
        dst["frontend"]["router_policy_config"] = {"worker_selection": {"decode": selector}}
    assert any("decode: source uses request-count load_balancing" in m for m in messages(dst, src)) == (
        selector != "least-loaded"
    )
    assert ("ERROR", "routing") not in findings(dst, src)


def test_mixed_python_routing_needs_request_count_decode():
    src, dst = token_weighted_pair()
    dst["frontend"]["args"]["load-aware"] = True
    assert not any("decode: source uses request-count load_balancing" in m for m in messages(dst, src))
    dst["roles"]["decode"]["env"].pop("DYN_ROUTER_MODE")
    assert any("decode: source uses request-count load_balancing" in m for m in messages(dst, src))


def test_token_weighted_routing_explains_legacy_tracking_flag_precedence():
    src, dst = token_weighted_pair()
    dst["roles"]["prefill"]["env"]["DYN_ROUTER_TRACK_PREFILL_TOKENS"] = "false"
    assert ("ERROR", "routing") not in findings(dst, src)
    assert any("preset overrides legacy flags" in m for m in messages(dst, src))


@pytest.mark.parametrize("tracking", [None, True])
def test_native_prefill_policy_resolves_legacy_tracking_flag(tracking):
    src, dst = token_weighted_pair()
    for role in dst["roles"].values():
        role["sidecar"] = True
    dst["frontend"]["args"]["no-router-track-prefill-tokens"] = True
    policy = {"worker_selection": {"prefill": "default", "decode": "least-loaded"}}
    if tracking is not None:
        policy["router"] = {"router_track_prefill_tokens": tracking}
    dst["frontend"]["router_policy_config"] = policy
    assert (("ERROR", "routing") in findings(dst, src)) == (tracking is None)
    assert any("enable prefill-token tracking on the effective router" in m for m in messages(dst, src)) == (
        tracking is None
    )


@pytest.mark.parametrize("named", [False, True])
def test_load_aware_prefill_rejects_explicit_overlap_credit(named):
    src, dst = token_weighted_pair()
    policy = {"type": "dynamo-default-cost-fn", "parameters": {"overlap_score_credit": 1}}
    selections = {"prefill": policy}
    if named:
        selections = {"prefill": "custom-prefill", "instances": [{"name": "custom-prefill", **policy}]}
    dst["frontend"]["router_policy_config"] = {"worker_selection": selections}
    assert ("ERROR", "routing") in findings(dst, src)
    assert any("overlap_score_credit=1" in m for m in messages(dst, src))
    dst["frontend"]["args"]["router-prefill-policy"] = "default"
    assert ("ERROR", "routing") not in findings(dst, src)


def test_load_aware_prefill_warns_when_policy_overrides_preset():
    src, dst = token_weighted_pair()
    for role in dst["roles"].values():
        role["sidecar"] = True
    dst["frontend"]["args"]["load-aware"] = True
    dst["frontend"]["router_policy_config"] = {
        "worker_selection": {"prefill": "dynamo-two-tier-cost-fn", "decode": "least-loaded"},
        "router": {"use_kv_events": True, "router_assume_kv_reuse": True},
    }
    msgs = messages(dst, src)
    assert any("overrides the load-aware selector" in m for m in msgs)
    assert any("enables use_kv_events, overriding" in m for m in msgs)
    assert any("enables router_assume_kv_reuse, overriding" in m for m in msgs)


def test_load_aware_prefill_warns_about_external_policy():
    src, dst = token_weighted_pair()
    dst["frontend"]["router_policy_config"] = "/configs/policy.yaml"
    assert any(
        "verify load-only selection and token tracking in the external router policy" in m for m in messages(dst, src)
    )


def test_token_weighted_routing_flags_request_count_policy_override():
    src, dst = token_weighted_pair()
    dst["frontend"]["router_policy_config"] = {"worker_selection": {"prefill": "least-loaded"}}
    assert ("ERROR", "routing") in findings(dst, src)


def test_sidecar_selector_override_precedence():
    src, dst = token_weighted_pair()
    for role in dst["roles"].values():
        role["sidecar"] = True
    dst["frontend"]["args"]["load-aware"] = True
    dst["frontend"]["router_policy_config"] = {"worker_selection": {"prefill": "default", "decode": "least-loaded"}}
    dst["frontend"]["env"] = {"DYN_ROUTER_WORKER_SELECTION_POLICY": "round-robin"}
    assert any("prefill: router policy 'round-robin' overrides" in m for m in messages(dst, src))
    dst["frontend"]["env"]["DYN_ROUTER_PREFILL_POLICY"] = "random"
    assert any("prefill: router policy 'random' overrides" in m for m in messages(dst, src))
    dst["frontend"]["args"]["router-prefill-policy"] = "default"
    assert ("ERROR", "routing") not in findings(dst, src)


def test_explicit_load_policy_requires_review_without_legacy_preset():
    src, dst = token_weighted_pair()
    dst["roles"]["prefill"]["env"].pop("DYN_ROUTER_LOAD_AWARE")
    dst["frontend"]["router_policy_config"] = {"worker_selection": {"prefill": "default"}}
    assert ("ERROR", "routing") not in findings(dst, src)
    assert any("verify an equivalent load-only policy" in m for m in messages(dst, src))


@pytest.mark.parametrize("ttl", [None, 0, "0", "14400"])
def test_token_weighted_prefill_warns_only_for_enabled_affinity(ttl):
    src, dst = token_weighted_pair()
    dst["roles"]["prefill"]["env"]["DYN_ROUTER_SESSION_AFFINITY_TTL_SECS"] = ttl
    assert any("TTL can bypass load-aware" in m for m in messages(dst, src)) == (ttl == "14400")


def test_single_token_weighted_prefill_does_not_recommend_least_loaded():
    src, dst = token_weighted_pair()
    src["roles"]["prefill"]["workers"] = dst["roles"]["prefill"]["workers"] = 1
    dst["frontend"]["args"]["router-session-affinity-ttl-secs"] = "14400"
    assert not any("least-loaded without a TTL" in m for m in messages(dst, src))


def test_request_count_balancing_does_not_require_load_aware():
    src, dst = token_weighted_pair()
    src["frontend"]["ctx_router"]["use_tokens"] = False
    dst["roles"]["prefill"]["env"] = {"DYN_ROUTER_MODE": "least-loaded"}
    assert ("ERROR", "routing") not in findings(dst, src)


@pytest.mark.parametrize("block", ["ctx_router", "gen_router"])
def test_use_tokens_without_a_mapping_is_reported(block):
    src, dst = token_weighted_pair()
    src["frontend"][block] = {"type": "kv_cache_aware", "use_tokens": True}
    assert any(f"frontend.{block}.use_tokens=True has no Dynamo equivalent" in m for m in messages(dst, src))


def test_token_weighted_generation_has_no_verified_equivalent():
    src, dst = token_weighted_pair()
    src["frontend"]["gen_router"]["use_tokens"] = True
    assert ("ERROR", "routing") in findings(dst, src)
    dst["roles"]["decode"]["env"].update(DYN_ROUTER_MODE="kv", DYN_ROUTER_LOAD_AWARE="1")
    assert ("ERROR", "routing") in findings(dst, src)
    assert any(
        "decode: source load_balancing with use_tokens: true has no verified Dynamo equivalent" in m
        for m in messages(dst, src)
    )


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
