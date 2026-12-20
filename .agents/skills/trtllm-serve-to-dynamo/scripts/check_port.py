#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static checks for a trtllm-serve -> Dynamo recipe port.

Compares a resolved trtllm-serve recipe (``frontend.type: trtllm_serve``) with
the Dynamo recipe ported from it, and flags the known causes of a
trtllm-serve vs Dynamo performance gap. It catches known gap classes only; a
matched run at one point is still required (see SKILL.md).

Usage:
  python3 check_port.py SOURCE.yaml TARGET.yaml \
      [--trtllm-src DIR] [--dynamo-src DIR]

Both files must be single resolved recipes (use ``srtctl resolve-override
--stdout`` for override files). With --trtllm-src / --dynamo-src, every
TRTLLM_* / TLLM_* / DYN_* variable on the worker roles is looked up in that
source tree to find who reads it. Exit status is 1 when any ERROR is found.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROLES = ("prefill", "decode", "agg")

# Engine-arg keys the skill allows the port to add or change.
ALLOWED_ARG_CHANGES = (
    "cache_transceiver_config.max_tokens_in_buffer",
    "cache_transceiver_config.transceiver_runtime",
    "cache_transceiver_config.kv_transfer_timeout_ms",
    "return_perf_metrics",
    "enable_iter_perf_stats",
    "kv_cache_config.kv_cache_event_hash_algo",
    "kv_cache_config.event_buffer_max_size",
    "attention_dp_config.",
)

# trtllm-serve orchestrator keys checked elsewhere in this script.
CHECKED_ORCH_KEYS = {
    "ctx_router.type",
    "gen_router.type",
    "ctx_router.max_sessions",
    "gen_router.max_sessions",
}

# Orchestrator keys whose Dynamo replacement is known; reported as INFO.
MAPPED_ORCH_NOTES = {
    "server_config_extra.gen_strip_message_history": "Dynamo sends token IDs, not message history, to decode; nothing to set",
    "server_config_extra.gen_tokids_ctxbytes": "replaced by top-level environment DYN_TOKEN_IDS_AS_BYTES=1",
    "server_config_extra.conversation_affinity_header_for_subagents": "the Dynamo frontend reads X-Dynamo-Parent-Session-ID; see the subagent check",
    "server_config_extra.subagent_affinity_scope": "Dynamo binds a child's prefill to its parent; see the subagent check",
    "server_config_extra.internal_request_auth_key": "orchestrator-to-worker auth only; keep the engine key, never copy its value",
}

# Dynamo default for router-session-affinity-max-entries; trtllm-serve's ConversationRouter defaults to 100000.
DYN_SESSION_MAX_ENTRIES = 65536
TRTLLM_MAX_SESSIONS = 100000

# Read by the Python dynamo.trtllm worker only; the TRT-LLM sidecar ignores them.
PY_WORKER_ONLY_ENV = (
    "DYN_ENGINE_CONV_AFFINITY",
    "DYN_ENGINE_CONV_AFFINITY_DP_RANK_SOURCE",
    "DYN_TRTLLM_ENABLE_ATTENTION_DP",
    "DYN_TRTLLM_PUBLISH_KV_EVENTS",
)

PARSER_FLAGS = {
    "--tool_parser": "DYN_TOOL_CALL_PARSER",
    "--reasoning_parser": "DYN_REASONING_PARSER",
    "--chat_template": "DYN_CUSTOM_JINJA_TEMPLATE",
}

SESSION_HEADER_ENV = "AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID"
# Keys whose values are secrets: the report says only whether they changed.
SENSITIVE = re.compile(r"auth_key|secret|password|passwd|api_key|access_key|(^|_)token$", re.IGNORECASE)
# Policies that keep a soft session binding (exclusive affinity) and ones that pick by load and ignore it.
STICKY_POLICIES = {"default", "dynamo-default-cost-fn", "kvcr"}
LOAD_POLICIES = {"least-loaded", "dynamo-two-tier-cost-fn", "round-robin", "random"}


class Report:
    def __init__(self) -> None:
        self.items: list[tuple[str, str, str]] = []

    def add(self, level: str, check: str, msg: str) -> None:
        self.items.append((level, check, msg))

    def print(self) -> int:
        order = {"ERROR": 0, "WARN": 1, "INFO": 2}
        for level, check, msg in sorted(self.items, key=lambda i: order[i[0]]):
            print(f"{level:5} [{check}] {msg}")
        n = {k: sum(1 for i in self.items if i[0] == k) for k in order}
        print(f"\n{n['ERROR']} error(s), {n['WARN']} warning(s), {n['INFO']} note(s)")
        return 1 if n["ERROR"] else 0


def flat(d: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(d, dict) and d:
        out: dict[str, Any] = {}
        for k, v in d.items():
            out.update(flat(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {prefix: d}


def get(d: Any, path: str, default: Any = None) -> Any:
    for part in path.split("."):
        if not isinstance(d, dict) or part not in d:
            return default
        d = d[part]
    return d


def roles(recipe: dict) -> dict[str, dict]:
    return {r: v for r, v in (recipe.get("roles") or {}).items() if r in ROLES and isinstance(v, dict)}


def role_env(recipe: dict, role: str) -> dict[str, Any]:
    env = dict(recipe.get("environment") or {})
    env.update(get(recipe, f"roles.{role}.env") or {})
    return {k: v for k, v in env.items() if v is not None}


def is_sidecar(recipe: dict) -> bool:
    # srtctl makes sidecar mode job-wide: any role opting in (and none opting out) turns it on.
    if get(recipe, "dynamo.sidecar") is True:
        return True
    flags = {v.get("sidecar") for v in roles(recipe).values() if v.get("sidecar") is not None}
    return flags == {True}


def shown(key: str, value: Any) -> str:
    return "<redacted>" if SENSITIVE.search(key.rsplit(".", 1)[-1]) else repr(value)


def drift(key: str, a: Any, b: Any) -> str:
    if SENSITIVE.search(key.rsplit(".", 1)[-1]):
        return "changed (values redacted)"
    return f"{a!r} -> {b!r}"


def effective_concurrency(recipe: dict) -> Any:
    # AgentPerf passes benchmark.concurrency when set, else benchmark.concurrencies.
    c = get(recipe, "benchmark.concurrency")
    levels = get(recipe, "benchmark.concurrencies")
    if get(recipe, "benchmark.type") != "agentperf":
        return c if c is not None else levels
    if c is not None:
        return [c]
    if isinstance(levels, str):
        try:
            return [int(level) for level in levels.split("x")]
        except ValueError:
            return levels
    return levels


def split_role_routing(recipe: dict) -> bool:
    p, d = role_env(recipe, "prefill"), role_env(recipe, "decode")
    ttl = "DYN_ROUTER_SESSION_AFFINITY_TTL_SECS"
    load_decode = str(d.get("DYN_ROUTER_MODE", "")).lower() in LOAD_POLICIES
    return ttl in p and (ttl not in d or load_decode)


def policy_selection(ws: dict, role: str) -> str | dict | None:
    sel = ws.get(role)
    if sel is None or isinstance(sel, dict):
        return sel
    for inst in ws.get("instances") or []:
        if isinstance(inst, dict) and inst.get("name") == sel:
            return inst
    return str(sel)


def policy_type(ws: dict, role: str) -> str | None:
    selection = policy_selection(ws, role)
    return str(selection.get("type")) if isinstance(selection, dict) else selection


def truthy(v: Any) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def parser_flags(extra_args: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    args = [str(a) for a in (extra_args or [])]
    for i, a in enumerate(args):
        flag, _, val = a.partition("=")
        if flag in PARSER_FLAGS:
            out[PARSER_FLAGS[flag]] = val or (args[i + 1] if i + 1 < len(args) else "")
    return out


def wheel_date(recipe: dict) -> str | None:
    wheel = str(get(recipe, "dynamo.source.wheel") or "")
    m = re.search(r"dev(\d{8})", wheel)
    return m.group(1) if m else None


def readers(var: str, tree: Path) -> list[str]:
    try:
        res = subprocess.run(
            ["grep", "-rlw", "--include=*.py", "--include=*.rs", "--include=*.cpp", "--include=*.h", var, str(tree)],
            capture_output=True,
            check=False,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [str(Path(p).relative_to(tree)) for p in res.stdout.split() if "/test" not in p and "/tests/" not in p]


def check(src: dict, dst: dict, trtllm_src: Path | None, dynamo_src: Path | None) -> Report:
    rep = Report()
    sidecar = is_sidecar(dst)
    mode = "sidecar" if sidecar else "python-worker"
    rep.add("INFO", "mode", f"target worker mode: {mode}")

    source_frontend = get(src, "frontend.type", "dynamo")
    python_source = source_frontend == "dynamo" and not is_sidecar(src)
    if python_source:
        rep.add("INFO", "input", "source is a Python-worker Dynamo recipe; checking a move to the target's worker mode")
    elif source_frontend != "trtllm_serve":
        rep.add("WARN", "input", f"source frontend.type is {source_frontend!r}, expected 'trtllm_serve'")
    if get(dst, "frontend.type", "dynamo") != "dynamo":
        rep.add("ERROR", "input", f"target frontend.type is {get(dst, 'frontend.type')!r}, expected 'dynamo'")

    # A/B confounds: the parity run must differ only in the serving stack.
    for path in ("model.container", "model.path", "resources.gpu_type", "benchmark.type"):
        if get(src, path) != get(dst, path):
            rep.add("ERROR", "same-setup", f"{path} differs: {get(src, path)!r} -> {get(dst, path)!r}")
    source_concurrency, target_concurrency = effective_concurrency(src), effective_concurrency(dst)
    if source_concurrency != target_concurrency:
        rep.add(
            "ERROR",
            "same-setup",
            f"benchmark concurrency differs: {source_concurrency!r} -> {target_concurrency!r}",
        )
    for path in ("host_setup", "slurm.constraint"):
        if get(src, path) != get(dst, path):
            rep.add("WARN", "same-setup", f"{path} differs; it confounds a parity A/B")

    for path in ("model.stage_dir", "container_mounts"):
        if get(src, path) != get(dst, path):
            rep.add("WARN", "same-setup", f"{path} differs; check the target reads the same files")
    for role in roles(src):
        if get(src, f"roles.{role}.gpu_indices") != get(dst, f"roles.{role}.gpu_indices"):
            rep.add(
                "WARN",
                "same-setup",
                f"roles.{role}.gpu_indices differs; GPU placement changes NUMA and NVLink locality",
            )

    # Topology.
    for role in set(roles(src)) | set(roles(dst)):
        for key in ("workers", "nodes", "gpus"):
            a, b = get(src, f"roles.{role}.{key}"), get(dst, f"roles.{role}.{key}")
            if a != b:
                rep.add("ERROR", "topology", f"roles.{role}.{key}: {a!r} -> {b!r}")

    # Engine args drift.
    for role in roles(src):
        a, b = flat(get(src, f"roles.{role}.args") or {}), flat(get(dst, f"roles.{role}.args") or {})
        for k in sorted(set(a) | set(b)):
            if a.get(k, "<unset>") == b.get(k, "<unset>") or k.startswith(ALLOWED_ARG_CHANGES):
                continue
            rep.add(
                "WARN", "engine-args", f"roles.{role}.args.{k}: {drift(k, a.get(k, '<unset>'), b.get(k, '<unset>'))}"
            )

    # Worker env drift (engine variables must carry over).
    for role in roles(src):
        ea, eb = role_env(src, role), role_env(dst, role)
        for k in sorted(ea):
            if k not in eb:
                rep.add("WARN", "env", f"roles.{role}: {k}={shown(k, ea[k])} from the source is missing in the target")
            elif str(ea[k]) != str(eb[k]):
                rep.add("WARN", "env", f"roles.{role}: {k} {drift(k, ea[k], eb[k])}")

    # Orchestrator settings with no Dynamo equivalent.
    for block in ("ctx_router", "gen_router", "server_config_extra"):
        options = get(src, f"frontend.{block}") or {}
        for k, v in flat(options).items():
            if not k or f"{block}.{k}" in CHECKED_ORCH_KEYS:
                continue
            if (
                block != "server_config_extra"
                and k == "use_tokens"
                and str(options.get("type")).lower() == "load_balancing"
            ):
                continue
            if f"{block}.{k}" in MAPPED_ORCH_NOTES:
                rep.add("INFO", "orchestrator", f"frontend.{block}.{k}: {MAPPED_ORCH_NOTES[f'{block}.{k}']}")
                continue
            rep.add(
                "WARN",
                "orchestrator",
                f"frontend.{block}.{k}={shown(k, v)} has no Dynamo equivalent; state what replaces it",
            )
    if source_frontend == "trtllm_serve" and not (get(src, "frontend.args") or {}).get("request_timeout"):
        rep.add(
            "WARN",
            "source",
            "source frontend.args has no request_timeout; trtllm-serve's orchestrator cancels requests after 180 s, so a long-context baseline fails; copy the harness value or set it to the client's timeout",
        )
    for k, v in (get(src, "frontend.args") or {}).items():
        if v is not None:
            rep.add("INFO", "orchestrator", f"frontend.args.{k}={shown(k, v)} was a trtllm-serve orchestrator option")

    # Routing translation.
    fargs = get(dst, "frontend.args") or {}
    fenv = {**(dst.get("environment") or {}), **(get(dst, "frontend.env") or {})}
    router_mode = fargs.get("router-mode") or fenv.get("DYN_ROUTER_MODE") or "round-robin"
    types = {str(get(src, f"frontend.{b}.type") or "round_robin").lower() for b in ("ctx_router", "gen_router")}
    load_balancing_roles = {
        role: truthy(get(src, f"frontend.{block}.use_tokens"))
        for role, block in (("prefill", "ctx_router"), ("decode", "gen_router"))
        if str(get(src, f"frontend.{block}.type") or "").lower() == "load_balancing"
    }
    token_weighted_roles = {role for role, use_tokens in load_balancing_roles.items() if use_tokens}
    frontend_args = {k: v for k, v in fargs.items() if v is not False and v is not None}
    frontend_policy = (
        get(dst, "frontend.router_policy_config")
        or frontend_args.get("router-policy-config")
        or fenv.get("DYN_ROUTER_POLICY_CONFIG")
    )
    selections = (frontend_policy.get("worker_selection") or {}) if isinstance(frontend_policy, dict) else {}
    advertisements = {
        role: env
        for role in ("prefill", "decode")
        if not sidecar and (env := role_env(dst, role)).get("DYN_ROUTER_MODE") is not None
    }
    for role in sorted(load_balancing_roles if token_weighted_roles else ()):
        if role == "decode" and role in token_weighted_roles:
            rep.add(
                "ERROR",
                "routing",
                "decode: source load_balancing with use_tokens: true has no verified Dynamo equivalent; "
                "disaggregated decode disables prompt-token accounting even with load-aware enabled",
            )
            continue
        # A prefill worker without an advertisement inherits the decode router.
        worker_env = advertisements.get(role, advertisements.get("decode"))
        args, env = ({}, worker_env) if worker_env is not None else (frontend_args, fenv)
        load_aware = truthy(args.get("load-aware", env.get("DYN_ROUTER_LOAD_AWARE")))
        target_mode = str(args.get("router-mode") or env.get("DYN_ROUTER_MODE") or "round-robin").lower()
        if worker_env is None and load_aware:
            target_mode = "kv"
        override = next(
            (
                name.strip()
                for name in (
                    frontend_args.get(f"router-{role}-policy", fenv.get(f"DYN_ROUTER_{role.upper()}_POLICY")),
                    fenv.get("DYN_ROUTER_WORKER_SELECTION_POLICY"),
                )
                if isinstance(name, str) and name.strip()
            ),
            None,
        )
        effective_selections = {**selections, role: override} if override else selections
        selection = policy_type(effective_selections, role)
        if role not in token_weighted_roles:
            if target_mode != "least-loaded" and (target_mode != "kv" or selection != "least-loaded"):
                rep.add(
                    "WARN",
                    "routing",
                    f"{role}: source uses request-count load_balancing; use least-loaded for this role (got router-mode {target_mode!r}, selector {selection!r})",
                )
            continue
        if target_mode != "kv":
            rep.add(
                "ERROR",
                "routing",
                f"{role}: source load_balancing with use_tokens: true needs router-mode kv with load-aware selection; target mode is {target_mode!r}",
            )
        if not load_aware:
            rep.add(
                "WARN" if frontend_policy or env.get("DYN_ROUTER_POLICY_CONFIG") or override else "ERROR",
                "routing",
                f"{role}: source load_balancing with use_tokens: true needs DYN_ROUTER_LOAD_AWARE=1 (or --load-aware) on the effective router; verify an equivalent load-only policy when using router_policy_config",
            )
        if selection in {"least-loaded", "round-robin", "random"}:
            rep.add(
                "ERROR",
                "routing",
                f"{role}: router policy {selection!r} overrides token-weighted load-aware selection with request-count or non-load routing",
            )
        elif selection not in {None, "default"}:
            entry = policy_selection(effective_selections, role)
            overlap = get(entry, "parameters.overlap_score_credit")
            if selection == "dynamo-default-cost-fn" and isinstance(overlap, int | float) and overlap > 0:
                rep.add(
                    "ERROR",
                    "routing",
                    f"{role}: router policy {selection!r} enables cache-based selection with overlap_score_credit={overlap}; "
                    "token-weighted load_balancing needs load-only selection",
                )
            elif load_aware:
                rep.add(
                    "WARN",
                    "routing",
                    f"{role}: router policy {selection!r} overrides the load-aware selector; verify an equivalent load-only policy",
                )
        # Frontend selectors overlay worker advertisements, but scalar settings
        # belong to the effective router's own policy.
        scalar_policy = env.get("DYN_ROUTER_POLICY_CONFIG") if worker_env is not None else frontend_policy
        if load_aware:
            if isinstance(frontend_policy, str) or isinstance(scalar_policy, str):
                rep.add(
                    "WARN",
                    "routing",
                    f"{role}: verify load-only selection and token tracking in the external router policy",
                )
            for key in ("use_kv_events", "router_assume_kv_reuse"):
                if truthy(get(scalar_policy, f"router.{key}")):
                    rep.add(
                        "WARN",
                        "routing",
                        f"{role}: router_policy_config enables {key}, overriding the load-aware preset; verify load-only routing",
                    )
        tracking = get(scalar_policy, "router.router_track_prefill_tokens")
        disabled_tracking = truthy(args.get("no-router-track-prefill-tokens")) or not truthy(
            args.get("router-track-prefill-tokens", env.get("DYN_ROUTER_TRACK_PREFILL_TOKENS", True))
        )
        if tracking is not None and not truthy(tracking):
            rep.add(
                "ERROR",
                "routing",
                f"{role}: source uses token-weighted load_balancing; keep router_track_prefill_tokens enabled in router_policy_config",
            )
        elif tracking is None and not load_aware and disabled_tracking:
            rep.add(
                "ERROR",
                "routing",
                f"{role}: source uses token-weighted load_balancing; enable prefill-token tracking on the effective router",
            )
        elif load_aware and disabled_tracking:
            rep.add(
                "WARN",
                "routing",
                f"{role}: token-weighted routing needs prefill-token tracking; remove the contradictory disable-tracking flag (the pinned load-aware preset overrides legacy flags; explicit policy YAML can override the preset)",
            )
        ttl = args.get("router-session-affinity-ttl-secs", env.get("DYN_ROUTER_SESSION_AFFINITY_TTL_SECS"))
        if ttl is not None and str(ttl).strip().lower() not in ("", "0", "0.0", "none", "false"):
            rep.add(
                "WARN",
                "routing",
                f"{role}: source uses token-weighted load_balancing; a session-affinity TTL can bypass load-aware selection, so do not add stickiness unless the source requires it",
            )
    one_ctx = get(src, "roles.prefill.workers") == 1
    gen_type = str(get(src, "frontend.gen_router.type") or "round_robin").lower()
    has_ttl = fargs.get("router-session-affinity-ttl-secs") or fenv.get("DYN_ROUTER_SESSION_AFFINITY_TTL_SECS")
    # One prefill worker and a non-sticky decode router: affinity has nothing to keep sticky.
    single_prefill_rule = one_ctx and gen_type != "conversation" and not token_weighted_roles
    if single_prefill_rule and "conversation" in types:
        rep.add(
            "INFO",
            "routing",
            "source has one prefill worker and a non-conversation generation router; the conversation router has no Dynamo counterpart to keep, use least-loaded without a TTL",
        )
    if "conversation" in types and not single_prefill_rule:
        if router_mode != "kv":
            rep.add(
                "ERROR",
                "routing",
                f"source uses the conversation router; target router-mode is {router_mode!r}, expected 'kv'",
            )
        ttl = fargs.get("router-session-affinity-ttl-secs") or fenv.get("DYN_ROUTER_SESSION_AFFINITY_TTL_SECS")
        worker_ttl = any("DYN_ROUTER_SESSION_AFFINITY_TTL_SECS" in role_env(dst, r) for r in roles(dst))
        if not ttl and worker_ttl and not sidecar:
            rep.add(
                "WARN",
                "routing",
                "session affinity TTL is set only in worker env; it works for Python workers but is lost if the recipe moves to sidecar mode; set it on the frontend",
            )
        elif not ttl:
            rep.add(
                "ERROR",
                "routing",
                "source uses the conversation router; target sets no session affinity TTL on the frontend (worker env does not count in sidecar mode)",
            )
        if not truthy(get(dst, f"benchmark.env.{SESSION_HEADER_ENV}")):
            rep.add(
                "WARN",
                "routing",
                f"benchmark does not set {SESSION_HEADER_ENV}; check the client sends X-Dynamo-Session-ID",
            )
        want = max(
            int(get(src, f"frontend.{b}.max_sessions") or TRTLLM_MAX_SESSIONS)
            for b in ("ctx_router", "gen_router")
            if str(get(src, f"frontend.{b}.type") or "").lower() == "conversation"
        )
        have = int(
            fargs.get("router-session-affinity-max-entries")
            or fenv.get("DYN_ROUTER_SESSION_AFFINITY_MAX_ENTRIES")
            or DYN_SESSION_MAX_ENTRIES
        )
        if have < want:
            rep.add(
                "WARN",
                "routing",
                f"session table holds {have} entries vs {want} in the source; trtllm-serve evicts the oldest session, Dynamo rejects new sessions when full; raise router-session-affinity-max-entries",
            )
    # Sticky prefill, least-loaded decode: either a trtllm-serve source with a conversation ctx router and a
    # balancing gen router, or a Python-worker recipe whose prefill env sets a TTL and decode env does not.
    sticky_ctx_only = (
        not one_ctx
        and str(get(src, "frontend.ctx_router.type") or "").lower() == "conversation"
        and gen_type != "conversation"
    )
    # A Python-worker recipe (the source, or role env left in the target) that routes the roles differently.
    py_split = sidecar and ((python_source and split_role_routing(src)) or split_role_routing(dst))
    if py_split and not has_ttl:
        rep.add(
            "ERROR",
            "routing",
            "the Python-worker roles route differently (session TTL on prefill only); set a session affinity TTL on the target frontend to preserve sticky prefill",
        )
    elif (sticky_ctx_only or py_split) and has_ttl:
        ws = get(dst, "frontend.router_policy_config.worker_selection") or {}
        mode = str(
            fargs.get("router-session-affinity-mode") or fenv.get("DYN_ROUTER_SESSION_AFFINITY_MODE") or "hard"
        ).lower()
        why = (
            "the source pins prefill by conversation but balances decode"
            if sticky_ctx_only
            else "the Python-worker roles route differently (session TTL on prefill only); the sidecar publishes no per-role routing"
        )
        ptype, dtype = policy_type(ws, "prefill"), policy_type(ws, "decode")
        if mode != "soft" or dtype not in LOAD_POLICIES:
            rep.add(
                "WARN",
                "routing",
                f"{why}; with one frontend TTL, Dynamo's hard session affinity pins decode too; set DYN_ROUTER_SESSION_AFFINITY_MODE=soft and a decode policy that picks by load ({', '.join(sorted(LOAD_POLICIES))}; got {dtype!r}) in frontend.router_policy_config (mapping.md: Sticky prefill, least-loaded decode)",
            )
        if ptype not in STICKY_POLICIES:
            rep.add(
                "WARN",
                "routing",
                f"frontend.router_policy_config prefill policy is {ptype!r}; soft affinity keeps prefill sticky only under a policy with exclusive affinity ({', '.join(sorted(STICKY_POLICIES))}), and Dynamo 1.8 makes kv default to dynamo-two-tier-cost-fn, which ignores it; set worker_selection.prefill: default",
            )
    if single_prefill_rule and has_ttl:
        rep.add(
            "WARN",
            "routing",
            "one prefill worker and a non-sticky generation router: session affinity only pins decode; least-loaded without a TTL matched trtllm-serve on DSv4.1 small-batch points",
        )
    if get(src, "frontend.server_config_extra.conversation_affinity_header_for_subagents"):
        penv = role_env(dst, "prefill")
        if sidecar and "TRTLLM_SUBAGENT_AFFINITY_AUTH_KEY" not in penv:
            rep.add(
                "WARN",
                "subagents",
                "source places subagents by parent; set TRTLLM_SUBAGENT_AFFINITY_AUTH_KEY on the prefill sidecar, equal to the engine internal_request_auth_key",
            )
        if sidecar and not get(dst, "roles.prefill.args.internal_request_auth_key"):
            rep.add(
                "WARN",
                "subagents",
                "the sidecar's signed parent hint needs internal_request_auth_key in the prefill engine args",
            )
        if not sidecar and str(penv.get("DYN_ENGINE_CONV_AFFINITY_DP_RANK_SOURCE")) != "dynamo":
            rep.add(
                "WARN",
                "subagents",
                "source places subagents by parent; on a Python worker set DYN_ENGINE_CONV_AFFINITY_DP_RANK_SOURCE=dynamo",
            )
    if not sidecar:
        for r in ("prefill", "decode"):
            if get(dst, f"roles.{r}.args.internal_request_auth_key"):
                rep.add(
                    "ERROR",
                    "engine-args",
                    f"roles.{r}.args.internal_request_auth_key: only trtllm-serve reads it; the Python worker's LLM API rejects it and the worker exits at startup",
                )
    if "kv_cache_aware" in types and router_mode != "kv":
        rep.add("ERROR", "routing", f"source uses kv_cache_aware; target router-mode is {router_mode!r}")
    if router_mode == "kv" and "conversation" in types and not token_weighted_roles:
        track = fargs.get("no-router-track-prefill-tokens") or not truthy(
            fenv.get("DYN_ROUTER_TRACK_PREFILL_TOKENS", "true")
        )
        if not track:
            rep.add(
                "WARN",
                "routing",
                "router-mode kv counts prefill tokens as load; set no-router-track-prefill-tokens (about 50% on DSv4 AgentX)",
            )
    for role in roles(dst):
        for k in role_env(dst, role):
            if sidecar and k.startswith("DYN_ROUTER_"):
                rep.add(
                    "WARN",
                    "sidecar-env",
                    f"roles.{role}.env.{k}: the sidecar ignores worker DYN_ROUTER_*; set it on the frontend",
                )
            if sidecar and k in PY_WORKER_ONLY_ENV:
                rep.add(
                    "WARN",
                    "sidecar-env",
                    f"roles.{role}.env.{k} is read only by the Python worker; in sidecar mode it does nothing",
                )

    for role in roles(dst):
        if get(dst, f"roles.{role}.extra_args"):
            rep.add(
                "ERROR",
                "extra-args",
                f"roles.{role}.extra_args are dropped on Dynamo workers; move parsers and templates to DYN_* env",
            )
        if "DYN_TOKEN_IDS_AS_BYTES" in (get(dst, f"roles.{role}.env") or {}) and "DYN_TOKEN_IDS_AS_BYTES" not in (
            dst.get("environment") or {}
        ):
            rep.add(
                "WARN",
                "request-plane",
                f"roles.{role}.env sets DYN_TOKEN_IDS_AS_BYTES; the frontend writes the packed form, so set it in top-level environment",
            )

    # Stats and events overhead.
    if get(dst, "engine.publish_events_and_metrics") is True:
        rep.add("WARN", "overhead", "engine.publish_events_and_metrics: true also turns on iteration stats (about 10%)")
    for role in roles(dst):
        args = get(dst, f"roles.{role}.args") or {}
        if args.get("enable_iter_perf_stats") is True:
            rep.add("INFO", "overhead", f"roles.{role}.args.enable_iter_perf_stats: true adds per-iteration work")
        events = get(dst, f"roles.{role}.kv_events") or truthy(
            role_env(dst, role).get("DYN_TRTLLM_PUBLISH_KV_EVENTS", "0")
        )
        algo = get(args, "kv_cache_config.kv_cache_event_hash_algo")
        if events and algo not in ("v2_sha256", "v2_sha256_64"):
            rep.add(
                "WARN",
                "overhead",
                f"roles.{role} publishes KV events with hash algo {algo or 'auto'!r}; v2_sha256 avoids scheduler-path re-hashing",
            )

    # Parsers and chat template must match, or token counts differ.
    for role in roles(src):
        want = parser_flags(get(src, f"roles.{role}.extra_args"))
        have = {k: str(v) for k, v in role_env(dst, role).items() if k in PARSER_FLAGS.values()}
        for k in sorted(set(want) | set(have)):
            if want.get(k) == have.get(k):
                continue
            if k not in want:
                rep.add(
                    "WARN",
                    "parsers",
                    f"roles.{role}: target sets {k}={have[k]!r} but the source had no equivalent flag; outputs and token counts differ",
                )
            else:
                rep.add(
                    "ERROR", "parsers", f"roles.{role}: source {want[k]!r} for {k}, target {have.get(k, '<unset>')!r}"
                )

    # Version gates.
    version = str(get(dst, "dynamo.source.wheel") or get(dst, "dynamo.source.pypi") or "")
    m = re.match(r"(\d+)\.(\d+)", version)
    if sidecar and m and (int(m.group(1)), int(m.group(2))) < (1, 7):
        rep.add(
            "ERROR",
            "versions",
            f"sidecar needs Dynamo 1.7.0+ (served-name 404 before dynamo#17556); target pins {version}",
        )
    date = wheel_date(dst)
    if date:
        if not sidecar and date < "20261110" and get(dst, "engine.publish_metrics", True) is not False:
            rep.add(
                "WARN",
                "versions",
                "Python worker before 1.7.0.dev20261110 turns on per-request perf metrics with --publish-metrics (13-40%)",
            )
        admission = [k for r in roles(dst) for k in role_env(dst, r) if k.startswith("DYN_BACKEND_ADMISSION_")]
        if date >= "20261031" and admission:
            rep.add(
                "INFO",
                "versions",
                "DYN_BACKEND_ADMISSION_* is set, but this wheel leaves admission control off by default; remove it",
            )
        if "20261022" <= date < "20261031" and not admission:
            rep.add(
                "WARN",
                "versions",
                "this wheel caps each DP rank at max_batch_size and returns 529; set DYN_BACKEND_ADMISSION_* high or use a newer wheel",
            )
    else:
        rep.add(
            "INFO",
            "versions",
            "no dynamo.source.wheel date; check TRT-LLM#21043 and dynamo#11820 are in the build by hand",
        )

    # Who reads each worker variable? A Python worker runs none of the
    # trtllm-serve server code; a sidecar runs the OpenEngine gRPC server under
    # commands/serve.py but not the OpenAI server or the disaggregated orchestrator.
    wrapper = (
        ("tensorrt_llm/serve/openai", "tensorrt_llm/serve/disagg", "tensorrt_llm/serve/router")
        if sidecar
        else ("tensorrt_llm/serve/", "tensorrt_llm/commands/serve.py", "tensorrt_llm/grpc/")
    )
    unread: dict[str, set[str]] = {}
    for role in roles(dst):
        for k in sorted(role_env(dst, role)):
            tree = dynamo_src if k.startswith("DYN_") else trtllm_src if k.startswith(("TRTLLM_", "TLLM_")) else None
            if tree is None:
                continue
            files = readers(k, tree)
            if (
                not files
                and sidecar
                and dynamo_src
                and k.startswith("TRTLLM_")
                and readers(k, dynamo_src / "lib/sidecar")
            ):
                continue  # read by the Dynamo TRT-LLM sidecar
            if not files and k.startswith("DYN_"):
                rep.add("WARN", "env-readers", f"roles.{role}.env.{k}: nothing in {tree} reads it; likely a no-op")
            elif not files:
                unread.setdefault(role, set()).add(k)
            elif k.startswith(("TRTLLM_", "TLLM_")) and all(f.startswith(wrapper) for f in files):
                rep.add(
                    "WARN",
                    "env-readers",
                    f"roles.{role}.env.{k}: read only by trtllm-serve code that a {mode} does not run ({', '.join(files[:3])})",
                )
    for role, names in unread.items():
        rep.add(
            "INFO",
            "env-readers",
            f"roles.{role}: {len(names)} TRT-LLM variables are not read by {trtllm_src} "
            f"(out-of-tree image code or no-ops); confirm in the image's own source: {', '.join(sorted(names)[:5])}...",
        )
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("target", type=Path)
    ap.add_argument("--trtllm-src", type=Path)
    ap.add_argument("--dynamo-src", type=Path)
    a = ap.parse_args()
    src, dst = yaml.safe_load(a.source.read_text()), yaml.safe_load(a.target.read_text())
    return check(src, dst, a.trtllm_src, a.dynamo_src).print()


if __name__ == "__main__":
    sys.exit(main())
