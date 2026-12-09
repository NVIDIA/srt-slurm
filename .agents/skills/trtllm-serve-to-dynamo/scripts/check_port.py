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
CHECKED_ORCH_KEYS = {"ctx_router.type", "gen_router.type", "ctx_router.max_sessions", "gen_router.max_sessions"}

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
    if get(recipe, "dynamo.sidecar") is True:
        return True
    rs = roles(recipe)
    return bool(rs) and all(v.get("sidecar") is True for v in rs.values())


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

    if get(src, "frontend.type") != "trtllm_serve":
        rep.add("WARN", "input", f"source frontend.type is {get(src, 'frontend.type')!r}, expected 'trtllm_serve'")
    if get(dst, "frontend.type", "dynamo") != "dynamo":
        rep.add("ERROR", "input", f"target frontend.type is {get(dst, 'frontend.type')!r}, expected 'dynamo'")

    # A/B confounds: the parity run must differ only in the serving stack.
    for path in ("model.container", "model.path", "resources.gpu_type", "benchmark.type", "benchmark.concurrencies"):
        if get(src, path) != get(dst, path):
            rep.add("ERROR", "same-setup", f"{path} differs: {get(src, path)!r} -> {get(dst, path)!r}")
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
            rep.add("WARN", "engine-args", f"roles.{role}.args.{k}: {a.get(k, '<unset>')!r} -> {b.get(k, '<unset>')!r}")

    # Worker env drift (engine variables must carry over).
    for role in roles(src):
        ea, eb = role_env(src, role), role_env(dst, role)
        for k in sorted(ea):
            if k not in eb:
                rep.add("WARN", "env", f"roles.{role}: {k}={ea[k]!r} from the source is missing in the target")
            elif str(ea[k]) != str(eb[k]):
                rep.add("WARN", "env", f"roles.{role}: {k} {ea[k]!r} -> {eb[k]!r}")

    # Orchestrator settings with no Dynamo equivalent.
    for block in ("ctx_router", "gen_router", "server_config_extra"):
        for k, v in flat(get(src, f"frontend.{block}") or {}).items():
            if not k or f"{block}.{k}" in CHECKED_ORCH_KEYS:
                continue
            if f"{block}.{k}" in MAPPED_ORCH_NOTES:
                rep.add("INFO", "orchestrator", f"frontend.{block}.{k}: {MAPPED_ORCH_NOTES[f'{block}.{k}']}")
                continue
            rep.add(
                "WARN", "orchestrator", f"frontend.{block}.{k}={v!r} has no Dynamo equivalent; state what replaces it"
            )
    if get(src, "frontend.type") == "trtllm_serve" and not (get(src, "frontend.args") or {}).get("request_timeout"):
        rep.add(
            "WARN",
            "source",
            "source frontend.args has no request_timeout; trtllm-serve's orchestrator cancels requests after 180 s, so a long-context baseline fails; copy the harness value or set it to the client's timeout",
        )
    for k, v in (get(src, "frontend.args") or {}).items():
        if v is not None:
            rep.add("INFO", "orchestrator", f"frontend.args.{k}={v!r} was a trtllm-serve orchestrator option")

    # Routing translation.
    fargs = get(dst, "frontend.args") or {}
    fenv = get(dst, "frontend.env") or {}
    router_mode = fargs.get("router-mode") or fenv.get("DYN_ROUTER_MODE") or "round-robin"
    types = {str(get(src, f"frontend.{b}.type") or "round_robin").lower() for b in ("ctx_router", "gen_router")}
    one_ctx = get(src, "roles.prefill.workers") == 1
    gen_type = str(get(src, "frontend.gen_router.type") or "round_robin").lower()
    has_ttl = fargs.get("router-session-affinity-ttl-secs") or fenv.get("DYN_ROUTER_SESSION_AFFINITY_TTL_SECS")
    # One prefill worker and a non-sticky decode router: affinity has nothing to keep sticky.
    single_prefill_rule = one_ctx and gen_type != "conversation"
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
    penv, denv = role_env(dst, "prefill"), role_env(dst, "decode")
    py_split = (
        sidecar
        and "DYN_ROUTER_SESSION_AFFINITY_TTL_SECS" in penv
        and "DYN_ROUTER_SESSION_AFFINITY_TTL_SECS" not in denv
    )
    if (sticky_ctx_only or py_split) and has_ttl:
        ws = get(dst, "frontend.router_policy_config.worker_selection") or {}
        mode = str(
            fargs.get("router-session-affinity-mode") or fenv.get("DYN_ROUTER_SESSION_AFFINITY_MODE") or "hard"
        ).lower()
        why = (
            "the source pins prefill by conversation but balances decode"
            if sticky_ctx_only
            else "the prefill role env sets a session TTL and the decode role env does not; the sidecar ignores both"
        )
        if mode != "soft" or not ws.get("decode"):
            rep.add(
                "WARN",
                "routing",
                f"{why}; with one frontend TTL, Dynamo's hard session affinity pins decode too; set DYN_ROUTER_SESSION_AFFINITY_MODE=soft and a least-loaded decode policy in frontend.router_policy_config (mapping.md: Sticky prefill, least-loaded decode)",
            )
        if not ws.get("prefill"):
            rep.add(
                "WARN",
                "routing",
                "frontend.router_policy_config sets no prefill policy; soft affinity keeps prefill sticky only under the default selector, and Dynamo 1.8 makes kv default to dynamo-two-tier-cost-fn, which ignores it; set worker_selection.prefill: default",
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
    if router_mode == "kv":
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
