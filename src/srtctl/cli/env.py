# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``srtctl env``: the cache of environments that recipes' ``provision:`` blocks built."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone

from srtctl.core.provision import CachedEnv, cache_root, cached_envs, collect_garbage

DEFAULT_UNUSED_DAYS = 30


def _days(text: str) -> int:
    days = int(text)
    if days < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return days


def add_commands(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="env_command", required=True)
    listing = commands.add_parser("list", help="List the cached environments, most recently used first")
    listing.add_argument("--json", action="store_true", dest="json_output", help="Print a JSON array")
    inspect = commands.add_parser("inspect", help="Print the manifest of one environment as JSON")
    inspect.add_argument("id", help="Environment ID from `srtctl env list`, or a unique prefix of one")
    gc = commands.add_parser("gc", help="Delete unused environments and unfinished builds; one a job holds is kept")
    age = gc.add_mutually_exclusive_group()
    age.add_argument("--all", action="store_true", dest="all_envs", help="Delete every environment no job is using")
    age.add_argument(
        "--unused-days",
        type=_days,
        default=DEFAULT_UNUSED_DAYS,
        metavar="N",
        help=f"Delete environments no job has used for N days (default: {DEFAULT_UNUSED_DAYS})",
    )
    gc.add_argument("--dry-run", action="store_true", help="Print what would be deleted and delete nothing")


def _size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB"):
        if value < 1024:
            return f"{value:.0f} {unit}"
        value /= 1024
    return f"{value:.1f} GiB"


def _summary(env: CachedEnv) -> str:
    return env.manifest.get("summary", "") if env.manifest else "(unfinished build)"


def _list(json_output: bool) -> int:
    oldest = datetime.min.replace(tzinfo=timezone.utc)
    envs = sorted(cached_envs(), key=lambda env: env.last_used or oldest, reverse=True)
    if json_output:
        rows = [
            {
                "id": env.key,
                "kind": env.kind,
                "prefix": str(env.prefix),
                "complete": env.manifest is not None,
                "size_bytes": env.size_bytes(),
                "last_used": env.manifest.get("last_used") if env.manifest else None,
                "summary": _summary(env),
            }
            for env in envs
        ]
        print(json.dumps(rows, indent=2))
        return 0
    if not envs:
        print(f"No environments in {cache_root()}")
        return 0
    print(f"{'ID':<16}  {'KIND':<8}  {'SIZE':>9}  {'LAST USED':<20}  CONTENTS")
    for env in envs:
        used = env.manifest.get("last_used", "") if env.manifest else ""
        print(f"{env.key:<16}  {env.kind:<8}  {_size(env.size_bytes()):>9}  {used:<20}  {_summary(env)}")
    return 0


def _inspect(prefix: str) -> int:
    matches = [env for env in cached_envs() if env.key.startswith(prefix)]
    if len(matches) != 1:
        problem = f"matches {len(matches)} environments" if matches else "matches no environment"
        print(f"Error: {prefix!r} {problem} in {cache_root()}; see `srtctl env list`", file=sys.stderr)
        return 1
    env = matches[0]
    if env.manifest is None:
        print(f"Error: {env.prefix} is an unfinished build; `srtctl env gc` deletes it", file=sys.stderr)
        return 1
    print(json.dumps({"id": env.key, "prefix": str(env.prefix), **env.manifest}, indent=2))
    return 0


def _gc(*, all_envs: bool, unused_days: int, dry_run: bool) -> int:
    before = None if all_envs else datetime.now(timezone.utc) - timedelta(days=unused_days)
    result = collect_garbage(unused_before=before, dry_run=dry_run)
    for env, size in result.removed:
        print(f"{'Would delete' if dry_run else 'Deleted'} {env.kind}/{env.key} ({_size(size)}) {_summary(env)}")
    for env in result.in_use:
        print(f"Kept {env.kind}/{env.key}: a job is using or building it")
    if result.removed:
        print(f"Total: {_size(sum(size for _, size in result.removed))}")
    else:
        print("Nothing to delete")
    return 0


def run(args: argparse.Namespace) -> int:
    match args.env_command:
        case "list":
            return _list(args.json_output)
        case "inspect":
            return _inspect(args.id)
        case _:
            return _gc(all_envs=args.all_envs, unused_days=args.unused_days, dry_run=args.dry_run)
