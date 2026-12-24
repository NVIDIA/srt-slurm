# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``srtctl runtime``: the cache of what recipes' ``runtime:`` blocks installed for ``launcher: host``."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone

from srtctl.core.provision import CachedRuntime, cache_root, cached_runtimes, collect_garbage

DEFAULT_UNUSED_DAYS = 30


def _days(text: str) -> int:
    days = int(text)
    if days < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return days


def add_commands(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="runtime_command", required=True)
    listing = commands.add_parser("list", help="List the cached runtimes, most recently used first")
    listing.add_argument("--json", action="store_true", dest="json_output", help="Print a JSON array")
    inspect = commands.add_parser("inspect", help="Print the manifest of one runtime as JSON")
    inspect.add_argument("id", help="Runtime ID from `srtctl runtime list`, or a unique prefix of one")
    gc = commands.add_parser("gc", help="Delete unused runtimes and unfinished builds; one a job holds is kept")
    gc.add_argument(
        "--unused-days",
        type=_days,
        default=DEFAULT_UNUSED_DAYS,
        metavar="N",
        help=f"Delete runtimes no job has used for N days (default: {DEFAULT_UNUSED_DAYS}); 0 deletes every one",
    )
    gc.add_argument("--dry-run", action="store_true", help="Print what would be deleted and delete nothing")


def _size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB"):
        if value < 1024:
            return f"{value:.0f} {unit}"
        value /= 1024
    return f"{value:.1f} GiB"


def _summary(runtime: CachedRuntime) -> str:
    return runtime.manifest.get("summary", "") if runtime.manifest else "(unfinished build)"


def _list(json_output: bool) -> int:
    oldest = datetime.min.replace(tzinfo=timezone.utc)
    runtimes = sorted(cached_runtimes(), key=lambda runtime: runtime.last_used or oldest, reverse=True)
    if json_output:
        rows = [
            {
                "id": runtime.key,
                "source": runtime.source,
                "prefix": str(runtime.prefix),
                "complete": runtime.manifest is not None,
                "size_bytes": runtime.size_bytes(),
                "last_used": runtime.manifest.get("last_used") if runtime.manifest else None,
                "summary": _summary(runtime),
            }
            for runtime in runtimes
        ]
        print(json.dumps(rows, indent=2))
        return 0
    if not runtimes:
        print(f"No runtimes in {cache_root()}")
        return 0
    print(f"{'ID':<16}  {'SOURCE':<13}  {'SIZE':>9}  {'LAST USED':<20}  CONTENTS")
    for runtime in runtimes:
        used = runtime.manifest.get("last_used", "") if runtime.manifest else ""
        print(
            f"{runtime.key:<16}  {runtime.source:<13}  {_size(runtime.size_bytes()):>9}  {used:<20}  {_summary(runtime)}"
        )
    return 0


def _inspect(prefix: str) -> int:
    matches = [runtime for runtime in cached_runtimes() if runtime.key.startswith(prefix)]
    if len(matches) != 1:
        problem = f"matches {len(matches)} runtimes" if matches else "matches no runtime"
        print(f"Error: {prefix!r} {problem} in {cache_root()}; see `srtctl runtime list`", file=sys.stderr)
        return 1
    runtime = matches[0]
    if runtime.manifest is None:
        print(f"Error: {runtime.prefix} is an unfinished build; `srtctl runtime gc` deletes it", file=sys.stderr)
        return 1
    print(json.dumps({"id": runtime.key, "prefix": str(runtime.prefix), **runtime.manifest}, indent=2))
    return 0


def _gc(*, unused_days: int, dry_run: bool) -> int:
    before = datetime.now(timezone.utc) - timedelta(days=unused_days) if unused_days else None
    result = collect_garbage(unused_before=before, dry_run=dry_run)
    for runtime, size in result.removed:
        print(
            f"{'Would delete' if dry_run else 'Deleted'} {runtime.source}/{runtime.key} ({_size(size)}) {_summary(runtime)}"
        )
    for runtime in result.in_use:
        print(f"Kept {runtime.source}/{runtime.key}: a job is using or building it")
    if result.removed:
        print(f"Total: {_size(sum(size for _, size in result.removed))}")
    else:
        print("Nothing to delete")
    return 0


def run(args: argparse.Namespace) -> int:
    match args.runtime_command:
        case "list":
            return _list(args.json_output)
        case "inspect":
            return _inspect(args.id)
        case _:
            return _gc(unused_days=args.unused_days, dry_run=args.dry_run)
