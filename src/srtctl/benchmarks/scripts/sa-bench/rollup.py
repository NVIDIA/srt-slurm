#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate benchmark-rollup.json and benchmark-rollup.csv from sa-bench results."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


OUTPUT_FIELDS = [
    "Config",
    "Total GPU Count",
    "Decode GPU Count",
    "Total Working GPU Count",
    "Decode Working GPU Count",
    "Prefill Working GPU Count",
    "Concurrency",
    "Total Token Throughput",
    "Output Token Throughput",
    "Median TTFT",
    "Median TPOT",
    "Median ITL",
    "P90 Decode Running Requests",
    "Output Token Throughput per User",
    "Total Token Throughput per GPU",
]

RUNNING_REQ_PATTERN = re.compile(r"#running-req:\s*(\d+)")


def _safe_get(data: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    """Return the first present, non-None value among ``keys`` (alias fallback).

    A newer srtctl may consume results produced by an older sa-bench whose keys
    differ (e.g. ``total_input`` vs ``total_input_tokens``). Trying aliases in
    order keeps the rollup forward/backward compatible.
    """
    for key in keys:
        value = data.get(key)
        if value is not None:
            return value
    return default


def _percentile_from_list(percentiles: Any, target: float = 99.0) -> float | None:
    """Extract a percentile value from a legacy ``[(p, v), ...]`` list."""
    if not percentiles:
        return None
    for entry in percentiles:
        try:
            p, v = entry
        except (TypeError, ValueError):
            continue
        if p == target:
            return v
    return None


def _p99(data: dict[str, Any], metric: str) -> float | None:
    """P99 for ``metric``, preferring the flat ``p99_<metric>_ms`` key.

    Falls back to the legacy ``percentiles_<metric>_ms`` list so a newer srtctl
    still reads results emitted by an older sa-bench.
    """
    value = data.get(f"p99_{metric}_ms")
    if value is not None:
        return value
    return _percentile_from_list(data.get(f"percentiles_{metric}_ms"))


def _looks_like_job_metadata(data: Any) -> bool:
    """Heuristic: submit metadata carries a job_id / resources / benchmark block.

    Guards against sibling JSON files (benchmark-rollup.json, fingerprint_*.json,
    postprocess-status.json) that live next to the metadata in a flat layout.
    """
    if not isinstance(data, dict):
        return False
    return "job_id" in data or "resources" in data or "benchmark" in data


def _read_job_metadata(log_dir: Path) -> dict[str, Any] | None:
    """Read submit metadata JSON, checking the log dir itself and its parent.

    Production layout keeps it in the parent (``outputs/<job>/<job>.json`` with
    logs under ``outputs/<job>/logs``). A flat layout keeps the metadata next to
    the ``sa-bench_*`` result dirs in a single directory, so search both.
    """
    search_dirs: list[Path] = [log_dir]
    if log_dir.parent != log_dir:
        search_dirs.append(log_dir.parent)

    for search_dir in search_dirs:
        for metadata_path in sorted(search_dir.glob("*.json")):
            try:
                data = json.loads(metadata_path.read_text())
            except Exception as exc:
                print(f"Failed to parse {metadata_path}: {exc}", file=sys.stderr)
                continue
            if _looks_like_job_metadata(data):
                return data
    return None


def _benchmark_isl_osl(metadata: dict[str, Any] | None) -> tuple[Any, Any]:
    """Return ISL/OSL from the benchmark contract in metadata (None for agentic)."""
    benchmark = metadata.get("benchmark") if metadata else None
    if not benchmark:
        return None, None
    return benchmark.get("isl"), benchmark.get("osl")


def _as_int(value: Any) -> int:
    """Coerce to int, treating None / non-numeric as 0.

    Submit metadata serializes optional ResourceConfig fields as JSON null, so
    ``dict.get(key, 0)`` returns ``None`` (not 0) when the key is present but
    unset. ``int(None)`` raises, so every field read here must go through this.
    """
    if value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0

def _compute_gpu_counts(resources: dict[str, Any]) -> tuple[int | None, int | None]:
    """Compute total and decode-serving GPU counts from resource settings."""
    gpus_per_node = _as_int(resources.get("gpus_per_node"))
    prefill_nodes = _as_int(resources.get("prefill_nodes"))
    decode_nodes = _as_int(resources.get("decode_nodes"))
    agg_nodes = _as_int(resources.get("agg_nodes"))
    if gpus_per_node <= 0:
        return None, None

    if prefill_nodes > 0 or decode_nodes > 0:
        total_gpu_count = (prefill_nodes + decode_nodes) * gpus_per_node
    elif agg_nodes > 0:
        total_gpu_count = agg_nodes * gpus_per_node
    else:
        total_gpu_count = gpus_per_node

    if decode_nodes > 0:
        return total_gpu_count, decode_nodes * gpus_per_node

    decode_workers = _as_int(resources.get("decode_workers"))
    gpus_per_decode = _as_int(resources.get("gpus_per_decode"))
    if decode_workers > 0 and gpus_per_decode > 0:
        return total_gpu_count, decode_workers * gpus_per_decode

    # Aggregated deployments: all provisioned GPUs serve both prefill and decode.
    agg_workers = _as_int(resources.get("agg_workers"))
    gpus_per_agg = _as_int(resources.get("gpus_per_agg"))
    if agg_workers > 0 and gpus_per_agg > 0:
        return total_gpu_count, agg_workers * gpus_per_agg
    if agg_nodes > 0:
        return total_gpu_count, total_gpu_count

    return total_gpu_count, None


def _extract_p90_decode_running_requests(log_dir: Path, metadata: dict[str, Any] | None) -> int | None:
    """Stream decode logs and compute the nearest-rank P90 of #running-req values."""
    if not metadata or metadata.get("backend_type") != "sglang":
        return None

    resources = metadata.get("resources")
    if resources is None:
        return None
    if not (_as_int(resources.get("prefill_nodes")) > 0 and _as_int(resources.get("decode_nodes")) > 0):
        return None
    if _as_int(resources.get("agg_workers")) > 0:
        return None

    counts: Counter[int] = Counter()
    total = 0

    for decode_log in sorted(log_dir.glob("*decode*.out")):
        try:
            with decode_log.open("r", errors="replace") as f:
                for line in f:
                    match = RUNNING_REQ_PATTERN.search(line)
                    if not match:
                        continue
                    value = int(match.group(1))
                    counts[value] += 1
                    total += 1
        except OSError as exc:
            print(f"Failed to read {decode_log}: {exc}", file=sys.stderr)

    if total == 0:
        return None

    rank = math.ceil(total * 0.9)
    cumulative = 0
    for value in sorted(counts):
        cumulative += counts[value]
        if cumulative >= rank:
            return value

    return None


def _compute_working_gpu_counts(resources: dict[str, Any]) -> tuple[int | None, int | None, int | None]:
    """Compute prefill, decode, and total working GPU counts from worker-level resource settings."""
    prefill_workers = _as_int(resources.get("prefill_workers"))
    gpus_per_prefill = _as_int(resources.get("gpus_per_prefill"))
    decode_workers = _as_int(resources.get("decode_workers"))
    gpus_per_decode = _as_int(resources.get("gpus_per_decode"))
    agg_workers = _as_int(resources.get("agg_workers"))
    gpus_per_agg = _as_int(resources.get("gpus_per_agg"))

    prefill_working = prefill_workers * gpus_per_prefill if prefill_workers > 0 and gpus_per_prefill > 0 else None
    decode_working = decode_workers * gpus_per_decode if decode_workers > 0 and gpus_per_decode > 0 else None

    if prefill_working is not None and decode_working is not None:
        total_working = prefill_working + decode_working
    elif prefill_working is not None:
        total_working = prefill_working
    elif decode_working is not None:
        total_working = decode_working
    elif agg_workers > 0 and gpus_per_agg > 0:
        # Aggregated workers may use only part of a node; idle GPUs on it are not working GPUs.
        total_working = agg_workers * gpus_per_agg
    else:
        total_working = None

    return prefill_working, decode_working, total_working


def _safe_ratio(numerator: float | int | None, denominator: float | int | None) -> float | None:
    """Return numerator / denominator when both values are valid and denominator != 0."""
    if numerator is None or denominator in (None, 0):
        return None
    return float(numerator) / float(denominator)


def _format_csv_value(value: object) -> str:
    """Format CSV values with at most three decimal places for numeric fields."""
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def _build_csv_row(
    data: dict[str, object],
    config_name: str,
    gpu_num: int | None,
    decode_gpu_count: int | None,
    p90_decode_running_requests: int | None,
    prefill_working_gpu_count: int | None,
    decode_working_gpu_count: int | None,
    total_working_gpu_count: int | None,
) -> dict[str, object]:
    """Build one CSV row from a parsed sa-bench result."""
    total_token_throughput = data.get("total_token_throughput")
    median_tpot = data.get("median_tpot_ms")
    # Fall back to node-based GPU counts when worker-level counts are unavailable (e.g. legacy metadata).
    effective_total_working = total_working_gpu_count if total_working_gpu_count is not None else gpu_num
    effective_decode_working = decode_working_gpu_count if decode_working_gpu_count is not None else decode_gpu_count
    effective_prefill_working = prefill_working_gpu_count if prefill_working_gpu_count is not None else (0 if gpu_num is not None else None)
    row = {
        "Config": config_name,
        "Total GPU Count": gpu_num,
        "Decode GPU Count": decode_gpu_count,
        "Total Working GPU Count": effective_total_working,
        "Decode Working GPU Count": effective_decode_working,
        "Prefill Working GPU Count": effective_prefill_working,
        "Concurrency": data.get("max_concurrency"),
        "Total Token Throughput": total_token_throughput,
        "Output Token Throughput": data.get("output_throughput"),
        "Median TTFT": data.get("median_ttft_ms"),
        "Median TPOT": median_tpot,
        "Median ITL": data.get("median_itl_ms"),
        "P90 Decode Running Requests": p90_decode_running_requests,
        "Output Token Throughput per User": _safe_ratio(1000.0, median_tpot),
        "Total Token Throughput per GPU": _safe_ratio(total_token_throughput, effective_total_working),
    }
    return {key: _format_csv_value(value) for key, value in row.items()}


def _parse_concurrencies(value: Any) -> list[int]:
    """Requested concurrencies from the recipe forms ("4x8x16" or [4, 8, 16]), duplicates collapsed.

    bench.sh names each result file after its concurrency, so a repeated level is one point.
    """
    items = value.split("x") if isinstance(value, str) else (value or [])
    return list(dict.fromkeys(int(item) for item in items))


def _completeness(
    requested: list[int], runs: list[dict[str, Any]], isl: Any, osl: Any, exit_code: int | None
) -> dict[str, Any]:
    """Compare the requested points with the completed ones.

    A point with a result file but no successful request did not complete. A failed run
    (non-zero ``exit_code``) is never complete, even with a result for every point.
    """
    completed = {run["concurrency"] for run in runs if run["completed_requests"] != 0}
    missing = [concurrency for concurrency in requested if concurrency not in completed]
    completed_points = len(requested) - len(missing)
    if completed_points == 0:
        status = "failed"
    elif missing or exit_code:
        status = "partial"
    else:
        status = "complete"
    return {
        "complete": status == "complete",
        "status": status,
        "requested_points": len(requested),
        "completed_points": completed_points,
        "missing_points": [{"isl": isl, "osl": osl, "concurrency": concurrency} for concurrency in missing],
    }


def main(log_dir: Path, concurrencies: list[int] | None = None, exit_code: int | None = None) -> None:
    """Generate benchmark-rollup.json and benchmark-rollup.csv from sa-bench result files.

    ``concurrencies`` is the requested sweep, read from the job metadata when omitted. When
    neither names it, the rollup carries no completeness fields: nothing says what is missing.
    """
    metadata = _read_job_metadata(log_dir)
    requested = concurrencies or _parse_concurrencies(((metadata or {}).get("benchmark") or {}).get("concurrencies"))
    result_files = sorted(log_dir.glob("sa-bench_*/results_*.json"))
    if not result_files:
        print("No sa-bench results found", file=sys.stderr)
        if not requested:
            return

    runs = []
    csv_rows = []
    config = {}
    config_name = metadata.get("job_name") if metadata else None
    resources = metadata.get("resources") if metadata else None
    total_gpu_count, decode_gpu_count = _compute_gpu_counts(resources) if resources else (None, None)
    prefill_working_gpu_count, decode_working_gpu_count, total_working_gpu_count = (
        _compute_working_gpu_counts(resources) if resources else (None, None, None)
    )
    p90_decode_running_requests = _extract_p90_decode_running_requests(log_dir, metadata)
    isl, osl = _benchmark_isl_osl(metadata)

    for result_file in result_files:
        try:
            data = json.loads(result_file.read_text())
        except (OSError, ValueError) as exc:
            print(f"Failed to parse {result_file}: {exc}", file=sys.stderr)
            continue
        if not isinstance(data, dict):
            print(f"Skipping {result_file}: not a JSON object", file=sys.stderr)
            continue

        if not config:
            config = {
                "model": data.get("model_id"),
                "isl": isl,
                "osl": osl,
            }

        runs.append({
            "concurrency": data.get("max_concurrency"),
            "throughput_toks": data.get("output_throughput"),
            "request_throughput": data.get("request_throughput"),
            "ttft_mean_ms": data.get("mean_ttft_ms"),
            "ttft_p99_ms": _p99(data, "ttft"),
            "tpot_mean_ms": data.get("mean_tpot_ms"),
            "tpot_p99_ms": _p99(data, "tpot"),
            "itl_mean_ms": data.get("mean_itl_ms"),
            "itl_p99_ms": _p99(data, "itl"),
            "e2el_mean_ms": data.get("mean_e2el_ms"),
            "completed_requests": data.get("completed"),
            "total_input_tokens": _safe_get(data, ["total_input_tokens", "total_input"]),
            "total_output_tokens": _safe_get(data, ["total_output_tokens", "total_output"]),
        })

        csv_rows.append(
            _build_csv_row(
                data=data,
                config_name=config_name or str(data.get("model_id") or "unknown"),
                gpu_num=total_gpu_count,
                decode_gpu_count=decode_gpu_count,
                p90_decode_running_requests=p90_decode_running_requests,
                prefill_working_gpu_count=prefill_working_gpu_count,
                decode_working_gpu_count=decode_working_gpu_count,
                total_working_gpu_count=total_working_gpu_count,
            )
        )

    if not runs and not requested:
        print("No valid sa-bench results found", file=sys.stderr)
        return

    rollup = {
        "benchmark_type": "sa-bench",
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "config": config or {"model": None, "isl": isl, "osl": osl},
        "runs": runs,
    }
    if requested:
        rollup.update(_completeness(requested, runs, isl, osl, exit_code))

    json_path = log_dir / "benchmark-rollup.json"
    json_path.write_text(json.dumps(rollup, indent=2))
    print(f"Wrote {json_path}")
    if not csv_rows:
        return

    csv_rows.sort(key=lambda row: int(row["Concurrency"]) if row["Concurrency"] else -1)
    csv_path = log_dir / "benchmark-rollup.csv"
    with csv_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", nargs="?", type=Path, default=Path("/logs"))
    parser.add_argument(
        "--concurrencies",
        type=_parse_concurrencies,
        help="Requested sweep, e.g. 4x8x16 (default: benchmark.concurrencies in the job metadata)",
    )
    parser.add_argument("--exit-code", type=int, help="Exit code of the run; non-zero is never a complete sweep")
    args = parser.parse_args()
    main(args.log_dir, args.concurrencies, args.exit_code)
