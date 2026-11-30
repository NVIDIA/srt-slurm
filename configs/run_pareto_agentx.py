# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the image-pinned AgentX client with the native Pareto result checks."""

from __future__ import annotations

import json
import math
import os
import re
import resource
import subprocess
import sys
from pathlib import Path


def validate_results(artifact_dir: Path, threshold: float) -> None:
    summaries = list(artifact_dir.rglob("profile_export_aiperf.json"))
    if len(summaries) != 1:
        raise RuntimeError(f"Expected one AgentX summary in {artifact_dir}, found {len(summaries)}")
    data = json.loads(summaries[0].read_text())

    def count(name: str, default: int | float | None = None) -> int | float:
        value = data.get(name, {}).get("avg", default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise RuntimeError(f"Invalid AgentX metric {name}.avg: {value!r}")
        return value

    successes = count("request_count")
    errors = count("error_request_count", 0)
    completed = count("completed_request_count", successes + errors)
    if successes <= 0 or completed <= 0:
        raise RuntimeError("AgentX completed zero successful requests")
    if errors / completed > threshold:
        raise RuntimeError(f"AgentX request error rate {errors / completed:.3%} exceeds {threshold:.3%}")
    print(f"AgentX: {successes:g} successful requests, {errors / completed:.3%} errors", flush=True)


def main(args: list[str]) -> None:
    threshold = float(args[args.index("--failed-request-threshold") + 1])
    host = os.environ["SRT_FRONTEND_HOST"]
    port = os.environ["SRT_FRONTEND_PORT"]
    artifact_dir = Path("/logs/agentx/aiperf_results")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    _, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    soft_limit = 600_000 if hard_limit == resource.RLIM_INFINITY else min(600_000, hard_limit)
    resource.setrlimit(resource.RLIMIT_NOFILE, (soft_limit, hard_limit))
    env = os.environ.copy()
    # Preserve the source load point's measured workload without worker scrapes.
    env.pop("AIPERF_SERVER_METRICS_URLS", None)
    command = [
        "agentx_aiperf",
        "profile",
        "--scenario",
        "inferencex-agentx-mvp",
        "--url",
        f"http://{host}:{port}",
        "--endpoint",
        "/v1/chat/completions",
        "--endpoint-type",
        "chat",
        *args,
        "--output-artifact-dir",
        str(artifact_dir),
    ]
    coverage_lines = []
    error_types = set()
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as client:
        assert client.stdout is not None
        for line in client.stdout:
            print(line, end="", flush=True)
            error_types.update(re.findall(r"Error:\s+(\w+)", line))
            if "coverage" in line.lower():
                coverage_lines.append(line)
        returncode = client.wait()

    if returncode:
        if error_types != {"ProfileMetricCoverageError"}:
            raise subprocess.CalledProcessError(returncode, command)
        warning = artifact_dir / "coverage_warning.txt"
        warning.write_text("".join(coverage_lines))
        print(f"AgentX metric coverage warning recorded in {warning}", flush=True)
    validate_results(artifact_dir, threshold)


if __name__ == "__main__":
    main(sys.argv[1:])
