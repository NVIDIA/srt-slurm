# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for lifecycle-coupled native engine and Dynamo sidecars."""

import shlex
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.schema import DynamoConfig
    from srtctl.core.topology import Process


def get_dynamo_sidecar_config(runtime: "RuntimeContext") -> "DynamoConfig | None":
    """Return enabled Dynamo sidecar settings from a runtime context."""
    dynamo = getattr(runtime, "dynamo", None)
    if getattr(dynamo, "sidecar", False) is not True:
        return None
    return dynamo


def sidecar_grpc_port(process: "Process") -> int:
    """The gRPC port allocated for this process's sidecar.

    ``endpoints_to_processes(..., dynamo_sidecar=True)`` allocates one per process
    from ``dynamo.sidecar_port`` upward, so co-located workers never collide.
    """
    if process.sidecar_grpc_port is None:
        raise ValueError(
            f"process {process.node} rank {process.node_rank} has no sidecar gRPC port; "
            "the topology was built without dynamo_sidecar=True"
        )
    return process.sidecar_grpc_port


def build_sidecar_launch_command(
    *,
    engine: list[str],
    sidecar: list[str] | None,
    grpc_port: int,
    engine_name: str,
    startup_timeout: int,
    mpi_follower_ports: dict[int, int] | None = None,
) -> list[str]:
    """Supervise an engine and optional sidecar; spontaneous exits are failures.

    Headless followers pass sidecar=None and skip the local gRPC wait.

    Readiness is a LISTEN socket on the port in ``/proc/net/tcp{,6}``, not a
    connect: a loopback connect can be handed the destination port as its
    source and connect to itself with nothing listening, and the TIME_WAIT
    socket it leaves on the port makes the engine's bind fail. ``ss`` would
    say the same, but not every engine image ships it.
    """
    if startup_timeout < 1:
        raise ValueError(f"sidecar_startup_timeout must be at least 1, got {startup_timeout}")

    wait_engine = """set +e
wait "${ENGINE_PID}"
status=$?
set -e
if [[ "${status}" == 0 ]]; then status=1; fi
exit "${status}"
"""
    rank_guard = ""
    if mpi_follower_ports is not None:
        indented_wait = "".join(f"    {line}\n" for line in wait_engine.splitlines())
        if mpi_follower_ports:
            # The leader inherits its normal environment. Each relay needs its
            # own allocated metrics port; all other tasks just supervise MPI.
            cases = "".join(
                f"    {rank}) export DYN_SYSTEM_PORT={port} ;;\n" for rank, port in mpi_follower_ports.items()
            )
            rank_guard = f'case "${{SLURM_PROCID:?}}" in\n    0) ;;\n{cases}    *)\n{indented_wait}    ;;\nesac\n'
        else:
            rank_guard = f'if [[ "${{SLURM_PROCID:-0}}" != "0" ]]; then\n{indented_wait}fi\n'

    if sidecar is None:
        supervision = wait_engine
    else:
        supervision = f"""{rank_guard}port_ready=0
for _ in $(seq 1 {startup_timeout}); do
    if ! kill -0 "${{ENGINE_PID}}" 2>/dev/null; then
        echo "{engine_name} exited before native gRPC became ready" >&2
        exit 1
    fi
    if grep -qE '^ *[0-9]+: [0-9A-F]+:{grpc_port:04X} [0-9A-F]+:0000 0A ' /proc/net/tcp /proc/net/tcp6 2>/dev/null; then
        port_ready=1
        break
    fi
    sleep 1
done
if [[ "${{port_ready}}" != 1 ]]; then
    echo "Timed out waiting for {engine_name} native gRPC on port {grpc_port}" >&2
    exit 1
fi
{shlex.join(sidecar)} &
SIDECAR_PID=$!
set +e
wait -n "${{ENGINE_PID}}" "${{SIDECAR_PID}}"
status=$?
set -e
if [[ "${{status}}" == 0 ]]; then status=1; fi
exit "${{status}}"
"""

    compound = f"""set -euo pipefail
ENGINE_PID=
SIDECAR_PID=
request_stop() {{
    local pid="${{1:-}}"
    if [[ -n "${{pid}}" ]] && kill -0 "${{pid}}" 2>/dev/null; then
        kill "${{pid}}" 2>/dev/null || true
    fi
}}
reap_with_timeout() {{
    local pid="${{1:-}}"
    if [[ -z "${{pid}}" ]]; then return; fi
    for _ in $(seq 1 10); do
        if ! kill -0 "${{pid}}" 2>/dev/null; then break; fi
        sleep 1
    done
    if kill -0 "${{pid}}" 2>/dev/null; then
        kill -KILL "${{pid}}" 2>/dev/null || true
    fi
    wait "${{pid}}" 2>/dev/null || true
}}
cleanup() {{
    status=$?
    trap - EXIT INT TERM
    request_stop "${{SIDECAR_PID}}"
    request_stop "${{ENGINE_PID}}"
    reap_with_timeout "${{SIDECAR_PID}}"
    reap_with_timeout "${{ENGINE_PID}}"
    exit "${{status}}"
}}
trap cleanup EXIT INT TERM
{shlex.join(engine)} &
ENGINE_PID=$!
{supervision}
"""
    return ["bash", "-lc", compound]
