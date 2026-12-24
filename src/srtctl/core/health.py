# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
HTTP health check and port waiting utilities.

This module provides:
- wait_for_port(): Poll TCP port availability
- wait_for_health(): HTTP health check with worker count validation
- wait_for_etcd(): Wait for etcd to be ready
- wait_for_model(): Wait for model with worker count validation (replaces bash version)
- check_dynamo_health(): Parse dynamo /health response for worker counts
- check_static_router_health(): Parse static-router /workers responses
"""

import logging
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeAlias

import requests

from srtctl.core.ip_utils import url_host
from srtctl.core.readiness import ReadinessWait

logger = logging.getLogger(__name__)


# ============================================================================
# Worker Health Check Result
# ============================================================================


@dataclass
class WorkerHealthResult:
    """Result of a worker health check."""

    ready: bool
    message: str
    prefill_ready: int = 0
    prefill_expected: int = 0
    decode_ready: int = 0
    decode_expected: int = 0


# One readiness check of the endpoint at (host, port), within the limits of the wait it belongs to.
# Raises requests.RequestException while the endpoint is unreachable.
ReadinessProbe: TypeAlias = Callable[[str, int, ReadinessWait], WorkerHealthResult]


# ============================================================================
# Worker Count Parsing (moved from check_server_health.py)
# ============================================================================


def check_static_router_health(
    response_json: dict,
    expected_prefill: int,
    expected_decode: int,
) -> WorkerHealthResult:
    """Check health using a static router's /workers endpoint response.

    Expected response format:
    {
        "workers": [
            {"worker_type": "prefill", "is_healthy": true, ...},
            {"worker_type": "decode", "is_healthy": true, ...},
        ],
        "total": 3,
        "stats": {
            "prefill_count": 1,
            "decode_count": 2,
            "regular_count": 0
        }
    }

    For aggregated mode (no prefill/decode split), workers report as "regular"
    and are counted in regular_count. Pass expected_prefill=0 and use
    expected_decode for the total expected workers.

    Args:
        response_json: Parsed JSON from /workers endpoint
        expected_prefill: Expected number of prefill workers
        expected_decode: Expected number of decode workers (or agg workers)

    Returns:
        WorkerHealthResult with ready status and counts
    """
    if "stats" not in response_json:
        return WorkerHealthResult(
            ready=False,
            message=f"Key 'stats' not found in response: {response_json}",
        )

    stats = response_json["stats"]
    actual_prefill = stats.get("prefill_count", 0)
    actual_decode = stats.get("decode_count", 0)
    actual_regular = stats.get("regular_count", 0)

    # For aggregated mode, regular workers count towards decode
    # (caller passes expected_prefill=0, expected_decode=num_agg)
    effective_decode = actual_decode + actual_regular

    ready = actual_prefill >= expected_prefill and effective_decode >= expected_decode

    if ready:
        message = f"Model is ready. Have {actual_prefill} prefills and {effective_decode} decodes."
        if actual_regular > 0:
            message += f" ({actual_regular} regular workers)"
    else:
        message = (
            f"Model is not ready, waiting for "
            f"{max(0, expected_prefill - actual_prefill)} prefills and "
            f"{max(0, expected_decode - effective_decode)} decodes. "
            f"Have {actual_prefill} prefills and {effective_decode} decodes."
        )
        if actual_regular > 0:
            message += f" ({actual_regular} regular workers)"

    return WorkerHealthResult(
        ready=ready,
        message=message,
        prefill_ready=actual_prefill,
        prefill_expected=expected_prefill,
        decode_ready=effective_decode,
        decode_expected=expected_decode,
    )


def check_dynamo_health(
    response_json: dict,
    expected_prefill: int,
    expected_decode: int,
) -> WorkerHealthResult:
    """Check health using dynamo frontend /health endpoint response.

    Args:
        response_json: Parsed JSON from /health endpoint
        expected_prefill: Expected number of prefill workers
        expected_decode: Expected number of decode workers

    Returns:
        WorkerHealthResult with ready status and counts
    """
    if "instances" not in response_json:
        return WorkerHealthResult(
            ready=False,
            message=f"Key 'instances' not found in response: {response_json}",
        )

    prefill_count = 0
    decode_count = 0

    for instance in response_json["instances"]:
        if instance.get("endpoint") == "generate":
            component = instance.get("component")
            if component == "prefill":
                prefill_count += 1
            # TRTLLM decode workers are reported as "tensorrt_llm"
            elif component == "decode" or component == "tensorrt_llm":
                decode_count += 1
            elif component == "backend":
                # In aggregated mode, workers report as "backend"
                # Count them as decode (caller passes expected_prefill=0)
                decode_count += 1

    ready = prefill_count >= expected_prefill and decode_count >= expected_decode

    if ready:
        message = f"Model is ready. Have {prefill_count} prefills and {decode_count} decodes."
    else:
        message = (
            f"Model is not ready, waiting for "
            f"{expected_prefill - prefill_count} prefills and "
            f"{expected_decode - decode_count} decodes. "
            f"Have {prefill_count} prefills and {decode_count} decodes."
        )

    return WorkerHealthResult(
        ready=ready,
        message=message,
        prefill_ready=prefill_count,
        prefill_expected=expected_prefill,
        decode_ready=decode_count,
        decode_expected=expected_decode,
    )


# ============================================================================
# Port and Basic Health Waiting
# ============================================================================


def check_vllm_health(
    host: str,
    port: int,
    health_url: str,
) -> WorkerHealthResult:
    """Check a direct OpenAI-compatible server (vllm serve, sglang.launch_server) for readiness.

    /health returns HTTP 200 when the server is up; /v1/models verifies that
    the OpenAI serving stack has exposed at least one model.
    """
    models_url = f"http://{host}:{port}/v1/models"
    try:
        models_response = requests.get(models_url, timeout=5.0)
        if models_response.status_code != 200:
            return WorkerHealthResult(
                ready=False,
                message=f"/health is up but /v1/models returned {models_response.status_code}",
            )
        data = models_response.json()
        models = data.get("data", [])
        if models:
            return WorkerHealthResult(
                ready=True,
                message=f"OpenAI server ready at {health_url}; {len(models)} model(s) available",
                decode_ready=1,
                decode_expected=1,
            )
        return WorkerHealthResult(
            ready=False,
            message="vLLM /health is up but /v1/models has no models",
        )
    except Exception as e:  # noqa: BLE001
        return WorkerHealthResult(
            ready=False,
            message=f"vLLM /health is up but /v1/models check failed: {e}",
        )


def probe_json_health(
    host: str,
    port: int,
    endpoint: str,
    parse: Callable[[dict, int, int], WorkerHealthResult],
    expected_prefill: int,
    expected_decode: int,
) -> WorkerHealthResult:
    """GET ``host:port/endpoint`` and hand a 200 JSON body to ``parse``.

    The default ``probe_ready`` for frontends whose health endpoint reports worker
    counts as JSON (Dynamo ``/health``, the static routers' ``/workers``). A
    non-200 status is not ready; connection errors propagate for the caller to retry.
    """
    response = requests.get(f"http://{host}:{port}{endpoint}", timeout=5.0)
    if response.status_code != 200:
        return WorkerHealthResult(ready=False, message=f"{endpoint} returned HTTP {response.status_code}")
    return parse(response.json(), expected_prefill, expected_decode)


def probe_http_ok(
    host: str, port: int, endpoint: str, ready_message: str, *, timeout: float = 5.0
) -> WorkerHealthResult:
    """GET ``host:port/endpoint``; a 200 is ready, whatever the body. Connection errors propagate."""
    response = requests.get(f"http://{url_host(host)}:{port}{endpoint}", timeout=timeout)
    if response.status_code != 200:
        return WorkerHealthResult(ready=False, message=f"{endpoint} returned HTTP {response.status_code}")
    return WorkerHealthResult(ready=True, message=ready_message)


def probe_direct_server(host: str, port: int) -> WorkerHealthResult:
    """Readiness of a direct OpenAI server: ``/health`` must be 200, then ``/v1/models`` must list a model.

    The ``probe_ready`` of the frontends whose one worker is the public endpoint
    (direct vLLM and SGLang). Connection errors on ``/health`` propagate.
    """
    health_url = f"http://{host}:{port}/health"
    response = requests.get(health_url, timeout=5.0)
    if response.status_code != 200:
        return WorkerHealthResult(ready=False, message=f"/health returned HTTP {response.status_code}")
    return check_vllm_health(host, port, health_url)


def probe_openai_server(
    host: str,
    port: int,
    wait: ReadinessWait,
    *,
    model: str,
    require_listed: bool,
    smoke_prompt: bool,
) -> WorkerHealthResult:
    """Readiness of an OpenAI-compatible server that may have no ``/health``, or one that answers too early.

    ``/v1/models`` must list a model. With ``smoke_prompt``, a one-token chat completion
    for ``model``, the name clients will send, must then return 200; the server may accept
    a name it does not list. Without it nothing shows that the server accepts ``model``,
    so ``require_listed`` can insist that it is listed. Connection errors propagate.
    """
    base_url = f"http://{url_host(host)}:{port}"
    abandoned = WorkerHealthResult(ready=False, message="the probe was abandoned: the wait is over")
    response = wait.run(lambda: requests.get(f"{base_url}/v1/models", timeout=wait.budget(5.0)))
    if response is None:
        return abandoned
    if response.status_code != 200:
        return WorkerHealthResult(ready=False, message=f"/v1/models returned HTTP {response.status_code}")
    try:
        entries = response.json()["data"] or []  # some servers answer null until a model exists
        models = [entry["id"] for entry in entries]
    except (ValueError, KeyError, TypeError):
        return WorkerHealthResult(ready=False, message="/v1/models did not return an OpenAI model list")
    if not models:
        return WorkerHealthResult(ready=False, message="/v1/models lists no models yet")
    model = model or models[0]
    unlisted = "The server lists %s, not %r, the name benchmark clients send; set engine.served_model_name"
    if not smoke_prompt:
        if model not in models:
            wait.warn_once(unlisted, models, model)
            if require_listed:
                return WorkerHealthResult(ready=False, message=f"/v1/models lists {models}, not {model!r}")
        return WorkerHealthResult(ready=True, message=f"OpenAI server ready at {base_url}; it lists {models}")

    payload = {"model": model, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1, "stream": False}
    # The first request can take as long as loading the weights. A short timeout would keep
    # cancelling the load it waits for, so it gets all that is left of the wait.
    completion = wait.run(
        lambda: requests.post(
            f"{base_url}/v1/chat/completions", json=payload, timeout=(wait.budget(5.0), wait.budget())
        )
    )
    if completion is None:
        return abandoned
    if completion.status_code != 200:
        if 400 <= completion.status_code < 500 and model not in models:
            wait.warn_once(unlisted, models, model)
        return WorkerHealthResult(
            ready=False,
            message=f"a one-token chat completion with model {model!r} returned HTTP {completion.status_code}: "
            f"{completion.text[:200]}",
        )
    return WorkerHealthResult(ready=True, message=f"OpenAI server ready at {base_url}; model {model!r} answers")


def wait_for_port(
    host: str,
    port: int,
    timeout: float = 60.0,
    interval: float = 1.0,
    stop_event: threading.Event | None = None,
) -> bool:
    """Wait for a TCP port to become available.

    Args:
        host: Hostname or IP address
        port: Port number
        timeout: Maximum time to wait in seconds
        interval: Time between checks in seconds
        stop_event: Stops the wait early, e.g. when a critical process has exited

    Returns:
        True if port became available, False if timeout or stopped
    """
    start_time = time.time()

    while time.time() - start_time < timeout and not (stop_event is not None and stop_event.is_set()):
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except (TimeoutError, ConnectionRefusedError, OSError):
            time.sleep(interval)

    return False


def wait_for_health(
    host: str,
    port: int,
    max_attempts: int = 60,
    interval: float = 10.0,
    expected_workers: int | None = None,
    stop_event: threading.Event | None = None,
) -> bool:
    """Wait for HTTP health endpoint to return healthy status.

    Checks /health endpoint and optionally /v1/models for worker readiness.

    Args:
        host: Hostname or IP address
        port: HTTP port
        max_attempts: Maximum number of attempts
        interval: Time between attempts in seconds
        expected_workers: Expected number of workers (checks /v1/models)
        stop_event: Optional threading.Event to abort waiting

    Returns:
        True if healthy, False if timeout or aborted
    """
    health_url = f"http://{host}:{port}/health"
    models_url = f"http://{host}:{port}/v1/models"

    for attempt in range(max_attempts):
        if stop_event and stop_event.is_set():
            logger.warning("Wait aborted by stop event")
            return False

        try:
            # Check health endpoint
            response = requests.get(health_url, timeout=5.0)
            if response.status_code != 200:
                logger.debug(
                    "Health check failed (attempt %d/%d): status %d",
                    attempt + 1,
                    max_attempts,
                    response.status_code,
                )
                time.sleep(interval)
                continue

            # If expected_workers specified, check /v1/models
            if expected_workers is not None:
                try:
                    models_response = requests.get(models_url, timeout=5.0)
                    if models_response.status_code == 200:
                        data = models_response.json()
                        # Check if we have the expected number of workers
                        # The response format depends on the backend
                        models = data.get("data", [])
                        if len(models) > 0:
                            logger.info(
                                "Health check passed: %d models available",
                                len(models),
                            )
                            return True
                except Exception as e:  # noqa: BLE001
                    logger.debug("Models check failed: %s", e)
                    time.sleep(interval)
                    continue
            else:
                logger.info("Health check passed")
                return True

        except requests.exceptions.RequestException as e:
            logger.debug(
                "Health check failed (attempt %d/%d): %s",
                attempt + 1,
                max_attempts,
                e,
            )

        time.sleep(interval)

    logger.error("Health check failed after %d attempts", max_attempts)
    return False


def wait_for_etcd(
    etcd_url: str,
    max_retries: int = 60,
    interval: float = 2.0,
) -> bool:
    """Wait for etcd to be ready.

    Args:
        etcd_url: Base URL of etcd (e.g., http://node1:2379)
        max_retries: Maximum number of retries
        interval: Time between retries in seconds

    Returns:
        True if etcd is ready, False if timeout
    """
    health_url = f"{etcd_url}/health"

    for attempt in range(max_retries):
        try:
            response = requests.get(health_url, timeout=5.0)
            if response.status_code == 200:
                logger.info("etcd is ready")
                return True
        except requests.exceptions.RequestException:
            pass

        logger.debug(
            "etcd not ready (attempt %d/%d), retrying...",
            attempt + 1,
            max_retries,
        )
        time.sleep(interval)

    logger.error("etcd not ready after %d attempts", max_retries)
    return False


# ============================================================================
# Wait for Model (replaces bash wait_for_model)
# ============================================================================


def wait_for_http_endpoints(
    urls: list[str],
    poll_interval: float = 1.0,
    timeout: float = 600.0,
    report_every: float = 60.0,
    stop_event: threading.Event | None = None,
) -> bool:
    """Wait until every URL returns HTTP 200 in the same polling pass."""
    targets = list(dict.fromkeys(urls))
    if not targets:
        return True

    logger.info("Polling %d backend health endpoints every %.1fs", len(targets), poll_interval)
    start_time = time.time()
    last_report_time = start_time
    while True:
        if stop_event and stop_event.is_set():
            logger.warning("Wait for backend health endpoints aborted by stop event")
            return False
        if time.time() - start_time >= timeout:
            logger.error("Backend health endpoints did not all become ready in %.0f seconds", timeout)
            return False

        pending: list[str] = []
        for url in targets:
            try:
                response = requests.get(url, timeout=5.0)
                if response.status_code != 200:
                    pending.append(url)
            except requests.exceptions.RequestException:
                pending.append(url)

        if not pending:
            logger.info("All %d backend health endpoints are ready", len(targets))
            return True
        if time.time() - last_report_time >= report_every:
            logger.info(
                "Waiting for %d/%d backend health endpoints: %s",
                len(pending),
                len(targets),
                ", ".join(pending),
            )
            last_report_time = time.time()
        time.sleep(poll_interval)


def wait_for_model(
    host: str,
    port: int,
    n_prefill: int = 1,
    n_decode: int = 1,
    poll_interval: float = 1.0,
    timeout: float = 600.0,
    report_every: float = 60.0,
    frontend_type: str = "dynamo",
    stop_event: threading.Event | None = None,
    *,
    config: Any,
    abort_when: Callable[[], str | None] | None = None,
    probe: ReadinessProbe | None = None,
) -> bool:
    """Wait for the public endpoint to report every expected worker.

    The loop owns timing, abort, and progress logging; the frontend owns the
    probe. ``frontend.probe_ready`` performs one readiness check (a JSON worker
    count, a bare 200, the direct server's ``/health`` plus ``/v1/models``) and
    returns a ``WorkerHealthResult``; a ``requests.RequestException`` means the
    endpoint is not up yet and is retried. ``config`` is the recipe the frontend
    reads when its readiness contract depends on it.

    Args:
        host: Model server hostname or IP
        port: Model server port
        n_prefill: Expected number of prefill workers
        n_decode: Expected number of decode workers
        poll_interval: Seconds between health checks
        timeout: Maximum wait time in seconds, probes included; a probe that succeeds later does not count
        report_every: Log progress every N seconds
        frontend_type: Frontend whose probe_ready decides readiness
        stop_event: Optional threading.Event to abort waiting
        abort_when: Asked before and after every probe and several times a second between
            probes; a non-empty string is the reason the wait is pointless (a worker that
            already exited, say) and ends it with False at once instead of at ``timeout``
        probe: ``Frontend.readiness_probe`` of this run, called instead of ``frontend.probe_ready``
            with the ``ReadinessWait`` that bounds it

    Returns:
        True if model is ready with expected workers, False if timeout/aborted
    """
    from srtctl.frontends import get_frontend

    frontend = get_frontend(frontend_type)
    logger.info(
        "Polling %s readiness at http://%s:%d every %.1fs for %d prefills and %d decodes",
        frontend_type,
        host,
        port,
        poll_interval,
        n_prefill,
        n_decode,
    )

    wait = ReadinessWait(timeout, stop_event, abort_when)
    last_report_time = time.monotonic()

    def over() -> bool:
        if not wait.over:
            return False
        reason = wait.abort_reason()
        if stop_event is not None and stop_event.is_set():
            logger.warning("Wait for model aborted by stop event")
        elif reason is not None:
            logger.error("Not waiting for the model to get healthy: %s", reason)
        else:
            logger.error("Model did not get healthy in %.0f seconds", timeout)
        return True

    while not over():
        try:
            if probe is not None:
                result = probe(host, port, wait)
            else:
                result = frontend.probe_ready(host, port, n_prefill, n_decode, config)
        except requests.exceptions.RequestException as e:
            # Report connection errors periodically
            if time.monotonic() - last_report_time >= report_every:
                logger.debug("Health check failed: %s", e)
                last_report_time = time.monotonic()
        except Exception as e:  # noqa: BLE001
            logger.debug("Unexpected error during health check: %s", e)
        else:
            if result.ready:
                # The run may have stopped, the worker exited or the time run out during the probe.
                if over():
                    return False
                logger.info(result.message)
                return True
            # Report progress periodically
            if time.monotonic() - last_report_time >= report_every:
                logger.info(result.message)
                last_report_time = time.monotonic()

        wait.sleep(poll_interval)
    return False
