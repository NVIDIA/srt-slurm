# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``core/host_lease.py``: one host job per machine, and occupied ports."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys

import pytest

from srtctl.contract.failures import FailureCode, SrtFailure
from srtctl.core.host_lease import (
    acquire_host_lease,
    host_lease_holder,
    lease_path,
    port_in_use,
    ports_in_use,
    require_free_ports,
)

HOLD_LEASE = """
import sys, time
from srtctl.core.host_lease import acquire_host_lease
exclusive = sys.argv[1:] != ["shared"]
lease = acquire_host_lease(job_id="host-other", recipe_name="other", gpus=[0], exclusive=exclusive)
print("held", flush=True)
time.sleep(60)
"""


@pytest.fixture
def listener():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        yield server.getsockname()[1]


class TestLease:
    def test_metadata_says_who_holds_the_machine(self):
        lease = acquire_host_lease(job_id="host-1", recipe_name="qwen", gpus=(0, 1))
        holder = json.loads(lease_path().read_text())
        started = holder.pop("started_at")
        assert started.endswith("Z")
        assert holder == {
            "job_id": "host-1",
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "recipe_name": "qwen",
            "gpus": [0, 1],
        }
        assert (host_lease_holder() or {})["job_id"] == "host-1"
        lease.release()

    def test_another_process_holding_it_is_named(self):
        with subprocess.Popen([sys.executable, "-c", HOLD_LEASE], stdout=subprocess.PIPE, text=True) as other:
            try:
                assert other.stdout is not None and other.stdout.readline() == "held\n"
                with pytest.raises(SrtFailure, match=rf"job host-other \(pid {other.pid}, recipe other") as excinfo:
                    acquire_host_lease(job_id="host-2", recipe_name="mine", gpus=())
                assert excinfo.value.code is FailureCode.PREFLIGHT_FAILED
                assert excinfo.value.subcode == "HOST_BUSY"
                assert "--allow-shared-host" in excinfo.value.message
            finally:
                other.send_signal(signal.SIGKILL)
        # The kernel released it with the process; what it wrote is stale and does not count.
        assert json.loads(lease_path().read_text())["job_id"] == "host-other"
        assert host_lease_holder() is None
        lease = acquire_host_lease(job_id="host-2", recipe_name="mine", gpus=())
        assert json.loads(lease_path().read_text())["job_id"] == "host-2"
        lease.release()

    def test_release_frees_it_and_can_be_repeated(self):
        lease = acquire_host_lease(job_id="host-1", recipe_name="r", gpus=())
        lease.release()
        lease.release()
        assert lease_path().read_text() == "" and host_lease_holder() is None
        acquire_host_lease(job_id="host-2", recipe_name="r", gpus=()).release()

    def test_garbage_in_the_file_is_ignored(self):
        lease_path().parent.mkdir(parents=True)
        lease_path().write_text("{not json")
        acquire_host_lease(job_id="host-1", recipe_name="r", gpus=()).release()

    def test_a_child_process_does_not_keep_it(self):
        """An engine that outlives the orchestrator must not block the next job through an inherited lock."""
        lease = acquire_host_lease(job_id="host-1", recipe_name="r", gpus=())
        with subprocess.Popen(["sleep", "30"]) as child:
            lease.release()
            assert host_lease_holder() is None
            child.kill()

    def test_an_unusable_directory_is_explained(self, monkeypatch, tmp_path):
        (tmp_path / "file").write_text("")
        monkeypatch.setenv("SRTCTL_LEASE_DIR", str(tmp_path / "file" / "leases"))
        with pytest.raises(SrtFailure, match="Set SRTCTL_LEASE_DIR to a writable local directory"):
            acquire_host_lease(job_id="host-1", recipe_name="r", gpus=())


class TestSharedLease:
    """Jobs started with ``--allow-shared-host`` run beside each other, and keep an exclusive one out."""

    def test_an_exclusive_job_is_refused_while_a_shared_one_runs(self):
        with subprocess.Popen([sys.executable, "-c", HOLD_LEASE, "shared"], stdout=subprocess.PIPE, text=True) as other:
            try:
                assert other.stdout is not None and other.stdout.readline() == "held\n"
                assert (host_lease_holder() or {})["pid"] == other.pid
                with pytest.raises(SrtFailure, match=rf"job host-other \(pid {other.pid}, recipe other") as excinfo:
                    acquire_host_lease(job_id="host-2", recipe_name="mine", gpus=())
                assert excinfo.value.subcode == "HOST_BUSY"
            finally:
                other.send_signal(signal.SIGKILL)
        # Killed, so it left its file behind, which no longer counts.
        assert host_lease_holder() is None
        acquire_host_lease(job_id="host-2", recipe_name="mine", gpus=()).release()

    def test_shared_jobs_coexist_and_the_last_one_frees_the_machine(self):
        first = acquire_host_lease(job_id="host-1", recipe_name="a", gpus=(0,), exclusive=False)
        second = acquire_host_lease(job_id="host-2", recipe_name="b", gpus=(1,), exclusive=False)
        first.release()
        assert (host_lease_holder() or {})["job_id"] == "host-2"
        with pytest.raises(SrtFailure, match="job host-2"):
            acquire_host_lease(job_id="host-3", recipe_name="c", gpus=())
        second.release()
        second.release()
        assert host_lease_holder() is None
        acquire_host_lease(job_id="host-3", recipe_name="c", gpus=()).release()

    def test_a_shared_job_that_started_beside_an_exclusive_one_is_seen_after_it(self, caplog):
        exclusive = acquire_host_lease(job_id="host-1", recipe_name="a", gpus=())
        shared = acquire_host_lease(job_id="host-2", recipe_name="b", gpus=(), exclusive=False)
        assert "Sharing this machine with job host-1" in caplog.text
        exclusive.release()
        with pytest.raises(SrtFailure, match="job host-2"):
            acquire_host_lease(job_id="host-3", recipe_name="c", gpus=())
        shared.release()
        assert host_lease_holder() is None

    def test_an_unusable_directory_does_not_stop_a_shared_job(self, monkeypatch, tmp_path, caplog):
        (tmp_path / "file").write_text("")
        monkeypatch.setenv("SRTCTL_LEASE_DIR", str(tmp_path / "file" / "leases"))
        acquire_host_lease(job_id="host-1", recipe_name="r", gpus=(), exclusive=False).release()
        assert "exclusive jobs will not see it" in caplog.text


class TestPorts:
    def test_a_listener_is_found_and_named(self, listener):
        assert port_in_use(listener)
        with pytest.raises(SrtFailure, match=rf"port {listener} \(public endpoint\)") as excinfo:
            require_free_ports({listener: "public endpoint"})
        assert excinfo.value.subcode == "PORT_IN_USE"
        assert f"lsof -nP -iTCP:{listener}" in excinfo.value.message

    def test_a_listener_on_every_address_is_found(self):
        with socket.socket() as server:
            server.bind(("0.0.0.0", 0))
            server.listen()
            assert port_in_use(server.getsockname()[1])

    def test_an_ipv6_only_listener_is_found(self):
        try:
            server = socket.socket(socket.AF_INET6)
            server.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            server.bind(("::1", 0))
        except OSError:
            pytest.skip("no IPv6 loopback")
        with server:
            server.listen()
            assert port_in_use(server.getsockname()[1])

    def test_a_port_is_free_as_soon_as_its_server_is_gone(self):
        """Its last connections linger in TIME_WAIT, which does not stop the next server either."""
        with socket.socket() as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind(("127.0.0.1", 0))
            server.listen()
            port = server.getsockname()[1]
            with socket.create_connection(("127.0.0.1", port)) as client:
                connection, _ = server.accept()
                connection.close()
                client.recv(1)
        assert ports_in_use({port: "x"}) == {}
        require_free_ports({port: "x"})
