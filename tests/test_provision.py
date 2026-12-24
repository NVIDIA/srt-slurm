# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``core/provision.py``: the ``provision:`` schema, the three kinds, and the cache. No network."""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
from marshmallow import ValidationError

from srtctl.contract.failures import SrtFailure
from srtctl.core.provision import (
    MANIFEST_FILENAME,
    cache_root,
    cached_envs,
    collect_garbage,
    expected_prefix,
    get_provisioner,
    load_job_provision,
    provision,
    write_job_provision,
)
from srtctl.core.schema import ProvisionConfig

DIGEST = "0" * 64
PYTHON = f"{sys.version_info.major}.{sys.version_info.minor}"
needs_uv = pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")


def _spec(**settings) -> ProvisionConfig:
    return ProvisionConfig.Schema().load(settings)


def _tarball(path: Path, files: dict[str, str], *, mode: int = 0o755) -> tuple[str, str]:
    """Write a .tar.gz of ``files`` and return its ``(file:// URL, SHA-256)``."""
    with tarfile.open(path, "w:gz") as tar:
        for name, text in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(text.encode()), mode
            tar.addfile(info, io.BytesIO(text.encode()))
    return path.as_uri(), hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def server(tmp_path) -> dict:
    """A ``release`` spec of one flat archive: a server beside the backend library it loads."""
    url, sha256 = _tarball(
        tmp_path / "server.tar.gz",
        {"server-b1/fake-server": "#!/bin/sh\necho serving\n", "server-b1/libggml-cuda.so": "elf"},
    )
    return {"kind": "release", "url": url, "sha256": sha256, "binaries": ["fake-server"]}


@pytest.fixture
def scratch(tmp_path) -> Path:
    path = tmp_path / "scratch"
    path.mkdir()
    return path


class TestSchema:
    @pytest.mark.parametrize(
        ("settings", "message"),
        [
            ({"kind": "conda"}, "Unknown provision.kind 'conda'. Available: release, source, uv"),
            ({"kind": "uv", "packages": ["a==1"]}, "provision.python is required"),
            ({"kind": "uv", "python": "3.12"}, "provision.packages"),
            ({"kind": "uv", "python": "3.12", "packages": ["--pre"]}, "not pip options"),
            ({"kind": "uv", "python": "3.12", "packages": ["./src"]}, "is a directory"),
            ({"kind": "uv", "python": "3.12", "packages": ["a @ git+https://h/a@main"]}, "moving branch name"),
            ({"kind": "uv", "python": "3.12", "packages": ["a @ git+https://h/a"]}, "non-empty ref"),
            ({"kind": "uv", "python": "3.12", "packages": ["a @ git+https://tok@h/a@v1"]}, "credentials"),
            ({"kind": "uv", "python": "3.12", "packages": ["a==1"], "index_url": "https://u:p@h/s"}, "credentials"),
            ({"kind": "uv", "python": "3.12", "packages": ["a==1"], "rev": "v1"}, "does not use rev"),
            ({"kind": "release", "url": "https://h/a.tgz"}, "must be the archive's SHA-256"),
            ({"kind": "release", "url": "https://h/a.tgz", "sha256": "abc"}, "must be the archive's SHA-256"),
            ({"kind": "release", "url": "a.tgz", "sha256": DIGEST}, "https://, http:// or file://"),
            (
                {
                    "kind": "release",
                    "url": "https://h/a",
                    "sha256": DIGEST,
                    "companions": [{"url": "https://h/b", "sha256": ""}],
                },
                "companions",
            ),
            ({"kind": "source", "rev": "v1", "build_command": "make"}, "provision.repo is required"),
            ({"kind": "source", "repo": "https://h/r", "rev": "main", "build_command": "make"}, "moving branch name"),
            ({"kind": "source", "repo": "https://h/r", "rev": "v1"}, "provision.build_command is required"),
            ({"kind": "release", "url": "https://h/a", "sha256": DIGEST, "binaries": ["bin/x"]}, "command names"),
        ],
    )
    def test_what_does_not_pin_an_environment_is_rejected(self, settings, message):
        with pytest.raises(ValidationError, match=message.replace("(", r"\(")):
            _spec(**settings)

    def test_ssh_remotes_name_no_secret(self):
        _spec(kind="source", repo="ssh://git@github.com/o/r", rev="v1", build_command="make")
        _spec(kind="uv", python="3.12", packages=["a @ git+ssh://git@github.com/o/a@v1"])

    def test_unpinned_requirements_are_noted(self):
        packages = ["a", "b>=1", "c==1.2", "d[x]==1; python_version>'3.8'", "e==1.*", "f @ git+https://h/f@v1"]
        (note,) = get_provisioner("uv").notes(_spec(kind="uv", python="3.12", packages=packages))
        assert note.startswith("a, b>=1, e==1.*: no exact version")


class TestRelease:
    def test_a_flat_archive_keeps_libraries_beside_the_binary_and_on_the_library_path(self, server, scratch):
        env = provision(_spec(**server), scratch=scratch)
        assert env.prefix.parent == cache_root() / "release"
        assert subprocess.check_output([env.bin / "fake-server"], text=True) == "serving\n"
        assert (env.bin / "libggml-cuda.so").is_file()
        assert env.lib is not None and (env.lib / "libggml-cuda.so").read_text() == "elf"
        assert list(env.manifest["binaries"]) == ["fake-server"]

    def test_bin_and_lib_directories_and_companions_are_merged(self, server, scratch, tmp_path):
        url, sha256 = _tarball(tmp_path / "a.tar.gz", {"pkg/bin/tool": "#!/bin/sh\n", "pkg/lib/libtool.so.1": "a"})
        runtime, runtime_sha = _tarball(tmp_path / "b.tar.gz", {"libcudart.so.13": "cuda"})
        spec = _spec(
            kind="release", url=url, sha256=sha256, companions=[{"url": runtime, "sha256": runtime_sha}], binaries=[]
        )
        env = provision(spec, scratch=scratch)
        assert env.lib is not None
        assert {path.name for path in env.lib.iterdir()} == {"libtool.so.1", "libcudart.so.13"}
        assert (env.lib / "libcudart.so.13").read_text() == "cuda"
        assert [archive["sha256"] for archive in env.manifest["resolved"]["archives"]] == [sha256, runtime_sha]

    def test_a_digest_mismatch_is_refused_and_leaves_nothing(self, server, scratch):
        with pytest.raises(SrtFailure, match="nothing was extracted") as excinfo:
            provision(_spec(**{**server, "sha256": DIGEST}), scratch=scratch)
        assert excinfo.value.subcode == "PROVISION_FAILED"
        assert list((cache_root() / "release").iterdir()) == []

    def test_a_companion_digest_mismatch_is_refused(self, server, scratch, tmp_path):
        url, _ = _tarball(tmp_path / "b.tar.gz", {"libcudart.so.13": "cuda"})
        with pytest.raises(SrtFailure, match=f"the recipe pins {DIGEST}"):
            provision(_spec(**server, companions=[{"url": url, "sha256": DIGEST}]), scratch=scratch)
        assert cached_envs() == []

    def test_a_member_outside_the_archive_is_refused(self, scratch, tmp_path):
        url, sha256 = _tarball(tmp_path / "evil.tar.gz", {"../../evil": "x"})
        with pytest.raises(SrtFailure, match="extracting evil.tar.gz failed"):
            provision(_spec(kind="release", url=url, sha256=sha256), scratch=scratch)

    def test_a_zip_keeps_its_binaries_executable(self, scratch, tmp_path):
        archive = tmp_path / "tool.zip"
        with zipfile.ZipFile(archive, "w") as zipped:
            info = zipfile.ZipInfo("tool")
            info.external_attr = 0o755 << 16
            zipped.writestr(info, "#!/bin/sh\necho zipped\n")
        sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
        env = provision(_spec(kind="release", url=archive.as_uri(), sha256=sha256), scratch=scratch)
        assert subprocess.check_output([env.bin / "tool"], text=True) == "zipped\n"

    def test_a_missing_binary_fails_and_names_what_is_there(self, server, scratch):
        with pytest.raises(SrtFailure, match=r"does not provide llama-server in bin/ \(it has: fake-server\)"):
            provision(_spec(**{**server, "binaries": ["llama-server"]}), scratch=scratch)
        assert cached_envs() == []

    def test_a_missing_binary_of_an_environment_already_cached_fails_too(self, server, scratch):
        provision(_spec(**server), scratch=scratch).release()
        with pytest.raises(SrtFailure, match="does not provide llama-server"):
            provision(_spec(**{**server, "binaries": ["llama-server"]}), scratch=scratch)


@needs_uv
class TestUv:
    @staticmethod
    def _wheel(directory: Path, *, greeting: str = "hello") -> Path:
        """A pure-Python wheel with one console script and no dependencies."""
        directory.mkdir(exist_ok=True)
        path = directory / "srtdemo-1.0-py3-none-any.whl"
        info = "srtdemo-1.0.dist-info"
        files = {
            "srtdemo.py": f"import sys\ndef main():\n    print('{greeting}', sys.prefix)\n",
            f"{info}/METADATA": "Metadata-Version: 2.1\nName: srtdemo\nVersion: 1.0\n",
            f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
            f"{info}/entry_points.txt": "[console_scripts]\nsrtdemo = srtdemo:main\n",
        }
        with zipfile.ZipFile(path, "w") as wheel:
            for name, text in files.items():
                wheel.writestr(name, text)
            wheel.writestr(f"{info}/RECORD", "".join(f"{name},,\n" for name in [*files, f"{info}/RECORD"]))
        return path

    def test_a_console_script_runs_from_the_renamed_prefix(self, scratch, tmp_path):
        wheel = self._wheel(tmp_path / "w")
        spec = _spec(kind="uv", python=PYTHON, packages=[str(wheel)], binaries=["srtdemo"])
        env = provision(spec, scratch=scratch)
        output = subprocess.check_output([env.bin / "srtdemo"], text=True, env={"PATH": "/usr/bin:/bin"})
        assert output.split() == ["hello", str(env.prefix)]
        assert env.is_virtualenv and env.lib is None
        assert env.manifest["resolved"]["python"].startswith(PYTHON)
        assert any(line.startswith("srtdemo") for line in env.manifest["resolved"]["packages"])

    def test_the_key_follows_the_contents_of_a_local_wheel(self, tmp_path):
        first = self._wheel(tmp_path / "a")
        second = self._wheel(tmp_path / "b", greeting="bye")
        prefixes = [
            expected_prefix(_spec(kind="uv", python=PYTHON, packages=[str(wheel)]))[0] for wheel in (first, second)
        ]
        assert prefixes[0] != prefixes[1]

    def test_a_failed_install_reports_uvs_output_and_leaves_nothing(self, scratch, tmp_path):
        broken = tmp_path / "broken-1.0-py3-none-any.whl"
        broken.write_text("not a wheel")
        with pytest.raises(SrtFailure, match="uv` exited .*full output") as excinfo:
            provision(_spec(kind="uv", python=PYTHON, packages=[str(broken)]), scratch=scratch)
        assert "broken" in excinfo.value.message
        assert cached_envs() == []

    def test_a_missing_wheel_is_named(self, scratch, tmp_path):
        with pytest.raises(SrtFailure, match="gone.whl is not a file"):
            provision(_spec(kind="uv", python=PYTHON, packages=[str(tmp_path / "gone.whl")]), scratch=scratch)


@pytest.fixture
def repo(tmp_path) -> tuple[Path, str]:
    """A git repository with one commit, and that commit."""
    path = tmp_path / "repo"
    path.mkdir()
    (path / "tool.sh").write_text("#!/bin/sh\necho original\n")
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    for command in (["init", "-q"], ["add", "."], [*identity, "commit", "-qm", "one"]):
        subprocess.run(["git", *command], cwd=path, check=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
    return path, commit


class TestSource:
    BUILD = 'mkdir -p "$SRT_PREFIX/bin" && install -m 755 tool.sh "$SRT_PREFIX/bin/tool" && echo built'

    def test_a_commit_is_checked_out_patched_and_built(self, repo, scratch, tmp_path):
        path, commit = repo
        patch = tmp_path / "change.patch"
        patch.write_text(
            "--- a/tool.sh\n+++ b/tool.sh\n@@ -1,2 +1,2 @@\n #!/bin/sh\n-echo original\n+echo patched\n",
        )
        settings = {"kind": "source", "repo": path.as_uri(), "rev": commit, "build_command": self.BUILD}
        env = provision(_spec(**settings, patches=[str(patch)]), scratch=scratch)
        assert subprocess.check_output([env.bin / "tool"], text=True) == "patched\n"
        assert env.manifest["resolved"]["commit"] == commit
        plain = provision(_spec(**settings), scratch=scratch)
        assert plain.prefix != env.prefix
        assert subprocess.check_output([plain.bin / "tool"], text=True) == "original\n"

    def test_an_abbreviated_commit_and_a_tag_work(self, repo, scratch):
        path, commit = repo
        subprocess.run(["git", "tag", "v1"], cwd=path, check=True)
        for rev in (commit[:9], "v1"):
            spec = _spec(kind="source", repo=path.as_uri(), rev=rev, build_command=self.BUILD)
            assert provision(spec, scratch=scratch).manifest["resolved"]["commit"] == commit

    def test_a_build_sees_its_final_prefix_and_not_the_callers_environment(self, repo, scratch, monkeypatch):
        """An rpath or a script's interpreter line written at build time has to hold afterwards."""
        monkeypatch.setenv("CFLAGS", "-O0")
        monkeypatch.setenv("PYTHONPATH", "/leak")
        path, commit = repo
        build = f'{self.BUILD} && echo "$SRT_PREFIX ${{CFLAGS-unset}} ${{PYTHONPATH-unset}}" > "$SRT_PREFIX/seen"'
        env = provision(_spec(kind="source", repo=path.as_uri(), rev=commit, build_command=build), scratch=scratch)
        assert (env.prefix / "seen").read_text().split() == [str(env.prefix), "unset", "unset"]

    def test_a_failed_build_shows_its_output_and_leaves_nothing(self, repo, scratch):
        path, commit = repo
        build = 'mkdir -p "$SRT_PREFIX/bin"; echo "no rule to make target"; exit 2'
        with pytest.raises(SrtFailure, match="exited 2.*\n.*no rule to make target"):
            provision(_spec(kind="source", repo=path.as_uri(), rev=commit, build_command=build), scratch=scratch)
        assert cached_envs() == []

    def test_a_build_that_installs_nothing_fails(self, repo, scratch):
        path, commit = repo
        with pytest.raises(SrtFailure, match="does not provide any command in bin/"):
            provision(_spec(kind="source", repo=path.as_uri(), rev=commit, build_command="true"), scratch=scratch)

    def test_an_unpinned_rev_has_no_key_before_submission(self):
        spec = _spec(kind="source", repo="https://h/r", rev="v1", build_command="make")
        prefix, state = expected_prefix(spec)
        assert prefix is None and "the commit v1 resolves to" in state


class TestCache:
    def test_a_second_job_reuses_the_environment(self, server, scratch, tmp_path):
        first = provision(_spec(**server), scratch=scratch)
        assert expected_prefix(_spec(**server)) == (first.prefix, "cached")
        (tmp_path / "server.tar.gz").unlink()  # a rebuild would have to download it again
        second = provision(_spec(**server), scratch=scratch)
        assert second.prefix == first.prefix

    def test_an_interrupted_build_is_built_again(self, server, scratch):
        env = provision(_spec(**server), scratch=scratch)
        env.release()
        (env.prefix / ".complete").unlink()
        (env.prefix / "bin" / "fake-server").write_text("half written")
        again = provision(_spec(**server), scratch=scratch)
        assert subprocess.check_output([again.bin / "fake-server"], text=True) == "serving\n"

    def test_a_mirror_of_the_same_archive_is_the_same_environment(self, server, tmp_path):
        mirror = tmp_path / "mirror.tar.gz"
        shutil.copy(tmp_path / "server.tar.gz", mirror)
        assert expected_prefix(_spec(**server))[0] == expected_prefix(_spec(**{**server, "url": mirror.as_uri()}))[0]

    def test_ephemeral_lives_in_the_scratch_directory(self, server, scratch):
        env = provision(_spec(**server, policy="ephemeral"), scratch=scratch)
        assert env.prefix.is_relative_to(scratch)
        assert not cache_root().exists()

    def test_gc_keeps_what_a_job_holds(self, server, scratch):
        env = provision(_spec(**server), scratch=scratch)
        result = collect_garbage(unused_before=None)
        assert result.removed == [] and [kept.key for kept in result.in_use] == [env.prefix.name]
        env.release()
        assert [gone.key for gone, _ in collect_garbage(unused_before=None).removed] == [env.prefix.name]
        assert not env.prefix.exists()

    def test_gc_removes_staging_left_by_a_killed_build_but_not_a_live_one(self, server, scratch):
        env = provision(_spec(**server), scratch=scratch)
        env.release()
        staging = env.prefix.parent / f".staging-{env.prefix.name}-x"
        staging.mkdir()
        lock = os.open(cache_root() / ".locks" / f"release-{env.prefix.name}", os.O_RDWR)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            collect_garbage(unused_before=None)
            assert staging.exists() and env.prefix.exists()
        finally:
            os.close(lock)
        collect_garbage(unused_before=None)
        assert not staging.exists() and not env.prefix.exists()

    def test_the_manifest_describes_the_environment(self, server, scratch):
        env = provision(_spec(**server), scratch=scratch)
        manifest = json.loads((env.prefix / MANIFEST_FILENAME).read_text())
        assert manifest == env.manifest
        assert manifest["kind"] == "release" and manifest["spec_hash"].startswith(env.prefix.name)
        assert manifest["binaries"]["fake-server"] == hashlib.sha256(b"#!/bin/sh\necho serving\n").hexdigest()
        assert {"created", "last_used"} <= set(manifest)


def test_the_lockfile_records_what_the_job_ran_from(server, scratch, tmp_path):
    from srtctl.core.lockfile import build_lock_section
    from tests.test_launcher import SINGLE_NODE_DISAGG, _config

    config = _config(tmp_path, SINGLE_NODE_DISAGG)
    assert load_job_provision(tmp_path) is None
    assert "provision" not in build_lock_section(config, resolved_log_dir=tmp_path)
    write_job_provision(tmp_path, {"server": provision(_spec(**server), scratch=scratch).manifest})
    recorded = build_lock_section(config, resolved_log_dir=tmp_path)["provision"]
    assert recorded["server"]["resolved"]["archives"][0]["sha256"] == server["sha256"]
