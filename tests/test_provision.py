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
import threading
import time
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from marshmallow import ValidationError

from srtctl.contract.failures import SrtFailure
from srtctl.core import provision as provision_module
from srtctl.core.provision import (
    MANIFEST_FILENAME,
    cache_root,
    cached_envs,
    collect_garbage,
    expected_prefix,
    get_provisioner,
    load_job_provision,
    provision,
    remove_tree,
    write_job_provision,
)
from srtctl.core.schema import ProvisionConfig

DIGEST = "0" * 64
PYTHON = f"{sys.version_info.major}.{sys.version_info.minor}"
needs_uv = pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")


def _spec(**settings) -> ProvisionConfig:
    return ProvisionConfig.Schema().load(settings)


def _tarball(
    path: Path, files: dict[str, str], *, mode: int = 0o755, links: dict[str, str] | None = None
) -> tuple[str, str]:
    """Write a .tar.gz of ``files`` and symlinks ``links`` and return its ``(file:// URL, SHA-256)``."""
    with tarfile.open(path, "w:gz") as tar:
        for name, text in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(text.encode()), mode
            tar.addfile(info, io.BytesIO(text.encode()))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(name)
            info.type, info.linkname = tarfile.SYMTYPE, target
            tar.addfile(info)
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
            ({"kind": "uv", "python": "3.12", "packages": ["a @ file:///src/a"]}, "is a directory"),
            ({"kind": "uv", "python": "3.12", "packages": ["a @ file://host/a.whl"]}, "file on another host"),
            ({"kind": "uv", "python": "3.12", "packages": ["a @ git+https://h/a@main"]}, "moving branch name"),
            (
                {"kind": "uv", "python": "3.12", "packages": ["a @ git+https://h/a@main; python_version>'3'"]},
                "moving branch name",
            ),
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

    def test_a_url_without_a_digest_is_noted(self):
        url = "https://h/a-1-py3-none-any.whl"
        packages = [f"a @ {url}", f"b@{url}#sha256={DIGEST}", "c @ git+https://h/c@v1; python_version>'3.8'", "d==1"]
        (note,) = get_provisioner("uv").notes(_spec(kind="uv", python="3.12", packages=packages))
        assert note.startswith(f"a @ {url}: the URL has no #sha256=<digest>")

    def test_only_an_unpinned_rev_needs_the_network(self):
        source = {"kind": "source", "repo": "https://h/r", "build_command": "make"}
        assert get_provisioner("source").unpinned_reason(_spec(**source, rev="v1")) is not None
        assert get_provisioner("source").unpinned_reason(_spec(**source, rev="v1", sha="a" * 40)) is None
        assert get_provisioner("uv").unpinned_reason(_spec(kind="uv", python="3.12", packages=["a"])) is None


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

    @pytest.mark.parametrize("name", ["../../evil", "/tmp/evil", "bin/../../evil"])
    def test_a_zip_member_outside_the_archive_is_refused(self, scratch, tmp_path, name):
        """``ZipFile.extract`` drops such parts of a name and would install the member somewhere else."""
        archive = tmp_path / "evil.zip"
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr("bin/tool", "#!/bin/sh\n")
            zipped.writestr(name, "x")
        sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
        with pytest.raises(SrtFailure, match="contains a path outside it") as excinfo:
            provision(_spec(kind="release", url=archive.as_uri(), sha256=sha256), scratch=scratch)
        assert excinfo.value.subcode == "PROVISION_FAILED" and cached_envs() == []

    def test_a_symlink_that_leaves_the_environment_is_refused(self, scratch, tmp_path):
        """It stays inside the archive, which the tar filter checks, until the wrapper directories are dropped."""
        files, links = {"a/b/bin/tool": "#!/bin/sh\n"}, {"a/b/bin/up": "../../../x"}
        url, sha256 = _tarball(tmp_path / "evil.tar.gz", files, links=links)
        with pytest.raises(SrtFailure, match="bin/up is a symlink out of the environment"):
            provision(_spec(kind="release", url=url, sha256=sha256), scratch=scratch)
        assert cached_envs() == []

    def test_a_symlink_is_no_wrapper_directory(self, tmp_path):
        """Dropping it would install what it points at. The tar filter lets none out of the archive; this does not rely on it."""
        outside, tree = tmp_path / "outside", tmp_path / "tree"
        for directory in (outside, tree):
            directory.mkdir()
        (outside / "mine").write_text("x")
        (tree / "wrapper").symlink_to(outside)
        with pytest.raises(SrtFailure, match="bin/wrapper is a symlink out of the environment"):
            provision_module._install_tree(tree, tmp_path / "prefix")
        assert (outside / "mine").exists()

    def test_a_symlink_inside_the_environment_is_kept(self, scratch, tmp_path):
        files = {"pkg/bin/tool": "#!/bin/sh\n", "pkg/lib/liba.so.1": "elf"}
        url, sha256 = _tarball(tmp_path / "a.tar.gz", files, links={"pkg/lib/liba.so": "liba.so.1"})
        env = provision(_spec(kind="release", url=url, sha256=sha256), scratch=scratch)
        assert env.lib is not None and (env.lib / "liba.so").read_text() == "elf"

    @pytest.mark.parametrize("layout", ["directory", "flat"])
    def test_a_companion_is_not_installed_through_a_symlink(self, scratch, tmp_path, layout):
        name = "lib" if layout == "directory" else "bin"
        files = {"tool/x": "#!/bin/sh\n", "tool/y": "", "bin/tool": "#!/bin/sh\n"}
        if layout == "flat":
            files.pop("bin/tool")
        url, sha256 = _tarball(tmp_path / "a.tar.gz", files, links={name: "tool", "lib64": "tool"})
        companion = {"lib/libcuda.so": "elf", "bin/z": ""} if layout == "directory" else {"p": "", "q": ""}
        other, other_sha = _tarball(tmp_path / "b.tar.gz", companion)
        spec = _spec(kind="release", url=url, sha256=sha256, companions=[{"url": other, "sha256": other_sha}])
        with pytest.raises(SrtFailure, match=f"directory {name}/ where an earlier one installed a symlink"):
            provision(spec, scratch=scratch)

    def test_a_connection_cut_during_a_download_is_a_provision_failure(self, scratch):
        import http.client

        response = MagicMock()
        response.__enter__.return_value.read.side_effect = http.client.IncompleteRead(b"half", 100)
        spec = _spec(kind="release", url="https://h/a.tar.gz", sha256=DIGEST)
        with (
            patch("srtctl.core.provision.urllib.request.urlopen", return_value=response),
            pytest.raises(SrtFailure, match="downloading https://h/a.tar.gz failed: IncompleteRead") as excinfo,
        ):
            provision(spec, scratch=scratch)
        assert excinfo.value.subcode == "PROVISION_FAILED" and cached_envs() == []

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


class TestFindUv:
    @staticmethod
    def _executable(path: Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n")
        path.chmod(0o755)
        return str(path)

    @pytest.fixture
    def homes(self, tmp_path, monkeypatch) -> tuple[str, str]:
        """A uv on PATH and one where the standalone installer puts it."""
        on_path, installed = (self._executable(tmp_path / name / "uv") for name in ("path", "home/.local/bin"))
        monkeypatch.setenv("PATH", str(tmp_path / "path"))
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.delenv("SRTCTL_UV_BIN", raising=False)
        return on_path, installed

    def test_the_named_executable_comes_first(self, homes, tmp_path, monkeypatch):
        named = self._executable(tmp_path / "opt" / "uv-0.9")
        monkeypatch.setenv("SRTCTL_UV_BIN", named)
        assert provision_module.find_uv() == named

    @pytest.mark.parametrize("value", [None, "", "/nowhere/uv"])
    def test_without_one_it_is_looked_up_as_before(self, homes, tmp_path, monkeypatch, value):
        if value is not None:
            monkeypatch.setenv("SRTCTL_UV_BIN", value)
        on_path, installed = homes
        assert provision_module.find_uv() == on_path
        Path(on_path).unlink()
        assert provision_module.find_uv() == installed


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

    def test_the_uv_named_by_the_environment_builds_it(self, scratch, tmp_path, monkeypatch):
        """An executable of any name, which wins over the ``uv`` on PATH."""
        uv, calls = shutil.which("uv"), tmp_path / "calls"
        named = tmp_path / "uv-custom"
        named.write_text(f'#!/bin/sh\necho "$1" >> "{calls}"\nexec "{uv}" "$@"\n')
        named.chmod(0o755)
        monkeypatch.setenv("SRTCTL_UV_BIN", str(named))
        wheel = self._wheel(tmp_path / "w")
        env = provision(_spec(kind="uv", python=PYTHON, packages=[str(wheel)], binaries=["srtdemo"]), scratch=scratch)
        assert (env.bin / "srtdemo").is_file()
        assert calls.read_text().split() == ["venv", "pip", "pip"]

    def test_the_key_follows_the_contents_of_a_local_wheel(self, tmp_path):
        first = self._wheel(tmp_path / "a")
        second = self._wheel(tmp_path / "b", greeting="bye")
        prefixes = [
            expected_prefix(_spec(kind="uv", python=PYTHON, packages=[str(wheel)]))[0] for wheel in (first, second)
        ]
        assert prefixes[0] != prefixes[1]

    @pytest.mark.parametrize("spelling", ["srtdemo @ {uri}", "srtdemo@{uri}", "srtdemo @ {uri} ; python_version>'3'"])
    def test_the_key_follows_a_wheel_named_by_a_file_url(self, tmp_path, scratch, spelling):
        wheel = self._wheel(tmp_path / "with space")
        package = spelling.format(uri=wheel.as_uri())
        spec = _spec(kind="uv", python=PYTHON, packages=[package], binaries=["srtdemo"])
        first = provision(spec, scratch=scratch)
        assert subprocess.check_output([first.bin / "srtdemo"], text=True).startswith("hello")
        self._wheel(tmp_path / "with space", greeting="bye")
        second = provision(spec, scratch=scratch)
        assert second.prefix != first.prefix
        assert subprocess.check_output([second.bin / "srtdemo"], text=True).startswith("bye")

    def test_a_marker_applies_to_a_local_wheel(self, tmp_path, scratch):
        wheel = self._wheel(tmp_path / "w")
        spec = _spec(kind="uv", python=PYTHON, packages=[f"srtdemo @ {wheel.as_uri()}; python_version<'3'"])
        assert not (provision(spec, scratch=scratch).bin / "srtdemo").exists()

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

    def test_an_unmerged_pull_request_is_fetched_by_its_ref(self, repo, scratch):
        """No branch or tag reaches its commit, and a server need not serve a commit by its (short) SHA."""
        path, _ = repo
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
        (path / "tool.sh").write_text("#!/bin/sh\necho proposed\n")
        subprocess.run([*git, "commit", "-qam", "two"], cwd=path, check=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
        subprocess.run(["git", "update-ref", "refs/pull/7/head", commit], cwd=path, check=True)
        subprocess.run(["git", "reset", "-q", "--hard", "HEAD~1"], cwd=path, check=True)
        spec = _spec(
            kind="source", repo=path.as_uri(), rev="refs/pull/7/head", sha=commit[:9], build_command=self.BUILD
        )
        env = provision(spec, scratch=scratch)
        assert env.manifest["resolved"]["commit"] == commit
        assert subprocess.check_output([env.bin / "tool"], text=True) == "proposed\n"

    def test_a_build_that_only_links_to_its_checkout_fails(self, repo, scratch):
        """The checkout is deleted after the build, and the link with it stops working."""
        path, commit = repo
        build = 'chmod +x tool.sh && mkdir -p "$SRT_PREFIX/bin" && ln -s "$PWD/tool.sh" "$SRT_PREFIX/bin/tool"'
        spec = _spec(kind="source", repo=path.as_uri(), rev=commit, build_command=build)
        with pytest.raises(SrtFailure, match="incomplete: tool is missing"):
            provision(spec, scratch=scratch)
        assert [env.manifest for env in cached_envs()] == [None]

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

    @pytest.mark.parametrize("damage", ["deleted", "changed", "not executable"])
    def test_a_damaged_environment_is_built_again(self, server, scratch, caplog, damage):
        env = provision(_spec(**server), scratch=scratch)
        env.release()
        binary = env.bin / "fake-server"
        if damage == "deleted":
            binary.unlink()
        elif damage == "changed":
            binary.write_text("#!/bin/sh\necho tampered\n")
        else:
            binary.chmod(0o644)
        assert "cached but damaged" in expected_prefix(_spec(**server))[1]
        again = provision(_spec(**server), scratch=scratch)
        assert again.prefix == env.prefix and "building it again" in caplog.text
        assert subprocess.check_output([again.bin / "fake-server"], text=True) == "serving\n"

    def test_a_damaged_environment_that_a_job_runs_from_is_left_alone(self, server, scratch, monkeypatch):
        monkeypatch.setattr(provision_module, "_CONDEMN_SECONDS", 0)
        env = provision(_spec(**server), scratch=scratch)
        (env.bin / "fake-server").unlink()
        with pytest.raises(SrtFailure, match="is damaged and another job is running from it"):
            provision(_spec(**server), scratch=scratch)
        assert (env.bin / "libggml-cuda.so").exists()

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
        (staging / "partial").write_text("x" * 100)
        lock = os.open(cache_root() / ".locks" / f"release-{env.prefix.name}.build", os.O_RDWR | os.O_CREAT)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            kept = collect_garbage(unused_before=None)
            assert staging.exists() and env.prefix.exists()
            assert kept.removed == [] and [item.prefix for item in kept.in_use] == [env.prefix, staging]
        finally:
            os.close(lock)
        planned = collect_garbage(unused_before=None, dry_run=True)
        assert staging.exists() and env.prefix.exists()
        assert (staging, 100) in [(item.prefix, size) for item, size in planned.removed]
        assert collect_garbage(unused_before=None) == planned
        assert not staging.exists() and not env.prefix.exists()

    def test_gc_touches_only_what_srtctl_made(self, server, scratch, tmp_path):
        """A cache root can be shared: ``~/.local/share`` has uv's own tools in ``uv/tools``."""
        provision(_spec(**server), scratch=scratch).release()
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        foreign = [
            cache_root() / "uv" / name for name in ("tools", "0123456789ABCDEF", "0123456789abcdef0", ".staging-x")
        ]
        for directory in foreign:
            directory.mkdir(parents=True)
            (directory / "keep").write_text("")
        for link in (cache_root() / "uv" / "0123456789abcdef", cache_root() / "uv" / ".staging-0123456789abcdef-x"):
            link.symlink_to(elsewhere)
            foreign.append(link)
        assert [env.kind for env in cached_envs()] == ["release"]
        assert [env.kind for env, _ in collect_garbage(unused_before=None).removed] == ["release"]
        assert all(directory.exists() for directory in foreign)

    def test_gc_keeps_what_a_job_used_after_it_was_listed(self, server, scratch, monkeypatch):
        from contextlib import contextmanager
        from datetime import datetime, timedelta, timezone

        env = provision(_spec(**server), scratch=scratch)
        env.release()
        path = env.prefix / MANIFEST_FILENAME
        path.write_text(json.dumps({**env.manifest, "last_used": "2020-01-01T00:00:00Z"}))
        claimed = provision_module._claimed

        @contextmanager
        def used_meanwhile(root, kind, key):
            provision(_spec(**server), scratch=scratch).release()
            with claimed(root, kind, key) as free:
                yield free

        monkeypatch.setattr(provision_module, "_claimed", used_meanwhile)
        result = collect_garbage(unused_before=datetime.now(timezone.utc) - timedelta(days=30))
        assert result.removed == result.in_use == [] and env.prefix.exists()

    def test_the_manifest_describes_the_environment(self, server, scratch):
        env = provision(_spec(**server), scratch=scratch)
        manifest = json.loads((env.prefix / MANIFEST_FILENAME).read_text())
        assert manifest == env.manifest
        assert manifest["kind"] == "release" and manifest["spec_hash"].startswith(env.prefix.name)
        assert manifest["binaries"]["fake-server"] == hashlib.sha256(b"#!/bin/sh\necho serving\n").hexdigest()
        assert {"created", "last_used"} <= set(manifest)


def _wait_for(condition, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


class TestConcurrentBuilds:
    def test_a_job_that_waits_for_a_build_does_not_wait_for_the_job_that_ran_it(self, repo, tmp_path, caplog):
        path, commit = repo
        started, go = tmp_path / "started", tmp_path / "go"
        build = f"touch {started}; while [ ! -e {go} ]; do sleep 0.02; done; {TestSource.BUILD}; echo x >> {tmp_path / 'builds'}"
        spec = _spec(kind="source", repo=path.as_uri(), rev=commit, build_command=build)
        envs = []

        def job(name: str) -> None:
            (tmp_path / name).mkdir()
            envs.append(provision(spec, scratch=tmp_path / name))  # and never released: the job runs on

        first, second = (threading.Thread(target=job, args=(name,), daemon=True) for name in ("one", "two"))
        with caplog.at_level("INFO"):
            first.start()
            _wait_for(started.exists)
            second.start()
            _wait_for(lambda: "waiting for another job that builds" in caplog.text)
            assert envs == []
            go.touch()
            for thread in (first, second):
                thread.join(timeout=20)
        assert len(envs) == 2 and envs[0].prefix == envs[1].prefix
        assert (tmp_path / "builds").read_text() == "x\n"
        assert collect_garbage(unused_before=None).removed == []

    @pytest.mark.parametrize("escape", ["", "setsid "], ids=["process group", "session of its own"])
    def test_a_retry_waits_for_the_builder_a_killed_job_left_behind(self, repo, scratch, tmp_path, escape, caplog):
        """The orphan writes into the final prefix, so a build beside it could end with the orphan's files."""
        path, commit = repo
        orphan, go, done = tmp_path / "orphan", tmp_path / "go", tmp_path / "done"
        late = f'while [ ! -e {go} ]; do sleep 0.02; done; mkdir -p "$SRT_PREFIX/bin"; '
        late += f'printf "#!/bin/sh\\necho stale\\n" > "$SRT_PREFIX/bin/tool"; touch {done}'
        build = f"if [ -e {orphan} ]; then test -e {done}; {TestSource.BUILD}; else touch {orphan}; {escape}sh -c '{late}'; fi"
        settings = {"kind": "source", "repo": path.as_uri(), "rev": commit, "build_command": build}
        script = (
            "import json, sys; from pathlib import Path\n"
            "from srtctl.core.provision import provision; from srtctl.core.schema import ProvisionConfig\n"
            "provision(ProvisionConfig.Schema().load(json.loads(sys.argv[1])), scratch=Path(sys.argv[2]))\n"
        )
        with subprocess.Popen([sys.executable, "-c", script, json.dumps(settings), str(tmp_path)]) as job:
            _wait_for(orphan.exists)
            job.kill()
        envs = []
        retry = threading.Thread(target=lambda: envs.append(provision(_spec(**settings), scratch=scratch)), daemon=True)
        with caplog.at_level("INFO"):
            retry.start()
            _wait_for(lambda: "left of an interrupted build" in caplog.text)
            assert [kept.key for kept in collect_garbage(unused_before=None).in_use]  # gc keeps its hands off too
            go.touch()
            retry.join(timeout=20)
        assert done.exists() and len(envs) == 1
        assert subprocess.check_output([envs[0].bin / "tool"], text=True) == "original\n"


class TestRemoveTree:
    def test_read_only_files_and_directories_go(self, tmp_path):
        tree = tmp_path / "tree"
        (tree / "mod" / "deep").mkdir(parents=True)
        (tree / "mod" / "deep" / "file").write_text("x")
        (tree / "mod" / "deep" / "file").chmod(0o444)
        (tree / "mod" / "deep").chmod(0o000)
        (tree / "mod").chmod(0o500)
        remove_tree(tree)
        assert not tree.exists()

    def test_what_a_symlink_points_at_is_not_touched(self, tmp_path):
        mine = tmp_path / "mine"
        mine.mkdir(mode=0o750)
        (mine / "file").write_text("x")
        tree = tmp_path / "tree"
        tree.mkdir()
        (tree / "alias").symlink_to(mine)
        remove_tree(tree)
        assert not tree.exists() and (mine / "file").exists() and mine.stat().st_mode & 0o777 == 0o750


def test_the_lockfile_records_what_the_job_ran_from(server, scratch, tmp_path):
    from srtctl.core.lockfile import build_lock_section
    from tests.test_launcher import SINGLE_NODE_DISAGG, _config

    config = _config(tmp_path, SINGLE_NODE_DISAGG)
    assert load_job_provision(tmp_path) is None
    assert "provision" not in build_lock_section(config, resolved_log_dir=tmp_path)
    write_job_provision(tmp_path, {"server": provision(_spec(**server), scratch=scratch).manifest})
    recorded = build_lock_section(config, resolved_log_dir=tmp_path)["provision"]
    assert recorded["server"]["resolved"]["archives"][0]["sha256"] == server["sha256"]
