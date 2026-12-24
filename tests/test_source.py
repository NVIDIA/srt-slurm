# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the shared ``source:`` shape: validation, ref pinning, and the Dynamo mapping."""

from __future__ import annotations

import subprocess
import traceback
from unittest.mock import MagicMock, patch

import pytest
import yaml
from marshmallow import ValidationError

from srtctl.core.schema import DynamoConfig, SrtConfig
from srtctl.core.source import (
    DynamoSourceConfig,
    SourceConfig,
    is_commit_sha,
    pin_source_revs,
    redact_credentials,
    resolve_rev,
)
from srtctl.core.yaml_utils import dump_yaml_with_comments, load_yaml_text_with_comments

SHA = "2ecbdfdf192c69c02c6d21e931d20d3b4a0bb64a"
UPSTREAM = "https://github.com/ai-dynamo/dynamo.git"


# --- SourceConfig -------------------------------------------------------------------


def test_is_commit_sha() -> None:
    assert is_commit_sha(SHA)
    assert is_commit_sha("abc1234")
    assert is_commit_sha("abc123")  # legacy recipes use short hashes
    assert not is_commit_sha("v1.4.2")
    assert not is_commit_sha("refs/pull/14000/head")
    assert not is_commit_sha("main")


def test_source_config_rules() -> None:
    src = SourceConfig(git="https://example.com/r", rev="refs/pull/1/head")
    assert src.checkout == "refs/pull/1/head"
    assert SourceConfig(git="https://example.com/r", rev="v1", sha=SHA).checkout == SHA
    for rev in ("main", "master", "HEAD", " "):
        with pytest.raises(ValidationError, match="rev must be"):
            SourceConfig(git="https://example.com/r", rev=rev)
    with pytest.raises(ValidationError, match="sha must be a commit SHA"):
        SourceConfig(git="https://example.com/r", rev="v1", sha="not-a-sha")
    with pytest.raises(ValidationError, match="git must be"):
        SourceConfig(git="", rev="v1")


# --- resolve_rev ---------------------------------------------------------------------


def _ls_remote(stdout: str, returncode: int = 0) -> MagicMock:
    result = MagicMock()
    result.returncode = returncode
    result.stdout = stdout
    result.stderr = "" if returncode == 0 else "fatal: repository not found"
    return result


def test_resolve_rev_returns_sha_unchanged_without_network() -> None:
    with patch("srtctl.core.source.subprocess.run") as run:
        assert resolve_rev(UPSTREAM, SHA) == SHA
    run.assert_not_called()


@pytest.fixture
def tagged_repo(tmp_path) -> tuple[str, str, str]:
    """A repository whose first commit is tagged ``b12464``, as llama.cpp tags its releases: ``(url, tagged, head)``."""
    path = tmp_path / "engine"
    path.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]

    def commit(message: str) -> str:
        subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", message], cwd=path, check=True)
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()

    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    tagged = commit("release")
    subprocess.run([*git, "tag", "b12464"], cwd=path, check=True)
    return path.as_uri(), tagged, commit("later")


def test_a_tag_that_looks_like_a_short_sha_is_resolved(tagged_repo) -> None:
    url, tagged, head = tagged_repo
    assert is_commit_sha("b12464")  # the shape alone cannot tell
    assert resolve_rev(url, "b12464") == tagged
    assert resolve_rev(url, head[:9]) == head[:9]  # no such tag: an abbreviated SHA, as before
    document = {"runtime": {"git": url, "rev": "b12464"}, "dynamo": {"source": {"git": url, "rev": head[:9]}}}
    assert pin_source_revs(document) == [f"runtime: b12464 -> {tagged}"]
    assert document["runtime"]["sha"] == tagged and "sha" not in document["dynamo"]["source"]


def test_a_short_sha_is_not_guessed_when_the_repository_cannot_be_asked(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="git ls-remote"):
        resolve_rev((tmp_path / "gone").as_uri(), "b12464")


def test_resolve_rev_prefers_peeled_tag_and_handles_pr_refs() -> None:
    tag_obj, commit = "1" * 40, "2" * 40
    with patch(
        "srtctl.core.source.subprocess.run",
        return_value=_ls_remote(f"{tag_obj}\trefs/tags/v1.4.2\n{commit}\trefs/tags/v1.4.2^{{}}\n"),
    ) as run:
        assert resolve_rev(UPSTREAM, "v1.4.2") == commit
    cmd = run.call_args.args[0]
    assert cmd[:4] == ["git", "-c", "http.version=HTTP/1.1", "ls-remote"]
    assert "refs/tags/v1.4.2" in cmd
    assert run.call_args.kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"

    with patch("srtctl.core.source.subprocess.run", return_value=_ls_remote(f"{commit}\trefs/pull/14000/head\n")):
        assert resolve_rev(UPSTREAM, "refs/pull/14000/head") == commit


def test_resolve_rev_preserves_ssh_and_home_env(monkeypatch: pytest.MonkeyPatch) -> None:
    commit = "3" * 40
    monkeypatch.setenv("HOME", "/home/tester")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/ssh-agent.sock")
    monkeypatch.setenv("UNRELATED_SECRET", "do-not-pass")
    with patch(
        "srtctl.core.source.subprocess.run",
        return_value=_ls_remote(f"{commit}\trefs/tags/v1.0.0\n"),
    ) as run:
        assert resolve_rev("git@github.com:org/repo.git", "v1.0.0") == commit
    env = run.call_args.kwargs["env"]
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["HOME"] == "/home/tester"
    assert env["SSH_AUTH_SOCK"] == "/tmp/ssh-agent.sock"
    assert "UNRELATED_SECRET" not in env


def test_resolve_rev_failures_raise() -> None:
    with (
        patch("srtctl.core.source.subprocess.run", return_value=_ls_remote("", returncode=128)),
        pytest.raises(RuntimeError, match="repository not found"),
    ):
        resolve_rev(UPSTREAM, "v1")
    with (
        patch("srtctl.core.source.subprocess.run", return_value=_ls_remote("")),
        pytest.raises(RuntimeError, match="not found in"),
    ):
        resolve_rev(UPSTREAM, "refs/pull/99/head")
    with (
        patch("srtctl.core.source.subprocess.run", side_effect=subprocess.TimeoutExpired("git", 60)),
        pytest.raises(RuntimeError, match="failed"),
    ):
        resolve_rev(UPSTREAM, "v1")


# --- pin_source_revs ------------------------------------------------------------------

RECIPE = """\
name: pin-test
dynamo:
  source:
    rev: refs/pull/14000/head   # the PR under test
services:
  - name: router
    command: [python3, -m, router]
    source:
      git: https://example.com/r
      rev: v2.0.0
  - name: pinned
    command: [/bin/true]
    source:
      git: https://example.com/r
      rev: v1
      sha: 2ecbdfdf192c69c02c6d21e931d20d3b4a0bb64a
"""


def test_pin_source_revs_pins_every_unpinned_source_and_keeps_comments() -> None:
    document = load_yaml_text_with_comments(RECIPE)
    document["dynamo"]["source"]["git"] = UPSTREAM  # what DynamoSourceConfig defaults to
    seen: list[tuple[str, str]] = []

    def fake_resolve(git: str, rev: str) -> str:
        seen.append((git, rev))
        return SHA

    notes = pin_source_revs(document, resolve=fake_resolve)

    assert seen == [(UPSTREAM, "refs/pull/14000/head"), ("https://example.com/r", "v2.0.0")]
    assert notes == [
        f"dynamo.source: refs/pull/14000/head -> {SHA}",
        f"services.0.source: v2.0.0 -> {SHA}",
    ]
    assert document["dynamo"]["source"]["sha"] == SHA
    assert document["dynamo"]["source"]["rev"] == "refs/pull/14000/head"
    text = dump_yaml_with_comments(document)
    assert "# the PR under test" in text  # ruamel round-trip keeps the recipe's comments


def test_pin_source_revs_pins_the_repository_of_a_runtime_block() -> None:
    document = {
        "runtime": {"container": "img", "git": "https://example.com/engine", "rev": "v3"},
        "benchmark": {"runtime": {"packages": ["client==1"]}},
    }
    notes = pin_source_revs(document, resolve=lambda git, rev: SHA if git == "https://example.com/engine" else "")
    assert notes == [f"runtime: v3 -> {SHA}"]
    assert document["runtime"]["sha"] == SHA and "sha" not in document["benchmark"]["runtime"]


TOKEN_URL = "https://user:s3cret@example.com/engine"


def test_a_runtime_url_with_credentials_is_rejected_before_git_sees_it() -> None:
    """The document is raw here: the schema rejects such a URL, but only after the pinning."""
    document = {"base": {"runtime": {"git": TOKEN_URL, "rev": "v3"}}}
    with pytest.raises(ValidationError, match="base.runtime.git must not contain credentials") as excinfo:
        pin_source_revs(document, resolve=lambda git, rev: pytest.fail("ran git"))
    assert "s3cret" not in str(excinfo.value)


def test_runtime_blocks_are_skipped_for_a_launcher_that_does_not_build_them() -> None:
    document = {"runtime": {"git": TOKEN_URL, "rev": "v3"}}
    assert pin_source_revs(document, resolve=lambda git, rev: pytest.fail("ran git"), pin_runtime=False) == []
    assert "sha" not in document["runtime"]


@pytest.mark.parametrize("url", [TOKEN_URL, "https://s3cret@example.com/r", "https://u:s3cret@x@example.com/r"])
@pytest.mark.parametrize("how", ["exit code", "timeout", "unknown ref"])
def test_git_failures_name_no_credentials(url, how) -> None:
    result = MagicMock(returncode=128, stdout="", stderr=f"fatal: unable to access '{url}/'")
    if how == "unknown ref":
        result = MagicMock(returncode=0, stdout="", stderr="")
    effect = subprocess.TimeoutExpired(["git", "ls-remote", url], 60) if how == "timeout" else None
    with (
        patch("srtctl.core.source.subprocess.run", return_value=result, side_effect=effect),
        pytest.raises(RuntimeError, match=r"https://\*\*\*@example.com") as excinfo,
    ):
        resolve_rev(url, "v3")
    assert "s3cret" not in "".join(traceback.format_exception(excinfo.value))


def test_an_ssh_user_is_no_credential() -> None:
    assert (
        redact_credentials("ssh://git@github.com/o/r and https://h/a@v1")
        == "ssh://git@github.com/o/r and https://h/a@v1"
    )


@pytest.mark.parametrize(("launcher", "resolved"), [("slurm", False), ("docker", False), ("host", True)])
def test_submission_resolves_runtime_only_where_it_is_built(tmp_path, monkeypatch, launcher, resolved) -> None:
    from srtctl.cli.submit import materialize_config_path

    (tmp_path / "srtslurm.yaml").write_text(f"launcher: {launcher}\n")
    monkeypatch.setenv("SRTSLURM_CONFIG", str(tmp_path / "srtslurm.yaml"))
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("runtime:\n  git: https://example.com/engine\n  rev: v3\n")
    with (
        patch("srtctl.core.source.resolve_rev", return_value=SHA) as resolve,
        materialize_config_path(recipe, pin_sources=True) as path,
    ):
        assert (SHA in path.read_text()) is resolved
    assert resolve.called is resolved


def test_submission_reports_credentials_as_an_invalid_recipe(tmp_path, monkeypatch) -> None:
    from srtctl.cli.submit import materialize_config_path
    from srtctl.contract.failures import FailureCode, SrtFailure

    (tmp_path / "srtslurm.yaml").write_text("launcher: host\n")
    monkeypatch.setenv("SRTSLURM_CONFIG", str(tmp_path / "srtslurm.yaml"))
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(f"runtime:\n  git: {TOKEN_URL}\n  rev: v3\n")
    with (
        patch("srtctl.core.source.subprocess.run", side_effect=AssertionError("ran git")),
        pytest.raises(SrtFailure, match="must not contain credentials") as excinfo,
        materialize_config_path(recipe, pin_sources=True),
    ):
        pass
    assert excinfo.value.code is FailureCode.RECIPE_INVALID


def test_pin_source_revs_walks_override_format_and_leaves_failures_unpinned(caplog) -> None:
    document = load_yaml_text_with_comments(
        "base:\n  dynamo:\n    source:\n      git: https://example.com/d\n      rev: refs/pull/1/head\n"
        "override_x:\n  dynamo:\n    source:\n      git: https://example.com/d\n      rev: refs/pull/2/head\n"
    )

    def flaky(git: str, rev: str) -> str:
        if rev.endswith("2/head"):
            raise RuntimeError("boom")
        return SHA

    notes = pin_source_revs(document, resolve=flaky)
    assert notes == [f"base.dynamo.source: refs/pull/1/head -> {SHA}"]
    assert document["override_x"]["dynamo"]["source"].get("sha") is None
    assert "could not pin rev 'refs/pull/2/head'" in caplog.text


# --- dynamo.source -----------------------------------------------------------------------


def test_dynamo_source_git_maps_to_hash_and_defaults_upstream_repo() -> None:
    config = DynamoConfig(source=DynamoSourceConfig(rev="refs/pull/14000/head"))
    assert config.source is not None and config.source.git == UPSTREAM
    assert config.git_rev == "refs/pull/14000/head"
    assert config.pypi_version is None
    assert config.needs_source_install
    cmd = config.get_install_commands()
    # An unpinned ref is fetched by name; a plain clone has no PR refs.
    assert "git fetch origin refs/pull/14000/head && git checkout FETCH_HEAD" in cmd
    assert "/configs/dynamo-wheels/refs-pull-14000-head" in cmd
    assert f"clone {UPSTREAM} dynamo" in cmd


def test_dynamo_source_pinned_sha_and_fork_and_patches() -> None:
    patch_line = 'dynamo-tokenizers = { git = "https://github.com/ai-dynamo/frontend-crates", branch = "feat" }'
    config = DynamoConfig(
        source=DynamoSourceConfig(
            git="https://github.com/me/dynamo-fork", rev="refs/pull/3/head", sha=SHA, patches=[patch_line]
        )
    )
    assert config.git_rev == SHA
    assert config.cargo_patches == [patch_line]
    cmd = config.get_install_commands()
    assert "clone https://github.com/me/dynamo-fork dynamo" in cmd
    assert f"git checkout {SHA}" in cmd
    assert f"/configs/dynamo-wheels/{SHA}-patch-" in cmd
    assert patch_line in cmd


def test_dynamo_source_router_plugin_crate_is_linked_and_keys_the_cache() -> None:
    plain = DynamoConfig(source=DynamoSourceConfig(rev=SHA))
    assert plain.router_plugin_crate is None
    assert "DYN_PLUGIN" not in plain.get_install_commands()

    config = DynamoConfig(source=DynamoSourceConfig(rev=SHA, router_plugin_crate="router-plugins/least-active"))
    # A relative path is under srtctl's configs/ directory, mounted at /configs.
    assert config.router_plugin_crate == "/configs/router-plugins/least-active"
    cmd = config.get_install_commands()
    assert "DYN_PLUGIN_SRC=/configs/router-plugins/least-active" in cmd
    # The cache key carries a digest of the crate computed on the node, so an edit rebuilds.
    assert f"/configs/dynamo-wheels/{SHA}-plugin-${{DYN_PLUGIN_DIGEST}}/.complete" in cmd
    assert f"/configs/dynamo-wheels/{SHA}/.complete" not in cmd
    # Dynamo's documented link step: the crate fills the bindings' catalog slot.
    assert (
        "cargo add --quiet --manifest-path lib/bindings/python/Cargo.toml --optional "
        "--rename dynamo-worker-selection-policy-catalog --path lib/router-plugins/srtctl-plugin"
    ) in cmd
    # The plugin builds against the kv-router of the checkout being built.
    assert 'dynamo-kv-router = { path = "../../router/kv-router" }' in cmd
    assert (
        cmd.index("DYN_PLUGIN_DIGEST=$(")
        < cmd.index(f"git checkout {SHA}")
        < cmd.index("cargo add --quiet")
        < cmd.index("maturin build")
    )

    absolute = DynamoConfig(source=DynamoSourceConfig(rev=SHA, router_plugin_crate="/work/my-policy"))
    assert absolute.router_plugin_crate == "/work/my-policy"


def test_dynamo_source_router_plugin_crate_requires_a_git_source() -> None:
    with pytest.raises(ValidationError, match="router_plugin_crate only apply to a git source"):
        DynamoSourceConfig(pypi="1.4.2", router_plugin_crate="router-plugins/least-active")
    with pytest.raises(ValidationError, match="non-empty path"):
        DynamoSourceConfig(rev=SHA, router_plugin_crate=" ")


def test_dynamo_source_pypi_and_wheel() -> None:
    assert DynamoConfig(source=DynamoSourceConfig(pypi="1.4.2")).pypi_version == "1.4.2"
    assert "ai-dynamo==1.4.2" in DynamoConfig(source=DynamoSourceConfig(pypi="1.4.2")).get_install_commands()
    wheel = DynamoConfig(source=DynamoSourceConfig(wheel="1.5.0.dev20260901"))
    assert wheel.wheel_version == "1.5.0.dev20260901"
    assert wheel.pypi_version is None
    assert not wheel.needs_source_install


def test_dynamo_source_validation() -> None:
    with pytest.raises(ValidationError, match="exactly one of"):
        DynamoSourceConfig()
    with pytest.raises(ValidationError, match="exactly one of"):
        DynamoSourceConfig(pypi="1.0", wheel="1.0")
    with pytest.raises(ValidationError, match="requires rev"):
        DynamoSourceConfig(git="https://example.com/d")
    with pytest.raises(ValidationError, match="immutable ref"):
        DynamoSourceConfig(rev="main")
    with pytest.raises(ValidationError, match="only apply to a git source"):
        DynamoSourceConfig(pypi="1.0", patches=["x = 1"])
    with pytest.raises(ValueError, match="top_of_tree cannot be combined with dynamo.source"):
        DynamoConfig(top_of_tree=True, source=DynamoSourceConfig(rev="v1"))
    assert DynamoConfig().effective_source == DynamoSourceConfig(pypi=DynamoConfig.DEFAULT_PYPI_VERSION)
    assert DynamoConfig(top_of_tree=True).effective_source is None


def test_dynamo_source_loads_from_recipe_yaml() -> None:
    raw = yaml.safe_load(
        """
name: t
model:
  path: /m
  container: /c.sqsh
  precision: bf16
resources:
  gpu_type: h100
  gpus_per_node: 8
engine: sglang
roles:
  agg:
    nodes: 1
    workers: 2
    gpus: 1
frontend:
  type: dynamo
dynamo:
  source:
    git: https://github.com/ai-dynamo/dynamo
    rev: v1.4.2
    sha: 2ecbdfdf192c69c02c6d21e931d20d3b4a0bb64a
benchmark:
  type: manual
"""
    )
    config = SrtConfig.Schema().load(raw)
    assert config.dynamo.git_rev == SHA
    assert config.dynamo.pypi_version is None
    assert config.dynamo.source is not None and config.dynamo.source.rev == "v1.4.2"


# --- submit-time pinning through materialize_config_path -----------------------------------


def test_materialize_pins_sources_only_on_apply(tmp_path) -> None:
    from srtctl.cli.submit import materialize_config_path

    recipe = tmp_path / "r.yaml"
    recipe.write_text("name: t\ndynamo:\n  source:\n    git: https://example.com/d\n    rev: refs/pull/7/head\n")

    with patch("srtctl.core.source.resolve_rev", return_value=SHA) as resolve:
        with materialize_config_path(recipe, pin_sources=False) as path:
            assert path == recipe  # dry-run / preflight never touch the network
        resolve.assert_not_called()

        with materialize_config_path(recipe, pin_sources=True) as path:
            assert path != recipe
            staged = yaml.safe_load(path.read_text())
        resolve.assert_called_once_with("https://example.com/d", "refs/pull/7/head")

    assert staged["dynamo"]["source"]["sha"] == SHA
    assert staged["dynamo"]["source"]["rev"] == "refs/pull/7/head"
    assert recipe.read_text().count("sha") == 0  # the source file is never modified


def test_materialize_without_sources_is_a_passthrough(tmp_path) -> None:
    from srtctl.cli.submit import materialize_config_path

    recipe = tmp_path / "r.yaml"
    recipe.write_text("name: t\ndynamo:\n  version: '1.4.2'\n")
    with patch("srtctl.core.source.resolve_rev") as resolve, materialize_config_path(recipe, pin_sources=True) as path:
        assert path == recipe
    resolve.assert_not_called()
