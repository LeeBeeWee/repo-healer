"""Tests for SEARCH/REPLACE syntax-checked editor and sandbox backends."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import docker
import pytest

from repo_healer.sandbox.backend import DockerSandboxBackend, LocalSubprocessSandbox
from repo_healer.sandbox.editor import SearchReplaceEditor


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    (tmp_path / "calc.py").write_text(
        "def divide(a: float, b: float) -> float:\n"
        "    return a / b\n\n"
        "def add(a: int, b: int) -> int:\n"
        "    total = a + b\n"
        "    return total\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@repohealer.local"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "RepoHealer Test"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "initial"], cwd=tmp_path, check=True, capture_output=True
    )
    return tmp_path


def test_editor_exact_and_whitespace_tolerant_and_ast_rejection(git_repo: Path) -> None:
    editor = SearchReplaceEditor(git_repo)

    # 1. Invalid Python syntax must be rejected BEFORE touching disk
    bad = editor.apply_search_replace(
        "calc.py",
        "    return a / b",
        "    if b == 0\n        return 0.0",
    )
    assert bad.ok is False
    assert bad.syntax_valid is False
    assert "SyntaxError" in bad.message
    assert "if b == 0" not in (git_repo / "calc.py").read_text(encoding="utf-8")

    # 2. Exact match edit succeeds and emits unified diff
    good = editor.apply_search_replace(
        "calc.py",
        "    return a / b",
        "    if b == 0:\n        raise ZeroDivisionError('b cannot be zero')\n    return a / b",
    )
    assert good.ok is True
    assert good.match_mode == "exact"
    assert "+    if b == 0:" in good.diff_preview

    # 3. Whitespace/indentation-tolerant multi-line edit re-indents cleanly
    tol = editor.apply_search_replace(
        "calc.py",
        "  total = a + b\n  return total",
        "  total = int(a + b)\n  return total",
    )
    assert tol.ok is True
    assert tol.match_mode == "whitespace_tolerant"
    assert "    total = int(a + b)\n    return total" in (git_repo / "calc.py").read_text(
        encoding="utf-8"
    )

    # 4. Path traversal rejected
    esc = editor.apply_search_replace("../evil.py", "a", "b")
    assert esc.ok is False
    assert "outside repository root" in esc.message

    # 5. create_repro_test rejects invalid syntax and accepts valid Python
    bad_repro = editor.create_repro_test("test_repro.py", "def broken(:\n    pass\n")
    assert bad_repro.ok is False
    assert not (git_repo / "test_repro.py").exists()

    ok_repro = editor.create_repro_test("test_repro.py", "def test_ok():\n    assert 1 + 1 == 2\n")
    assert ok_repro.ok is True
    assert (git_repo / "test_repro.py").is_file()


@pytest.mark.parametrize(
    ("mode", "search", "replacement"),
    [
        ("exact", "return value", "return value"),
        ("exact", "    value = 1\r\n", "    value = 1\n"),
        (
            "whitespace_tolerant",
            "  value = 1\n  return value",
            "  value = 1\n  return value\n",
        ),
    ],
)
def test_editor_rejects_no_op_without_writing(
    tmp_path: Path, mode: str, search: str, replacement: str
) -> None:
    target = tmp_path / "calc.py"
    before = b"def run():\r\n    value = 1\r\n    return value"
    target.write_bytes(before)
    editor = SearchReplaceEditor(tmp_path)
    with patch.object(Path, "write_text") as write:
        result = editor.apply_search_replace("calc.py", search, replacement)
    write.assert_not_called()
    assert not result.ok and result.syntax_valid
    assert result.match_mode == mode and result.diff_preview == ""
    assert "no change" in result.message.lower() and "calc.py" in result.message
    assert target.read_bytes() == before


def test_docker_sandbox_container_isolation_flags(git_repo: Path) -> None:
    bind_sb = DockerSandboxBackend(git_repo, image="repo-healer-python:3.12", bind_mount=True)
    kwargs = bind_sb.build_container_kwargs()
    assert kwargs["network_mode"] == "none"
    assert kwargs["mem_limit"] == "2g"
    assert kwargs["cpu_quota"] == 200_000
    assert kwargs["pids_limit"] == 256
    assert "ALL" in kwargs["cap_drop"]
    assert "no-new-privileges:true" in kwargs["security_opt"]
    assert str(git_repo.resolve()) in kwargs["volumes"]

    # Image-native SWE-bench mode omits host bind mounts and uses /testbed
    swebench_sb = DockerSandboxBackend(
        git_repo,
        image="swebench/sweb.eval.x86_64.psf__requests-1234:latest",
        workdir="/testbed",
        bind_mount=False,
    )
    sb_kwargs = swebench_sb.build_container_kwargs()
    assert "volumes" not in sb_kwargs
    assert sb_kwargs["working_dir"] == "/testbed"


async def test_local_sandbox_timeout_diff_and_git_reset_checkpoint(git_repo: Path) -> None:
    async with LocalSubprocessSandbox(git_repo) as sb:
        # Apply edit + create untracked repro file
        res = sb.apply_search_replace("calc.py", "    total = a + b", "    total = a + b + 0")
        assert res.ok is True
        repro = sb.create_repro_test("test_tmp_repro.py", "assert True\n")
        assert repro.ok is True

        diff = await sb.git_diff()
        assert "+    total = a + b + 0" in diff

        # Timeout enforcement
        timeout_res = await sb.run_command(
            f'"{sys.executable}" -c "import time; time.sleep(5)"',
            timeout_sec=1,
        )
        assert timeout_res.timed_out is True
        assert timeout_res.exit_code == 124

        # Git checkpoint rollback cleans tracked edits AND untracked repro files
        reset_res = await sb.git_reset_checkpoint()
        assert reset_res.exit_code == 0
        assert await sb.git_diff() == ""
        assert not (git_repo / "test_tmp_repro.py").exists()


async def test_docker_uses_only_local_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = Mock()
    monkeypatch.setattr(docker, "from_env", lambda: client)
    sandbox = DockerSandboxBackend(tmp_path, image="local-only:demo")
    client.images.get.side_effect = docker.errors.ImageNotFound("not found")
    with pytest.raises(RuntimeError, match="local-only:demo.*missing locally"):
        await sandbox.start()
    client.containers.create.assert_not_called()
    client.close.assert_called_once()

    client.images.get.side_effect = None
    async with sandbox:
        client.containers.create.assert_called_once_with(**sandbox.build_container_kwargs())
        client.containers.create.return_value.start.assert_called_once()
    client.containers.run.assert_not_called()
    client.images.pull.assert_not_called()


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_edits_preserve_line_endings(tmp_path: Path, newline: bytes) -> None:
    target = tmp_path / "calc.py"
    before = newline.join([b"def run():", b"    return 1", b""])
    target.write_bytes(before)
    editor = SearchReplaceEditor(tmp_path)
    assert editor.apply_search_replace("calc.py", "return 1", "return 2").ok
    assert target.read_bytes() == before.replace(b"1", b"2")
    assert editor.create_repro_test("calc.py", "assert True\n").ok
    assert target.read_bytes() == b"assert True" + newline


async def test_git_diff_preserves_entire_patch_and_reports_errors(git_repo: Path) -> None:
    async with LocalSubprocessSandbox(git_repo, output_max_chars=200) as sandbox:
        content = "# " + "x" * 5000
        result = sandbox.apply_search_replace(
            "calc.py", "return total", f"{content}\n    return total"
        )
        assert result.ok
        patch = await sandbox.git_diff()
        assert content in patch
        assert (await sandbox.run_command("git diff")).truncated

    docker = DockerSandboxBackend(git_repo, output_max_chars=200)
    docker._container = Mock()
    docker._container.exec_run.return_value = (0, (patch.encode(), b""))
    assert await docker.git_diff() == patch
    assert 'safe.directory="$PWD"' in docker._container.exec_run.call_args.args[0][-1]
    docker._container.exec_run.return_value = (128, (b"", b"bad repository"))
    with pytest.raises(RuntimeError, match="bad repository"):
        await docker.git_diff()


async def test_cancel_cleanup_and_local_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REPO_HEALER_LLM_API_KEY", "test-secret")
    (tmp_path / "child.py").write_text(
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "assert 'REPO_HEALER_LLM_API_KEY' not in os.environ\n"
        "assert sys.dont_write_bytecode\n"
        "assert Path(os.environ['PATH'].split(os.pathsep)[0]) == Path(sys.executable).parent\n"
        "Path('ready').touch()\n"
        "time.sleep(0.5)\n"
        "Path('leaked').touch()\n",
        encoding="utf-8",
    )
    async with LocalSubprocessSandbox(tmp_path) as sandbox:
        task = asyncio.create_task(sandbox.run_command(f'"{sys.executable}" child.py'))
        async with asyncio.timeout(5):
            while not (tmp_path / "ready").exists():
                if task.done():
                    pytest.fail(task.result().format_for_agent())
                await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.55)
        assert not (tmp_path / "leaked").exists()
