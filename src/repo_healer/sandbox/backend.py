"""Unified SandboxBackend interface with isolated Docker and local subprocess implementations."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shlex
import signal
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from repo_healer.llm.context import truncate_tool_output
from repo_healer.sandbox.editor import EditResult, SearchReplaceEditor


async def workspace_io(operation: Callable[..., None], *args: Any) -> None:
    """Drain an in-flight filesystem or container mutation before releasing its workspace."""
    pending = asyncio.create_task(asyncio.to_thread(operation, *args))
    try:
        await asyncio.shield(pending)
    except asyncio.CancelledError:
        # Cancelling to_thread alone leaves the worker writing into a discarded directory.
        with contextlib.suppress(Exception):
            await pending
        raise


def workspace_environment() -> dict[str, str]:
    """Never let a caller's Git worktree, index or credential override the private checkout."""
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("GIT_") and key != "REPO_HEALER_LLM_API_KEY"
    }


class CommandResult(BaseModel):
    """Structured execution output from a sandboxed shell command."""

    command: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    duration_ms: float = 0.0
    truncated: bool = False

    def format_for_agent(self, max_chars: int = 4000) -> str:
        combined = []
        if self.stdout:
            combined.append(self.stdout)
        if self.stderr:
            combined.append(f"[STDERR]\n{self.stderr}")
        body = "\n".join(combined).strip() or "(no output)"
        body = truncate_tool_output(body, max_chars=max_chars)
        status = "TIMEOUT" if self.timed_out else f"EXIT {self.exit_code}"
        return f"[{status} | {self.duration_ms:.0f}ms] $ {self.command}\n{body}"


class SandboxBackend(ABC):
    """Abstract execution & version-control interface shared by generic demos and SWE-bench eval."""

    _git = "git"

    def __init__(self, repo_root: Path, *, output_max_chars: int = 4000) -> None:
        self.repo_root = repo_root.resolve()
        self.output_max_chars = output_max_chars
        self.editor = SearchReplaceEditor(self.repo_root)

    async def __aenter__(self) -> SandboxBackend:
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    @abstractmethod
    async def start(self) -> None:
        """Initialize the execution environment (e.g., start an isolated container)."""

    @abstractmethod
    async def close(self) -> None:
        """Tear down container/resources cleanly."""

    @abstractmethod
    async def run_command(
        self, cmd: str, timeout_sec: int = 120, *, truncate: bool = True
    ) -> CommandResult:
        """Run a shell command with hard timeout and head/tail truncated output."""

    async def git_diff(self, *, timeout_sec: int = 120) -> str:
        # A patch is an artifact. Only truncate its presentation in the model context.
        res = await self.run_command(
            f"{self._git} diff --no-ext-diff --no-textconv --no-color",
            timeout_sec=timeout_sec,
            truncate=False,
        )
        if res.timed_out:
            raise TimeoutError(f"git diff exceeded {timeout_sec}s")
        if res.exit_code != 0:
            raise RuntimeError(f"git diff failed: {res.format_for_agent()}")
        return res.stdout

    async def git_reset_checkpoint(self, *, timeout_sec: int = 120) -> CommandResult:
        """Discard uncommitted edits and untracked temporary files to restore a clean slate."""
        return await self.run_command(
            f"{self._git} checkout -- . && {self._git} clean -fd", timeout_sec=timeout_sec
        )

    def apply_search_replace(
        self,
        rel_path: str,
        search_block: str,
        replace_block: str,
    ) -> EditResult:
        return self.editor.apply_search_replace(rel_path, search_block, replace_block)

    def create_repro_test(self, rel_path: str, content: str) -> EditResult:
        return self.editor.create_repro_test(rel_path, content)


class DockerSandboxBackend(SandboxBackend):
    """Production-grade Docker container sandbox (--network none, CPU/RAM/PID limits, hard timeout).

    Supports both:
      1. Generic bind-mount mode (mounts `repo_root` at `/workspace` on a lightweight Python image).
      2. SWE-bench image-native mode (`bind_mount=False`, `workdir="/testbed"` inside official image).
    """

    # Bind mounts may be owned by a different UID. Trust only this invocation's workdir.
    _git = 'git -c safe.directory="$PWD"'

    def __init__(
        self,
        repo_root: Path,
        *,
        image: str = "repo-healer-python:3.12",
        workdir: str = "/workspace",
        bind_mount: bool = True,
        mem_limit: str = "2g",
        cpu_quota: int = 200_000,
        pids_limit: int = 256,
        network_disabled: bool = True,
        output_max_chars: int = 4000,
    ) -> None:
        super().__init__(repo_root, output_max_chars=output_max_chars)
        self.image = image
        self.workdir = workdir
        self.bind_mount = bind_mount
        self.mem_limit = mem_limit
        self.cpu_quota = cpu_quota
        self.pids_limit = pids_limit
        self.network_disabled = network_disabled
        self._client: Any = None
        self._container: Any = None

    def build_container_kwargs(self) -> dict[str, Any]:
        """Pure builder for container isolation parameters (verified by unit tests)."""
        kwargs: dict[str, Any] = {
            "image": self.image,
            "command": ["sleep", "infinity"],
            "detach": True,
            "working_dir": self.workdir,
            "network_mode": "none" if self.network_disabled else "bridge",
            "mem_limit": self.mem_limit,
            "cpu_period": 100_000,
            "cpu_quota": self.cpu_quota,
            "pids_limit": self.pids_limit,
            "security_opt": ["no-new-privileges:true"],
            "cap_drop": ["ALL"],
        }
        if self.bind_mount:
            kwargs["environment"] = {"PYTHONPATH": f"{self.workdir}/src:{self.workdir}"}
            kwargs["volumes"] = {str(self.repo_root): {"bind": self.workdir, "mode": "rw"}}
        return kwargs

    async def start(self) -> None:
        import docker

        def _start_sync() -> None:
            client = docker.from_env()
            container = None
            try:
                # The SDK's run() pulls on ImageNotFound. create() stays local even if the
                # image disappears between the preflight and container creation.
                client.images.get(self.image)
                container = client.containers.create(**self.build_container_kwargs())
                container.start()
            except Exception as exc:
                if container is not None:
                    with contextlib.suppress(Exception):
                        container.remove(force=True)
                client.close()
                if isinstance(exc, docker.errors.ImageNotFound):
                    raise RuntimeError(
                        f"Docker image {self.image!r} is missing locally. "
                        "Build or pull it explicitly before running RepoHealer."
                    ) from exc
                raise
            self._client, self._container = client, container

        try:
            await workspace_io(_start_sync)
        except asyncio.CancelledError:
            await self.close()
            raise

    async def close(self) -> None:
        if self._container is None:
            return
        container = self._container
        client = self._client
        self._container = None
        self._client = None

        def _cleanup_sync() -> None:
            with contextlib.suppress(Exception):
                container.kill()
            with contextlib.suppress(Exception):
                container.remove(force=True)
            if client is not None:
                with contextlib.suppress(Exception):
                    client.close()

        await workspace_io(_cleanup_sync)

    async def run_command(
        self, cmd: str, timeout_sec: int = 120, *, truncate: bool = True
    ) -> CommandResult:
        if self._container is None:
            raise RuntimeError("DockerSandboxBackend is not started; call start() first.")

        t0 = time.perf_counter()
        # Use GNU coreutils `timeout -k 5` inside container so runaway child processes are hard-killed.
        wrapped = f"timeout -k 5 {int(timeout_sec)} bash -lc {shlex.quote(cmd)}"

        def _exec_sync() -> tuple[int, bytes, bytes]:
            exit_code, output = self._container.exec_run(
                ["bash", "-lc", wrapped],
                workdir=self.workdir,
                demux=True,
            )
            stdout_b, stderr_b = output if isinstance(output, tuple) else (output, b"")
            return int(exit_code), stdout_b or b"", stderr_b or b""

        try:
            exit_code, stdout_b, stderr_b = await asyncio.wait_for(
                asyncio.to_thread(_exec_sync),
                timeout=timeout_sec + 10,
            )
            timed_out = exit_code == 124
        except TimeoutError:
            exit_code = 124
            stdout_b = b""
            stderr_b = f"Command exceeded hard timeout ({timeout_sec}s).".encode()
            timed_out = True

        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        raw_stdout = stdout_b.decode("utf-8", errors="replace")
        raw_stderr = stderr_b.decode("utf-8", errors="replace")
        limit = self.output_max_chars if truncate else 0
        trunc_stdout = truncate_tool_output(raw_stdout, max_chars=limit)
        trunc_stderr = truncate_tool_output(raw_stderr, max_chars=limit)

        return CommandResult(
            command=cmd,
            exit_code=exit_code,
            stdout=trunc_stdout,
            stderr=trunc_stderr,
            timed_out=timed_out,
            duration_ms=duration_ms,
            truncated=(len(trunc_stdout) < len(raw_stdout) or len(trunc_stderr) < len(raw_stderr)),
        )


class LocalSubprocessSandbox(SandboxBackend):
    """Lightweight local subprocess backend for unit tests and trusted local repositories."""

    async def start(self) -> None:
        if not self.repo_root.is_dir():
            raise FileNotFoundError(f"Repository path does not exist: {self.repo_root}")

    async def close(self) -> None:
        return None

    async def run_command(
        self, cmd: str, timeout_sec: int = 120, *, truncate: bool = True
    ) -> CommandResult:
        t0 = time.perf_counter()
        env = workspace_environment()
        env["GIT_CEILING_DIRECTORIES"] = str(self.repo_root.parent)
        env["PYTHONPATH"] = os.pathsep.join((str(self.repo_root / "src"), str(self.repo_root)))
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        windows = os.name == "nt"
        # Gate cmd.exe on stdin until its job is assigned so even fast children join the job.
        proc = await asyncio.create_subprocess_shell(
            f"set /p _repo_healer_ready= >nul && {cmd}" if windows else cmd,
            cwd=str(self.repo_root),
            env=env,
            start_new_session=not windows,
            stdin=asyncio.subprocess.PIPE if windows else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            job = self._windows_job(proc.pid) if windows else None
        except Exception:
            proc.kill()
            await proc.communicate()
            raise

        drain = asyncio.create_task(proc.communicate(b"1\n" if windows else None))
        timed_out = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(asyncio.shield(drain), timeout=timeout_sec)
            exit_code = int(proc.returncode or 0)
        except TimeoutError:
            timed_out = True
            exit_code = 124
            stdout_b = b""
            stderr_b = f"Command timed out after {timeout_sec}s.".encode()
        finally:
            if job is not None:
                job.Close()
            elif not drain.done():
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
            # Finish pipe reads and reap the process even on timeout or caller cancellation.
            await drain

        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        raw_stdout = stdout_b.decode("utf-8", errors="replace")
        raw_stderr = stderr_b.decode("utf-8", errors="replace")
        limit = self.output_max_chars if truncate else 0
        trunc_stdout = truncate_tool_output(raw_stdout, max_chars=limit)
        trunc_stderr = truncate_tool_output(raw_stderr, max_chars=limit)

        return CommandResult(
            command=cmd,
            exit_code=exit_code,
            stdout=trunc_stdout,
            stderr=trunc_stderr,
            timed_out=timed_out,
            duration_ms=duration_ms,
            truncated=(len(trunc_stdout) < len(raw_stdout) or len(trunc_stderr) < len(raw_stderr)),
        )

    @staticmethod
    def _windows_job(pid: int) -> Any:
        """Tie the shell and all its descendants to one kill-on-close handle."""
        import win32api
        import win32con
        import win32job

        job = win32job.CreateJobObject(None, "")
        info_type = win32job.JobObjectExtendedLimitInformation
        limits = win32job.QueryInformationJobObject(job, info_type)
        limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        win32job.SetInformationJobObject(job, info_type, limits)
        process = win32api.OpenProcess(
            win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE, False, pid
        )
        try:
            win32job.AssignProcessToJobObject(job, process)
        finally:
            process.Close()
        return job
