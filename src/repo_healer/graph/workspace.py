"""Private, disposable Git index per run. Never reset the user's checkout."""

import os
import shutil
import stat
import subprocess
from pathlib import Path

from repo_healer.retrieval.ast_index import IGNORED_DIRS
from repo_healer.sandbox.backend import workspace_environment


def snapshot(source: Path, workspace: Path, data_dir: Path) -> None:
    def ignore(directory: str, names: list[str]) -> set[str]:
        excluded = set()
        for name in names:
            path = Path(directory) / name
            if (
                name.lower() in IGNORED_DIRS
                or name.lower().startswith((".env", ".gitconfig"))
                or name.endswith((".pyc", ".pyo"))
                or (
                    Path(directory) == data_dir and name.startswith(("traces.db", "checkpoints.db"))
                )
                or path in (data_dir, workspace.parent.parent)
                or path.is_symlink()
                or path.is_junction()
            ):
                excluded.add(name)
        return excluded

    shutil.copytree(source, workspace, ignore=ignore)
    # An index (no commit, user identity or hooks) snapshots tracked AND untracked sources.
    for args in (
        ["init", "-q"],
        ["config", "core.longpaths", "true"],
        ["config", "core.autocrlf", "false"],
        ["add", "-f", "."],
    ):
        result = subprocess.run(
            ["git", "-c", "core.longpaths=true", *args],
            cwd=workspace,
            env=workspace_environment(),
            capture_output=True,
            timeout=120,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace")[:500])


def discard(workspace: Path) -> None:
    def retry_readonly(func, path, exc):
        if not isinstance(exc, PermissionError):
            raise exc
        os.chmod(path, stat.S_IWRITE)
        func(path)

    if workspace.exists() and not (workspace.is_symlink() or workspace.is_junction()):
        shutil.rmtree(workspace, onexc=retry_readonly)
