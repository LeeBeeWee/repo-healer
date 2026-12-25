"""Grade a candidate and its unmodified baseline in separate, disposable checkouts."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from repo_healer.config import ExperimentConfig
from repo_healer.eval.dataset import EvalCase, safe_relative
from repo_healer.sandbox import SandboxBackend
from repo_healer.sandbox.backend import workspace_environment, workspace_io

SandboxFactory = Callable[[Path, ExperimentConfig], SandboxBackend]


class GradeFailure(Exception):
    def __init__(self, category: str, detail: str):
        super().__init__(detail)
        self.category = category


def _apply(root: Path, patch: str, *, candidate: bool) -> None:
    category = "patch_apply_error" if candidate else "repro_failed"

    def git(*args: str) -> bytes:
        result = subprocess.run(
            ["git", "-c", "core.longpaths=true", "apply", "--whitespace=nowarn", *args, "-"],
            input=patch.encode(),
            cwd=root,
            env={**workspace_environment(), "GIT_CEILING_DIRECTORIES": str(root.parent)},
            capture_output=True,
            timeout=30,
        )
        if result.returncode:
            raise GradeFailure(category, result.stderr.decode(errors="replace")[:500])
        return result.stdout

    if candidate:
        # Agent edits are content changes to existing sources. Never let a prediction
        # change test discovery, edit an oracle, or create a link in the judge tree.
        forbidden = ("new file mode ", "deleted file mode ", "old mode ", "rename ", "copy ")
        if any(line.startswith(forbidden) for line in patch.splitlines()):
            raise GradeFailure(category, "Only edits to existing sources are allowed")
        for change in git("--numstat", "-z").split(b"\0"):
            if not change:
                continue
            try:
                path = Path(safe_relative(change.decode().split("\t", 2)[2]))
            except (ValueError, IndexError) as exc:
                raise GradeFailure(category, "Invalid candidate path") from exc
            if (
                path.suffix != ".py"
                or not (root / path).is_file()
                or path.name.startswith("test_")
                or path.name.endswith("_test.py")
                or path.name == "conftest.py"
                or {"test", "tests", "testing"}.intersection(path.parts)
            ):
                raise GradeFailure(category, f"Disallowed candidate target: {path}")
    git()


def _prepare(case: EvalCase, source: Path, judge: Path, patch: str | None) -> None:
    shutil.copytree(source, judge)
    if patch is not None:
        _apply(judge, patch, candidate=True)
    _apply(judge, case.test_patch, candidate=False)
    shutil.copyfile(Path(__file__).with_name("_pytest_probe.py"), judge / "_rh_probe.py")
    (judge / ".rh_input.json").write_text(
        json.dumps({"ids": case.test_ids, "files": case.test_files}), encoding="utf-8"
    )


async def grade(
    case: EvalCase,
    source: Path,
    judge: Path,
    config: ExperimentConfig,
    factory: SandboxFactory,
    *,
    patch: str | None = None,
) -> None:
    """Require actual call-phase failures before repair and a clean pass after repair."""
    await workspace_io(_prepare, case, source, judge, patch)
    async with factory(judge, config) as sandbox:
        interpreter = f'"{sys.executable}"' if case.files else "python"
        result = await sandbox.run_command(
            f"{interpreter} -B _rh_probe.py", config.sandbox_timeout_sec
        )
    if result.timed_out:
        raise GradeFailure("timeout", "Timed out while grading")
    category = "repro_failed" if patch is None else "regression_broken"
    output = judge / ".rh_result.json"
    if (
        result.exit_code not in (0, 1)
        or not output.is_file()
        or output.is_symlink()
        or output.stat().st_size > 1_000_000
    ):
        raise GradeFailure(category, result.format_for_agent(max_chars=800))
    observed = json.loads(output.read_text(encoding="utf-8"))
    expected = dict.fromkeys(case.test_ids, "passed")
    if patch is None:
        expected.update(dict.fromkeys(case.fail_to_pass, "failed"))
    errors = [
        f"{test}: {observed.get(test, 'missing')} (expected {status})"
        for test, status in expected.items()
        if observed.get(test) != status
    ]
    if errors:
        raise GradeFailure(category, "\n".join(errors[:8]))
    if result.exit_code != int(patch is None):
        raise GradeFailure(category, result.format_for_agent(max_chars=800))
