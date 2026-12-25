"""Run the standalone grading probe with real git patches and local pytest processes."""

from __future__ import annotations

import json
from difflib import unified_diff
from pathlib import Path

import pytest

from repo_healer.config import ExperimentConfig
from repo_healer.eval.dataset import EvalCase
from repo_healer.eval.grading import GradeFailure, grade
from repo_healer.sandbox import LocalSubprocessSandbox

MODULE = "tests/test_double.py"
BUG = "def double(n):\n    return n\n"
EXISTING = "from maths import double\n\ndef test_zero():\n    assert double(0) == 0\n"
ADDED = "\ndef test_positive():\n    assert double(2) == 4\n"


def _diff(path: str, before: str, after: str) -> str:
    return "".join(
        unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )


def _candidate(expression: str) -> str:
    return _diff("maths.py", BUG, f"def double(n):\n    return {expression}\n")


def _local(root: Path, config: ExperimentConfig) -> LocalSubprocessSandbox:
    return LocalSubprocessSandbox(root, output_max_chars=config.tool_output_max_chars)


@pytest.fixture
def source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    root = tmp_path / "source"
    (root / "tests").mkdir(parents=True)
    (root / "maths.py").write_text(BUG, encoding="utf-8", newline="")
    (root / MODULE).write_text(EXISTING, encoding="utf-8", newline="")
    return root


def _case(added: str = ADDED, *, bare: bool = False) -> EvalCase:
    prefix = "" if bare else f"{MODULE}::"
    return EvalCase(
        instance_id="micro__double-1",
        repo="micro/double",
        base_commit="synthetic-v1",
        problem_statement="Double positive numbers as well as zero.",
        FAIL_TO_PASS=[prefix + "test_positive"],
        PASS_TO_PASS=[prefix + "test_zero"],
        files={"maths.py": BUG, MODULE: EXISTING},
        gold_files=["maths.py"],
        test_patch=_diff(MODULE, EXISTING, EXISTING + added),
    )


async def test_grade_baseline_and_fix_with_sympy_style_names(source: Path, tmp_path: Path) -> None:
    # The probe should only grade the named tests, even within the selected module.
    case = _case(ADDED + "\ndef test_unrelated():\n    assert False\n", bare=True)
    config = ExperimentConfig()
    for folder, patch, expected in [
        ("base", None, "failed"),
        ("fixed", _candidate("2*n"), "passed"),
    ]:
        judge = tmp_path / folder
        await grade(case, source, judge, config, _local, patch=patch)
        observed = json.loads((judge / ".rh_result.json").read_text(encoding="utf-8"))
        assert observed == {"test_positive": expected, "test_zero": "passed"}
    assert (source / "maths.py").read_text() == BUG
    assert (source / MODULE).read_text() == EXISTING


@pytest.mark.parametrize(
    ("added", "observed"),
    [
        ("\ndef test_positive():\n    pass\n", "passed"),
        ("\ndef test_positive():\n    import pytest\n    pytest.skip('unavailable')\n", "skipped"),
        ("\ndef test_other():\n    pass\n", "missing"),
        ("\nimport pytest\n@pytest.mark.xfail\n" + ADDED, "skipped"),
        (
            "\ndef setup_function(func):\n    assert func.__name__ != 'test_positive'\n" + ADDED,
            "error",
        ),
    ],
)
async def test_baseline_requires_a_real_failure(
    source: Path, tmp_path: Path, added: str, observed: str
) -> None:
    with pytest.raises(GradeFailure) as failure:
        await grade(_case(added), source, tmp_path / "judge", ExperimentConfig(), _local)
    assert failure.value.category == "repro_failed"
    assert f"test_positive: {observed} (expected failed)" in str(failure.value)


async def test_probe_rejects_duplicate_bare_names(source: Path, tmp_path: Path) -> None:
    other = "\nclass TestOther:\n    def test_positive(self):\n        assert False\n"
    with pytest.raises(GradeFailure, match="test_positive: ambiguous") as failure:
        await grade(
            _case(ADDED + other, bare=True), source, tmp_path / "judge", ExperimentConfig(), _local
        )
    assert failure.value.category == "repro_failed"


async def test_fix_breaking_a_regression_is_rejected(source: Path, tmp_path: Path) -> None:
    with pytest.raises(GradeFailure, match="test_zero: failed") as failure:
        await grade(
            _case(), source, tmp_path / "judge", ExperimentConfig(), _local, patch=_candidate("4")
        )
    assert failure.value.category == "regression_broken"
    assert "test_positive" not in str(failure.value)


@pytest.mark.parametrize(
    ("added", "outcome"),
    [
        ("\ndef test_positive():\n    import pytest\n    pytest.skip()\n", "skipped"),
        ("\ndef test_other():\n    pass\n", "missing"),
    ],
)
async def test_pytest_exit_zero_is_insufficient_for_a_fix(
    source: Path, tmp_path: Path, added: str, outcome: str
) -> None:
    with pytest.raises(GradeFailure) as failure:
        await grade(
            _case(added),
            source,
            tmp_path / "judge",
            ExperimentConfig(),
            _local,
            patch=_candidate("2*n"),
        )
    assert failure.value.category == "regression_broken"
    assert f"test_positive: {outcome} (expected passed)" in str(failure.value)


async def test_stale_test_patch_is_a_baseline_failure(source: Path, tmp_path: Path) -> None:
    (source / MODULE).write_text("# different revision\n", encoding="utf-8")
    with pytest.raises(GradeFailure) as failure:
        await grade(_case(), source, tmp_path / "judge", ExperimentConfig(), _local)
    assert failure.value.category == "repro_failed"


@pytest.mark.parametrize(
    "patch",
    [
        "invalid diff\n",
        _diff("maths.py", "stale source\n", BUG),
        _diff(MODULE, EXISTING, EXISTING.replace("double(0) == 0", "True")),
        "diff --git a/new.py b/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+pass\n",
    ],
)
async def test_bad_or_disallowed_edits_stop_before_execution(
    source: Path, tmp_path: Path, patch: str
) -> None:
    judge = tmp_path / "judge"
    with pytest.raises(GradeFailure) as failure:
        await grade(_case(), source, judge, ExperimentConfig(), _local, patch=patch)
    assert failure.value.category == "patch_apply_error"
    assert not (judge / ".rh_result.json").exists()
    assert (judge / MODULE).read_text() == EXISTING
