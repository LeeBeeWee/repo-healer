"""Exchange per-test verdicts with the sandbox independently of truncated command logs."""

import json
import shutil
from pathlib import Path


def prepare_probe(root: Path, files: list[str], ids: list[str] | None = None) -> None:
    shutil.copyfile(Path(__file__).with_name("_pytest_probe.py"), root / "_rh_probe.py")
    (root / ".rh_input.json").write_text(
        json.dumps({"ids": ids, "files": files}), encoding="utf-8"
    )


def read_results(root: Path) -> dict[str, str]:
    """An absent or unreadable report can never authorize a patch."""
    path = root / ".rh_result.json"
    try:
        if root.is_symlink() or root.is_junction() or path.is_symlink() or not path.is_file():
            return {}
        with path.open("rb") as stream:
            data = stream.read(1_000_001)
        if len(data) > 1_000_000:
            return {}
        results = json.loads(data)
    except (OSError, ValueError, RecursionError):
        return {}
    if not isinstance(results, dict) or not all(
        name and isinstance(value, str) for name, value in results.items()
    ):
        return {}
    return results
