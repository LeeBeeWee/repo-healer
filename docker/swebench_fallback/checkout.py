"""Container build step. Run with the image interpreter in an empty /testbed."""

import re
import subprocess
import sys
from pathlib import Path


def main() -> None:
    repo, commit = sys.argv[1:3]
    if Path.cwd() != Path("/testbed") or any(Path.cwd().iterdir()):
        raise RuntimeError("Expected an empty /testbed")
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("BASE_COMMIT must be a full Git commit ID")

    subprocess.run(["git", "init", "-q"], check=True)
    subprocess.run(
        ["git", "fetch", "--depth=1", "--no-tags", f"https://github.com/{repo}.git", commit],
        check=True,
    )
    subprocess.run(["git", "checkout", "--detach", "-q", "FETCH_HEAD"], check=True)
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != commit:
        raise RuntimeError("HEAD differs from BASE_COMMIT")

    # These shallow snapshots lack the tags used by setuptools-scm. Provide
    # explicit local version metadata without changing any tracked source.
    version_path = Path("src/_pytest/_version.py")
    if repo == "pytest-dev/pytest" and not version_path.exists():
        series = sys.argv[3]
        if not re.fullmatch(r"\d+\.\d+", series):
            raise ValueError("Expected pytest major.minor from the dataset")
        version = f"{series}.0+g{commit[:12]}"
        major, minor = map(int, series.split("."))
        version_tuple = (major, minor, 0, f"g{commit[:12]}")
        version_path.write_text(
            f"version = __version__ = {version!r}\n"
            f"version_tuple = __version_tuple__ = {version_tuple!r}\n",
            encoding="utf-8",
        )

    # Dependencies live outside /testbed. The target itself must resolve to the checkout.
    project = repo.split("/")[1]
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib, sys; from pathlib import Path; "
            "project = importlib.import_module(sys.argv[1]); "
            "Path(project.__file__).resolve().relative_to(Path('/testbed'))",
            project,
        ],
        check=True,
    )
    subprocess.run(["timeout", "60", sys.executable, "-m", "pytest", "--version"], check=True)
    subprocess.run(["git", "archive", "HEAD"], stdout=subprocess.DEVNULL, check=True)
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise RuntimeError("Build checks left changes in /testbed")


if __name__ == "__main__":
    main()
