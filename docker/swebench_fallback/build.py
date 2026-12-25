"""Plan or explicitly build local SWE-bench images for selected Verified instances."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "src/repo_healer/eval/datasets/verified.jsonl"
REPOS = {"pytest-dev/pytest", "psf/requests", "pallets/flask", "sympy/sympy"}


def images() -> dict[str, tuple[str, str, str, str]]:
    """Validate the whole manifest before submitting the first build."""
    plans = {}
    for line in DATA.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        repo, commit, instance = row["repo"], row["base_commit"], row["instance_id"]
        if repo not in REPOS or not re.fullmatch("[0-9a-f]{40}", commit):
            raise ValueError(f"Invalid repo or base_commit for {instance!r}")
        pattern = re.escape(repo.replace("/", "__")) + r"-\d+"
        if instance in plans or not re.fullmatch(pattern, instance):
            raise ValueError(f"Invalid or duplicate instance_id {instance!r}")
        project = repo.split("/")[1]
        dockerfile = f"{project}.Dockerfile"
        if not (HERE / dockerfile).is_file():
            raise FileNotFoundError(dockerfile)
        tag = f"repo-healer-{project}:{commit[:12]}"
        plans[instance] = (tag, commit, dockerfile, row["version"])
    return plans


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="List available IDs and local tags.")
    mode.add_argument("--dry-run", action="store_true", help="Print the build plan (default).")
    mode.add_argument("--build", action="store_true", help="Run docker build for the selected IDs.")
    parser.add_argument("instances", nargs="*", metavar="INSTANCE_ID")
    args = parser.parse_args()
    plans = images()
    if args.list:
        for instance, (tag, _, _, _) in plans.items():
            print(instance, tag)
        return
    if not args.instances:
        parser.error("Specify at least one INSTANCE_ID. Use --list to see available IDs.")
    if missing := set(args.instances) - plans.keys():
        parser.error(f"Unknown instance IDs: {sorted(missing)}")
    print(f"Build context: {HERE}")
    for instance in dict.fromkeys(args.instances):
        tag, commit, dockerfile, series = plans[instance]
        command = [
            "docker",
            "build",
            "--file",
            dockerfile,
            "--build-arg",
            f"BASE_COMMIT={commit}",
            *(
                ["--build-arg", f"PYTEST_SERIES={series}"]
                if dockerfile == "pytest.Dockerfile"
                else []
            ),
            "--tag",
            tag,
            ".",
        ]
        print(shlex.join(command), flush=True)
        if args.build:
            subprocess.run(command, cwd=HERE, check=True)


if __name__ == "__main__":
    main()
