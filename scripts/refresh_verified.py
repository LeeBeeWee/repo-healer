"""Regenerate RepoHealer's fixed Verified sample from the official Hugging Face Rows API."""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.request import urlopen

REVISION = "78f471bf655a3137b2e8a75af1501690ec009ec3"
URL = (
    "https://datasets-server.huggingface.co/rows?dataset=SWE-bench%2FSWE-bench_Verified"
    "&config=default&split=test&offset={offset}&length=100"
)
TARGET = Path(__file__).resolve().parents[1] / "src/repo_healer/eval/datasets/verified.jsonl"
SELECTION = {
    "pallets/flask": (5014,),
    "psf/requests": (1142,),
    "pytest-dev/pytest": (5631, 5840, 6202, 7205, 7571, 7982, 10051),
    "sympy/sympy": (
        21379,
        21596,
        21612,
        21847,
        22456,
        22714,
        22914,
        23534,
        23824,
        23950,
        24066,
        24213,
        24443,
        24539,
        24661,
    ),
}
FIELDS = (
    "instance_id",
    "repo",
    "version",
    "base_commit",
    "environment_setup_commit",
    "image",
    "problem_statement",
    "test_patch",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
)


def download_pages():
    # At this revision all selected IDs occur in the last three pages of the test split.
    for offset in (200, 300, 400):
        with urlopen(URL.format(offset=offset), timeout=60) as response:
            if response.headers.get("X-Revision") != REVISION:
                raise ValueError("Dataset revision changed. Review the upstream snapshot first.")
            yield from json.load(response)["rows"]


def render(records) -> str:
    selected = {
        f"{repo.replace('/', '__')}-{number}": repo
        for repo, numbers in SELECTION.items()
        for number in numbers
    }
    cases = {}
    for record in records:
        row = record["row"]
        key = row["instance_id"]
        if key not in selected:
            continue
        if record["truncated_cells"] or key in cases or row["repo"] != selected[key]:
            raise ValueError(f"Incomplete or inconsistent data for {key}")
        case = {name: row[name] for name in FIELDS}
        paths = re.findall(r"^\+\+\+ b/([^\n\t]+\.py)$", row["patch"], re.MULTILINE)
        if not paths or len(paths) != row["patch"].count("diff --git "):
            raise ValueError(f"Review changed file paths for {key}")
        case["gold_files"] = sorted(paths)
        cases[key] = case
    if missing := selected.keys() - cases.keys():
        raise ValueError(f"Missing instances: {sorted(missing)}")
    return "".join(json.dumps(cases[key], ensure_ascii=False) + "\n" for key in selected)


if __name__ == "__main__":
    TARGET.write_text(render(download_pages()), encoding="utf-8", newline="\n")
