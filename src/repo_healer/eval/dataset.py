"""Validated, package-local benchmark data. No online dataset lookup during evaluation."""

from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

DatasetName = Literal["micro", "verified"]
DATA = Path(__file__).with_name("datasets")


def safe_relative(path: str) -> str:
    if (
        not path
        or path.startswith(("/", "-"))
        or "\\" in path
        or ":" in path
        or ".." in PurePosixPath(path).parts
        or ".git" in path.lower().split("/")
        or PureWindowsPath(path).drive
        or "\0" in path
    ):
        raise ValueError(f"Unsafe benchmark path: {path!r}")
    return path


class EvalCase(BaseModel):
    instance_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    repo: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")
    base_commit: str = Field(pattern=r"^([0-9a-f]{40}|synthetic-v1)$")
    problem_statement: str = Field(min_length=1)
    test_patch: str = Field(min_length=1)
    fail_to_pass: list[str] = Field(alias="FAIL_TO_PASS", min_length=1)
    pass_to_pass: list[str] = Field(alias="PASS_TO_PASS", min_length=1)
    gold_files: list[str] = Field(min_length=1)
    files: dict[str, str] = Field(default_factory=dict)
    version: str = ""
    environment_setup_commit: str = ""
    image: str = ""

    @field_validator("fail_to_pass", "pass_to_pass", mode="before")
    @classmethod
    def parse_ids(cls, value):
        return json.loads(value) if isinstance(value, str) else value

    @property
    def test_files(self) -> list[str]:
        # SymPy uses bare test names. Scope them to the modules from the official patch.
        paths = {node.split("::")[0] for node in self.test_ids if ".py::" in node}
        if any(".py::" not in node for node in self.test_ids):
            paths.update(re.findall(r"^\+\+\+ b/([^\n\t]+\.py)$", self.test_patch, re.M))
        return sorted(safe_relative(path) for path in paths)

    @property
    def test_ids(self) -> list[str]:
        return self.fail_to_pass + self.pass_to_pass

    @model_validator(mode="after")
    def validate_case(self):
        for path in (*self.files, *self.gold_files):
            safe_relative(path)
        if len(set(self.test_ids)) != len(self.test_ids) or not all(self.test_ids):
            raise ValueError(f"Duplicate or empty test in {self.instance_id}")
        if not self.test_files:
            raise ValueError(f"No test module in {self.instance_id}")
        if self.files:
            if self.base_commit != "synthetic-v1" or not set(self.gold_files) <= self.files.keys():
                raise ValueError("Invalid micro case")
        elif not self.image or self.base_commit == "synthetic-v1":
            raise ValueError("Verified cases require a base commit and an official image")
        return self


def load_dataset(dataset: DatasetName, instance_ids: list[str] | None = None) -> list[EvalCase]:
    if dataset not in ("micro", "verified"):
        raise ValueError(f"Unknown dataset: {dataset}")
    rows = (DATA / f"{dataset}.jsonl").read_text(encoding="utf-8").splitlines()
    cases = [EvalCase.model_validate_json(row) for row in rows if row.strip()]
    known = {c.instance_id for c in cases}
    if (
        not cases
        or len(cases) != len(known)
        or any(bool(c.files) != (dataset == "micro") for c in cases)
    ):
        raise ValueError("Empty, mixed or duplicate benchmark cases")
    if missing := set(instance_ids or []) - known:
        raise ValueError(f"Unknown instance IDs: {sorted(missing)}")
    return [c for c in cases if not instance_ids or c.instance_id in instance_ids]
