"""Checkpoint data. Keep clients, credentials, connections and callbacks out of SQLite."""

from typing import Any, Literal, TypedDict

Backend = Literal["docker", "local"]
ReviewDecision = Literal["approve", "revise", "abort"]
Status = Literal["running", "paused", "succeeded", "patched", "aborted", "failed"]
Phase = Literal["locate", "reproduce", "patch", "human_review", "verify", "reflect"]


class Attempt(TypedDict):
    diff: str
    outcome: str
    output: str


class AgentState(TypedDict):
    run_id: str
    thread_id: str
    root_span_id: str
    repo_path: str
    issue: str
    backend: Backend
    regression_command: str | None
    config: dict[str, Any]
    phase: Phase
    status: Status
    failure_reason: str
    error: str
    repo_map: str
    candidate_files: list[str]
    initial_candidates: list[str]
    evidence: str
    repro_path: str
    repro_content: str
    reproduced: bool
    repro_output: str
    repro_baseline: dict[str, str]
    patch_diff: str
    attempts: list[Attempt]
    reflections: list[str]
    relocate: bool
    steps: int
    patch_retries: int
    syntax_retries: int
    decision: ReviewDecision | None
    feedback: str
    usage_calls: list[dict[str, Any]]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cache_hit_tokens: int
    cache_hit_rate: float
    cost_cny: float
    model_calls: dict[str, int]
