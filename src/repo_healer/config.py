"""Global settings, pricing tables, and ExperimentConfig toggles for ablations."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

RetrievalMode = Literal["keyword", "vector", "bm25_ast", "hybrid_rrf"]
PresetName = Literal[
    "exp0", "exp1_vector", "exp1_bm25_ast", "exp1_hybrid", "exp2", "exp3", "exp3_bm25_ast"
]
PositiveCost = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class ModelPricing(BaseModel):
    """Per-1M-token pricing in CNY for transparent real-time cost tracking."""

    input_cache_hit_cny_per_m: float
    input_cache_miss_cny_per_m: float
    output_cny_per_m: float


# Default DeepSeek official API pricing reference (CNY per 1M tokens).
# Can be overridden in runtime settings if provider pricing changes.
DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    # Reserve at peak prices even when the provider bills the discounted rate.
    # https://api-docs.deepseek.com/zh-cn/quick_start/pricing/
    "deepseek-flash": ModelPricing(
        input_cache_hit_cny_per_m=0.04,
        input_cache_miss_cny_per_m=2.0,
        output_cny_per_m=8.0,
    ),
    "deepseek-v4-pro": ModelPricing(
        input_cache_hit_cny_per_m=0.30,
        input_cache_miss_cny_per_m=9.0,
        output_cny_per_m=27.0,
    ),
    "deepseek-chat": ModelPricing(
        input_cache_hit_cny_per_m=0.2,
        input_cache_miss_cny_per_m=2.0,
        output_cny_per_m=3.0,
    ),
    "deepseek-reasoner": ModelPricing(
        input_cache_hit_cny_per_m=0.2,
        input_cache_miss_cny_per_m=2.0,
        output_cny_per_m=3.0,
    ),
}


class ExperimentConfig(BaseModel):
    """Explicit feature switches enabling clean apples-to-apples Exp 0 - Exp 3 ablations."""

    name: str = "exp3_full_optimized"

    # Retrieval & Context Engineering
    retrieval_mode: RetrievalMode = "hybrid_rrf"
    retrieval_top_k: int = Field(8, gt=0)
    rrf_k: int = Field(20, ge=0)
    rrf_weights: dict[str, float] = Field(
        default_factory=lambda: {"ast": 0.45, "bm25": 0.35, "vector": 0.20}
    )
    repo_map_max_tokens: int = Field(1800, ge=0)
    max_context_tokens: int = Field(24000, gt=0)
    enable_prefix_cache_layout: bool = True
    tool_output_max_chars: int = Field(4000, gt=0)

    # Orchestration & Sandbox Loop
    enable_reproduce: bool = True
    enable_verify_loop: bool = True
    enable_hitl: bool = False

    # Model Routing
    enable_model_routing: bool = True
    uniform_model_override: str | None = None

    # Triple Circuit Breakers (hard safety guardrails)
    max_steps: int = Field(25, ge=0)
    max_locate_steps: int = Field(6, ge=0)
    max_patch_retries: int = Field(3, ge=0)
    max_syntax_retries: int = Field(2, ge=0)
    max_token_budget: int = Field(180_000, ge=0)
    max_cost_cny_budget: float = Field(3.0, ge=0, allow_inf_nan=False)
    sandbox_timeout_sec: int = Field(120, gt=0)

    @classmethod
    def preset(cls, preset_name: PresetName) -> ExperimentConfig:
        """Factory returning the canonical ablation configurations defined in the blueprint."""
        if preset_name == "exp0":
            return cls(
                name="exp0_naive_baseline",
                retrieval_mode="keyword",
                enable_reproduce=False,
                enable_verify_loop=False,
                enable_model_routing=False,
                uniform_model_override="deepseek-chat",
                enable_prefix_cache_layout=False,
                max_patch_retries=0,
            )
        if preset_name == "exp1_vector":
            return cls(
                name="exp1_vector_only",
                retrieval_mode="vector",
                enable_reproduce=False,
                enable_verify_loop=False,
                enable_model_routing=False,
                uniform_model_override="deepseek-chat",
                max_patch_retries=0,
            )
        if preset_name == "exp1_bm25_ast":
            return cls(
                name="exp1_bm25_ast",
                retrieval_mode="bm25_ast",
                enable_reproduce=False,
                enable_verify_loop=False,
                enable_model_routing=False,
                uniform_model_override="deepseek-chat",
                max_patch_retries=0,
            )
        if preset_name == "exp1_hybrid":
            return cls(
                name="exp1_hybrid_rrf",
                retrieval_mode="hybrid_rrf",
                enable_reproduce=False,
                enable_verify_loop=False,
                enable_model_routing=False,
                uniform_model_override="deepseek-chat",
                max_patch_retries=0,
            )
        if preset_name == "exp2":
            return cls(
                name="exp2_full_self_healing_uniform_strong",
                retrieval_mode="hybrid_rrf",
                enable_reproduce=True,
                enable_verify_loop=True,
                enable_model_routing=False,
                uniform_model_override="deepseek-reasoner",
                enable_prefix_cache_layout=False,
            )
        if preset_name == "exp3_bm25_ast":
            # Keep the full repair loop comparable on CPU-only hosts.
            return cls.preset("exp3").model_copy(
                update={"name": "exp3_routed_bm25_ast", "retrieval_mode": "bm25_ast"}
            )
        if preset_name != "exp3":
            raise ValueError(f"Unknown experiment preset: {preset_name}")
        return cls(
            name="exp3_full_routed_cached",
            retrieval_mode="hybrid_rrf",
            enable_reproduce=True,
            enable_verify_loop=True,
            enable_model_routing=True,
            enable_prefix_cache_layout=True,
        )


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_prefix="REPO_HEALER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    fast_model: str = "deepseek-chat"
    strong_model: str = "deepseek-reasoner"

    data_dir: Path = Path(".repo_healer")
    sandbox_image: str = "repo-healer-python:3.12"
    sandbox_memory_limit: str = "2g"
    sandbox_cpu_quota: int = 200_000  # 2 CPUs (Docker CFS period=100000)

    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    otlp_endpoint: str = ""
    eval_max_cost_cny: PositiveCost | None = None
    eval_preset_budgets_cny: dict[PresetName, PositiveCost] = Field(default_factory=dict)
    eval_total_budget_cny: PositiveCost | None = None

    @property
    def trace_db_path(self) -> Path:
        return self.data_dir / "traces.db"

    @property
    def checkpoint_db_path(self) -> Path:
        return self.data_dir / "checkpoints.db"

    def ensure_data_dir(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
