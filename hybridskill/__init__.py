"""HybridSkill: Soft/Hard Split Interruptible Programmatic Skills."""

from __future__ import annotations

from typing import Any

from .client import LLMClient, LLMConfig, LLMResponse
from .fuzzer import fuzz_validate_skill
from .skill_runtime import (
    RUNTIME_PRELUDE_CODE,
    build_prelude_with_skills,
    format_skills_prompt_block,
)

__all__ = [
    "LLMConfig",
    "LLMResponse",
    "LLMClient",
    "TaskEpisodeResult",
    "extract_python_code",
    "run_appworld_episode",
    "RUNTIME_PRELUDE_CODE",
    "build_prelude_with_skills",
    "format_skills_prompt_block",
    "fuzz_validate_skill",
    "compile_hybrid_skills",
]


def __getattr__(name: str) -> Any:
    if name == "compile_hybrid_skills":
        from .compiler import compile_hybrid_skills

        return compile_hybrid_skills
    if name in ("TaskEpisodeResult", "extract_python_code", "run_appworld_episode"):
        from . import env_runner

        return getattr(env_runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
