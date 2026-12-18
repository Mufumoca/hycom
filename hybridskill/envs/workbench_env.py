"""WorkBench (COLM 2024 / Revisited 2026) Stateful Enterprise Benchmark Environment & Method Suite.

Integrates WorkBench's 5 persistent enterprise databases + company directory (27 tools across 6 toolkits,
690 tasks across `email`, `calendar`, `analytics`, `project_management`, `customer_relationship_manager`,
and `multi_domain`) into an isolated pure-Python stateful REPL (`apis.<domain>.<tool>(...)`, `apis.api_docs`,
`apis.supervisor`) with 100% faithful official WorkBench state-diff grading and full support for all 6
Main-Table methods (`codeact`, `awm`, `wikiskill`, `trove`, `asi`, `hybridskill`) + 4 Component Ablations.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
import contextlib
import copy
import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import io
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import sys
import threading
import time
import traceback
import types
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _ensure_hybridskill_namespace_without_appworld() -> None:
    """Allow importing `hybridskill.{client,concurrency,router}` in `.bench-venv` without `appworld`."""
    if "hybridskill" not in sys.modules and importlib.util.find_spec("appworld") is None:
        pkg = types.ModuleType("hybridskill")
        pkg.__path__ = [str(ROOT_DIR / "hybridskill")]
        pkg.__package__ = "hybridskill"
        sys.modules["hybridskill"] = pkg
    if "hybridskill.envs" not in sys.modules:
        envs_pkg = types.ModuleType("hybridskill.envs")
        envs_pkg.__path__ = [str(ROOT_DIR / "hybridskill" / "envs")]
        envs_pkg.__package__ = "hybridskill.envs"
        sys.modules["hybridskill.envs"] = envs_pkg


_ensure_hybridskill_namespace_without_appworld()

from hybridskill.client import LLMClient  # noqa: E402
from hybridskill.concurrency import acquire_global_cpu_slot  # noqa: E402
from hybridskill.provenance import sha256_text  # noqa: E402
from hybridskill.router import tokenize  # noqa: E402
from hybridskill.subprocess_sandbox import (  # noqa: E402
    SubprocessREPLSandbox,
    run_one_shot_isolated_skill,
)

WORKBENCH_REPO_DIR = Path(os.environ.get("WORKBENCH_ROOT", str(ROOT_DIR / "external_benchmarks" / "WorkBench")))
DEFAULT_SPLITS_PATH = ROOT_DIR / "configs" / "workbench_splits.json"
DEFAULT_ARTIFACTS_DIR = ROOT_DIR / "memory_banks" / "gpt6_luna" / "workbench"

_MAX_OBS_CHARS = 6000
_HEAD_OBS_CHARS = 4500
_TAIL_OBS_CHARS = 1200
_FENCED_PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_FENCED_ANY_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)


@dataclass
class TaskEpisodeResult:
    task_id: str
    method: str
    success: bool
    difficulty: int
    num_tests: int
    num_passed: int
    collateral_fail: bool
    turns_used: int
    prompt_tokens: int
    completion_tokens: int
    llm_calls: int
    cached_calls: int
    skill_calls: int
    yield_count: int
    yield_resolved: int
    silent_misexec_flag: bool
    wall_s: float
    final_answer: str
    error: str
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    unintended_mutations: int = 0
    executed_tool_calls: list[str] = field(default_factory=list)
    skill_yield_count: int = 0
    guard_intercept_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _is_valid_py(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _is_bare_ident(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
        return isinstance(tree.body[0].value, (ast.Name, ast.Constant))
    return False


def extract_python_code(text: str) -> str:
    """Extract executable Python code from an LLM response."""
    if not text or not text.strip():
        return ""
    py_blocks = [b.strip() for b in _FENCED_PY_RE.findall(text) if b.strip()]
    if py_blocks:
        if len(py_blocks) == 1:
            return py_blocks[0]
        valid = [b for b in py_blocks if _is_valid_py(b)]
        return "\n\n".join(valid if valid else py_blocks)
    any_blocks = [b.strip() for b in _FENCED_ANY_RE.findall(text) if b.strip()]
    if any_blocks:
        valid_any = [b for b in any_blocks if _is_valid_py(b)]
        return "\n\n".join(valid_any) if valid_any else any_blocks[0]
    unclosed = re.search(r"```(?:python|py)?\s*\n(.*)$", text, re.IGNORECASE | re.DOTALL)
    if unclosed:
        cand = unclosed.group(1).strip().strip("`").strip()
        if cand:
            return cand
    stripped = text.strip()
    if _is_valid_py(stripped) and not _is_bare_ident(stripped):
        return stripped
    lines = stripped.splitlines()
    for i in range(len(lines)):
        sub = "\n".join(lines[i:]).strip()
        if sub and _is_valid_py(sub) and not _is_bare_ident(sub):
            return sub
    return ""


def _truncate_observation(obs: str, max_chars: int = _MAX_OBS_CHARS) -> str:
    if len(obs) <= max_chars:
        return obs
    notice = (
        f"\n...[OUTPUT TRUNCATED: {len(obs)} total chars > {max_chars} limit; "
        f"showing first {_HEAD_OBS_CHARS} and last {_TAIL_OBS_CHARS} chars.]...\n"
    )
    return obs[:_HEAD_OBS_CHARS] + notice + obs[-_TAIL_OBS_CHARS:]

if str(WORKBENCH_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(WORKBENCH_REPO_DIR))

# Official WorkBench imports (read-only external repo)
import src.tools.state as wb_state_mod  # noqa: E402
from src.data_generation.data_generation_utils import HARDCODED_CURRENT_TIME  # noqa: E402
from src.evals.actions import (  # noqa: E402
    EXECUTED_STATE_FIELDS,
    _parse_and_dispatch,
    convert_intermediate_step_to_function_call,
)
from src.evals.evaluation import (  # noqa: E402
    BENCHMARK_END_DATE,
    BENCHMARK_END_DATE_OFF_BY_ONE,
    CASE_SENSITIVE_FIELDS,
    SIDE_EFFECT_STATE_FIELDS,
    accept_either_chart_end_date,
)
from src.tools.tool import Tool  # noqa: E402
from src.tools.toolkits import all_tools, tools_with_side_effects  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Domain Definitions
# ---------------------------------------------------------------------------

CSV_TASK_DOMAINS: tuple[str, ...] = (
    "analytics",
    "calendar",
    "customer_relationship_manager",
    "email",
    "multi_domain",
    "project_management",
)

WORKBENCH_USER_APPS: tuple[str, ...] = (
    "email",
    "calendar",
    "analytics",
    "project_management",
    "customer_relationship_manager",
    "company_directory",
)

APP_ALIASES: dict[str, str] = {
    "crm": "customer_relationship_manager",
    "customer_relationship_management": "customer_relationship_manager",
    "directory": "company_directory",
    "pm": "project_management",
    "projects": "project_management",
    "emails": "email",
    "events": "calendar",
}

APP_DESCRIPTIONS: dict[str, str] = {
    "api_docs": "Inspect WorkBench app descriptions, endpoint lists, parameter schemas, and return conventions.",
    "supervisor": "View active task metadata, current workplace date/time, and call complete_task(answer=...).",
    "email": "Search, inspect, send, reply, forward, and delete workplace emails.",
    "calendar": "Search, inspect, create, update, and delete workplace calendar meetings/events.",
    "analytics": "Query website visitor metrics, session durations, traffic sources, engaged users, and create plots.",
    "project_management": "Search, inspect, create, update, and delete project board tasks across Backlog/In Progress/In Review/Completed.",
    "customer_relationship_manager": "Search, add, update, and delete CRM customer records, statuses, product interests, and follow-up dates.",
    "company_directory": "Look up employee email addresses (`@atlas.com`) in the company directory by name substring.",
}

WB_MAIN_METHODS: tuple[str, ...] = (
    "codeact",
    "awm",
    "wikiskill",
    "trove",
    "asi",
    "hybridskill",
)

WB_ABLATION_METHODS: tuple[str, ...] = (
    "hs_no_fuzzer",
    "hs_no_yield",
    "hs_no_write_stage",
    "hs_unrouted_all",
)

WB_ORTHOGONAL_METHODS: tuple[str, ...] = (
    "hs_pure_noguard",
    "raw_plus_guard",
    "hs_soft_only",
    "hs_hard_only_nosoft",
    "hs_unrouted_fixed_notes",
)

WB_V2_CONTROL_METHODS: tuple[str, ...] = (
    "hs_primitives_only",
    "hs_unpruned_soft_notes",
    "awm_routed",
    "wikiskill_routed",
    "trove_routed",
    "asi_routed",
)

WB_ALL_METHODS: tuple[str, ...] = (
    WB_MAIN_METHODS + WB_ABLATION_METHODS + WB_ORTHOGONAL_METHODS + WB_V2_CONTROL_METHODS
)
WB_NO_ARTIFACT_METHODS: frozenset[str] = frozenset({"codeact", "raw_plus_guard", "hs_primitives_only"})
WB_EXTERNAL_BASELINES: frozenset[str] = frozenset({"codeact", "awm", "wikiskill", "trove", "asi"})
WB_ROUTED_BASELINE_CONTROLS: frozenset[str] = frozenset({
    "awm_routed",
    "wikiskill_routed",
    "trove_routed",
    "asi_routed",
})


def resolve_wb_v2_clean(
    artifacts_dir: Path | str | None = None,
    v2_clean: bool | None = None,
) -> bool:
    """Resolve whether Clean V2 mode (`v2_clean=True`) is active.

    Activates automatically when `v2_clean=True` is passed explicitly, when `artifacts_dir`
    contains `'v2'` in its path, or when `manifest.json` has `"schema_version": "v2_clean"`.
    """
    if v2_clean is not None:
        return bool(v2_clean)
    if artifacts_dir is not None:
        art_path = Path(artifacts_dir)
        if any("v2" in part.lower() for part in art_path.parts):
            return True
        manifest_path = art_path / "manifest.json"
        if manifest_path.exists():
            try:
                m_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(m_obj, dict) and m_obj.get("schema_version") == "v2_clean":
                    return True
            except Exception:
                pass
    return False

SIDE_EFFECT_TOOL_NAMES: frozenset[str] = frozenset(t.name for t in tools_with_side_effects)
TRUNCATED_5_TOOLS: frozenset[str] = frozenset({
    "email.search_emails",
    "calendar.search_events",
    "customer_relationship_manager.search_customers",
})

# Shared identically across ALL 6 Main-Table methods and ALL 4 Ablations (zero handicapping!)
BASE_WORKBENCH_SYSTEM_PROMPT: str = """You are an autonomous Python agent solving workplace tasks inside the stateful WorkBench interactive Python REPL.

### Workplace Clock & Business Rules:
- Today's date is Thursday, 2023-11-30 and the current time is 00:00:00. Remember the current date and time when completing tasks.
- Meetings must not start before 9am (09:00:00) or end after 6pm (18:00:00).
- Do not ask for confirmation in plain text before executing actions. Execute all actions explicitly requested by the user task directly inside the REPL, and do not modify or delete unrelated records.

### Execution & Coding Rules:
1. Write exactly ONE executable ```python ... ``` block per turn. Variables, functions, and imports persist across turns. Use `print(...)` to inspect intermediate results cleanly.
2. **Inspect API Docs Before Guessing**: Never guess tool names, parameter names, valid enum values, or field names.
   - `apis.api_docs.show_app_descriptions()` lists available apps (`email`, `calendar`, `analytics`, `project_management`, `customer_relationship_manager`, `company_directory`).
   - `apis.api_docs.show_api_descriptions(app_name="<app>")` lists all tools in `<app>`.
   - `apis.api_docs.show_api_doc(app_name="<app>", api_name="<api>")` shows exact parameter names, required formats, valid enum choices, search result limits, and return types.
3. **Tool Invocation & Return Values**:
   - Call tools via `apis.<app>.<tool>(...)` using keyword or positional arguments (e.g. `apis.email.search_emails(query="...")`, `apis.company_directory.find_email_address(name="...")`).
   - Read/search tools return parsed Python `list` or `dict` when records match, or a plain `str` status message when empty/invalid (e.g. `"No employee found with that name."`, `"No search parameters provided."`, `"Task not found."`). Always check `isinstance(res, (list, dict))` before indexing!
4. **Completing the Task**:
   - Verify all conditions in the instruction carefully before mutating state (if a conditional task's condition is not met, perform no mutations).
   - When finished, call `apis.supervisor.complete_task(answer=...)` (or `apis.supervisor.complete_task()` if no text answer is needed)."""

MONOLITHIC_SKILL_ADDENDUM: str = """
### Pre-Loaded Python Toolbox (`skills.*`):
- Reusable Python helper functions are pre-loaded on the global `skills` namespace (see signatures, wrapped endpoints, and docstrings in user context).
- When a helper in `skills.*` matches a domain or workflow in your task, call `res = skills.<func_name>(apis, ...)` on Turn 1 and inspect compactly (`print(type(res), res[:3] if isinstance(res, list) else res)`), or fall back to raw `apis.*` calls whenever a helper does not fit the exact task."""

HYBRIDSKILL_WB_ADDENDUM: str = """
### Pre-Loaded Soft+Hard HybridSkills & Open-World Runtime Helpers:
1. **Hard Lookup Shortcuts (`skills.<name>`)**: Schema-verified, truncation-safe read/join/free-slot/analytics helpers for relevant domains are mounted on `skills.<name>(apis, ...)` (docstrings in user context). Call matching `skills.<name>(apis, ...)` on Turn 1 to resolve people/entities and gather complete candidate sets without 5-item truncation.
2. **Open-World Fallback & Workplace Ownership Rules (CRITICAL)**:
   - Mounted `skills.*` only accelerate reads, cross-domain entity lookups, and slot/metric calculations — they are NEVER exhaustive. For ANY state mutation (`create_*`, `update_*`, `delete_*`, `send_email`, `reply_email`, `forward_email`, `add_customer`, `create_plot`) or uncovered query, inspect `apis.api_docs.show_api_doc` if needed and call `apis.<app>.*` directly.
   - All records in `calendar` and `email` belong to the current logged-in user (`participant_email` / `sender/recipient` is the other party). Never abstain on first names (resolve via `skills.*` or `apis.company_directory.find_email_address`), omitted years (`2023`), or 12-hour times within `09:00–18:00` work hours (e.g. `1` -> `13:00:00`, `2` -> `14:00:00`, `1.5 hour` -> `duration="90"`).
   - When an `analytics` chart request names the exact metric(s) directly without any condition or ranking (`"most/least popular"`), inspect `show_api_doc("analytics", "create_plot")` and call `apis.analytics.create_plot(...)` directly (mapping `"distribution"` -> `plot_type="histogram"`). When the request has a condition (`"if"`/`"was"`/`"did"`) OR asks to plot the `"most/least popular"` traffic source, query the analytics count/duration tools across the candidate range/sources first!
3. **Runtime Helpers & Soft/Hard Split (`[HYBRID_YIELD]`)**:
   - `hs_paginate(fetch_fn, **kwargs)` exhaustively collects all matching records across date/status facets without 5-item truncation; `hs_stage_write(write_fn, preview, confirm=False, **kwargs)` optionally previews writes before `confirm=True`.
   - If `[HYBRID_YIELD] checkpoint_id=...` appears on ambiguities, ties, or premature completion, inspect the hint/candidates (`cp = hs_resume(cp_id)`) and execute the verified lookup/action in the next Python turn before calling `apis.supervisor.complete_task()`."""

HYBRIDSKILL_WB_NO_WRITE_STAGE_ADDENDUM: str = """
### Pre-Loaded Soft+Hard HybridSkills & Open-World Runtime Helpers:
1. **Hard Lookup Shortcuts (`skills.<name>`)**: Schema-verified, truncation-safe read/join helpers for relevant domains are mounted on `skills.<name>(apis, ...)` (docstrings in user context).
2. **Open-World Fallback Rule (CRITICAL)**: Mounted `skills.*` only accelerate reads/joins — for any other endpoint or write action, inspect `apis.api_docs.show_api_doc` and call `apis.<app>.*` directly.
3. **Runtime Helpers & `[HYBRID_YIELD]`**: `hs_paginate(fetch_fn, **kwargs)` is pre-loaded globally; if `[HYBRID_YIELD]` appears on ties/ambiguities, inspect candidates (`hs_resume(cp_id)`) and resolve in the next Python turn."""

HYBRIDSKILL_WB_NO_YIELD_ADDENDUM: str = """
### Pre-Loaded Compiled Skills & Open-World Runtime Helpers:
1. Compiled read/join helpers are mounted on `skills.<name>(apis, ...)` (docstrings in user context); call `res = skills.<name>(apis, ...)` and inspect compactly.
2. **Open-World Fallback Rule (CRITICAL)**: Mounted `skills.*` only accelerate reads/joins — for any other endpoint or write action, inspect `apis.api_docs.show_api_doc` and call `apis.<app>.*` directly (using `hs_paginate(fetch_fn, **kwargs)` freely to avoid 5-item search truncation)."""

HYBRIDSKILL_WB_RUNTIME_ONLY_ADDENDUM: str = """
### Pre-Loaded Open-World Runtime Helpers:
1. `hs_paginate(fetch_fn, **kwargs)` -> exhaustively collects all matching records across date/status facets so 5-item-capped search tools (`search_emails`, `search_events`, `search_customers`) never truncate at 5 results, returning `[]` safely when no records match."""

HYBRIDSKILL_PURE_NOGUARD_WB_ADDENDUM: str = """
### Pre-Loaded Soft+Hard HybridSkills & Runtime Helpers:
1. **Hard Lookup Shortcuts (`skills.<name>`)**: Schema-verified, truncation-safe read/join helpers for relevant apps are mounted on `skills.<name>(apis, ...)` (signatures and docstrings in user context). Call matching `skills.<name>(apis, ...)` on Turn 1 and inspect the returned result compactly.
2. **Open-World Fallback**: Mounted `skills.*` only accelerate read/lookup sub-routines and are non-exhaustive. For state mutations or any uncovered endpoint, inspect `apis.api_docs.show_api_doc` if needed and call `apis.<app>.*` directly.
3. **Pagination & Ambiguity Handoff**: `hs_paginate(fetch_fn, **kwargs)` collects matching records without 5-item search truncation. If a `skills.*` call returns `[HYBRID_YIELD]` on multi-match ambiguity (`cp = hs_resume(cp_id)`), inspect `candidates` against the task instruction before executing actions."""

RAW_PLUS_GUARD_WB_ADDENDUM: str = """
### Runtime Completion Guard (`[HYBRID_YIELD]`):
- Calling `apis.supervisor.complete_task()` before executing any domain tool call triggers a `[HYBRID_YIELD]` verification checkpoint. If `[HYBRID_YIELD] checkpoint_id=...` appears, inspect the hint (`cp = hs_resume(cp_id)`) and execute the verified lookup/action in the next Python turn before calling `apis.supervisor.complete_task()`."""

# 100% Domain-Agnostic Mechanism Contract (`v2_clean=True` — zero benchmark/API/date/metric priors)
HYBRIDSKILL_WB_V2_CLEAN_ADDENDUM: str = """
### Pre-Loaded HybridSkills & Runtime Primitives:
1. **Compiled Read Helpers (`skills.<name>`)**: Verified, non-mutating read and cross-namespace lookup helpers for relevant domains are mounted on `skills.<name>(apis, ...)` (signatures and docstrings appear in user context). Call matching `skills.<name>(apis, ...)` on Turn 1 and print a compact summary of the returned data.
2. **Schema-Driven Pagination (`hs_paginate`)**: `hs_paginate(fetch_fn, **kwargs)` introspects tool schemas to partition enum facets, temporal bounds, and query tokens so capped read endpoints return complete result sets without truncation (returning `[]` on status messages).
3. **Ambiguity Suspension & Checkpoints (`hs_yield` / `hs_resume`)**: When a helper encounters tied extrema or ambiguous multi-record matches, or when `apis.supervisor.complete_task()` is called before any domain tool call, execution emits `[HYBRID_YIELD] checkpoint_id=<cp_id>` (previewing at most 4 items). Call `cp = hs_resume('<cp_id>')` to inspect all saved candidates before acting.
4. **Induced Invariants & Open-World Fallback**: Follow train-induced parameter invariants in user context. Mounted `skills.*` cover read sub-routines only; for state mutations or uncovered queries, inspect `apis.api_docs.show_api_doc` and call `apis.<app>.<tool>(...)` directly."""

HYBRIDSKILL_WB_V2_CLEAN_PURE_NOGUARD_ADDENDUM: str = """
### Pre-Loaded HybridSkills & Runtime Primitives:
1. **Compiled Read Helpers (`skills.<name>`)**: Verified, non-mutating read and cross-namespace lookup helpers for relevant domains are mounted on `skills.<name>(apis, ...)` (signatures and docstrings appear in user context). Call matching `skills.<name>(apis, ...)` on Turn 1 and print a compact summary of the returned data.
2. **Schema-Driven Pagination (`hs_paginate`)**: `hs_paginate(fetch_fn, **kwargs)` introspects tool schemas to partition enum facets, temporal bounds, and query tokens so capped read endpoints return complete result sets without truncation.
3. **Ambiguity Suspension & Checkpoints (`hs_yield` / `hs_resume`)**: When a `skills.*` helper emits `[HYBRID_YIELD] checkpoint_id=<cp_id>` on tied extrema or ambiguous multi-record matches, call `cp = hs_resume('<cp_id>')` to inspect all saved candidates before acting.
4. **Induced Invariants & Open-World Fallback**: Follow train-induced parameter invariants in user context. Mounted `skills.*` cover read sub-routines only; for state mutations or uncovered queries, inspect `apis.api_docs.show_api_doc` and call `apis.<app>.<tool>(...)` directly."""

HYBRIDSKILL_WB_V2_CLEAN_NO_YIELD_ADDENDUM: str = """
### Pre-Loaded HybridSkills & Runtime Primitives:
1. **Compiled Read Helpers (`skills.<name>`)**: Verified, non-mutating read helpers for relevant domains are mounted on `skills.<name>(apis, ...)` (signatures and docstrings appear in user context).
2. **Schema-Driven Pagination & Open-World Fallback**: Use `hs_paginate(fetch_fn, **kwargs)` on capped read endpoints; for state mutations or uncovered queries, inspect `apis.api_docs.show_api_doc` and call `apis.<app>.<tool>(...)` directly."""

HYBRIDSKILL_WB_V2_CLEAN_PRIMITIVES_ONLY_ADDENDUM: str = """
### Pre-Loaded Runtime Primitives:
1. **Schema-Driven Pagination (`hs_paginate`)**: `hs_paginate(fetch_fn, **kwargs)` introspects tool schemas to partition enum facets, temporal bounds, and query tokens so capped read endpoints return complete result sets without truncation (returning `[]` on status messages).
2. **Open-World Execution**: Inspect tool schemas via `apis.api_docs.show_api_doc` and invoke `apis.<app>.<tool>(...)` directly."""

RAW_PLUS_GUARD_WB_V2_CLEAN_ADDENDUM: str = """
### Runtime Completion Verification (`[HYBRID_YIELD]`):
- Calling `apis.supervisor.complete_task()` before executing any domain tool call emits `[HYBRID_YIELD] checkpoint_id=<cp_id>`. When this checkpoint appears, inspect tool schemas via `apis.api_docs.show_api_doc` (`cp = hs_resume('<cp_id>')`) and execute the required verification or action in the next Python turn before calling `apis.supervisor.complete_task()`."""

WB_V2_ZERO_CALL_GUARD_HINT_WITH_SKILLS: str = (
    "Zero domain tool calls have been executed yet. Inspect relevant helpers on `skills.*` or tool schemas "
    "via `apis.api_docs.show_api_doc`, verify task conditions, and execute any required tool calls before calling `complete_task()`."
)
WB_V2_ZERO_CALL_GUARD_HINT_NO_SKILLS: str = (
    "Zero domain tool calls have been executed yet. Inspect tool schemas via `apis.api_docs.show_api_doc`, "
    "verify task conditions, and execute any required tool calls before calling `complete_task()`."
)


# ---------------------------------------------------------------------------
# Pristine Sandbox Loader & Official State-Diff Grading
# ---------------------------------------------------------------------------

_INIT_LOCK = threading.Lock()
_PRISTINE_STATE: wb_state_mod.ToolState | None = None
_GROUND_TRUTH_CACHE: dict[str, tuple[str, dict[str, Any]]] | None = None
_PRISTINE_NORM_CACHE: dict[str, pd.DataFrame] | None = None


def _ensure_pristine_workbench_state() -> wb_state_mod.ToolState:
    """Load WorkBench's CSV tables once per process via absolute paths (cwd-independent)."""
    global _PRISTINE_STATE
    with _INIT_LOCK:
        if _PRISTINE_STATE is None:
            cal_df = pd.read_csv(WORKBENCH_REPO_DIR / "data/processed/calendar_events.csv", dtype=str)
            em_df = pd.read_csv(WORKBENCH_REPO_DIR / "data/processed/emails.csv", dtype=str)
            an_df = pd.read_csv(WORKBENCH_REPO_DIR / "data/processed/analytics_data.csv", dtype=str)
            an_df["user_engaged"] = an_df["user_engaged"] == "True"
            plots_df = pd.DataFrame(columns=pd.Index(["file_path"]))
            pm_df = pd.read_csv(WORKBENCH_REPO_DIR / "data/processed/project_tasks.csv", dtype=str)
            crm_df = pd.read_csv(
                WORKBENCH_REPO_DIR / "data/processed/customer_relationship_manager_data.csv",
                dtype=str,
            )
            dir_df = pd.read_csv(
                WORKBENCH_REPO_DIR / "data/raw/email_addresses.csv",
                header=None,
                names=["email_address"],
                dtype=str,
            )
            _PRISTINE_STATE = wb_state_mod.ToolState(
                calendar_events=cal_df,
                emails=em_df,
                analytics_data=an_df,
                plots_data=plots_df,
                project_tasks=pm_df,
                crm_data=crm_df,
                directory_emails=dir_df,
            )
            # Install onto WorkBench's state module so state.reset() / get_state() work from any cwd
            wb_state_mod._pristine = _PRISTINE_STATE
        return _PRISTINE_STATE


def _normalize_df_for_eval(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Exact WorkBench state normalization: chart end-date canonicalization + case normalization."""
    out = df.copy()
    if name == "plots_data" and "file_path" in out.columns and not out.empty:
        out["file_path"] = out["file_path"].astype(str).str.replace(
            rf"^(plots/[^_]+_){re.escape(BENCHMARK_END_DATE_OFF_BY_ONE)}(_.+)$",
            rf"\g<1>{BENCHMARK_END_DATE}\g<2>",
            regex=True,
        )
    for col in out.columns:
        if col not in CASE_SENSITIVE_FIELDS:
            out[col] = out[col].map(lambda x: x.lower() if isinstance(x, str) else x)
    return out


def _df_unordered_equals(pred: pd.DataFrame, gt: pd.DataFrame) -> bool:
    """Exact WorkBench order-independent row comparison (`_states_match`)."""
    if list(pred.columns) != list(gt.columns):
        return False
    if len(pred) != len(gt):
        return False
    if len(pred) == 0:
        return True
    cols = list(gt.columns)
    pred_sorted = pred.sort_values(by=cols, na_position="last").reset_index(drop=True)
    gt_sorted = gt.sort_values(by=cols, na_position="last").reset_index(drop=True)
    return bool(pred_sorted.equals(gt_sorted))


def _count_row_multiset_diff(df_a: pd.DataFrame, df_b: pd.DataFrame) -> int:
    """Count symmetric multiset difference in rows between two normalized DataFrames."""
    def _to_counter(df: pd.DataFrame) -> Counter[tuple[Any, ...]]:
        if df.empty:
            return Counter()
        filled = df.fillna("__WB_NA__")
        return Counter(tuple(row) for row in filled.itertuples(index=False, name=None))

    ca = _to_counter(df_a)
    cb = _to_counter(df_b)
    diff = sum((ca - cb).values()) + sum((cb - ca).values())
    return int(diff)


def _get_pristine_normalized_states() -> dict[str, pd.DataFrame]:
    global _PRISTINE_NORM_CACHE
    if _PRISTINE_NORM_CACHE is None:
        pristine = _ensure_pristine_workbench_state()
        _PRISTINE_NORM_CACHE = {
            name: _normalize_df_for_eval(name, getattr(pristine, name))
            for name in EXECUTED_STATE_FIELDS
        }
    return _PRISTINE_NORM_CACHE


_WB_TOOL_DISPATCH: dict[str, Tool] = {t.name: t for t in all_tools}


def _escape_wb_arg_value(v: str) -> str:
    return (
        str(v)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def _serialize_wb_tool_call(tool_name: str, tool_input: dict[str, Any]) -> str:
    """Losslessly serialize executed WorkBench tool calls, preserving explicit `None` kwargs (`k=None`)."""
    args: list[str] = []
    for k, v in tool_input.items():
        if v is None:
            args.append(f"{k}=None")
        else:
            args.append(f'{k}="{_escape_wb_arg_value(str(v))}"')
    return f"{tool_name}.func({', '.join(args)})"


def _dispatch_workbench_action(action: str) -> bool:
    """Replay a serialized WorkBench action string, preserving explicit `None` keyword arguments 1-to-1."""
    tree = ast.parse(action, mode="eval")
    call = tree.body
    if not isinstance(call, ast.Call):
        return False

    func_parts: list[str] = []
    node = call.func
    while isinstance(node, ast.Attribute):
        func_parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        func_parts.append(node.id)
    func_parts.reverse()

    parts = func_parts[:-1] if len(func_parts) >= 3 and func_parts[-1] == "func" else func_parts
    tool_name = ".".join(parts)
    tool = _WB_TOOL_DISPATCH.get(tool_name)
    if tool is None:
        return False

    kwargs: dict[str, Any] = {}
    for kw in call.keywords:
        if kw.arg is None:
            continue
        value = ast.literal_eval(kw.value)
        kwargs[kw.arg] = None if value is None else str(value)

    tool(**kwargs)
    return True


def replay_workbench_actions(actions: list[str]) -> tuple[bool, dict[str, pd.DataFrame]]:
    """Replay WorkBench action strings on an isolated pristine ToolState without touching caller state."""
    pristine = _ensure_pristine_workbench_state()
    prev_state = getattr(wb_state_mod._local, "tool_state", None)
    temp_state = pristine.copy()
    wb_state_mod._local.tool_state = temp_state
    try:
        canon_actions = accept_either_chart_end_date(
            [a.replace("\n", "\\n") for a in (actions or [])]
        )
        ok = True
        for act in canon_actions:
            try:
                dispatched = _dispatch_workbench_action(act)
            except (SyntaxError, ValueError, KeyError, AttributeError, TypeError):
                ok = False
                continue
            if not dispatched:
                ok = False
        norm_states = {
            name: _normalize_df_for_eval(name, getattr(temp_state, name))
            for name in EXECUTED_STATE_FIELDS
        }
        return ok, norm_states
    finally:
        wb_state_mod._local.tool_state = prev_state


def evaluate_workbench_state(
    post_episode_state: wb_state_mod.ToolState,
    ground_truth_actions: list[str],
    recorded_calls: list[str] | None = None,
) -> dict[str, Any]:
    """Grade post-episode sandbox DataFrames strictly via official WorkBench state-diff semantics."""
    gt_ok, gt_norm = replay_workbench_actions(ground_truth_actions)
    if not gt_ok:
        raise RuntimeError(f"Ground-truth actions failed to replay cleanly: {ground_truth_actions}")

    pred_norm = {
        name: _normalize_df_for_eval(name, getattr(post_episode_state, name))
        for name in EXECUTED_STATE_FIELDS
    }
    pristine_norm = _get_pristine_normalized_states()

    table_matches = {
        name: _df_unordered_equals(pred_norm[name], gt_norm[name])
        for name in EXECUTED_STATE_FIELDS
    }
    success = all(table_matches.values())

    # Official WorkBench `has_side_effects`: any mutation on persistent enterprise tables when not correct
    side_effect_tables_changed = any(
        not _df_unordered_equals(pred_norm[name], pristine_norm[name])
        for name in SIDE_EFFECT_STATE_FIELDS
    )

    # Also count unintended row mutations (rows present in pred_norm that are neither in pristine_norm nor gt_norm,
    # or rows deleted in pred_norm that were preserved in gt_norm)
    unintended_mutations = 0
    for name in SIDE_EFFECT_STATE_FIELDS:
        if not table_matches[name]:
            # Check symmetric difference vs ground-truth and vs pristine
            p_cnt = Counter(
                tuple(r) for r in pred_norm[name].fillna("__WB_NA__").itertuples(index=False, name=None)
            )
            o_cnt = Counter(
                tuple(r) for r in pristine_norm[name].fillna("__WB_NA__").itertuples(index=False, name=None)
            )
            g_cnt = Counter(
                tuple(r) for r in gt_norm[name].fillna("__WB_NA__").itertuples(index=False, name=None)
            )
            added_by_agent = p_cnt - o_cnt
            expected_added = g_cnt - o_cnt
            unexpected_added = added_by_agent - expected_added

            removed_by_agent = o_cnt - p_cnt
            expected_removed = o_cnt - g_cnt
            unexpected_removed = removed_by_agent - expected_removed
            unintended_mutations += sum(unexpected_added.values()) + sum(unexpected_removed.values())

    collateral_fail = bool((not success) and (side_effect_tables_changed or unintended_mutations > 0))

    pred_se_calls = [
        c.lower()
        for c in accept_either_chart_end_date([x.replace("\n", "\\n") for x in (recorded_calls or [])])
        if ".".join(c.split("(")[0].split(".")[:2]) in SIDE_EFFECT_TOOL_NAMES
    ]
    gt_se_calls = [
        c.lower()
        for c in accept_either_chart_end_date([x.replace("\n", "\\n") for x in (ground_truth_actions or [])])
    ]
    exact_match = sorted(pred_se_calls) == sorted(gt_se_calls)

    num_tables = len(EXECUTED_STATE_FIELDS)
    num_tables_passed = sum(1 for v in table_matches.values() if v)

    return {
        "success": bool(success),
        "exact_match": bool(exact_match),
        "collateral_fail": bool(collateral_fail),
        "unintended_mutations": int(unintended_mutations),
        "num_tests": num_tables,
        "num_passed": num_tables_passed,
        "num_gt_actions": len(ground_truth_actions or []),
        "num_pred_side_effect_actions": len(pred_se_calls),
    }


# ---------------------------------------------------------------------------
# Dataset Loading & Disjoint Zero-Leakage Splits (`seed=42`)
# ---------------------------------------------------------------------------

def _load_all_raw_tasks_internal() -> dict[str, dict[str, Any]]:
    """Internal catalog loader indexed by `f'{domain}_{row_idx:03d}'`."""
    global _GROUND_TRUTH_CACHE
    with _INIT_LOCK:
        if _GROUND_TRUTH_CACHE is not None:
            return _GROUND_TRUTH_CACHE  # type: ignore[return-value]

        catalog: dict[str, dict[str, Any]] = {}
        gt_dir = WORKBENCH_REPO_DIR / "data" / "processed" / "tasks_and_outcomes"
        for domain in CSV_TASK_DOMAINS:
            csv_path = gt_dir / f"{domain}_tasks_and_outcomes.csv"
            df = pd.read_csv(csv_path, dtype=str)
            tmpl_order: dict[str, int] = {}
            for row_idx, row in df.iterrows():
                base_tmpl = str(row["base_template"])
                if base_tmpl not in tmpl_order:
                    tmpl_order[base_tmpl] = len(tmpl_order)
                t_idx = tmpl_order[base_tmpl]
                tid = f"{domain}_{int(row_idx):03d}"
                raw_domains = ast.literal_eval(str(row["domains"]))
                norm_domains = [APP_ALIASES.get(str(d).lower(), str(d).lower()) for d in raw_domains]
                outcome_list = [
                    str(a) for a in ast.literal_eval(str(row["outcome"]))
                ]
                catalog[tid] = {
                    "task_id": tid,
                    "csv_domain": domain,
                    "row_index": int(row_idx),
                    "template_id": f"{domain}_t{t_idx:02d}",
                    "base_template": base_tmpl,
                    "chosen_template": str(row["chosen_template"]),
                    "instruction": str(row["task"]),
                    "domains": norm_domains,
                    "_ground_truth_actions": outcome_list,
                }
        _GROUND_TRUTH_CACHE = catalog  # type: ignore[assignment]
        return catalog


def generate_workbench_splits(
    seed: int = 42,
    train_per_csv: int = 10,
    dev_pilot_per_csv: int = 5,
    test_full_per_csv: int = 30,
) -> dict[str, Any]:
    """Deterministically stratify 690 WorkBench tasks across all 6 CSVs & 69 templates with zero leakage."""
    catalog = _load_all_raw_tasks_internal()
    rng = random.Random(seed)

    by_csv_tmpl: dict[str, dict[str, list[str]]] = {d: defaultdict(list) for d in CSV_TASK_DOMAINS}
    for tid, rec in sorted(catalog.items()):
        by_csv_tmpl[rec["csv_domain"]][rec["template_id"]].append(tid)

    train_ids: list[str] = []
    dev_pilot_ids: list[str] = []
    test_full_ids: list[str] = []
    per_csv_counts: dict[str, dict[str, int]] = {}

    for domain in CSV_TASK_DOMAINS:
        tmpl_map = by_csv_tmpl[domain]
        tmpl_keys = sorted(tmpl_map.keys())
        rng.shuffle(tmpl_keys)
        pools: dict[str, list[str]] = {}
        for tk in tmpl_keys:
            items = list(tmpl_map[tk])
            rng.shuffle(items)
            pools[tk] = items

        def _draw_round_robin(target_n: int, start_offset: int) -> tuple[list[str], int]:
            drawn: list[str] = []
            cursor = start_offset
            safety = 0
            while len(drawn) < target_n and safety < 10000:
                safety += 1
                tk = tmpl_keys[cursor % len(tmpl_keys)]
                cursor += 1
                if pools[tk]:
                    drawn.append(pools[tk].pop(0))
            if len(drawn) != target_n:
                raise RuntimeError(f"Could only draw {len(drawn)}/{target_n} tasks for {domain}.")
            return sorted(drawn), cursor

        d_train, cur = _draw_round_robin(train_per_csv, 0)
        d_dev, cur = _draw_round_robin(dev_pilot_per_csv, cur)
        d_test, cur = _draw_round_robin(test_full_per_csv, 0)  # Reset cursor=0 to hit every template evenly!

        train_ids.extend(d_train)
        dev_pilot_ids.extend(d_dev)
        test_full_ids.extend(d_test)
        per_csv_counts[domain] = {
            "total": sum(len(v) for v in tmpl_map.values()),
            "train": len(d_train),
            "dev_pilot": len(d_dev),
            "test_full": len(d_test),
        }

    # Strict pairwise disjointness assertions
    s_train, s_dev, s_test = set(train_ids), set(dev_pilot_ids), set(test_full_ids)
    assert len(s_train & s_dev) == 0, "Leakage detected between train and dev_pilot!"
    assert len(s_train & s_test) == 0, "Leakage detected between train and test_full!"
    assert len(s_dev & s_test) == 0, "Leakage detected between dev_pilot and test_full!"

    payload = {
        "benchmark": "WorkBench (COLM 2024 / Revisited 2026)",
        "seed": seed,
        "total_pool_size": len(catalog),
        "counts": {
            "train": len(train_ids),
            "dev_pilot": len(dev_pilot_ids),
            "test_full": len(test_full_ids),
        },
        "per_csv_counts": per_csv_counts,
        "splits": {
            "train": train_ids,
            "dev_pilot": dev_pilot_ids,
            "test_full": test_full_ids,
        },
    }
    digest = hashlib.sha256(
        json.dumps(payload["splits"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload["splits_sha256"] = digest
    return payload


def ensure_workbench_splits(splits_path: Path | str = DEFAULT_SPLITS_PATH) -> dict[str, Any]:
    path = Path(splits_path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    data = generate_workbench_splits(seed=42)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return data


def load_workbench_split_ids(split: str, splits_path: Path | str = DEFAULT_SPLITS_PATH) -> list[str]:
    data = ensure_workbench_splits(splits_path)
    splits = data.get("splits") or {}
    if split in splits:
        return list(splits[split])
    if split in ("test_remaining420", "test_all600"):
        catalog = _load_all_raw_tasks_internal()
        held_out_excl = set(splits.get("train") or []) | set(splits.get("dev_pilot") or [])
        if split == "test_all600":
            return sorted(tid for tid in catalog.keys() if tid not in held_out_excl)
        excl_420 = held_out_excl | set(splits.get("test_full") or [])
        return sorted(tid for tid in catalog.keys() if tid not in excl_420)
    valid_names = sorted(set(splits.keys()) | {"test_remaining420", "test_all600"})
    raise ValueError(f"Unknown WorkBench split `{split}`. Valid splits: {valid_names}")


def subsample_wb_train_ids(train_ids: list[str], train_fraction: float = 1.0) -> list[str]:
    """Deterministically subsample `train_ids` with nested CSV & template stratification (`S(0.25) < S(0.50) < S(1.0)`)."""
    frac = float(train_fraction)
    if frac <= 0.0 or frac > 1.0:
        raise ValueError(f"`train_fraction` must be in (0.0, 1.0], got {train_fraction}.")
    if frac >= 1.0 or not train_ids:
        return list(train_ids)

    catalog = _load_all_raw_tasks_internal()
    by_dom: dict[str, list[str]] = defaultdict(list)
    for tid in train_ids:
        dom = catalog[tid]["csv_domain"] if tid in catalog else "_".join(tid.split("_")[:-1])
        by_dom[dom].append(tid)

    ordered_by_dom: dict[str, list[str]] = {}
    for dom in sorted(by_dom.keys()):
        by_tmpl: dict[str, list[str]] = defaultdict(list)
        for tid in sorted(by_dom[dom]):
            tmpl = catalog[tid]["template_id"] if tid in catalog else tid
            by_tmpl[tmpl].append(tid)
        interleaved: list[str] = []
        tmpl_keys = sorted(by_tmpl.keys())
        round_idx = 0
        while len(interleaved) < len(by_dom[dom]):
            for tk in tmpl_keys:
                if round_idx < len(by_tmpl[tk]):
                    interleaved.append(by_tmpl[tk][round_idx])
            round_idx += 1
        ordered_by_dom[dom] = interleaved

    dom_keys = sorted(ordered_by_dom.keys())
    n_doms = len(dom_keys)
    target_total = max(1, min(len(train_ids), int(round(len(train_ids) * frac))))
    base_per_dom = target_total // max(n_doms, 1)
    rem = target_total % max(n_doms, 1)

    selected: list[str] = []
    for idx, dom in enumerate(dom_keys):
        quota = base_per_dom + (1 if idx < rem else 0)
        selected.extend(sorted(ordered_by_dom[dom][:quota]))
    return selected


def load_workbench_task(task_id: str, *, load_ground_truth: bool = False) -> dict[str, Any]:
    """Load task metadata. Ground-truth reference actions are omitted unless `load_ground_truth=True`."""
    catalog = _load_all_raw_tasks_internal()
    if task_id not in catalog:
        raise KeyError(f"Unknown WorkBench task_id `{task_id}`.")
    rec = catalog[task_id]
    out: dict[str, Any] = {
        "task_id": rec["task_id"],
        "csv_domain": rec["csv_domain"],
        "template_id": rec["template_id"],
        "instruction": rec["instruction"],
        "domains": list(rec["domains"]),
    }
    if load_ground_truth:
        out["ground_truth_actions"] = list(rec["_ground_truth_actions"])
    return out


# ---------------------------------------------------------------------------
# Public WorkBench API Schema Registry (Zero Task Leakage)
# ---------------------------------------------------------------------------

_WB_SCHEMAS_CACHE: dict[str, dict[str, dict[str, Any]]] | None = None


def load_workbench_api_schemas() -> dict[str, dict[str, dict[str, Any]]]:
    """Build structured API docs directly from public `WorkBench/src/tools/*.py` Tool objects."""
    global _WB_SCHEMAS_CACHE
    if _WB_SCHEMAS_CACHE is not None:
        return _WB_SCHEMAS_CACHE

    schemas: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for t in all_tools:
        app_name, api_name = t.name.split(".", 1)
        sig = inspect.signature(t.func)
        params: list[dict[str, Any]] = []
        for pname, p in sig.parameters.items():
            meta = t.args_schema.get(pname, {})
            has_default = p.default is not inspect.Parameter.empty
            # Notice WorkBench wraps optional params with `= None`, while docstrings specify required fields
            params.append({
                "name": pname,
                "type": meta.get("type", "string"),
                "required": not has_default,
                "default": p.default if has_default else None,
            })
        is_se = t.name in SIDE_EFFECT_TOOL_NAMES
        search_limit = 5 if t.name in TRUNCATED_5_TOOLS else (200 if t.name == "project_management.search_tasks" else None)
        schemas[app_name][api_name] = {
            "app_name": app_name,
            "api_name": api_name,
            "full_name": t.name,
            "signature": t.signature_str,
            "description": (t.description or "").strip(),
            "parameters": params,
            "side_effect": is_se,
            "method": "POST" if is_se else "GET",
            "max_results_per_call": search_limit,
        }
    _WB_SCHEMAS_CACHE = dict(schemas)
    return _WB_SCHEMAS_CACHE


# ---------------------------------------------------------------------------
# Pure-Python Stateful REPL (`WorkBenchSandbox`)
# ---------------------------------------------------------------------------

def _parse_tool_return_value(raw: Any) -> Any:
    """Parse JSON list/dict string outputs into native Python list/dict while keeping status/error strings intact."""
    if not isinstance(raw, str):
        return raw
    s = raw.strip()
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return raw
    return raw


class _WBAppNamespace:
    def __init__(self, sandbox: "WorkBenchSandbox", app_name: str, tools_map: dict[str, Tool]) -> None:
        self._sandbox = sandbox
        self._app_name = app_name
        self._tools_map = tools_map

    def __getattr__(self, api_name: str) -> Any:
        if api_name not in self._tools_map:
            valid = sorted(self._tools_map.keys())
            raise AttributeError(
                f"App '{self._app_name}' has no tool '{api_name}'. Available tools: {valid}"
            )
        tool_obj = self._tools_map[api_name]
        sig = inspect.signature(tool_obj.func)

        def _invoke(*args: Any, **kwargs: Any) -> Any:
            bound = sig.bind_partial(*args, **kwargs)
            str_call_kwargs: dict[str, Any] = {}
            for k, v in bound.arguments.items():
                str_call_kwargs[k] = None if v is None else str(v)

            wb_state_mod._local.tool_state = self._sandbox.state
            raw_res = tool_obj.func(**str_call_kwargs)
            self._sandbox.recorded_calls.append(
                _serialize_wb_tool_call(tool_obj.name, str_call_kwargs)
            )
            return _parse_tool_return_value(raw_res)

        _invoke.__name__ = api_name
        _invoke.__qualname__ = f"{self._app_name}.{api_name}"
        return _invoke

    def __repr__(self) -> str:
        return f"<WorkBenchApp '{self._app_name}' tools={sorted(self._tools_map.keys())}>"


class _WBApiDocsNamespace:
    def __init__(self) -> None:
        self._schemas = load_workbench_api_schemas()

    def show_app_descriptions(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for app in ("api_docs", "supervisor") + WORKBENCH_USER_APPS:
            n_apis = len(self._schemas.get(app, {}))
            entry: dict[str, Any] = {
                "name": app,
                "description": APP_DESCRIPTIONS.get(app, ""),
            }
            if n_apis:
                entry["num_apis"] = n_apis
            out.append(entry)
        return out

    def show_api_descriptions(self, app_name: str) -> list[dict[str, Any]]:
        canon = APP_ALIASES.get(str(app_name or "").strip().lower(), str(app_name or "").strip().lower())
        if canon == "supervisor":
            return [
                {"name": "show_active_task", "description": "Show active task instruction and current workplace datetime."},
                {"name": "show_profile", "description": "Show workplace date/time, work hours (09:00-18:00), and company domain."},
                {"name": "complete_task", "description": "Mark the current task completed (`complete_task(answer=None)`)."},
            ]
        if canon == "api_docs":
            return [
                {"name": "show_app_descriptions", "description": "List all available apps."},
                {"name": "show_api_descriptions", "description": "List all tools in an app."},
                {"name": "show_api_doc", "description": "Show full documentation & parameter schema for a tool."},
            ]
        app_spec = self._schemas.get(canon)
        if app_spec is None:
            raise ValueError(f"Unknown app_name '{app_name}'. Valid apps: {list(WORKBENCH_USER_APPS)}")
        rows: list[dict[str, Any]] = []
        for api_name, spec in sorted(app_spec.items()):
            first_line = next((ln.strip() for ln in spec["description"].splitlines() if ln.strip()), "")
            rows.append({
                "app_name": canon,
                "name": api_name,
                "signature": spec["signature"],
                "side_effect": spec["side_effect"],
                "max_results_per_call": spec["max_results_per_call"],
                "description": first_line,
            })
        return rows

    def show_api_doc(self, app_name: str, api_name: str) -> dict[str, Any]:
        canon = APP_ALIASES.get(str(app_name or "").strip().lower(), str(app_name or "").strip().lower())
        api_clean = str(api_name or "").strip()
        if "." in api_clean:
            api_clean = api_clean.split(".")[-1]
        if canon == "supervisor" and api_clean in ("complete_task", "show_active_task", "show_profile"):
            return {
                "app_name": "supervisor",
                "api_name": api_clean,
                "signature": f"supervisor.{api_clean}(answer=None)" if api_clean == "complete_task" else f"supervisor.{api_clean}()",
                "description": "Supervisor task lifecycle helper.",
            }
        app_spec = self._schemas.get(canon)
        if app_spec is None:
            raise ValueError(f"Unknown app_name '{app_name}'. Valid apps: {list(WORKBENCH_USER_APPS)}")
        if api_clean not in app_spec:
            raise ValueError(
                f"Unknown api_name '{api_name}' in app '{canon}'. Valid APIs: {sorted(app_spec.keys())}"
            )
        spec = copy.deepcopy(app_spec[api_clean])
        spec["return_convention"] = (
            "Returns parsed Python `list` or `dict` when JSON records match, or plain `str` confirmation/error message."
        )
        return spec


class _WBSupervisorNamespace:
    def __init__(self, sandbox: "WorkBenchSandbox") -> None:
        self._sandbox = sandbox

    def show_active_task(self) -> dict[str, Any]:
        return {
            "task_id": self._sandbox.task_id,
            "instruction": self._sandbox.instruction,
            "current_datetime": "2023-11-30 00:00:00 (Thursday)",
            "work_hours": "09:00:00 to 18:00:00",
            "completed": self._sandbox.completed,
            "answer": self._sandbox.final_answer,
        }

    def show_profile(self) -> dict[str, Any]:
        return {
            "current_date": "2023-11-30",
            "current_day": "Thursday",
            "current_time": "00:00:00",
            "work_hours": "09:00:00 to 18:00:00",
            "company_domain": "atlas.com",
        }

    def show_account_passwords(self) -> list[dict[str, str]]:
        return []

    def _mark_completed_direct(self, answer: Any = None, status: str = "success") -> dict[str, Any]:
        self._sandbox.completed = True
        self._sandbox.completion_status = str(status or "success")
        self._sandbox.final_answer = "" if answer is None else str(answer)
        return {
            "status": self._sandbox.completion_status,
            "completed": True,
            "answer": self._sandbox.final_answer,
        }

    def complete_task(self, answer: Any = None, status: str = "success") -> dict[str, Any]:
        ns = self._sandbox.namespace
        if ns.get("_hs_completion_guard_enabled", False):
            if self._sandbox.has_unseen_yield_in_current_turn():
                msg = (
                    "[TASK NOT COMPLETED YET: A [HYBRID_YIELD] checkpoint was raised in this turn. "
                    "Inspect the yielded candidates/preview above, resolve or confirm in the next turn, "
                    "and then call apis.supervisor.complete_task().]"
                )
                print(msg)
                return {"status": "deferred_due_to_yield", "completed": False}
            if (
                ns.get("_hs_yield_enabled", False)
                and not ns.get("_hs_zero_call_checked", False)
                and len(self._sandbox.recorded_calls) == 0
            ):
                ns["_hs_zero_call_checked"] = True
                hs_yield_fn = ns.get("hs_yield")
                if callable(hs_yield_fn):
                    has_mounted_skills = bool(
                        "skills" in ns
                        and hasattr(ns["skills"], "list_skills")
                        and ns["skills"].list_skills()
                    )
                    if ns.get("_hs_v2_clean", False):
                        v2_hint = (
                            WB_V2_ZERO_CALL_GUARD_HINT_WITH_SKILLS
                            if has_mounted_skills
                            else WB_V2_ZERO_CALL_GUARD_HINT_NO_SKILLS
                        )
                        return hs_yield_fn(
                            reason="unverified_zero_tool_call_completion",
                            candidates=[],
                            hint=v2_hint,
                        )
                    query_clause = (
                        "Query `skills.*`, `apis.company_directory.find_email_address`, or `apis.api_docs.show_api_doc`"
                        if has_mounted_skills
                        else "Query `apis.company_directory.find_email_address` or `apis.api_docs.show_api_doc`"
                    )
                    return hs_yield_fn(
                        reason="unverified_zero_tool_call_completion",
                        candidates=[],
                        hint=(
                            "Zero domain tool calls have been executed yet! Do NOT abstain on first names, "
                            "omitted years (use 2023), or 12-hour times in 09:00-18:00 work hours (e.g. 1 -> 13:00:00, "
                            f"1.5 hours -> duration='90'). {query_clause} and execute the requested action before calling complete_task()."
                        ),
                    )
        return self._mark_completed_direct(answer=answer, status=status)


class _WBApisRoot:
    def __init__(self, sandbox: "WorkBenchSandbox") -> None:
        self.api_docs = _WBApiDocsNamespace()
        self.supervisor = _WBSupervisorNamespace(sandbox)
        by_app: dict[str, dict[str, Tool]] = defaultdict(dict)
        for t in all_tools:
            app_name, api_name = t.name.split(".", 1)
            by_app[app_name][api_name] = t
        self._apps: dict[str, _WBAppNamespace] = {
            app: _WBAppNamespace(sandbox, app, tools_dict)
            for app, tools_dict in by_app.items()
        }
        for app, proxy in self._apps.items():
            setattr(self, app, proxy)
        # Safe ergonomic aliases matching WorkBench tool docstring examples (`crm.`, `directory.`)
        self.crm = self._apps["customer_relationship_manager"]
        self.directory = self._apps["company_directory"]
        self.pm = self._apps["project_management"]

    def __repr__(self) -> str:
        return f"<WorkBenchApis apps={list(WORKBENCH_USER_APPS)}>"


class _ParentSkillMirror:
    """Read-only parent-side mirror of mounted skill names inside the isolated child REPL."""

    def __init__(self, skill_names: list[str]) -> None:
        self._names = sorted(str(x) for x in (skill_names or []) if str(x))

    def list_skills(self) -> list[str]:
        return list(self._names)

    def __repr__(self) -> str:
        return f"<HybridSkillNamespace skills={self._names}>"


_WB_SANDBOX_APIS_SPEC_CACHE: dict[str, Any] | None = None
_WB_ALLOWED_TOOLS_CACHE: dict[str, set[str]] | None = None


def _build_wb_sandbox_apis_spec() -> dict[str, Any]:
    global _WB_SANDBOX_APIS_SPEC_CACHE
    if _WB_SANDBOX_APIS_SPEC_CACHE is not None:
        return _WB_SANDBOX_APIS_SPEC_CACHE
    schemas = load_workbench_api_schemas()
    apps_map: dict[str, dict[str, str]] = {
        "api_docs": {
            "show_app_descriptions": "List all available apps.",
            "show_api_descriptions": "List all tools in an app.",
            "show_api_doc": "Show full documentation & parameter schema for a tool.",
        },
        "supervisor": {
            "show_active_task": "Show active task instruction and current workplace datetime.",
            "show_profile": "Show workplace date/time, work hours (09:00-18:00), and company domain.",
            "show_account_passwords": "Return workplace account passwords (empty in WorkBench).",
            "complete_task": "Mark the current task completed (`complete_task(answer=None)`).",
        },
    }
    for app in WORKBENCH_USER_APPS:
        apps_map[app] = {
            api_name: str(spec.get("description") or "")
            for api_name, spec in sorted(schemas.get(app, {}).items())
        }
    _WB_SANDBOX_APIS_SPEC_CACHE = {
        "apps": apps_map,
        "aliases": {
            "crm": "customer_relationship_manager",
            "directory": "company_directory",
            "pm": "project_management",
        },
        "repr_label": f"<WorkBenchApis apps={list(WORKBENCH_USER_APPS)}>",
        "workbench_supervisor_guard": True,
    }
    return _WB_SANDBOX_APIS_SPEC_CACHE


def _build_wb_allowed_tools() -> dict[str, set[str]]:
    """Build explicit parent-side `(app -> public_methods)` allowlist for WorkBench IPC."""
    global _WB_ALLOWED_TOOLS_CACHE
    if _WB_ALLOWED_TOOLS_CACHE is not None:
        return {k: set(v) for k, v in _WB_ALLOWED_TOOLS_CACHE.items()}
    spec = _build_wb_sandbox_apis_spec()
    apps_map = spec["apps"]
    allow: dict[str, set[str]] = {
        app: {m for m in methods.keys() if not m.startswith("_")}
        for app, methods in apps_map.items()
        if not app.startswith("_")
    }
    for alias_name, target_name in spec["aliases"].items():
        allow[alias_name] = set(allow[target_name])
    _WB_ALLOWED_TOOLS_CACHE = allow
    return {k: set(v) for k, v in allow.items()}


def _parse_skill_mirror_repr(raw_val: Any) -> _ParentSkillMirror:
    if isinstance(raw_val, _ParentSkillMirror):
        return raw_val
    text = str(raw_val or "")
    m = re.search(r"skills=(\[.*\])>", text)
    if m:
        try:
            parsed = ast.literal_eval(m.group(1))
            if isinstance(parsed, list):
                return _ParentSkillMirror([str(x) for x in parsed])
        except Exception:
            pass
    return _ParentSkillMirror([])


class WorkBenchSandbox:
    """Isolated per-episode WorkBench Python REPL backed by `SubprocessREPLSandbox`.

    All model/prelude Python executes inside a low-privilege child process (`python -I -u`,
    `RLIMIT_FSIZE=0`, scrubbed env, restricted imports/builtins), while `self.state` and
    ground-truth evaluation remain strictly inside the parent process.
    """

    _SYNC_STATE_KEYS = [
        "_hs_checkpoints",
        "_hs_resumed_ids",
        "_hs_read_ids",
        "_hs_completion_guard_enabled",
        "_hs_yield_enabled",
        "_hs_write_stage_enabled",
        "_hs_v2_clean",
        "_hs_skill_yield_count",
        "_hs_guard_intercept_count",
        "skills",
        "hs_paginate",
        "hs_stage_write",
        "hs_find_extremum",
    ]

    def __init__(self, task_id: str, instruction: str) -> None:
        self.task_id = task_id
        self.instruction = instruction
        self.state = _ensure_pristine_workbench_state().copy()
        self.recorded_calls: list[str] = []
        self.completed: bool = False
        self.completion_status: str = ""
        self.final_answer: str = ""
        self._active_stdout_buf: io.StringIO | None = None
        self.apis = _WBApisRoot(self)
        self._subproc: SubprocessREPLSandbox | None = None
        self.namespace: dict[str, Any] = {
            "__name__": "__workbench_repl__",
            "apis": self.apis,
        }

    def _ensure_subproc(self) -> SubprocessREPLSandbox:
        if self._subproc is None:
            self._subproc = SubprocessREPLSandbox(
                apis_spec=_build_wb_sandbox_apis_spec(),
                tool_dispatcher=self._dispatch_ipc_call,
                filename_tag="<workbench_repl>",
                auto_print_last_expr=True,
                allowed_tools=_build_wb_allowed_tools(),
            )
        return self._subproc

    @property
    def child_pid(self) -> int:
        return self._ensure_subproc().child_pid

    @property
    def child_uid(self) -> int:
        return self._ensure_subproc().child_uid

    @property
    def chrooted(self) -> bool:
        return self._ensure_subproc().chrooted

    def _dispatch_ipc_call(
        self,
        kind: str,
        app: str,
        method: str,
        args: list[Any],
        kwargs: dict[str, Any],
    ) -> tuple[Any, str]:
        allow = _build_wb_allowed_tools()
        if kind == "meta":
            if app == "supervisor" and method == "__recorded_calls_len__":
                return len(self.recorded_calls), ""
            if method == "__list_methods__" and app in allow:
                return sorted(allow[app]), ""
            raise PermissionError(f"Unsupported or disallowed meta RPC: {app}.{method}")

        if app.startswith("_") or method.startswith("_") or app not in allow or method not in allow[app]:
            raise PermissionError(f"Disallowed WorkBench RPC target '{app}.{method}'.")

        buf = io.StringIO()
        prev_state = getattr(wb_state_mod._local, "tool_state", None)
        wb_state_mod._local.tool_state = self.state
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                if app == "supervisor" and method == "complete_task":
                    ans = kwargs.get("answer", args[0] if len(args) >= 1 else None)
                    st = kwargs.get("status", args[1] if len(args) >= 2 else "success")
                    res = self.apis.supervisor._mark_completed_direct(answer=ans, status=st)
                else:
                    app_obj = getattr(self.apis, app)
                    fn = getattr(app_obj, method)
                    res = fn(*args, **kwargs)
            return res, buf.getvalue()
        finally:
            wb_state_mod._local.tool_state = prev_state

    def _apply_child_state_snapshot(self, snap: dict[str, Any], *, full_sync: bool = False) -> None:
        for k in (
            "_hs_checkpoints",
            "_hs_resumed_ids",
            "_hs_read_ids",
            "_hs_completion_guard_enabled",
            "_hs_yield_enabled",
            "_hs_write_stage_enabled",
            "_hs_v2_clean",
            "_hs_skill_yield_count",
            "_hs_guard_intercept_count",
        ):
            if k in snap:
                self.namespace[k] = snap[k]
            elif full_sync:
                self.namespace.pop(k, None)
        if full_sync:
            if "skills" in snap:
                self.namespace["skills"] = _parse_skill_mirror_repr(snap["skills"])
            else:
                self.namespace.pop("skills", None)
            for fn_k in ("hs_paginate", "hs_stage_write", "hs_find_extremum"):
                if fn_k in snap:
                    self.namespace[fn_k] = snap[fn_k]
                else:
                    self.namespace.pop(fn_k, None)

    def set_globals(self, values: dict[str, Any], *, record_for_respawn: bool = False) -> None:
        sub = self._ensure_subproc()
        sub.set_globals(values, record_for_respawn=record_for_respawn)
        snap = sub.get_state(self._SYNC_STATE_KEYS)
        self._apply_child_state_snapshot(snap, full_sync=True)

    def get_state(self, keys: list[str] | None = None) -> dict[str, Any]:
        sub = self._ensure_subproc()
        return sub.get_state(keys or self._SYNC_STATE_KEYS)

    def has_unseen_yield_in_current_turn(self) -> bool:
        if self._active_stdout_buf is None:
            return False
        cur_out = self._active_stdout_buf.getvalue()
        if "[HYBRID_YIELD]" not in cur_out:
            return False
        cps = self.namespace.get("_hs_checkpoints")
        resumed = self.namespace.get("_hs_resumed_ids")
        if isinstance(cps, dict) and cps:
            latest_cp = list(cps.keys())[-1]
            if isinstance(resumed, set) and latest_cp in resumed:
                return False
        return True

    def execute(self, code: str, timeout_s: float = 20.0, *, record_as_prelude: bool = False) -> str:
        if not code or not code.strip():
            return ""
        sub = self._ensure_subproc()
        is_prelude = bool(record_as_prelude)
        out = sub.execute(code, timeout_s=timeout_s, record_as_prelude=is_prelude)
        if is_prelude or any(tok in code for tok in ("skills", "hs_paginate", "_hs_", "del ")):
            try:
                snap = sub.get_state(self._SYNC_STATE_KEYS)
                self._apply_child_state_snapshot(snap, full_sync=True)
            except Exception:
                self._apply_child_state_snapshot(sub.last_hs_state, full_sync=False)
        else:
            self._apply_child_state_snapshot(sub.last_hs_state, full_sync=False)
        return out

    def task_completed(self) -> bool:
        return self.completed

    def close(self) -> None:
        if self._subproc is not None:
            self._subproc.close()
            self._subproc = None

    def __enter__(self) -> "WorkBenchSandbox":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# WorkBench Runtime Prelude (`hs_paginate`, `hs_yield`, `hs_resume`, `hs_stage_write`)
# ---------------------------------------------------------------------------

WB_RUNTIME_PRELUDE_CODE: str = '''
import datetime as _hs_dt
import json as _hs_json


class PaginatedList(list):
    """List subclass carrying explicit pagination completeness & exhaustiveness diagnostics."""

    def __init__(
        self,
        iterable=(),
        *,
        complete: bool = True,
        truncated: bool = False,
        provably_exhaustive: bool | None = None,
        unresolved_partitions: list | None = None,
        heuristic_subquery_partitions: list | None = None,
        pagination_error: str | None = None,
    ):
        super().__init__(iterable)
        unresolved_copy = list(unresolved_partitions) if unresolved_partitions else []
        heuristic_copy = list(heuristic_subquery_partitions) if heuristic_subquery_partitions else []
        is_complete = bool(complete and not truncated and not unresolved_copy and pagination_error is None)
        self.complete = is_complete
        self.truncated = not is_complete
        if provably_exhaustive is None:
            self.provably_exhaustive = bool(is_complete and not heuristic_copy)
        else:
            self.provably_exhaustive = bool(provably_exhaustive and is_complete and not heuristic_copy)
        self.unresolved_partitions = unresolved_copy
        self.heuristic_subquery_partitions = heuristic_copy
        self.pagination_error = pagination_error


class _SkillNamespace:
    def list_skills(self):
        return sorted(k for k in self.__dict__.keys() if not k.startswith("_"))

    def __repr__(self):
        return f"<HybridSkillNamespace skills={self.list_skills()}>"


skills = _SkillNamespace()
_hs_checkpoints = {}
_hs_resumed_ids = set()
_hs_read_ids = set()
_hs_seq = 0
_hs_write_stage_enabled = True
_hs_yield_enabled = True
_hs_completion_guard_enabled = True
_hs_zero_call_checked = False


def hs_get_token(apis, app_name: str = "") -> str:
    """Compatibility helper (WorkBench toolkits require no auth token)."""
    return ""


hs_login = hs_get_token


def _hs_item_key(item):
    if isinstance(item, dict):
        for id_k in ("email_id", "event_id", "task_id", "customer_id", "visitor_id", "id"):
            if id_k in item and item[id_k] is not None:
                return f"{id_k}:{item[id_k]}"
    try:
        return _hs_json.dumps(item, sort_keys=True, default=str)
    except Exception:
        return repr(item)


def _hs_as_list(res):
    if res is None or isinstance(res, str):
        return []
    if isinstance(res, list):
        return res
    if isinstance(res, tuple):
        return list(res)
    if isinstance(res, dict):
        return [res]
    return []


def _hs_dedup_extend(dest: list, seen: set, items: list) -> int:
    added = 0
    for it in items:
        k = _hs_item_key(it)
        if k not in seen:
            seen.add(k)
            dest.append(it)
            added += 1
    return added


def hs_paginate(fetch_fn, **kwargs) -> PaginatedList:
    """Exhaustively collect matching WorkBench records with explicit `PaginatedList` completeness tracking.

    Uses ONLY public `apis.<domain>.<tool>(**kwargs)` calls by partitioning date/time/status/sender-suffix
    facets whenever a capped tool returns a full page, and sets `complete=False, truncated=True` with
    `unresolved_partitions` / `pagination_error` if any mid-pagination exception or saturated leaf remains.
    """
    clean_kw = {k: v for k, v in kwargs.items() if v is not None}
    qname = getattr(fetch_fn, "__qualname__", "") or getattr(fetch_fn, "__name__", "")
    unresolved = []
    err_holder = [None]
    calls = [0]

    def _safe_call(max_budget: int, part_desc: dict, **call_kw):
        if calls[0] >= max_budget:
            unresolved.append({"reason": "max_leaf_calls_exceeded", **part_desc})
            return None
        calls[0] += 1
        try:
            return fetch_fn(**call_kw)
        except Exception as exc:
            emsg = f"{type(exc).__name__}: {exc}"
            if err_holder[0] is None:
                err_holder[0] = emsg
            unresolved.append({"reason": "pagination_exception", "error": emsg, **part_desc})
            return None

    # 1. project_management.search_tasks (limit=200; requires >=1 param; case-sensitive list_name/board)
    if "search_tasks" in qname:
        valid_lists = ["Backlog", "In Progress", "In Review", "Completed"]
        valid_boards = ["Back end", "Front end", "Design"]
        if "list_name" in clean_kw and isinstance(clean_kw["list_name"], str):
            for vl in valid_lists:
                if vl.lower() == clean_kw["list_name"].strip().lower():
                    clean_kw["list_name"] = vl
                    break
        if "board" in clean_kw and isinstance(clean_kw["board"], str):
            for vb in valid_boards:
                if vb.lower() == clean_kw["board"].strip().lower():
                    clean_kw["board"] = vb
                    break
        out, seen = [], set()
        if not clean_kw:
            for vl in valid_lists:
                raw_b = _safe_call(100, {"tool": "search_tasks", "list_name": vl}, list_name=vl)
                if raw_b is None:
                    continue
                b_list = _hs_as_list(raw_b)
                _hs_dedup_extend(out, seen, b_list)
                if len(b_list) >= 200:
                    for vb in valid_boards:
                        raw_sub = _safe_call(100, {"tool": "search_tasks", "list_name": vl, "board": vb}, list_name=vl, board=vb)
                        if raw_sub is None:
                            continue
                        b_sub = _hs_as_list(raw_sub)
                        _hs_dedup_extend(out, seen, b_sub)
                        if len(b_sub) >= 200:
                            unresolved.append({"tool": "search_tasks", "list_name": vl, "board": vb, "count": len(b_sub)})
            return PaginatedList(out, complete=(not unresolved and err_holder[0] is None), unresolved_partitions=unresolved, pagination_error=err_holder[0])

        raw_one = _safe_call(100, {"tool": "search_tasks", **clean_kw}, **clean_kw)
        if raw_one is None:
            return PaginatedList(out, complete=False, truncated=True, unresolved_partitions=unresolved, pagination_error=err_holder[0])
        b_one = _hs_as_list(raw_one)
        _hs_dedup_extend(out, seen, b_one)
        if len(b_one) >= 200 and "board" not in clean_kw:
            for vb in valid_boards:
                sub_kw = dict(clean_kw)
                sub_kw["board"] = vb
                raw_sub = _safe_call(100, {"tool": "search_tasks", **sub_kw}, **sub_kw)
                if raw_sub is None:
                    continue
                b_sub = _hs_as_list(raw_sub)
                _hs_dedup_extend(out, seen, b_sub)
                if len(b_sub) >= 200:
                    unresolved.append({"tool": "search_tasks", **sub_kw, "count": len(b_sub)})
        elif len(b_one) >= 200:
            unresolved.append({"tool": "search_tasks", **clean_kw, "count": len(b_one)})
        return PaginatedList(out, complete=(not unresolved and err_holder[0] is None), unresolved_partitions=unresolved, pagination_error=err_holder[0])

    # 2. customer_relationship_manager.search_customers (limit=5; requires >=1 param)
    if "search_customers" in qname:
        statuses = ["Qualified", "Won", "Lost", "Lead", "Proposal"]
        interests = ["Software", "Hardware", "Services", "Consulting", "Training"]
        if "status" in clean_kw and isinstance(clean_kw["status"], str):
            for vs in statuses:
                if vs.lower() == clean_kw["status"].strip().lower():
                    clean_kw["status"] = vs
                    break
        if "product_interest" in clean_kw and isinstance(clean_kw["product_interest"], str):
            for vp in interests:
                if vp.lower() == clean_kw["product_interest"].strip().lower():
                    clean_kw["product_interest"] = vp
                    break

        out, seen = [], set()
        max_crm_calls = 800

        def _collect_crm_dates(base_kw: dict, d_min_str: str, d_max_str: str, depth: int = 0) -> None:
            sub_kw = dict(base_kw)
            sub_kw["last_contact_date_min"] = d_min_str
            sub_kw["last_contact_date_max"] = d_max_str
            raw_b = _safe_call(max_crm_calls, {"tool": "search_customers", "date_min": d_min_str, "date_max": d_max_str}, **sub_kw)
            if raw_b is None:
                return
            batch = _hs_as_list(raw_b)
            _hs_dedup_extend(out, seen, batch)
            if len(batch) >= 5:
                try:
                    d0 = _hs_dt.date.fromisoformat(d_min_str)
                    d1 = _hs_dt.date.fromisoformat(d_max_str)
                except Exception as exc:
                    if err_holder[0] is None:
                        err_holder[0] = f"{type(exc).__name__}: {exc}"
                    unresolved.append({"tool": "search_customers", "date_min": d_min_str, "date_max": d_max_str, "error": str(exc)})
                    return
                if d0 < d1 and depth < 11:
                    mid = d0 + _hs_dt.timedelta(days=(d1 - d0).days // 2)
                    _collect_crm_dates(base_kw, d0.isoformat(), mid.isoformat(), depth + 1)
                    _collect_crm_dates(
                        base_kw,
                        (mid + _hs_dt.timedelta(days=1)).isoformat(),
                        d1.isoformat(),
                        depth + 1,
                    )
                else:
                    unresolved.append({
                        "tool": "search_customers",
                        "status": base_kw.get("status"),
                        "product_interest": base_kw.get("product_interest"),
                        "date_min": d_min_str,
                        "date_max": d_max_str,
                        "count": len(batch),
                    })

        if not clean_kw:
            status_iter = statuses
        else:
            raw_init = _safe_call(max_crm_calls, {"tool": "search_customers", **clean_kw}, **clean_kw)
            if raw_init is None:
                return PaginatedList(out, complete=False, truncated=True, unresolved_partitions=unresolved, pagination_error=err_holder[0])
            initial = _hs_as_list(raw_init)
            _hs_dedup_extend(out, seen, initial)
            if len(initial) < 5:
                return PaginatedList(out, complete=(not unresolved and err_holder[0] is None), unresolved_partitions=unresolved, pagination_error=err_holder[0])
            status_iter = [clean_kw["status"]] if "status" in clean_kw else statuses

        for st in status_iter:
            kw_st = dict(clean_kw)
            kw_st["status"] = st
            raw_st = _safe_call(max_crm_calls, {"tool": "search_customers", "status": st}, **kw_st)
            if raw_st is None:
                continue
            b_st = _hs_as_list(raw_st)
            _hs_dedup_extend(out, seen, b_st)
            if len(b_st) >= 5:
                pi_iter = [kw_st["product_interest"]] if "product_interest" in kw_st else interests
                for pi in pi_iter:
                    kw_pi = dict(kw_st)
                    kw_pi["product_interest"] = pi
                    raw_pi = _safe_call(max_crm_calls, {"tool": "search_customers", "status": st, "product_interest": pi}, **kw_pi)
                    if raw_pi is None:
                        continue
                    b_pi = _hs_as_list(raw_pi)
                    _hs_dedup_extend(out, seen, b_pi)
                    if len(b_pi) >= 5:
                        c_dmin = str(kw_pi.get("last_contact_date_min") or "2023-01-01")[:10]
                        c_dmax = str(kw_pi.get("last_contact_date_max") or "2023-12-31")[:10]
                        _collect_crm_dates(kw_pi, c_dmin, c_dmax, 0)
        return PaginatedList(out, complete=(not unresolved and err_holder[0] is None), unresolved_partitions=unresolved, pagination_error=err_holder[0])

    # 3. calendar.search_events (limit=5; time_min / time_max "YYYY-MM-DD HH:MM:SS")
    if "search_events" in qname:
        max_cal_calls = 800
        raw_first = _safe_call(max_cal_calls, {"tool": "search_events", **clean_kw}, **clean_kw)
        if raw_first is None:
            return PaginatedList([], complete=False, truncated=True, unresolved_partitions=unresolved, pagination_error=err_holder[0])
        first = _hs_as_list(raw_first)
        if len(first) < 5:
            return PaginatedList(sorted(first, key=lambda e: str(e.get("event_start", ""))), complete=True, truncated=False)
        out, seen = [], set()
        _hs_dedup_extend(out, seen, first)
        t_min_s = str(clean_kw.get("time_min") or "2023-07-25 00:00:00")
        t_max_s = str(clean_kw.get("time_max") or "2023-12-25 23:59:59")
        if len(t_min_s) == 10:
            t_min_s += " 00:00:00"
        if len(t_max_s) == 10:
            t_max_s += " 23:59:59"
        base_q = str(clean_kw.get("query") or "")

        def _bisect_events(ts0: _hs_dt.datetime, ts1: _hs_dt.datetime, depth: int = 0) -> None:
            if ts0 > ts1:
                return
            s0 = ts0.strftime("%Y-%m-%d %H:%M:%S")
            s1 = ts1.strftime("%Y-%m-%d %H:%M:%S")
            raw_b = _safe_call(
                max_cal_calls,
                {"tool": "search_events", "query": base_q, "time_min": s0, "time_max": s1},
                query=base_q,
                time_min=s0,
                time_max=s1,
            )
            if raw_b is None:
                return
            batch = _hs_as_list(raw_b)
            _hs_dedup_extend(out, seen, batch)
            span_sec = (ts1 - ts0).total_seconds()
            if len(batch) >= 5:
                if span_sec >= 2 and depth < 20:
                    mid = ts0 + _hs_dt.timedelta(seconds=int(span_sec // 2))
                    _bisect_events(ts0, mid, depth + 1)
                    _bisect_events(mid + _hs_dt.timedelta(seconds=1), ts1, depth + 1)
                else:
                    unresolved.append({"tool": "search_events", "query": base_q, "time_min": s0, "time_max": s1, "count": len(batch)})

        try:
            dt0 = _hs_dt.datetime.fromisoformat(t_min_s)
            dt1 = _hs_dt.datetime.fromisoformat(t_max_s)
            _bisect_events(dt0, dt1)
        except Exception as exc:
            emsg = f"{type(exc).__name__}: {exc}"
            if err_holder[0] is None:
                err_holder[0] = emsg
            unresolved.append({"tool": "search_events", "time_min": t_min_s, "time_max": t_max_s, "error": emsg})
        sorted_cal = sorted(out, key=lambda e: str(e.get("event_start", "")))
        return PaginatedList(sorted_cal, complete=(not unresolved and err_holder[0] is None), unresolved_partitions=unresolved, pagination_error=err_holder[0])

    # 4. email.search_emails (limit=5, sorted by sent_datetime DESC; date_min / date_max "YYYY-MM-DD")
    if "search_emails" in qname:
        max_em_calls = 1600
        heuristic_parts = []
        raw_first = _safe_call(max_em_calls, {"tool": "search_emails", **clean_kw}, **clean_kw)
        if raw_first is None:
            return PaginatedList(
                [],
                complete=False,
                truncated=True,
                provably_exhaustive=False,
                unresolved_partitions=unresolved,
                heuristic_subquery_partitions=heuristic_parts,
                pagination_error=err_holder[0],
            )
        first = _hs_as_list(raw_first)
        if len(first) < 5:
            return PaginatedList(first, complete=True, truncated=False, provably_exhaustive=True)

        out, seen = [], set()
        _hs_dedup_extend(out, seen, first)
        d_min_s = str(clean_kw.get("date_min") or "2023-07-01")[:10]
        d_max_s = str(clean_kw.get("date_max") or "2023-12-31")[:10]
        base_q = str(clean_kw.get("query") or "")
        # Full RFC 5322 `atext` + `.` local-part characters + `@`
        at_chars = "abcdefghijklmnopqrstuvwxyz0123456789!#$%&'*+-/=?^_`{|}~."
        char_alphabet = at_chars + "@"
        at_scan_ran = [False]
        any_at_hit = [False]

        def _refine_day_at_suffix(ds: str, suf: str, depth: int = 0) -> None:
            if depth >= 10:
                unresolved.append({"tool": "search_emails", "date": ds, "query": f"{base_q} {suf}".strip(), "reason": "max_suffix_depth"})
                return
            progressed = False
            for ch in at_chars:
                nsuf = f"{ch}{suf}"
                q = f"{base_q} {nsuf}".strip()
                raw_b = _safe_call(max_em_calls, {"tool": "search_emails", "date": ds, "query": q}, query=q, date_min=ds, date_max=ds)
                if raw_b is None:
                    return
                b = _hs_as_list(raw_b)
                if b:
                    progressed = True
                    _hs_dedup_extend(out, seen, b)
                    if len(b) >= 5:
                        locals_set = {
                            str(it.get("sender/recipient", "")).lower().split("@")[0]
                            for it in b
                            if isinstance(it, dict) and "@" in str(it.get("sender/recipient", ""))
                        }
                        if locals_set and all(nsuf[:-1] == lp for lp in locals_set):
                            unresolved.append({"tool": "search_emails", "date": ds, "query": q, "count": len(b), "reason": "saturated_single_sender_day"})
                        else:
                            _refine_day_at_suffix(ds, nsuf, depth + 1)
            if not progressed:
                unresolved.append({"tool": "search_emails", "date": ds, "query": f"{base_q} {suf}".strip(), "reason": "unpartitionable_leaf"})

        def _bisect_at_suffix_dates(d0: _hs_dt.date, d1: _hs_dt.date, suf: str, depth: int = 0) -> None:
            if d0 > d1:
                return
            q = f"{base_q} {suf}".strip()
            raw_b = _safe_call(
                max_em_calls,
                {"tool": "search_emails", "date_min": d0.isoformat(), "date_max": d1.isoformat(), "query": q},
                query=q,
                date_min=d0.isoformat(),
                date_max=d1.isoformat(),
            )
            if raw_b is None:
                return
            b = _hs_as_list(raw_b)
            _hs_dedup_extend(out, seen, b)
            if len(b) < 5:
                return
            try:
                newest_d = _hs_dt.date.fromisoformat(str(b[0].get("sent_datetime", ""))[:10])
                if d0 <= newest_d < d1:
                    d1 = newest_d
            except Exception:
                pass
            if d0 < d1 and depth < 12:
                mid = d0 + _hs_dt.timedelta(days=(d1 - d0).days // 2)
                _bisect_at_suffix_dates(mid + _hs_dt.timedelta(days=1), d1, suf, depth + 1)
                _bisect_at_suffix_dates(d0, mid, suf, depth + 1)
            elif d0 == d1:
                _refine_day_at_suffix(d0.isoformat(), suf, 0)
            else:
                unresolved.append({"tool": "search_emails", "date_min": d0.isoformat(), "date_max": d1.isoformat(), "query": q, "count": len(b)})

        def _run_lazy_at_suffix_scan(d0_r: _hs_dt.date, d1_r: _hs_dt.date) -> None:
            if at_scan_ran[0]:
                return
            at_scan_ran[0] = True
            for c1 in at_chars:
                suf = f"{c1}@"
                q1 = f"{base_q} {suf}".strip()
                rb1 = _safe_call(
                    max_em_calls,
                    {"tool": "search_emails", "date_min": d0_r.isoformat(), "date_max": d1_r.isoformat(), "query": q1},
                    query=q1,
                    date_min=d0_r.isoformat(),
                    date_max=d1_r.isoformat(),
                )
                if rb1 is None:
                    break
                b1 = _hs_as_list(rb1)
                if b1:
                    any_at_hit[0] = True
                    _hs_dedup_extend(out, seen, b1)
                    if len(b1) >= 5:
                        _bisect_at_suffix_dates(d0_r, d1_r, suf, 0)

        def _refine_single_day_char_alphabet(ds: str) -> None:
            for c1 in char_alphabet:
                q1 = f"{base_q} {c1}".strip()
                rb1 = _safe_call(max_em_calls, {"tool": "search_emails", "date": ds, "query": q1}, query=q1, date_min=ds, date_max=ds)
                if rb1 is None:
                    return
                b1 = _hs_as_list(rb1)
                _hs_dedup_extend(out, seen, b1)
                if len(b1) >= 5:
                    for c2 in char_alphabet:
                        q2 = f"{base_q} {c1}{c2}".strip()
                        rb2 = _safe_call(max_em_calls, {"tool": "search_emails", "date": ds, "query": q2}, query=q2, date_min=ds, date_max=ds)
                        if rb2 is None:
                            return
                        b2 = _hs_as_list(rb2)
                        _hs_dedup_extend(out, seen, b2)
                        if len(b2) >= 5:
                            unresolved.append({"tool": "search_emails", "date": ds, "query": q2, "count": len(b2)})

        def _bisect_primary_dates(d0: _hs_dt.date, d1: _hs_dt.date, d0_r: _hs_dt.date, d1_r: _hs_dt.date, depth: int = 0) -> None:
            if d0 > d1:
                return
            raw_b = _safe_call(
                max_em_calls,
                {"tool": "search_emails", "date_min": d0.isoformat(), "date_max": d1.isoformat(), "query": base_q},
                query=base_q,
                date_min=d0.isoformat(),
                date_max=d1.isoformat(),
            )
            if raw_b is None:
                return
            b = _hs_as_list(raw_b)
            _hs_dedup_extend(out, seen, b)
            if len(b) < 5:
                return
            try:
                newest_d = _hs_dt.date.fromisoformat(str(b[0].get("sent_datetime", ""))[:10])
                if d0 <= newest_d < d1:
                    d1 = newest_d
            except Exception:
                pass
            if d0 < d1 and depth < 12:
                mid = d0 + _hs_dt.timedelta(days=(d1 - d0).days // 2)
                _bisect_primary_dates(mid + _hs_dt.timedelta(days=1), d1, d0_r, d1_r, depth + 1)
                _bisect_primary_dates(d0, mid, d0_r, d1_r, depth + 1)
            elif d0 == d1:
                ds = d0.isoformat()
                heuristic_parts.append({"tool": "search_emails", "date": ds, "query": base_q, "count": len(b)})
                _run_lazy_at_suffix_scan(d0_r, d1_r)
                day_has_non_at = any(
                    not isinstance(it, dict)
                    or not any(
                        f"{c}@" in f"{it.get('subject', '')} {it.get('body', '')} {it.get('sender/recipient', '')}".lower()
                        for c in at_chars
                    )
                    for it in b
                )
                if day_has_non_at or not any_at_hit[0]:
                    _refine_single_day_char_alphabet(ds)
            else:
                unresolved.append({"tool": "search_emails", "date_min": d0.isoformat(), "date_max": d1.isoformat(), "query": base_q, "count": len(b)})

        try:
            explicit_dmin = bool(clean_kw.get("date_min"))
            explicit_dmax = bool(clean_kw.get("date_max"))
            d0_root = _hs_dt.date.fromisoformat(d_min_s)
            d1_root = _hs_dt.date.fromisoformat(d_max_s)
            if not explicit_dmax:
                _post0 = _hs_dt.date(2024, 1, 1)
                _post1 = _hs_dt.date(2099, 12, 31)
                _bisect_primary_dates(_post0, _post1, _post0, _post1, 0)
            try:
                newest_root = _hs_dt.date.fromisoformat(str(first[0].get("sent_datetime", ""))[:10])
                if d0_root <= newest_root < d1_root:
                    d1_root = newest_root
            except Exception:
                pass
            _bisect_primary_dates(d0_root, d1_root, d0_root, d1_root, 0)
            if not explicit_dmin:
                _pre0 = _hs_dt.date(1970, 1, 1)
                _pre1 = _hs_dt.date(2023, 6, 30)
                _bisect_primary_dates(_pre0, _pre1, _pre0, _pre1, 0)
        except Exception as exc:
            emsg = f"{type(exc).__name__}: {exc}"
            if err_holder[0] is None:
                err_holder[0] = emsg
            unresolved.append({"tool": "search_emails", "date_min": d_min_s, "date_max": d_max_s, "error": emsg})

        sorted_em = sorted(out, key=lambda m: str(m.get("sent_datetime", "")) if isinstance(m, dict) else "", reverse=True)
        is_comp = bool(not unresolved and err_holder[0] is None)
        return PaginatedList(
            sorted_em,
            complete=is_comp,
            truncated=(not is_comp),
            provably_exhaustive=bool(is_comp and not heuristic_parts),
            unresolved_partitions=unresolved,
            heuristic_subquery_partitions=heuristic_parts,
            pagination_error=err_holder[0],
        )

    # 5. Generic fallback (e.g. analytics, company_directory.find_email_address, or custom function)
    raw_gen = _safe_call(100, {"tool": qname or "fetch_fn", **clean_kw}, **clean_kw)
    if raw_gen is None:
        return PaginatedList([], complete=False, truncated=True, unresolved_partitions=unresolved, pagination_error=err_holder[0])
    return PaginatedList(_hs_as_list(raw_gen), complete=True, truncated=False)


def _hs_compact_preview(item, max_chars: int = 240) -> str:
    try:
        text = _hs_json.dumps(item, ensure_ascii=False, default=str)
    except Exception:
        text = repr(item)
    return text[: max_chars - 3] + "..." if len(text) > max_chars else text


def hs_yield(reason: str, candidates: list, hint: str, resume_data: dict | None = None) -> dict:
    """Interrupt programmatic skill execution on semantic ambiguity, ties, or unconfirmed writes."""
    global _hs_seq
    _hs_seq += 1
    cp_id = f"cp_{_hs_seq}"
    cand_list = list(candidates) if candidates is not None else []
    if isinstance(resume_data, dict):
        stored_resume = dict(resume_data)
        stored_resume.setdefault("candidates", cand_list)
        stored_resume.setdefault("checkpoint_id", cp_id)
        stored_resume.setdefault("reason", str(reason))
    else:
        stored_resume = {
            "checkpoint_id": cp_id,
            "reason": str(reason),
            "candidates": cand_list,
            "data": resume_data,
        }
    entry = {
        "status": "YIELDED",
        "checkpoint_id": cp_id,
        "reason": str(reason),
        "candidates": cand_list,
        "hint": str(hint),
        "resume_data": stored_resume,
    }
    _hs_checkpoints[cp_id] = entry

    lines = [
        f"[HYBRID_YIELD] checkpoint_id={cp_id} reason={reason}",
        f"Candidates ({len(cand_list)}):",
    ]
    for idx, cand in enumerate(cand_list[:12]):
        lines.append(f"  [{idx}] {_hs_compact_preview(cand)}")
    if len(cand_list) > 12:
        lines.append(f"  ... ({len(cand_list) - 12} more candidates in {cp_id})")
    lines.append(f"Hint: {hint}")
    lines.append(f"Resume helper: cp = hs_resume('{cp_id}')")
    print("\\n".join(lines))
    return {
        "status": "YIELDED",
        "checkpoint_id": cp_id,
        "reason": str(reason),
        "candidates": cand_list,
        "hint": str(hint),
    }


def hs_resume(checkpoint_id: str | None = None) -> dict:
    """Retrieve checkpoint data saved by hs_yield()."""
    if not _hs_checkpoints:
        return {}
    if checkpoint_id is None:
        checkpoint_id = list(_hs_checkpoints.keys())[-1]
    cp_key = str(checkpoint_id).strip()
    entry = _hs_checkpoints.get(cp_key)
    if entry is None:
        raise KeyError(f"Unknown checkpoint_id '{cp_key}'. Available: {list(_hs_checkpoints.keys())}")
    _hs_resumed_ids.add(cp_key)
    _hs_read_ids.add(cp_key)
    return entry["resume_data"]


hs_get_checkpoint = hs_resume


def hs_find_extremum(items, key_fn, maximize: bool = True, reason: str = "tied_extremum"):
    """Select global max/min safely, yielding if input pagination was truncated or top items tie."""
    if getattr(items, "truncated", False):
        if _hs_yield_enabled:
            return hs_yield(
                reason="truncated_pagination_incomplete",
                candidates=list(items)[:12],
                hint="Pagination returned an incomplete/truncated set; narrow query filters before computing a global extremum.",
                resume_data={
                    "unresolved_partitions": getattr(items, "unresolved_partitions", []),
                    "pagination_error": getattr(items, "pagination_error", None),
                },
            )
    seq = list(items) if items is not None else []
    if not seq:
        return None
    scored = [(key_fn(it), it) for it in seq]
    best_val = max(s[0] for s in scored) if maximize else min(s[0] for s in scored)
    tied = [it for val, it in scored if val == best_val]
    if len(tied) > 1 and _hs_yield_enabled:
        return hs_yield(
            reason=reason,
            candidates=tied,
            hint="Multiple records tied for the extremum; inspect candidates to disambiguate.",
            resume_data={"extremum_value": best_val, "candidates": tied},
        )
    return tied[0]


def hs_stage_write(write_fn, preview, confirm: bool = False, **kwargs):
    """Universal open-world staged write helper: yields on truncated preview or unconfirmed writes."""
    cand_list = list(preview) if isinstance(preview, list) else [preview]
    fn_label = getattr(write_fn, "__qualname__", None) or getattr(write_fn, "__name__", "write_action")
    if getattr(preview, "truncated", False) and _hs_yield_enabled and not confirm:
        return hs_yield(
            reason="truncated_pagination_incomplete",
            candidates=cand_list,
            hint=f"Preview collection is truncated/incomplete; resolve unresolved partitions before executing {fn_label}.",
            resume_data={
                "action": fn_label,
                "kwargs": kwargs,
                "unresolved_partitions": getattr(preview, "unresolved_partitions", []),
                "pagination_error": getattr(preview, "pagination_error", None),
            },
        )
    if _hs_write_stage_enabled and not confirm:
        return hs_yield(
            reason=f"confirm_{fn_label}",
            candidates=cand_list,
            hint=f"Verify target candidate(s) against the Task Instruction, then re-call hs_stage_write(..., confirm=True) to execute {fn_label}.",
            resume_data={"action": fn_label, "kwargs": kwargs, "candidates": cand_list},
        )
    clean_kw = {k: v for k, v in kwargs.items() if v is not None}
    return write_fn(**clean_kw)
'''.strip()


# ---------------------------------------------------------------------------
# Isolated Per-Skill `try ... except` Prelude Mounting
# ---------------------------------------------------------------------------

def _strip_future_imports(code: str) -> str:
    lines = [
        ln for ln in code.splitlines()
        if not re.match(r"^\s*from\s+__future__\s+import\b", ln)
    ]
    return "\n".join(lines).strip()


def _wrap_skill_chunk_in_try(code: str, fn_name: str, explicit_name: str = "") -> str:
    clean_code = _strip_future_imports(code)
    if not clean_code or not fn_name:
        return ""
    try:
        ast.parse(clean_code)
    except SyntaxError:
        return ""

    body_lines = clean_code.splitlines()
    body_lines.append(f"skills.{fn_name} = {fn_name}")
    if explicit_name and explicit_name != fn_name and explicit_name.isidentifier():
        body_lines.append(f"skills.{explicit_name} = {fn_name}")
    if fn_name.startswith("skill_") and len(fn_name) > len("skill_"):
        short_alias = fn_name[len("skill_") :]
        if short_alias.isidentifier():
            body_lines.append(f"skills.{short_alias} = {fn_name}")
    elif explicit_name and not explicit_name.startswith("skill_"):
        pref = f"skill_{explicit_name}"
        if pref.isidentifier():
            body_lines.append(f"skills.{pref} = {fn_name}")

    indented = "\n".join(("    " + ln if ln.strip() else "") for ln in body_lines)
    wrapped = f"try:\n{indented}\nexcept Exception:\n    pass"
    try:
        ast.parse(wrapped)
    except SyntaxError:
        return ""
    return wrapped


def build_wb_monolithic_prelude(skill_defs: list[dict[str, Any]]) -> str:
    """Mount TroVE / ASI monolithic skills onto `skills.*`, each isolated in its own `try ... except` block."""
    blocks = [
        "class _SkillNamespace:\n"
        "    def list_skills(self):\n"
        "        return sorted(k for k in self.__dict__.keys() if not k.startswith('_'))\n\n"
        "    def __repr__(self):\n"
        "        return f'<HybridSkillNamespace skills={self.list_skills()}>'\n\n"
        "skills = _SkillNamespace()"
    ]
    for s in skill_defs or []:
        code = str(s.get("code") or "").strip()
        fn_name = str(s.get("name") or s.get("func_name") or "").strip()
        chunk = _wrap_skill_chunk_in_try(code, fn_name, explicit_name=fn_name)
        if chunk:
            blocks.append(chunk)
    return "\n\n".join(blocks) + "\n"


WB_GUARD_ONLY_PRELUDE_CODE: str = '''
import json as _hs_json

_hs_checkpoints = {}
_hs_resumed_ids = set()
_hs_seq = 0
_hs_yield_enabled = True
_hs_completion_guard_enabled = True
_hs_zero_call_checked = False


def _hs_compact_preview(item, max_chars: int = 240) -> str:
    try:
        text = _hs_json.dumps(item, ensure_ascii=False, default=str)
    except Exception:
        text = repr(item)
    return text[: max_chars - 3] + "..." if len(text) > max_chars else text


def hs_yield(reason: str, candidates: list, hint: str, resume_data: dict | None = None) -> dict:
    global _hs_seq
    _hs_seq += 1
    cp_id = f"cp_{_hs_seq}"
    cand_list = list(candidates) if candidates is not None else []
    stored_resume = {
        "checkpoint_id": cp_id,
        "reason": str(reason),
        "candidates": cand_list,
        "data": resume_data,
    }
    entry = {
        "status": "YIELDED",
        "checkpoint_id": cp_id,
        "reason": str(reason),
        "candidates": cand_list,
        "hint": str(hint),
        "resume_data": stored_resume,
    }
    _hs_checkpoints[cp_id] = entry
    lines = [
        f"[HYBRID_YIELD] checkpoint_id={cp_id} reason={reason}",
        f"Candidates ({len(cand_list)}):",
    ]
    for idx, cand in enumerate(cand_list[:12]):
        lines.append(f"  [{idx}] {_hs_compact_preview(cand)}")
    lines.append(f"Hint: {hint}")
    lines.append(f"Resume helper: cp = hs_resume('{cp_id}')")
    print("\\n".join(lines))
    return {
        "status": "YIELDED",
        "checkpoint_id": cp_id,
        "reason": str(reason),
        "candidates": cand_list,
        "hint": str(hint),
    }


def hs_resume(checkpoint_id: str | None = None) -> dict:
    if not _hs_checkpoints:
        return {}
    if checkpoint_id is None:
        checkpoint_id = list(_hs_checkpoints.keys())[-1]
    cp_key = str(checkpoint_id).strip()
    entry = _hs_checkpoints.get(cp_key)
    if entry is None:
        raise KeyError(f"Unknown checkpoint_id '{cp_key}'. Available: {list(_hs_checkpoints.keys())}")
    _hs_resumed_ids.add(cp_key)
    return entry["resume_data"]


hs_get_checkpoint = hs_resume
'''.strip()


WB_GUARD_ONLY_PRELUDE_V2_CLEAN_CODE: str = (
    "import json as _hs_json\n\n"
    "_hs_checkpoints = {}\n"
    "_hs_resumed_ids = set()\n"
    "_hs_seq = 0\n"
    "_hs_yield_enabled = True\n"
    "_hs_completion_guard_enabled = True\n"
    "_hs_zero_call_checked = False\n"
    "_hs_v2_clean = True\n"
    "_hs_skill_yield_count = 0\n"
    "_hs_guard_intercept_count = 0\n"
    f"_HS_V2_HINT_SKILLS = {WB_V2_ZERO_CALL_GUARD_HINT_WITH_SKILLS!r}\n"
    f"_HS_V2_HINT_NOSKILLS = {WB_V2_ZERO_CALL_GUARD_HINT_NO_SKILLS!r}\n\n"
    r'''
def _hs_compact_preview(item, max_chars: int = 240) -> str:
    try:
        text = _hs_json.dumps(item, ensure_ascii=False, default=str)
    except Exception:
        text = repr(item)
    return text[: max_chars - 3] + "..." if len(text) > max_chars else text


def hs_yield(reason: str, candidates: list, hint: str, resume_data: dict | None = None) -> dict:
    global _hs_seq, _hs_skill_yield_count, _hs_guard_intercept_count
    _hs_seq += 1
    cp_id = f"cp_{_hs_seq}"
    cand_list = list(candidates) if candidates is not None else []
    reason_str = str(reason)
    hint_str = str(hint)
    if reason_str == "unverified_zero_tool_call_completion":
        _hs_guard_intercept_count += 1
        try:
            has_sk = bool(skills.list_skills())
        except Exception:
            has_sk = False
        hint_str = _HS_V2_HINT_SKILLS if has_sk else _HS_V2_HINT_NOSKILLS
    else:
        _hs_skill_yield_count += 1
    stored_resume = {
        "checkpoint_id": cp_id,
        "reason": reason_str,
        "candidates": cand_list,
        "data": resume_data,
    }
    entry = {
        "status": "YIELDED",
        "checkpoint_id": cp_id,
        "reason": reason_str,
        "candidates": cand_list,
        "hint": hint_str,
        "resume_data": stored_resume,
    }
    _hs_checkpoints[cp_id] = entry
    preview_limit = 4
    lines = [
        f"[HYBRID_YIELD] checkpoint_id={cp_id} reason={reason_str}",
        f"Candidates ({len(cand_list)}):",
    ]
    for idx, cand in enumerate(cand_list[:preview_limit]):
        lines.append(f"  [{idx}] {_hs_compact_preview(cand)}")
    if len(cand_list) > preview_limit:
        omitted = len(cand_list) - preview_limit
        lines.append(
            f"  ... ({omitted} more candidates omitted; call cp = hs_resume('{cp_id}') to inspect all {len(cand_list)})"
        )
    lines.append(f"Hint: {hint_str}")
    lines.append(f"Resume helper: cp = hs_resume('{cp_id}')")
    print("\n".join(lines))
    return {
        "status": "YIELDED",
        "checkpoint_id": cp_id,
        "reason": reason_str,
        "candidates": cand_list,
        "hint": hint_str,
    }


def hs_resume(checkpoint_id: str | None = None) -> dict:
    if not _hs_checkpoints:
        return {}
    if checkpoint_id is None:
        checkpoint_id = list(_hs_checkpoints.keys())[-1]
    cp_key = str(checkpoint_id).strip()
    entry = _hs_checkpoints.get(cp_key)
    if entry is None:
        raise KeyError(f"Unknown checkpoint_id '{cp_key}'. Available: {list(_hs_checkpoints.keys())}")
    _hs_resumed_ids.add(cp_key)
    return entry["resume_data"]


hs_get_checkpoint = hs_resume


def _hs_install_v2_sup_hook():
    sup = getattr(apis, "supervisor", None)
    if sup is None or not hasattr(sup, "complete_task"):
        return
    orig_ct = sup.complete_task

    def _wrapped_complete_task(answer=None, status: str = "success"):
        global _hs_guard_intercept_count
        res = orig_ct(answer=answer, status=status)
        if isinstance(res, dict) and res.get("status") == "deferred_due_to_yield":
            _hs_guard_intercept_count += 1
        return res

    try:
        sup["complete_task"] = _wrapped_complete_task
    except Exception:
        pass


_hs_install_v2_sup_hook()
'''.strip()
)


WB_RUNTIME_PRELUDE_V2_CLEAN_CODE: str = (
    "import datetime as _hs_dt\n"
    "import json as _hs_json\n"
    "import re as _hs_re\n\n"
    f"_HS_V2_HINT_SKILLS = {WB_V2_ZERO_CALL_GUARD_HINT_WITH_SKILLS!r}\n"
    f"_HS_V2_HINT_NOSKILLS = {WB_V2_ZERO_CALL_GUARD_HINT_NO_SKILLS!r}\n\n"
    r'''
class PaginatedList(list):
    """List subclass carrying explicit pagination completeness & exhaustiveness diagnostics."""

    def __init__(
        self,
        iterable=(),
        *,
        complete: bool = True,
        truncated: bool = False,
        provably_exhaustive: bool | None = None,
        unresolved_partitions: list | None = None,
        heuristic_subquery_partitions: list | None = None,
        pagination_error: str | None = None,
    ):
        super().__init__(iterable)
        unresolved_copy = list(unresolved_partitions) if unresolved_partitions else []
        heuristic_copy = list(heuristic_subquery_partitions) if heuristic_subquery_partitions else []
        is_complete = bool(complete and not truncated and not unresolved_copy and pagination_error is None)
        self.complete = is_complete
        self.truncated = not is_complete
        self.provably_exhaustive = (
            bool(provably_exhaustive)
            if provably_exhaustive is not None
            else bool(is_complete and not heuristic_copy)
        )
        self.unresolved_partitions = unresolved_copy
        self.heuristic_subquery_partitions = heuristic_copy
        self.pagination_error = pagination_error


class _SkillNamespace:
    def __init__(self):
        object.__setattr__(self, "_names", set())

    def __setattr__(self, key, val):
        if isinstance(key, str) and not key.startswith("_"):
            self._names.add(key)
        object.__setattr__(self, key, val)

    def list_skills(self):
        return sorted(self._names)

    def __repr__(self):
        return f"<HybridSkillNamespace skills={self.list_skills()}>"


skills = _SkillNamespace()
_hs_checkpoints = {}
_hs_resumed_ids = set()
_hs_read_ids = set()
_hs_seq = 0
_hs_yield_enabled = True
_hs_completion_guard_enabled = True
_hs_zero_call_checked = False
_hs_v2_clean = True
_hs_skill_yield_count = 0
_hs_guard_intercept_count = 0
_hs_schema_cache = {}


def hs_get_token(apis_obj=None, app_name: str = "") -> str:
    """Compatibility helper for unauthenticated workspaces."""
    return ""


hs_login = hs_get_token


def _hs_item_key(item):
    if isinstance(item, dict):
        for k in sorted(item.keys(), key=str):
            ks = str(k)
            if (ks == "id" or ks.endswith("_id")) and item[k] is not None:
                return f"{ks}:{item[k]}"
    try:
        return _hs_json.dumps(item, sort_keys=True, default=str)
    except Exception:
        return repr(item)


def _hs_as_list(res):
    if res is None or isinstance(res, str):
        return []
    if isinstance(res, list):
        return res
    if isinstance(res, tuple):
        return list(res)
    if isinstance(res, dict):
        return [res]
    return []


def _hs_dedup_extend(dest: list, seen: set, items: list) -> int:
    added = 0
    for it in items:
        k = _hs_item_key(it)
        if k not in seen:
            seen.add(k)
            dest.append(it)
            added += 1
    return added


def _hs_introspect_endpoint(fetch_fn):
    qname = str(getattr(fetch_fn, "__qualname__", "") or getattr(fetch_fn, "__name__", ""))
    if qname in _hs_schema_cache:
        return _hs_schema_cache[qname]

    doc_str = str(getattr(fetch_fn, "__doc__", "") or "")
    param_names = []
    spec_cap = None
    has_api_doc = False

    if "." in qname:
        ns_part, fn_part = qname.split(".", 1)
        try:
            api_docs_ns = getattr(apis, "api_docs", None)
            if api_docs_ns is not None and hasattr(api_docs_ns, "show_api_doc"):
                spec = api_docs_ns.show_api_doc(ns_part, fn_part)
                if isinstance(spec, dict):
                    has_api_doc = True
                    doc_str = str(spec.get("description") or doc_str)
                    spec_cap = spec.get("max_results_per_call")
                    for p in spec.get("parameters") or []:
                        if isinstance(p, dict) and p.get("name"):
                            pname = str(p["name"])
                            if pname not in param_names:
                                param_names.append(pname)
        except Exception:
            pass

    ann = getattr(fetch_fn, "__annotations__", None)
    if isinstance(ann, dict):
        for k in ann.keys():
            if k != "return" and str(k) not in param_names:
                param_names.append(str(k))

    param_blocks = {}
    for m in _hs_re.finditer(
        r"^[ \t]*([a-zA-Z_][a-zA-Z0-9_]*)[ \t]*:[ \t]*([^\n]+)\n((?:[ \t]{2,}[^\n]+\n?)*)",
        doc_str,
        _hs_re.M,
    ):
        pname = m.group(1)
        pbody = (m.group(2) + " " + m.group(3)).strip()
        param_blocks[pname] = pbody
        if pname not in param_names and pname not in ("Returns", "Examples", "Parameters"):
            param_names.append(pname)

    observed_cap = 5
    if isinstance(spec_cap, int) and spec_cap > 0:
        observed_cap = spec_cap
    else:
        m_cap = _hs_re.search(r"(?:at most|up to|maximum of)\s+(\d+)", doc_str, _hs_re.I)
        if m_cap:
            observed_cap = max(1, int(m_cap.group(1)))

    enum_facets = []
    for pname in param_names:
        pbody = param_blocks.get(pname, "")
        m_enum = _hs_re.search(
            r"(?:one of|choose from|valid values|available values(?:\s+are)?|options|can be)\s*:?\s*([^\n]+)",
            pbody,
            _hs_re.I,
        )
        if m_enum:
            opts = _hs_re.findall(r"""['"]([^'"]+)['"]""", m_enum.group(1))
            if len(opts) >= 2:
                enum_facets.append((pname, opts))

    temporal_windows = []
    param_set = set(param_names)
    for pname in param_names:
        if pname.endswith("_min"):
            base_p = pname[:-4]
            pmax = base_p + "_max"
            if pmax in param_set:
                pbody = (param_blocks.get(pname, "") + " " + param_blocks.get(pmax, "")).lower()
                w_mode = "datetime" if ("hh:mm:ss" in pbody or "time" in pname.lower()) else "date"
                temporal_windows.append((pname, pmax, w_mode))

    meta = {
        "qname": qname,
        "has_api_doc": has_api_doc,
        "param_names": param_names,
        "observed_cap": observed_cap,
        "enum_facets": enum_facets,
        "temporal_windows": temporal_windows,
    }
    if has_api_doc or doc_str:
        _hs_schema_cache[qname] = meta
    return meta


def _hs_infer_anchor_date(records: list, kw_dict: dict) -> _hs_dt.date:
    iso_re = _hs_re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
    for val in kw_dict.values():
        m = iso_re.search(str(val or ""))
        if m:
            try:
                return _hs_dt.date.fromisoformat(m.group(1))
            except Exception:
                pass
    for rec in records[:8]:
        if isinstance(rec, dict):
            for val in rec.values():
                if isinstance(val, str):
                    m = iso_re.search(val)
                    if m:
                        try:
                            return _hs_dt.date.fromisoformat(m.group(1))
                        except Exception:
                            pass
    try:
        sup = getattr(apis, "supervisor", None)
        if sup is not None and hasattr(sup, "show_profile"):
            prof = sup.show_profile()
            if isinstance(prof, dict) and prof.get("current_date"):
                return _hs_dt.date.fromisoformat(str(prof["current_date"])[:10])
    except Exception:
        pass
    return _hs_dt.date(2024, 1, 1)


def _hs_record_text_blob(rec) -> str:
    if isinstance(rec, dict):
        return " ".join(str(v) for v in rec.values() if isinstance(v, str)).lower()
    return str(rec).lower()


def _hs_sort_records_like_initial(out: list, first: list) -> list:
    if len(out) <= 1 or not first or not isinstance(first[0], dict):
        return out
    ts_re = _hs_re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}")
    ts_key = None
    for k, v in first[0].items():
        if isinstance(v, str) and ts_re.match(v):
            ts_key = k
            break
    if ts_key is None:
        return out
    desc = False
    if len(first) >= 2 and isinstance(first[-1], dict):
        v0 = str(first[0].get(ts_key, ""))
        v1 = str(first[-1].get(ts_key, ""))
        desc = bool(v0 > v1)
    return sorted(out, key=lambda r: str(r.get(ts_key, "")) if isinstance(r, dict) else "", reverse=desc)


def hs_paginate(fetch_fn, **kwargs) -> PaginatedList:
    """Generic schema-introspective pagination across enum facets, temporal windows, and query tokens."""
    clean_kw = {k: v for k, v in kwargs.items() if v is not None}
    meta = _hs_introspect_endpoint(fetch_fn)
    qname = meta["qname"]
    cap = meta["observed_cap"]
    enum_facets = list(meta["enum_facets"])
    temporal_windows = list(meta["temporal_windows"])
    param_names = list(meta["param_names"])

    for pname, opts in enum_facets:
        if pname in clean_kw and isinstance(clean_kw[pname], str):
            low = clean_kw[pname].strip().lower()
            for opt in opts:
                if opt.lower() == low:
                    clean_kw[pname] = opt
                    break

    unresolved = []
    heuristic_parts = []
    err_holder = [None]
    calls = [0]
    max_budget = 1600

    def _safe_call(part_desc: dict, **call_kw):
        if calls[0] >= max_budget:
            unresolved.append({"reason": "max_leaf_calls_exceeded", **part_desc})
            return None
        calls[0] += 1
        try:
            return fetch_fn(**call_kw)
        except Exception as exc:
            emsg = f"{type(exc).__name__}: {exc}"
            if err_holder[0] is None:
                err_holder[0] = emsg
            unresolved.append({"reason": "pagination_exception", "error": emsg, **part_desc})
            return None

    def _probe_kwarg_supported(test_kw: dict) -> tuple[bool, object]:
        if calls[0] >= max_budget:
            return False, None
        try:
            res = fetch_fn(**test_kw)
            calls[0] += 1
            return True, res
        except TypeError as exc:
            if "unexpected keyword argument" in str(exc):
                return False, None
            calls[0] += 1
            emsg = f"TypeError: {exc}"
            if err_holder[0] is None:
                err_holder[0] = emsg
            unresolved.append({"reason": "pagination_exception", "error": emsg, "tool": qname})
            return True, None
        except Exception as exc:
            calls[0] += 1
            emsg = f"{type(exc).__name__}: {exc}"
            if err_holder[0] is None:
                err_holder[0] = emsg
            unresolved.append({"reason": "pagination_exception", "error": emsg, "tool": qname})
            return True, None

    out, seen = [], set()
    first_batch = []

    raw_first = _safe_call({"tool": qname, **clean_kw}, **clean_kw)
    if raw_first is None:
        return PaginatedList(
            [],
            complete=False,
            truncated=True,
            provably_exhaustive=False,
            unresolved_partitions=unresolved,
            heuristic_subquery_partitions=heuristic_parts,
            pagination_error=err_holder[0],
        )

    if isinstance(raw_first, str):
        if not clean_kw and enum_facets:
            pass
        else:
            return PaginatedList([], complete=True, truncated=False, provably_exhaustive=True)
    else:
        first_batch = _hs_as_list(raw_first)
        _hs_dedup_extend(out, seen, first_batch)
        if len(first_batch) < cap:
            return PaginatedList(first_batch, complete=True, truncated=False, provably_exhaustive=True)

    anchor = _hs_infer_anchor_date(first_batch, clean_kw)

    if not meta["has_api_doc"] and not temporal_windows and err_holder[0] is None:
        d0_p = (anchor - _hs_dt.timedelta(days=365)).isoformat()
        d1_p = (anchor + _hs_dt.timedelta(days=180)).isoformat()
        for pmin, pmax, wmode in (
            ("date_min", "date_max", "date"),
            ("time_min", "time_max", "datetime"),
        ):
            probe_kw = dict(clean_kw)
            probe_kw[pmin] = d0_p if wmode == "date" else f"{d0_p} 00:00:00"
            probe_kw[pmax] = d1_p if wmode == "date" else f"{d1_p} 23:59:59"
            supported, probe_res = _probe_kwarg_supported(probe_kw)
            if supported:
                temporal_windows.append((pmin, pmax, wmode))
                if probe_res is not None:
                    _hs_dedup_extend(out, seen, _hs_as_list(probe_res))
                if "query" in clean_kw and "query" not in param_names:
                    param_names.append("query")
                elif "query" not in param_names and err_holder[0] is None:
                    q_probe = dict(clean_kw)
                    q_probe["query"] = clean_kw.get("query", "")
                    q_sup, q_res = _probe_kwarg_supported(q_probe)
                    if q_sup:
                        param_names.append("query")
                        if q_res is not None:
                            _hs_dedup_extend(out, seen, _hs_as_list(q_res))
                break

    at_chars = "abcdefghijklmnopqrstuvwxyz0123456789!#$%&'*+-/=?^_`{|}~."
    char_alphabet = at_chars + "@"

    def _refine_query_saturated_leaf(base_kw: dict, pmin: str, pmax: str, ds: str, d0_r: _hs_dt.date, d1_r: _hs_dt.date, leaf_batch: list, at_state: dict) -> None:
        base_q = str(base_kw.get("query") or "")
        heuristic_parts.append({"tool": qname, pmin: ds, pmax: ds, "query": base_q, "count": len(leaf_batch)})

        def _call_q_window(q_val: str, s0: str, s1: str):
            kw_q = dict(base_kw)
            kw_q["query"] = q_val
            kw_q[pmin] = s0
            kw_q[pmax] = s1
            return _safe_call({"tool": qname, pmin: s0, pmax: s1, "query": q_val}, **kw_q)

        def _refine_day_at_suffix(day_s: str, suf: str, depth: int = 0) -> None:
            if depth >= 10:
                unresolved.append({"tool": qname, pmin: day_s, "query": f"{base_q} {suf}".strip(), "reason": "max_suffix_depth"})
                return
            progressed = False
            for ch in at_chars:
                nsuf = f"{ch}{suf}"
                q_sub = f"{base_q} {nsuf}".strip()
                rb = _call_q_window(q_sub, day_s, day_s)
                if rb is None:
                    return
                b = _hs_as_list(rb)
                if b:
                    progressed = True
                    _hs_dedup_extend(out, seen, b)
                    if len(b) >= cap:
                        tok_lp = set()
                        for it in b:
                            blob = _hs_record_text_blob(it)
                            for m_tok in _hs_re.findall(r"([a-z0-9!#$%&'*+\-/=?^_`{|}~.]+)@", blob):
                                if m_tok.endswith(nsuf[:-1]):
                                    tok_lp.add(m_tok)
                        if tok_lp and all(lp == nsuf[:-1] for lp in tok_lp):
                            unresolved.append({"tool": qname, pmin: day_s, "query": q_sub, "count": len(b), "reason": "saturated_single_token_leaf"})
                        else:
                            _refine_day_at_suffix(day_s, nsuf, depth + 1)
            if not progressed:
                unresolved.append({"tool": qname, pmin: day_s, "query": f"{base_q} {suf}".strip(), "reason": "unpartitionable_leaf"})

        def _bisect_at_dates(d0_a: _hs_dt.date, d1_a: _hs_dt.date, suf: str, depth: int = 0) -> None:
            if d0_a > d1_a:
                return
            q_sub = f"{base_q} {suf}".strip()
            rb = _call_q_window(q_sub, d0_a.isoformat(), d1_a.isoformat())
            if rb is None:
                return
            b = _hs_as_list(rb)
            _hs_dedup_extend(out, seen, b)
            if len(b) < cap:
                return
            if d0_a < d1_a and depth < 12:
                mid = d0_a + _hs_dt.timedelta(days=(d1_a - d0_a).days // 2)
                _bisect_at_dates(mid + _hs_dt.timedelta(days=1), d1_a, suf, depth + 1)
                _bisect_at_dates(d0_a, mid, suf, depth + 1)
            elif d0_a == d1_a:
                _refine_day_at_suffix(d0_a.isoformat(), suf, 0)
            else:
                unresolved.append({"tool": qname, pmin: d0_a.isoformat(), pmax: d1_a.isoformat(), "query": q_sub, "count": len(b)})

        if not at_state["ran"]:
            at_state["ran"] = True
            for c1 in at_chars:
                suf = f"{c1}@"
                q1 = f"{base_q} {suf}".strip()
                rb1 = _call_q_window(q1, d0_r.isoformat(), d1_r.isoformat())
                if rb1 is None:
                    break
                b1 = _hs_as_list(rb1)
                if b1:
                    at_state["any_hit"] = True
                    _hs_dedup_extend(out, seen, b1)
                    if len(b1) >= cap:
                        _bisect_at_dates(d0_r, d1_r, suf, 0)

        leaf_has_non_at = any(
            not any(f"{c}@" in _hs_record_text_blob(it) for c in at_chars)
            for it in leaf_batch
        )
        if leaf_has_non_at or not at_state["any_hit"]:
            for c1 in char_alphabet:
                q1 = f"{base_q} {c1}".strip()
                rb1 = _call_q_window(q1, ds, ds)
                if rb1 is None:
                    return
                b1 = _hs_as_list(rb1)
                _hs_dedup_extend(out, seen, b1)
                if len(b1) >= cap:
                    for c2 in char_alphabet:
                        q2 = f"{base_q} {c1}{c2}".strip()
                        rb2 = _call_q_window(q2, ds, ds)
                        if rb2 is None:
                            return
                        b2 = _hs_as_list(rb2)
                        _hs_dedup_extend(out, seen, b2)
                        if len(b2) >= cap:
                            unresolved.append({"tool": qname, pmin: ds, "query": q2, "count": len(b2)})

    def _partition_temporal(base_kw: dict, win_idx: int) -> None:
        if win_idx >= len(temporal_windows):
            unresolved.append({"tool": qname, **base_kw, "reason": "saturated_facet_leaf"})
            return
        pmin, pmax, wmode = temporal_windows[win_idx]
        raw_s0 = str(base_kw.get(pmin) or (anchor - _hs_dt.timedelta(days=365)).isoformat())
        raw_s1 = str(base_kw.get(pmax) or (anchor + _hs_dt.timedelta(days=180)).isoformat())

        if wmode == "datetime":
            s0_full = raw_s0 + " 00:00:00" if len(raw_s0) == 10 else raw_s0
            s1_full = raw_s1 + " 23:59:59" if len(raw_s1) == 10 else raw_s1

            def _bisect_dt(ts0: _hs_dt.datetime, ts1: _hs_dt.datetime, depth: int = 0) -> None:
                if ts0 > ts1 or err_holder[0] is not None:
                    return
                f0 = ts0.strftime("%Y-%m-%d %H:%M:%S")
                f1 = ts1.strftime("%Y-%m-%d %H:%M:%S")
                kw_t = dict(base_kw)
                kw_t[pmin] = f0
                kw_t[pmax] = f1
                rb = _safe_call({"tool": qname, pmin: f0, pmax: f1}, **kw_t)
                if rb is None:
                    return
                b = _hs_as_list(rb)
                _hs_dedup_extend(out, seen, b)
                span = (ts1 - ts0).total_seconds()
                if len(b) >= cap:
                    if span >= 2 and depth < 22:
                        mid = ts0 + _hs_dt.timedelta(seconds=int(span // 2))
                        _bisect_dt(ts0, mid, depth + 1)
                        _bisect_dt(mid + _hs_dt.timedelta(seconds=1), ts1, depth + 1)
                    elif win_idx + 1 < len(temporal_windows):
                        _partition_temporal(kw_t, win_idx + 1)
                    else:
                        unresolved.append({"tool": qname, pmin: f0, pmax: f1, "count": len(b)})

            try:
                dt0 = _hs_dt.datetime.fromisoformat(s0_full)
                dt1 = _hs_dt.datetime.fromisoformat(s1_full)
                _bisect_dt(dt0, dt1, 0)
            except Exception as exc:
                emsg = f"{type(exc).__name__}: {exc}"
                if err_holder[0] is None:
                    err_holder[0] = emsg
                unresolved.append({"tool": qname, pmin: s0_full, pmax: s1_full, "error": emsg})
            return

        # Date-granularity window ("YYYY-MM-DD")
        at_state = {"ran": False, "any_hit": False}
        try:
            d0_root = _hs_dt.date.fromisoformat(raw_s0[:10])
            d1_root = _hs_dt.date.fromisoformat(raw_s1[:10])
        except Exception as exc:
            emsg = f"{type(exc).__name__}: {exc}"
            if err_holder[0] is None:
                err_holder[0] = emsg
            unresolved.append({"tool": qname, pmin: raw_s0, pmax: raw_s1, "error": emsg})
            return

        def _bisect_d(d0: _hs_dt.date, d1: _hs_dt.date, depth: int = 0) -> None:
            if d0 > d1 or err_holder[0] is not None:
                return
            s0 = d0.isoformat()
            s1 = d1.isoformat()
            kw_d = dict(base_kw)
            kw_d[pmin] = s0
            kw_d[pmax] = s1
            rb = _safe_call({"tool": qname, pmin: s0, pmax: s1}, **kw_d)
            if rb is None:
                return
            b = _hs_as_list(rb)
            _hs_dedup_extend(out, seen, b)
            if len(b) < cap:
                return
            if d0 < d1 and depth < 12:
                mid = d0 + _hs_dt.timedelta(days=(d1 - d0).days // 2)
                _bisect_d(mid + _hs_dt.timedelta(days=1), d1, depth + 1)
                _bisect_d(d0, mid, depth + 1)
            elif d0 == d1:
                if win_idx + 1 < len(temporal_windows):
                    _partition_temporal(kw_d, win_idx + 1)
                elif "query" in param_names:
                    _refine_query_saturated_leaf(base_kw, pmin, pmax, s0, d0_root, d1_root, b, at_state)
                else:
                    unresolved.append({"tool": qname, pmin: s0, pmax: s1, "count": len(b)})
            else:
                unresolved.append({"tool": qname, pmin: s0, pmax: s1, "count": len(b)})

        _bisect_d(d0_root, d1_root, 0)

    def _sweep_facets(cur_kw: dict, facet_idx: int) -> None:
        if err_holder[0] is not None:
            return
        while facet_idx < len(enum_facets) and enum_facets[facet_idx][0] in cur_kw:
            facet_idx += 1
        if facet_idx >= len(enum_facets):
            _partition_temporal(cur_kw, 0)
            return
        fp_name, fp_opts = enum_facets[facet_idx]
        for opt in fp_opts:
            if err_holder[0] is not None:
                return
            sub_kw = dict(cur_kw)
            sub_kw[fp_name] = opt
            rb = _safe_call({"tool": qname, **sub_kw}, **sub_kw)
            if rb is None:
                continue
            b = _hs_as_list(rb)
            _hs_dedup_extend(out, seen, b)
            if len(b) >= cap:
                _sweep_facets(sub_kw, facet_idx + 1)

    if err_holder[0] is None:
        if enum_facets:
            _sweep_facets(clean_kw, 0)
        elif temporal_windows:
            _partition_temporal(clean_kw, 0)
        else:
            unresolved.append({"tool": qname, **clean_kw, "count": len(first_batch), "reason": "no_partition_facets"})

    sorted_out = _hs_sort_records_like_initial(out, first_batch)
    is_comp = bool(not unresolved and err_holder[0] is None)
    return PaginatedList(
        sorted_out,
        complete=is_comp,
        truncated=(not is_comp),
        provably_exhaustive=bool(is_comp and not heuristic_parts),
        unresolved_partitions=unresolved,
        heuristic_subquery_partitions=heuristic_parts,
        pagination_error=err_holder[0],
    )


def _hs_compact_preview(item, max_chars: int = 240) -> str:
    try:
        text = _hs_json.dumps(item, ensure_ascii=False, default=str)
    except Exception:
        text = repr(item)
    return text[: max_chars - 3] + "..." if len(text) > max_chars else text


def hs_yield(reason: str, candidates: list, hint: str, resume_data: dict | None = None) -> dict:
    """Suspend execution on semantic ambiguity, ties, or premature completion."""
    global _hs_seq, _hs_skill_yield_count, _hs_guard_intercept_count
    _hs_seq += 1
    cp_id = f"cp_{_hs_seq}"
    cand_list = list(candidates) if candidates is not None else []
    reason_str = str(reason)
    hint_str = str(hint)
    if reason_str == "unverified_zero_tool_call_completion":
        _hs_guard_intercept_count += 1
        has_sk = bool(skills.list_skills())
        hint_str = _HS_V2_HINT_SKILLS if has_sk else _HS_V2_HINT_NOSKILLS
    else:
        _hs_skill_yield_count += 1
    if isinstance(resume_data, dict):
        stored_resume = dict(resume_data)
        stored_resume.setdefault("candidates", cand_list)
        stored_resume.setdefault("checkpoint_id", cp_id)
        stored_resume.setdefault("reason", reason_str)
    else:
        stored_resume = {
            "checkpoint_id": cp_id,
            "reason": reason_str,
            "candidates": cand_list,
            "data": resume_data,
        }
    entry = {
        "status": "YIELDED",
        "checkpoint_id": cp_id,
        "reason": reason_str,
        "candidates": cand_list,
        "hint": hint_str,
        "resume_data": stored_resume,
    }
    _hs_checkpoints[cp_id] = entry

    preview_limit = 4
    lines = [
        f"[HYBRID_YIELD] checkpoint_id={cp_id} reason={reason_str}",
        f"Candidates ({len(cand_list)}):",
    ]
    for idx, cand in enumerate(cand_list[:preview_limit]):
        lines.append(f"  [{idx}] {_hs_compact_preview(cand)}")
    if len(cand_list) > preview_limit:
        omitted = len(cand_list) - preview_limit
        lines.append(
            f"  ... ({omitted} more candidates omitted; call cp = hs_resume('{cp_id}') to inspect all {len(cand_list)})"
        )
    lines.append(f"Hint: {hint_str}")
    lines.append(f"Resume helper: cp = hs_resume('{cp_id}')")
    print("\n".join(lines))
    return {
        "status": "YIELDED",
        "checkpoint_id": cp_id,
        "reason": reason_str,
        "candidates": cand_list,
        "hint": hint_str,
    }


def hs_resume(checkpoint_id: str | None = None) -> dict:
    """Retrieve checkpoint data saved by hs_yield()."""
    if not _hs_checkpoints:
        return {}
    if checkpoint_id is None:
        checkpoint_id = list(_hs_checkpoints.keys())[-1]
    cp_key = str(checkpoint_id).strip()
    entry = _hs_checkpoints.get(cp_key)
    if entry is None:
        raise KeyError(f"Unknown checkpoint_id '{cp_key}'. Available: {list(_hs_checkpoints.keys())}")
    _hs_resumed_ids.add(cp_key)
    _hs_read_ids.add(cp_key)
    return entry["resume_data"]


hs_get_checkpoint = hs_resume


def _hs_install_v2_sup_hook():
    sup = getattr(apis, "supervisor", None)
    if sup is None or not hasattr(sup, "complete_task"):
        return
    orig_ct = sup.complete_task

    def _wrapped_complete_task(answer=None, status: str = "success"):
        global _hs_guard_intercept_count
        res = orig_ct(answer=answer, status=status)
        if isinstance(res, dict) and res.get("status") == "deferred_due_to_yield":
            _hs_guard_intercept_count += 1
        return res

    try:
        sup["complete_task"] = _wrapped_complete_task
    except Exception:
        pass


_hs_install_v2_sup_hook()
'''.strip()
)


def build_wb_hybrid_prelude(
    skill_defs: list[dict[str, Any]],
    *,
    enable_write_stage: bool = True,
    enable_yield: bool = True,
    enable_completion_guard: bool = True,
    v2_clean: bool = False,
) -> str:
    """Mount WorkBench runtime prelude + HybridSkill functions, each isolated in its own `try ... except` block."""
    blocks = [WB_RUNTIME_PRELUDE_V2_CLEAN_CODE if v2_clean else WB_RUNTIME_PRELUDE_CODE]
    if not v2_clean and not enable_write_stage:
        blocks.append("_hs_write_stage_enabled = False")
    if not enable_yield:
        blocks.append("_hs_yield_enabled = False")
    if not enable_completion_guard:
        blocks.append("_hs_completion_guard_enabled = False")
    for sdef in skill_defs or []:
        code = str(sdef.get("code") or "").strip()
        if not code:
            continue
        try:
            tree = ast.parse(_strip_future_imports(code))
        except SyntaxError:
            continue
        defined = [
            n.name for n in tree.body
            if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")
        ]
        explicit_name = str(sdef.get("name") or "").strip()
        primary_fn = explicit_name if explicit_name in defined else (defined[0] if defined else "")
        chunk = _wrap_skill_chunk_in_try(code, primary_fn, explicit_name=explicit_name)
        if chunk:
            blocks.append(chunk)
    return "\n\n".join(blocks) + "\n"


# ---------------------------------------------------------------------------
# WorkBench Domain Keyword & Okapi BM25 Router
# ---------------------------------------------------------------------------

WB_APP_KEYWORDS: dict[str, set[str]] = {
    "email": {
        "email", "emails", "inbox", "outbox", "mail", "send", "sent", "reply",
        "replied", "forward", "forwarded", "subject", "sender", "recipient", "message",
    },
    "calendar": {
        "calendar", "event", "events", "meeting", "meetings", "schedule", "scheduled",
        "book", "booked", "reschedule", "free", "slot", "availability", "available",
        "tomorrow", "duration", "minute", "minutes", "hour", "hours", "cancel",
    },
    "analytics": {
        "analytics", "visit", "visits", "visitor", "visitors", "session",
        "engaged", "traffic", "referral", "direct", "social", "plot", "chart", "bar",
        "line", "scatter", "histogram", "graph", "average", "views", "distribution",
    },
    "project_management": {
        "project", "projects", "task", "tasks", "board", "boards", "backlog",
        "progress", "review", "completed", "due", "deadline", "front", "back",
        "design", "move", "assign", "assigned", "list", "overdue", "urgent",
        "actively", "ui", "add", "create",
    },
    "customer_relationship_manager": {
        "crm", "customer", "customers", "client", "clients", "lead", "leads",
        "qualified", "won", "lost", "proposal", "software", "hardware", "services",
        "consulting", "training", "follow", "contact", "contacted", "spoke", "spoken",
        "fortnight", "status", "interest", "notes", "phone",
    },
    "company_directory": {
        "directory", "employee", "employees", "colleague", "team", "member",
        "address", "whoever", "atlas",
    },
}

_STEMMED_WB_KEYWORDS: dict[str, set[str]] = {
    app: set(tokenize(" ".join(words)))
    for app, words in WB_APP_KEYWORDS.items()
}


def infer_wb_instruction_apps(instruction: str) -> list[str]:
    """Infer relevant WorkBench toolkits from task instruction deterministically."""
    if not instruction:
        return []
    lower = instruction.lower()
    stemmed = set(tokenize(instruction))
    scores: dict[str, float] = {}

    for app in WORKBENCH_USER_APPS:
        sc = 0.0
        phrase = app.replace("_", " ")
        if app in lower or phrase in lower:
            sc += 3.5
        if app == "customer_relationship_manager" and "crm" in re.findall(r"[a-z0-9]+", lower):
            sc += 3.5
        hits = len(stemmed & _STEMMED_WB_KEYWORDS[app])
        if hits > 0:
            sc += min(float(hits), 4.5) * 0.9
        if sc > 0:
            scores[app] = sc

    # Person-name / pronoun / assignment cues frequently require company_directory email resolution
    has_possessive_name = bool(re.search(r"\b[a-zA-Z]+'s\b", instruction))
    has_from_to_with = bool(
        re.search(r"\b(?:from|to|with|for|assigned to)\s+[A-Za-z][a-z]{2,}\b", instruction)
    )
    if has_possessive_name or has_from_to_with or "whoever" in lower:
        if any(a in scores for a in ("email", "calendar", "project_management", "customer_relationship_manager")):
            scores["company_directory"] = max(scores.get("company_directory", 0.0), 1.35)

    ranked = sorted(scores.items(), key=lambda kv: (-round(kv[1], 6), kv[0]))
    return [app for app, sc in ranked if sc >= 0.85]


def _extract_wb_skill_apps(skill: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    raw_apps = skill.get("apps")
    if isinstance(raw_apps, (list, tuple, set)):
        for a in raw_apps:
            s = str(a).strip().lower()
            out.add(APP_ALIASES.get(s, s))
    elif isinstance(raw_apps, str) and raw_apps.strip():
        s = raw_apps.strip().lower()
        out.add(APP_ALIASES.get(s, s))
    if isinstance(skill.get("app"), str):
        s = skill["app"].strip().lower()
        out.add(APP_ALIASES.get(s, s))
    code = str(skill.get("code") or "")
    for m in re.findall(r"apis\.([a-z_]+)\.", code):
        canon = APP_ALIASES.get(m, m)
        if canon in WORKBENCH_USER_APPS:
            out.add(canon)
    return {a for a in out if a in WORKBENCH_USER_APPS}


def _build_wb_skill_doc_tokens(skill: dict[str, Any]) -> list[str]:
    tokens: list[str] = []
    high: list[str] = []
    for k in ("name", "func_name", "title"):
        if isinstance(skill.get(k), str):
            high.append(skill[k])
    for k in ("apps", "triggers", "tags"):
        v = skill.get(k)
        if isinstance(v, list):
            high.extend(str(x) for x in v)
        elif isinstance(v, str):
            high.append(v)
    tokens.extend(tokenize(" ".join(high)) * 3)

    med: list[str] = []
    for k in ("docstring", "description", "summary", "signature"):
        if isinstance(skill.get(k), str):
            med.append(skill[k])
    tokens.extend(tokenize(" ".join(med)) * 2)

    low: list[str] = []
    for k in ("skill_md", "content", "workflow"):
        if isinstance(skill.get(k), str):
            low.append(skill[k])
    for k in ("steps", "example_apis", "pitfalls_and_fixes", "api_patterns"):
        if isinstance(skill.get(k), list):
            low.extend(str(x) for x in skill[k])
    code = str(skill.get("code") or "")
    if code:
        low.extend(re.findall(r"apis\.([a-z_]+\.[a-z0-9_]+)", code))
    tokens.extend(tokenize(" ".join(low)))
    return tokens


def select_top_k_wb_skills(
    instruction: str,
    skills: list[dict[str, Any]],
    k: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    """Okapi BM25 + WorkBench domain match router (shared across all routed methods)."""
    if k <= 0 or not skills:
        return []
    q_tokens = tokenize(instruction)
    q_apps = infer_wb_instruction_apps(instruction)
    primary_apps = set(q_apps[:2])
    all_q_apps = set(q_apps)

    docs = [_build_wb_skill_doc_tokens(s) for s in skills]
    doc_freqs = [Counter(d) for d in docs]
    n_docs = len(docs)
    avgdl = max(sum(len(d) for d in docs) / max(n_docs, 1), 1.0)
    uniq_q = list(dict.fromkeys(q_tokens))
    df = {qt: sum(1 for tf_m in doc_freqs if qt in tf_m) for qt in uniq_q}

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, (sk, d_toks, tf_m) in enumerate(zip(skills, docs, doc_freqs)):
        dl = len(d_toks)
        bm25 = 0.0
        for qt in uniq_q:
            tf = tf_m.get(qt, 0)
            if tf <= 0:
                continue
            nq = df[qt]
            idf = math.log(1.0 + (n_docs - nq + 0.5) / (nq + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            bm25 += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-9))

        s_apps = _extract_wb_skill_apps(sk)
        app_boost = 0.0
        if s_apps and all_q_apps:
            p_ov = len(s_apps & primary_apps)
            s_ov = len((s_apps & all_q_apps) - primary_apps)
            app_boost += 2.6 * p_ov + 1.2 * s_ov
            if p_ov == 0 and s_ov == 0:
                app_boost -= 0.75
        scored.append((bm25 + app_boost, idx, sk))

    scored.sort(key=lambda x: (-round(x[0], 8), x[1]))
    return [sk for _, _, sk in scored[:k]]


# ---------------------------------------------------------------------------
# Episode Execution Loop (`run_workbench_episode`)
# ---------------------------------------------------------------------------

def _format_wb_apps_header() -> str:
    details = "; ".join(f"{a}: {APP_DESCRIPTIONS[a]}" for a in ("api_docs", "supervisor") + WORKBENCH_USER_APPS)
    names = ", ".join(("api_docs", "supervisor") + WORKBENCH_USER_APPS)
    return f"Available Apps: [{names}]\nApp Descriptions: {details}"


def run_workbench_episode(
    task_id: str,
    method_name: str,
    client: LLMClient,
    system_prompt: str,
    prelude_code: str = "",
    extra_user_context: str = "",
    max_turns: int = 12,
    max_format_retries: int = 2,
) -> TaskEpisodeResult:
    """Execute one isolated stateful WorkBench episode inside the global 2-slot CPU guard."""
    with acquire_global_cpu_slot():
        t_start = time.perf_counter()
        # Agent NEVER receives ground-truth actions during execution
        task_info = load_workbench_task(task_id, load_ground_truth=False)
        instruction = task_info["instruction"]

        turns_used = 0
        prompt_tokens = 0
        completion_tokens = 0
        llm_calls = 0
        cached_calls = 0
        skill_calls = 0
        yield_count = 0
        skill_yield_count = 0
        guard_intercept_count = 0
        yield_resolved = 0
        pending_yields = 0
        final_answer = ""
        error_msg = ""
        trajectory: list[dict[str, Any]] = []

        success = False
        num_tests = 5
        num_passed = 0
        collateral_fail = False
        unintended_mutations = 0
        executed_tool_calls: list[str] = []
        silent_misexec_flag = False

        sandbox: WorkBenchSandbox | None = None
        try:
            sandbox = WorkBenchSandbox(task_id=task_id, instruction=instruction)
            if prelude_code and prelude_code.strip():
                prelude_obs = sandbox.execute(prelude_code, record_as_prelude=True)
                if "Traceback" in prelude_obs or "SyntaxError" in prelude_obs:
                    error_msg = f"Prelude warning: {prelude_obs[:300]}"

            user_sections = [
                f"Task Instruction: {instruction}",
                "Current Date & Time: 2023-11-30 00:00:00 (Thursday) | Work Hours: 09:00:00 to 18:00:00",
                _format_wb_apps_header(),
            ]
            if extra_user_context and extra_user_context.strip():
                user_sections.append(extra_user_context.strip())

            messages: list[dict[str, str]] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "\n\n".join(user_sections)},
            ]

            last_raw_obs = ""
            turn_idx = 0
            format_retries_used = 0
            max_env_turns = max(1, int(max_turns))

            while turn_idx < max_env_turns:
                resp = client.chat(messages)
                prompt_tokens += resp.prompt_tokens
                completion_tokens += resp.completion_tokens
                llm_calls += 1
                if resp.cached:
                    cached_calls += 1

                code = extract_python_code(resp.text)
                used_skill = False
                yielded_this_turn = False

                if not code:
                    if format_retries_used < max_format_retries:
                        format_retries_used += 1
                        messages.append({"role": "assistant", "content": resp.text})
                        messages.append({
                            "role": "user",
                            "content": (
                                "Format reminder: output executable Python inside a ```python ... ``` "
                                "code block now (and call apis.supervisor.complete_task(...) when finished)."
                            ),
                        })
                        continue
                    turn_idx += 1
                    turns_used = turn_idx
                    raw_obs = (
                        "[No executable Python code block detected. Please write valid Python "
                        "inside ```python ... ``` fences and call apis.supervisor.complete_task(...) "
                        "when the task is finished.]"
                    )
                    obs = raw_obs
                else:
                    turn_idx += 1
                    turns_used = turn_idx
                    mounted_skills = (
                        sandbox.namespace["skills"].list_skills()
                        if ("skills" in sandbox.namespace and hasattr(sandbox.namespace["skills"], "list_skills"))
                        else []
                    )
                    called_mounted_skill = bool(
                        mounted_skills
                        and "skills." in code
                        and (
                            any(f"skills.{sn}" in code for sn in mounted_skills)
                            or "skills.list_skills" not in code
                        )
                    )
                    has_stage_write = "hs_stage_write" in sandbox.namespace and "hs_stage_write(" in code
                    if called_mounted_skill or has_stage_write:
                        used_skill = True
                        skill_calls += 1
                    raw_obs = sandbox.execute(code)
                    obs = _truncate_observation(raw_obs)

                    if "[HYBRID_YIELD]" in raw_obs:
                        yielded_this_turn = True
                        yield_count += 1
                        pending_yields += 1
                        if "reason=unverified_zero_tool_call_completion" in raw_obs:
                            guard_intercept_count += 1
                        else:
                            skill_yield_count += 1
                    elif pending_yields > 0:
                        if "[TASK NOT COMPLETED YET:" in raw_obs:
                            guard_intercept_count += 1
                        resumed_or_acted = any(
                            tok in code
                            for tok in (
                                "hs_resume",
                                "hs_get_checkpoint",
                                "_hs_checkpoints",
                                "confirm=",
                                "confirmed_",
                                "apis.",
                            )
                        )
                        if resumed_or_acted and "Traceback" not in raw_obs:
                            yield_resolved += 1
                            pending_yields -= 1

                last_raw_obs = raw_obs
                step_record: dict[str, Any] = {
                    "turn": turn_idx,
                    "assistant": resp.text,
                    "code": code,
                    "observation": obs,
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "cached": resp.cached,
                    "latency_s": round(resp.latency_s, 4),
                    "skill_call": used_skill,
                    "yielded": yielded_this_turn,
                }
                if turn_idx == 1:
                    step_record["task_instruction"] = instruction
                trajectory.append(step_record)

                messages.append({"role": "assistant", "content": resp.text})
                rendered_obs = obs if obs.strip() else "[Executed cleanly with no stdout]"
                messages.append({"role": "user", "content": f"Execution Output:\n{rendered_obs}"})

                if sandbox.task_completed():
                    break

            final_answer = sandbox.final_answer
            # Post-episode official WorkBench state-diff evaluation (never leaks GT strings!)
            gt_task = load_workbench_task(task_id, load_ground_truth=True)
            ev = evaluate_workbench_state(
                post_episode_state=sandbox.state,
                ground_truth_actions=gt_task["ground_truth_actions"],
                recorded_calls=sandbox.recorded_calls,
            )
            success = bool(ev["success"])
            num_tests = int(ev["num_tests"])
            num_passed = int(ev["num_passed"])
            collateral_fail = bool(ev["collateral_fail"])
            unintended_mutations = int(ev["unintended_mutations"])
            executed_tool_calls = list(sandbox.recorded_calls)

            try:
                end_snap = sandbox.get_state(["_hs_skill_yield_count", "_hs_guard_intercept_count"])
                if "_hs_skill_yield_count" in end_snap:
                    skill_yield_count = int(end_snap["_hs_skill_yield_count"])
                if "_hs_guard_intercept_count" in end_snap:
                    guard_intercept_count = int(end_snap["_hs_guard_intercept_count"])
            except Exception:
                pass

            if success and yield_count > yield_resolved:
                yield_resolved = yield_count

            last_obs_check = trajectory[-1]["observation"] if trajectory else last_raw_obs
            silent_misexec_flag = bool(
                skill_calls > 0
                and (not success)
                and yield_count == 0
                and ("Traceback" not in last_obs_check)
            )
        except Exception as exc:
            err_str = f"{type(exc).__name__}: {exc}"
            error_msg = f"{error_msg}; {err_str}" if error_msg else err_str
        finally:
            if sandbox is not None:
                sandbox.close()

        wall_s = round(time.perf_counter() - t_start, 4)
        return TaskEpisodeResult(
            task_id=task_id,
            method=method_name,
            success=success,
            difficulty=2 if task_info["csv_domain"] == "multi_domain" else 1,
            num_tests=num_tests,
            num_passed=num_passed,
            collateral_fail=collateral_fail,
            turns_used=turns_used,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            llm_calls=llm_calls,
            cached_calls=cached_calls,
            skill_calls=skill_calls,
            yield_count=yield_count,
            yield_resolved=yield_resolved,
            silent_misexec_flag=silent_misexec_flag,
            wall_s=wall_s,
            final_answer=final_answer,
            error=error_msg,
            trajectory=trajectory,
            unintended_mutations=unintended_mutations,
            executed_tool_calls=executed_tool_calls,
            skill_yield_count=skill_yield_count,
            guard_intercept_count=guard_intercept_count,
        )


def compute_wb_episode_unintended_mutations(
    ep: dict[str, Any],
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    *,
    allow_code_replay_fallback: bool = True,
) -> int:
    """Return exact extra/wrong row mutation count (`unintended_mutations`) for an episode record.

    Prefers cached `unintended_mutations`, `0` when `collateral_fail` is False, and structured
    `executed_tool_calls` replay without executing trajectory code. Legacy logs without
    `executed_tool_calls` replay inside an isolated `SubprocessREPLSandbox` only when
    `allow_code_replay_fallback=True`.
    """
    if "unintended_mutations" in ep and ep["unintended_mutations"] is not None:
        return int(ep["unintended_mutations"])
    if not ep.get("collateral_fail"):
        return 0

    task_id = str(ep.get("task_id") or "")
    if not task_id:
        return 0
    gt_task = load_workbench_task(task_id, load_ground_truth=True)
    gt_actions = gt_task["ground_truth_actions"]

    saved_calls = ep.get("executed_tool_calls")
    if isinstance(saved_calls, list):
        if not saved_calls:
            return 0
        pristine = _ensure_pristine_workbench_state()
        prev_state = getattr(wb_state_mod._local, "tool_state", None)
        temp_state = pristine.copy()
        wb_state_mod._local.tool_state = temp_state
        try:
            for act in saved_calls:
                try:
                    _dispatch_workbench_action(str(act).replace("\n", "\\n"))
                except Exception:
                    pass
        finally:
            wb_state_mod._local.tool_state = prev_state
        ev = evaluate_workbench_state(temp_state, gt_actions, saved_calls)
        return int(ev["unintended_mutations"])

    if not allow_code_replay_fallback:
        raise ValueError(
            f"Episode `{task_id}` lacks structured `executed_tool_calls` and `allow_code_replay_fallback=False`."
        )

    sb = WorkBenchSandbox(task_id=task_id, instruction=gt_task["instruction"])
    try:
        m_name = str(ep.get("method") or "codeact")
        if m_name in WB_ALL_METHODS:
            try:
                cfg = build_wb_method_config(m_name, gt_task["instruction"], artifacts_dir=artifacts_dir)
                if cfg.get("prelude_code"):
                    sb.execute(cfg["prelude_code"], record_as_prelude=True)
            except Exception:
                pass
        for step in ep.get("trajectory") or []:
            code = str(step.get("code") or "") if isinstance(step, dict) else ""
            if code.strip():
                sb.execute(code)
        ev = evaluate_workbench_state(sb.state, gt_actions, sb.recorded_calls)
        return int(ev["unintended_mutations"])
    finally:
        sb.close()


# ---------------------------------------------------------------------------
# Faithful External Baseline Induction on WorkBench (`AWM`, `WikiSkill`, `TroVE`, `ASI`)
# ---------------------------------------------------------------------------

def _extract_wb_trajectory_summary(ep: dict[str, Any], max_obs_chars: int = 380) -> dict[str, Any]:
    traj = ep.get("trajectory") or []
    code_blocks: list[str] = []
    api_calls: list[str] = []
    errors: list[str] = []
    observations: list[str] = []
    instruction = ""

    for step in traj:
        if not isinstance(step, dict):
            continue
        if not instruction and step.get("task_instruction"):
            instruction = str(step["task_instruction"]).strip()
        code = str(step.get("code") or "").strip()
        if code:
            code_blocks.append(code[:750])
            for app_raw, fn_raw in re.findall(r"apis\.([a-z_]+)\.([a-z0-9_]+)", code):
                app_c = APP_ALIASES.get(app_raw, app_raw)
                if app_c in WORKBENCH_USER_APPS:
                    api_calls.append(f"{app_c}.{fn_raw}")
        obs = str(step.get("observation") or step.get("obs") or "").strip()
        if obs:
            observations.append(obs[:max_obs_chars])
            if any(tok in obs for tok in ("Traceback", "Error", "Exception", "not valid", "not found", "not provided")):
                errors.append(obs[-max_obs_chars:])

    if not instruction:
        tid = str(ep.get("task_id") or "")
        if tid:
            try:
                instruction = load_workbench_task(tid, load_ground_truth=False)["instruction"]
            except Exception:
                pass

    apps_used = sorted({a.split(".")[0] for a in api_calls if a.split(".")[0] in WORKBENCH_USER_APPS})
    if not apps_used and instruction:
        apps_used = infer_wb_instruction_apps(instruction)[:3]

    return {
        "task_id": str(ep.get("task_id") or ""),
        "instruction": instruction,
        "success": bool(ep.get("success", False)),
        "collateral_fail": bool(ep.get("collateral_fail", False)),
        "num_passed": int(ep.get("num_passed", 0)),
        "num_tests": int(ep.get("num_tests", 5)),
        "apps": apps_used,
        "apis": list(dict.fromkeys(api_calls)),
        "code_blocks": code_blocks[:6],
        "observations": observations[:4],
        "errors": errors[:3],
    }


def _parse_json_payload(text: str) -> Any:
    if not text:
        return None
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.S | re.I)
    candidates = [m.group(1).strip(), cleaned] if m else [cleaned]
    decoder = json.JSONDecoder()
    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            pass
        for idx, ch in enumerate(cand):
            if ch in "[{":
                try:
                    obj, _ = decoder.raw_decode(cand[idx:])
                    return obj
                except Exception:
                    continue
    return None


def _ast_wb_func_to_skill_dict(
    node: ast.FunctionDef,
    source: str,
    top_imports: list[str] | None = None,
) -> dict[str, Any] | None:
    arg_names = [a.arg for a in node.args.args]
    if not arg_names or arg_names[0] != "apis":
        return None
    fn_src = ast.get_source_segment(source, node) or ast.unparse(node)
    if top_imports:
        needed = [
            imp for imp in top_imports
            if any(tok in fn_src for tok in re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", imp))
        ]
        if needed:
            fn_src = "\n".join(needed) + "\n\n" + fn_src

    doc = ast.get_docstring(node) or f"Reusable WorkBench helper {node.name}."
    sig_line = f"{node.name}({ast.unparse(node.args)})"
    apps: set[str] = set()
    m_apps = re.search(r"Apps?:\s*([a-z0-9_,\s]+)", doc, re.I)
    if m_apps:
        for tok in re.findall(r"[a-z_]+", m_apps.group(1).lower()):
            canon = APP_ALIASES.get(tok, tok)
            if canon in WORKBENCH_USER_APPS:
                apps.add(canon)
    for match in re.findall(r"apis\.([a-z_]+)\.", fn_src):
        canon = APP_ALIASES.get(match, match)
        if canon in WORKBENCH_USER_APPS:
            apps.add(canon)
    if not apps:
        apps.update(infer_wb_instruction_apps(doc + " " + node.name)[:2])

    return {
        "name": node.name,
        "apps": sorted(apps),
        "signature": sig_line,
        "docstring": doc.strip(),
        "code": fn_src.strip(),
    }


def _extract_wb_python_skill_defs(text: str) -> list[dict[str, Any]]:
    if not text:
        return []
    fences = re.findall(r"```(?:python)?\s*(.*?)```", text, re.S | re.I)
    sources = fences if fences else [text]
    extracted: list[dict[str, Any]] = []
    seen: set[str] = set()

    for src in sources:
        src = _strip_future_imports(src.strip())
        if not src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            chunks = re.split(r"(?=^def\s+skill_[a-zA-Z0-9_]+\s*\()", src, flags=re.M)
            for ch in chunks:
                ch = ch.strip()
                if not ch.startswith("def skill_"):
                    continue
                try:
                    sub = ast.parse(ch)
                except SyntaxError:
                    continue
                for n in sub.body:
                    if isinstance(n, ast.FunctionDef) and n.name.startswith("skill_"):
                        rec = _ast_wb_func_to_skill_dict(n, ch)
                        if rec and rec["name"] not in seen:
                            seen.add(rec["name"])
                            extracted.append(rec)
            continue

        top_imps: list[str] = []
        for n in tree.body:
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                seg = ast.get_source_segment(src, n)
                if seg:
                    top_imps.append(seg)
        for n in tree.body:
            if isinstance(n, ast.FunctionDef) and n.name.startswith("skill_"):
                rec = _ast_wb_func_to_skill_dict(n, src, top_imports=top_imps)
                if rec and rec["name"] not in seen:
                    seen.add(rec["name"])
                    extracted.append(rec)
    return extracted


def induce_wb_awm(
    train_results: list[dict[str, Any]],
    client: LLMClient,
    max_workflows: int = 16,
) -> list[dict[str, Any]]:
    """Faithful AWM (Wang et al., ICML 2025): offline natural-language workflow induction from successful train traces."""
    summaries = [_extract_wb_trajectory_summary(r) for r in train_results]
    pos = [s for s in summaries if s["success"]]
    if not pos:
        pos = sorted(summaries, key=lambda s: s["num_passed"], reverse=True)[: min(8, len(summaries))]
    if not pos:
        return []

    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in pos:
        key = "+".join(s["apps"][:2]) if s["apps"] else "general"
        by_app[key].append(s)

    workflows: list[dict[str, Any]] = []
    per_group_cap = max(2, (max_workflows + max(len(by_app), 1) - 1) // max(len(by_app), 1))
    valid_apps_str = ", ".join(WORKBENCH_USER_APPS)

    for group_key, items in sorted(by_app.items()):
        trace_blob = json.dumps(items[:6], ensure_ascii=False, indent=2)[:7500]
        prompt = (
            "You are implementing Agent Workflow Memory (AWM, Wang et al., ICML 2025) offline workflow induction.\n"
            f"Given successful WorkBench training trajectories for domain cluster `{group_key}` "
            f"(valid apps: {valid_apps_str}), abstract concrete entity names/IDs/dates into `<placeholders>` "
            f"and induce 2 to {min(per_group_cap + 1, 4)} reusable multi-step natural-language workflows.\n\n"
            "Return ONLY a valid JSON array where each element has:\n"
            '{"name": "workflow_snake_name", "apps": ["email"], "description": "When to use this workflow", '
            '"steps": ["Step 1: ...", "Step 2: ..."], "example_apis": ["apis.email.search_emails", ...]}\n\n'
            f"Successful Training Trajectories:\n{trace_blob}"
        )
        try:
            resp = client.chat([
                {"role": "system", "content": "Output valid JSON array only. Abstract task-specific constants into <placeholders>."},
                {"role": "user", "content": prompt},
            ], max_tokens=1200)
        except RuntimeError:
            continue
        parsed = _parse_json_payload(resp.text)
        if isinstance(parsed, dict) and "workflows" in parsed:
            parsed = parsed["workflows"]
        if isinstance(parsed, list):
            for wf in parsed:
                if not isinstance(wf, dict):
                    continue
                name = str(wf.get("name") or f"workflow_{len(workflows)+1}").strip()
                steps = [str(st).strip() for st in (wf.get("steps") or []) if str(st).strip()]
                desc = str(wf.get("description") or "").strip()
                if not steps or not desc:
                    continue
                apps = [
                    APP_ALIASES.get(str(a).lower(), str(a).lower())
                    for a in (wf.get("apps") or [])
                ]
                apps = [a for a in apps if a in WORKBENCH_USER_APPS]
                workflows.append({
                    "name": name,
                    "apps": apps or [a for a in group_key.split("+") if a in WORKBENCH_USER_APPS],
                    "description": desc,
                    "steps": steps[:8],
                    "example_apis": [str(x) for x in (wf.get("example_apis") or [])][:10],
                })
                if len(workflows) >= max_workflows:
                    break
        if len(workflows) >= max_workflows:
            break
    return workflows[:max_workflows]


def _validate_wb_wikiskill_card(card: dict[str, Any]) -> bool:
    name = str(card.get("name") or "").strip()
    md = str(card.get("skill_md") or "").strip()
    apps = [a for a in (card.get("apps") or []) if a in WORKBENCH_USER_APPS]
    if not name or len(md) < 80 or not apps:
        return False
    if not any(sec in md.lower() for sec in ("procedure", "step", "pitfall", "guard", "when")):
        return False
    for app_ref, _ in re.findall(r"apis\.([a-z_]+)\.([a-z_]+)", md):
        canon = APP_ALIASES.get(app_ref, app_ref)
        if canon not in WORKBENCH_USER_APPS and canon not in ("supervisor", "api_docs"):
            return False
    return True


def induce_wb_wikiskill(
    train_results: list[dict[str, Any]],
    client: LLMClient,
    max_cards: int = 14,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Faithful WikiSkill 3-Layer Induction (Tang et al., Google Research Aug 2026) from train passes & failures."""
    layer1 = [_extract_wb_trajectory_summary(r) for r in train_results]
    if not layer1:
        return [], []

    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in layer1:
        for a in (t["apps"] or ["general"])[:2]:
            by_app[a].append(t)

    wiki_entries: list[dict[str, Any]] = []
    for app_name, traces in sorted(by_app.items()):
        succ = [t for t in traces if t["success"]][:4]
        fail = [t for t in traces if not t["success"]][:4]
        payload = json.dumps({"successful_traces": succ, "failed_traces": fail}, ensure_ascii=False, indent=2)[:7500]
        prompt = (
            "You are building Layer 2 (Persistent Failure & Strategy Wiki) of WikiSkill (Tang et al., 2026).\n"
            f"Contrast the successful AND failed WorkBench training traces for `{app_name}`.\n"
            "Extract verified API call conventions, search result cap / parameter invariants, and concrete pitfalls that caused failures.\n"
            "Return ONLY a JSON object:\n"
            '{"app": "' + app_name + '", "api_patterns": ["..."], "pitfalls_and_fixes": ["Pitfall: ... -> Fix: ..."], '
            '"verified_invariants": ["..."]}\n\n'
            f"Layer-1 Train Traces:\n{payload}"
        )
        try:
            resp = client.chat([
                {"role": "system", "content": "Output valid JSON object only. Preserve concrete failure lessons."},
                {"role": "user", "content": prompt},
            ], max_tokens=900)
        except RuntimeError:
            continue
        parsed = _parse_json_payload(resp.text)
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            parsed = parsed[0]
        if isinstance(parsed, dict):
            wiki_entries.append({
                "app": app_name if app_name in WORKBENCH_USER_APPS else "general",
                "num_succ_traces": len(succ),
                "num_fail_traces": len(fail),
                "api_patterns": [str(x) for x in (parsed.get("api_patterns") or [])][:8],
                "pitfalls_and_fixes": [str(x) for x in (parsed.get("pitfalls_and_fixes") or [])][:8],
                "verified_invariants": [str(x) for x in (parsed.get("verified_invariants") or [])][:8],
            })

    cards: list[dict[str, Any]] = []
    wiki_blob = json.dumps(wiki_entries, ensure_ascii=False, indent=2)[:8500]
    card_prompt = (
        "You are building Layer 3 (Procedural SKILL.md Guides) of WikiSkill (Tang et al., 2026) from the Layer-2 Wiki.\n"
        f"Synthesize up to {min(max_cards, 12)} modular, app-scoped procedural `SKILL.md` guide cards "
        f"(valid WorkBench apps: {', '.join(WORKBENCH_USER_APPS)}; pure markdown guidance, NO pre-mounted Python macros).\n"
        "Each card MUST have:\n"
        '{"name": "skill_md_snake_name", "apps": ["calendar"], "description": "One-sentence trigger summary", '
        '"skill_md": "## When to Use\\n...\\n## Step-by-Step Procedure\\n1. ...\\n## Pitfall Guards\\n- ..."}\n\n'
        f"Layer-2 Persistent Wiki:\n{wiki_blob}"
    )
    try:
        resp_cards = client.chat([
            {"role": "system", "content": "Output a valid JSON array of SKILL.md guide card objects only."},
            {"role": "user", "content": card_prompt},
        ], max_tokens=1800)
        raw_cards = _parse_json_payload(resp_cards.text)
    except RuntimeError:
        raw_cards = None
    if isinstance(raw_cards, dict) and "cards" in raw_cards:
        raw_cards = raw_cards["cards"]

    if isinstance(raw_cards, list):
        for rc in raw_cards:
            if not isinstance(rc, dict):
                continue
            apps_clean = [
                APP_ALIASES.get(str(a).lower(), str(a).lower())
                for a in (rc.get("apps") or [])
            ]
            apps_clean = [a for a in apps_clean if a in WORKBENCH_USER_APPS]
            if not apps_clean:
                apps_clean = infer_wb_instruction_apps(
                    str(rc.get("name", "")) + " " + str(rc.get("description", ""))
                )[:2]
            cand = {
                "name": str(rc.get("name") or f"wikiskill_card_{len(cards)+1}").strip(),
                "apps": apps_clean,
                "description": str(rc.get("description") or "").strip(),
                "skill_md": str(rc.get("skill_md") or "").strip(),
            }
            if not _validate_wb_wikiskill_card(cand) and cand["apps"]:
                matching = [w for w in wiki_entries if w["app"] in cand["apps"]]
                if matching:
                    w0 = matching[0]
                    cand["skill_md"] = (
                        f"## When to Use\nTasks involving `{w0['app']}` ({cand['description'] or w0['app']}).\n"
                        "## Step-by-Step Procedure\n"
                        + "\n".join(f"- {p}" for p in (w0["api_patterns"][:4] or ["Inspect API docs via show_api_doc first."]))
                        + "\n## Pitfall Guards\n"
                        + "\n".join(f"- {pf}" for pf in (w0["pitfalls_and_fixes"][:4] or ["Check search limits and types."]))
                    )
            if _validate_wb_wikiskill_card(cand):
                cand["validated"] = True
                cards.append(cand)
                if len(cards) >= max_cards:
                    break

    covered = {a for c in cards for a in c.get("apps", [])}
    for w in wiki_entries:
        if len(cards) >= max_cards:
            break
        app_id = w["app"]
        if app_id in WORKBENCH_USER_APPS and app_id not in covered:
            cards.append({
                "name": f"guide_{app_id}_operations",
                "apps": [app_id],
                "description": f"Verified API workflow and pitfall guards for {app_id}.",
                "skill_md": (
                    f"## When to Use\nMulti-step WorkBench operations on `{app_id}`.\n"
                    "## Step-by-Step Procedure\n"
                    + "\n".join(f"- {p}" for p in (w["api_patterns"][:4] or [f"Check `apis.api_docs.show_api_descriptions('{app_id}')`."]))
                    + "\n## Pitfall Guards\n"
                    + "\n".join(f"- {pf}" for pf in (w["pitfalls_and_fixes"][:4] or ["Verify exact field names before mutating."]))
                ),
                "validated": True,
            })
    return wiki_entries, cards[:max_cards]


def _score_wb_trove_utility(skill: dict[str, Any], summaries: list[dict[str, Any]]) -> float:
    code = str(skill.get("code") or "")
    skill_apis = {
        f"{APP_ALIASES.get(a, a)}.{fn}"
        for a, fn in re.findall(r"apis\.([a-z_]+)\.([a-z0-9_]+)", code)
    }
    skill_apps = set(skill.get("apps") or [])
    if not skill_apis and not skill_apps:
        return 0.0
    matches = 0
    for s in summaries:
        s_apis = set(s.get("apis") or [])
        s_apps = set(s.get("apps") or [])
        if (skill_apis and (skill_apis & s_apis)) or (skill_apps and skill_apps <= s_apps):
            matches += 1
    return float(matches) + min(len(skill_apis), 5) * 0.4


def induce_wb_trove(
    train_results: list[dict[str, Any]],
    client: LLMClient,
    max_skills: int = 12,
    batch_size: int = 6,
) -> list[dict[str, Any]]:
    """Faithful TroVE (Wang et al., ICML 2024): stream batch induction + periodic utility trimming."""
    summaries = [_extract_wb_trajectory_summary(r) for r in train_results]
    usable = [s for s in summaries if s["code_blocks"]]
    if not usable:
        return []

    toolbox: dict[str, dict[str, Any]] = {}
    valid_apps_str = ", ".join(WORKBENCH_USER_APPS)
    for start in range(0, len(usable), max(batch_size, 1)):
        batch = usable[start : start + max(batch_size, 1)]
        existing_sigs = [v["signature"] for v in toolbox.values()]
        batch_blob = json.dumps(batch, ensure_ascii=False, indent=2)[:7000]
        prompt = (
            "You are implementing TroVE (Wang et al., ICML 2024: Inducing Verifiable and Efficient Toolboxes).\n"
            f"Inspect this batch of WorkBench training tasks (apps: {valid_apps_str}) and induce 2 to 4 general, "
            "reusable Python helper functions named `def skill_<name>(apis, ...):` that encapsulate recurring multi-step `apis.*` operations.\n"
            "Rules:\n"
            "1. First parameter MUST be `apis`.\n"
            "2. Include a clear docstring starting with `Apps: <comma-separated WorkBench app names>` and parameter/return behavior.\n"
            "3. Use ONLY Python stdlib (`datetime`, `json`, `re`, `collections`) and `apis.*` (no external packages, no custom runtime globals).\n"
            f"Existing toolbox functions (do not duplicate): {existing_sigs}\n\n"
            "Output your functions inside a single ```python ... ``` code block.\n\n"
            f"Training Batch:\n{batch_blob}"
        )
        try:
            resp = client.chat([
                {"role": "system", "content": "Output valid Python `def skill_<name>(apis, ...):` functions in one ```python``` block."},
                {"role": "user", "content": prompt},
            ], max_tokens=1400)
        except RuntimeError:
            continue
        for d in _extract_wb_python_skill_defs(resp.text):
            toolbox[d["name"]] = d
        if len(toolbox) > max_skills:
            ranked = sorted(
                toolbox.values(),
                key=lambda sk: (-round(_score_wb_trove_utility(sk, summaries), 6), sk["name"]),
            )
            toolbox = {sk["name"]: sk for sk in ranked[:max_skills]}

    final_ranked = sorted(
        toolbox.values(),
        key=lambda sk: (-round(_score_wb_trove_utility(sk, summaries), 6), sk["name"]),
    )[:max_skills]
    for sk in final_ranked:
        sk["utility_score"] = round(_score_wb_trove_utility(sk, summaries), 3)
    return final_ranked


class _WBHappyMockApp:
    """Happy-path non-empty WorkBench mock app for faithful ASI trajectory verification."""

    def __init__(self, app_name: str, counter: list[int], max_calls: int = 200) -> None:
        self._app = APP_ALIASES.get(app_name, app_name)
        self._counter = counter
        self._max_calls = max_calls

    def __getattr__(self, api_name: str) -> Any:
        def _call(*args: Any, **kwargs: Any) -> Any:
            self._counter[0] += 1
            if self._counter[0] > self._max_calls:
                raise RuntimeError("Exceeded mock API call limit.")
            if self._app == "company_directory" and api_name == "find_email_address":
                return ["alex.smith@atlas.com"]
            if self._app == "email":
                if api_name == "search_emails":
                    return [{
                        "email_id": "00000101",
                        "inbox/outbox": "inbox",
                        "sender/recipient": "alex.smith@atlas.com",
                        "subject": "Project Update",
                        "sent_datetime": "2023-11-28 10:00:00",
                        "body": "Status looks good.",
                    }]
                if api_name == "get_email_information_by_id":
                    field = kwargs.get("field") or (args[1] if len(args) > 1 else "subject")
                    return {str(field): "Sample"}
                return "Email sent successfully."
            if self._app == "calendar":
                if api_name == "search_events":
                    return [{
                        "event_id": "00000101",
                        "event_name": "Sync with Alex",
                        "participant_email": "alex.smith@atlas.com",
                        "event_start": "2023-12-01 10:00:00",
                        "duration": "60",
                    }]
                if api_name == "get_event_information_by_id":
                    field = kwargs.get("field") or (args[1] if len(args) > 1 else "event_name")
                    return {str(field): "Sync with Alex"}
                if api_name == "create_event":
                    return "00000301"
                return "Event updated successfully."
            if self._app == "analytics":
                if api_name == "get_visitor_information_by_id":
                    return [{
                        "date_of_visit": "2023-11-28",
                        "visitor_id": "001",
                        "page_views": "4",
                        "session_duration_seconds": "25.0",
                        "traffic_source": "direct",
                        "user_engaged": True,
                    }]
                if api_name == "create_plot":
                    return "plots/2023-11-01_2023-11-29_total_visits_bar.png"
                return {"2023-11-28": 12, "2023-11-29": 15}
            if self._app == "project_management":
                if api_name == "search_tasks":
                    return [{
                        "task_id": "00000101",
                        "task_name": "Fix API latency",
                        "assigned_to_email": "alex.smith@atlas.com",
                        "list_name": "In Progress",
                        "due_date": "2023-12-05",
                        "board": "Back end",
                    }]
                if api_name == "get_task_information_by_id":
                    field = kwargs.get("field") or (args[1] if len(args) > 1 else "task_name")
                    return {str(field): "Fix API latency"}
                if api_name == "create_task":
                    return "00000301"
                return "Task updated successfully."
            if self._app == "customer_relationship_manager":
                if api_name == "search_customers":
                    return [{
                        "customer_id": "00000048",
                        "assigned_to_email": "alex.smith@atlas.com",
                        "customer_name": "Cameron Anderson",
                        "customer_email": "cameron@client.com",
                        "customer_phone": "555-0101",
                        "last_contact_date": "2023-11-10",
                        "product_interest": "Software",
                        "status": "Qualified",
                        "follow_up_by": "2023-12-05",
                        "notes": "Follow up soon.",
                    }]
                if api_name == "add_customer":
                    return "00000201"
                return "Customer updated successfully."
            return {"status": "ok"}

        return _call


class _WBHappyMockApis:
    def __init__(self) -> None:
        self.counter = [0]

    def __getattr__(self, app_name: str) -> _WBHappyMockApp:
        return _WBHappyMockApp(app_name, self.counter)


def verify_wb_asi_mock_execution(skill_code: str, func_name: str) -> tuple[bool, str]:
    """Faithful ASI (Wang et al., CMU 2025) happy-path syntax + isolated subprocess mock execution."""
    clean_code = _strip_future_imports(skill_code)
    try:
        tree = ast.parse(clean_code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    fn_node = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func_name),
        None,
    )
    if fn_node is None:
        return False, f"Function `{func_name}` not found."

    total_pos = len(fn_node.args.args)
    num_defaults = len(fn_node.args.defaults)
    num_required = total_pos - num_defaults
    call_args_extra: list[Any] = []
    for arg in fn_node.args.args[1:num_required]:
        aname = arg.arg.lower()
        if "date" in aname or "time" in aname:
            call_args_extra.append("2023-12-01")
        elif "duration" in aname or "minutes" in aname:
            call_args_extra.append(30)
        elif "status" in aname:
            call_args_extra.append("Qualified")
        elif "list" in aname:
            call_args_extra.append("In Progress")
        elif "board" in aname:
            call_args_extra.append("Back end")
        elif "email" in aname:
            call_args_extra.append("alex.smith@atlas.com")
        elif "id" in aname:
            call_args_extra.append("00000101")
        else:
            call_args_extra.append("Alex")

    happy_mock = _WBHappyMockApis()
    allow = _build_wb_allowed_tools()

    def _happy_dispatch(kind: str, app: str, method: str, args: list[Any], kwargs: dict[str, Any]) -> tuple[Any, str]:
        if kind == "meta":
            if method == "__list_methods__" and app in allow:
                return sorted(allow[app]), ""
            return [], ""
        if app.startswith("_") or method.startswith("_"):
            raise PermissionError(f"Private attribute '{app}.{method}' is forbidden.")
        canon = APP_ALIASES.get(app, app)
        if canon not in allow or method not in allow[canon]:
            raise PermissionError(f"Disallowed WorkBench RPC target '{app}.{method}'.")
        fn = getattr(getattr(happy_mock, canon), method)
        return fn(*args, **kwargs), ""

    res = run_one_shot_isolated_skill(
        apis_spec={"dynamic_all": True},
        tool_dispatcher=_happy_dispatch,
        prelude_code="",
        skill_code=clean_code,
        func_name=func_name,
        call_args=call_args_extra,
        call_kwargs={},
        pass_apis_first=True,
        timeout_s=8.0,
        allowed_tools=allow,
    )
    if res.exc_type is not None:
        return False, f"Happy-path mock execution raised {res.exc_type}: {res.exc_msg}"
    return True, ""


def induce_wb_asi(
    train_results: list[dict[str, Any]],
    client: LLMClient,
    max_skills: int = 12,
) -> list[dict[str, Any]]:
    """Faithful ASI (Wang et al., CMU 2025): trajectory abstraction + happy-path execution verification."""
    summaries = [_extract_wb_trajectory_summary(r) for r in train_results]
    pos = [s for s in summaries if s["success"] and s["code_blocks"]]
    if len(pos) < 3:
        pos = [s for s in summaries if s["code_blocks"]][: max(6, len(pos))]
    if not pos:
        return []

    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in pos:
        key = "+".join(s["apps"][:2]) if s["apps"] else "general"
        clusters[key].append(s)

    verified: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    per_cluster = max(2, (max_skills + max(len(clusters), 1) - 1) // max(len(clusters), 1))
    valid_apps_str = ", ".join(WORKBENCH_USER_APPS)

    for cluster_key, items in sorted(clusters.items()):
        cluster_blob = json.dumps(items[:6], ensure_ascii=False, indent=2)[:7500]
        prompt = (
            "You are implementing Agent Skill Induction (ASI, Wang et al., CMU 2025).\n"
            f"Given WorkBench trajectories in cluster `{cluster_key}` (apps: {valid_apps_str}), abstract shared "
            f"multi-step API subsequences into 2 to {min(per_cluster + 1, 4)} parameterized monolithic Python skill "
            "functions `def skill_<name>(apis, ...):`.\n"
            "Requirements:\n"
            "1. First argument MUST be `apis`; parameterize task-specific names/dates/filters with sensible defaults where helpful.\n"
            "2. Include a docstring starting with `Apps: <comma-separated WorkBench apps>` explaining arguments and return value.\n"
            "3. Use ONLY Python stdlib (`datetime`, `json`, `re`, `collections`) + `apis.*` (no external packages, no custom runtime globals).\n\n"
            "Output all functions inside one ```python ... ``` block.\n\n"
            f"Cluster Trajectories:\n{cluster_blob}"
        )
        try:
            resp = client.chat([
                {"role": "system", "content": "Output valid Python `def skill_<name>(apis, ...):` functions inside a ```python``` block."},
                {"role": "user", "content": prompt},
            ], max_tokens=1500)
        except RuntimeError:
            continue

        for cand in _extract_wb_python_skill_defs(resp.text):
            if cand["name"] in seen_names:
                continue
            ok, err = verify_wb_asi_mock_execution(cand["code"], cand["name"])
            if not ok:
                fix_prompt = (
                    f"The induced skill `{cand['name']}` failed happy-path mock execution with:\n{err}\n\n"
                    f"Original code:\n```python\n{cand['code']}\n```\n\n"
                    "Return the corrected `def skill_...(apis, ...):` inside a ```python``` block."
                )
                try:
                    fix_resp = client.chat([
                        {"role": "system", "content": "Fix the Python skill function and output one ```python``` block."},
                        {"role": "user", "content": fix_prompt},
                    ], max_tokens=900)
                    repaired = _extract_wb_python_skill_defs(fix_resp.text)
                except RuntimeError:
                    repaired = []
                if repaired:
                    cand = repaired[0]
                    ok, err = verify_wb_asi_mock_execution(cand["code"], cand["name"])
            if ok and cand["name"] not in seen_names:
                cand["asi_verified"] = True
                seen_names.add(cand["name"])
                verified.append(cand)
                if len(verified) >= max_skills:
                    break
        if len(verified) >= max_skills:
            break
    return verified[:max_skills]


# ---------------------------------------------------------------------------
# HybridSkill 3-Regime Counterfactual Fuzzer & Compiler for WorkBench
# ---------------------------------------------------------------------------

class _StrictSchemaDict(dict):
    """Counterfactual dict wrapper that flags hallucinated field accesses (e.g. `email.get('sender')` vs `'sender/recipient'`)."""

    def __init__(self, data: dict[str, Any], app_name: str, error_sink: list[str]) -> None:
        super().__init__(data)
        self._app_name = app_name
        self._valid_keys = set(data.keys()) | {"_source_api"}
        self._error_sink = error_sink

    def _check_key(self, key: Any) -> None:
        if isinstance(key, str) and key not in self._valid_keys:
            self._error_sink.append(
                f"Hallucinated dict field '{key}' on `{self._app_name}` record (valid keys: {sorted(self._valid_keys - {'_source_api'})})."
            )

    def __getitem__(self, key: Any) -> Any:
        self._check_key(key)
        return super().__getitem__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        self._check_key(key)
        return super().get(key, default)


class _WBMockAppProxy:
    def __init__(self, root: "_WBMockApis", app_name: str) -> None:
        self._root = root
        self._app = APP_ALIASES.get(app_name, app_name)

    def __getattr__(self, api_name: str):
        def _ep(*args: Any, **kwargs: Any) -> Any:
            return self._root._handle_call(self._app, api_name, args, kwargs)

        _ep.__name__ = api_name
        _ep.__qualname__ = f"{self._app}.{api_name}"
        return _ep


class _WBMockApis:
    """3-Regime Counterfactual WorkBench `apis` mock (`empty` / `tie` / `single`) with schema validation."""

    def __init__(self, mode: str, schemas: dict[str, dict[str, dict[str, Any]]]) -> None:
        self.mode = mode  # "empty" | "tie" | "single"
        self.schemas = schemas
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.mutations_called: list[tuple[str, str, dict[str, Any]]] = []
        self.schema_errors: list[str] = []

    def __getattr__(self, app_name: str) -> Any:
        canon = APP_ALIASES.get(app_name, app_name)
        if canon == "supervisor":
            return self._supervisor_mock()
        return _WBMockAppProxy(self, canon)

    def _supervisor_mock(self) -> Any:
        class _Sup:
            def show_profile(self) -> dict[str, Any]:
                return {
                    "current_date": "2023-11-30",
                    "current_day": "Thursday",
                    "current_time": "00:00:00",
                    "work_hours": "09:00:00 to 18:00:00",
                    "company_domain": "atlas.com",
                }

            def show_active_task(self) -> dict[str, Any]:
                return {"current_datetime": "2023-11-30 00:00:00 (Thursday)"}

        return _Sup()

    def _make_item(self, app_name: str, variant: str) -> dict[str, Any]:
        is_b = variant == "B"
        rid = "00000202" if is_b else "00000101"
        tag = "Beta" if is_b else "Alpha"
        emp_email = "alex.jones@atlas.com" if is_b else "alex.smith@atlas.com"
        cust_email = "alex.beta@client.com" if is_b else "alex.alpha@client.com"
        lname = "Jones" if is_b else "Smith"

        if app_name == "email":
            return _StrictSchemaDict({
                "_wb_schema_app": "email",
                "email_id": rid,
                "inbox/outbox": "inbox",
                "sender/recipient": emp_email,
                "subject": f"Alex Project Update {tag}",
                "sent_datetime": "2023-11-28 14:00:00",
                "body": f"Details from Alex {lname} ({tag}).",
            }, "email", self.schema_errors)
        if app_name == "calendar":
            return _StrictSchemaDict({
                "_wb_schema_app": "calendar",
                "event_id": rid,
                "event_name": f"Alex Sync {tag}",
                "participant_email": emp_email,
                "event_start": "2023-12-01 10:00:00",
                "duration": "60",
            }, "calendar", self.schema_errors)
        if app_name == "project_management":
            return _StrictSchemaDict({
                "_wb_schema_app": "project_management",
                "task_id": rid,
                "task_name": f"Alex Task {tag}",
                "assigned_to_email": emp_email,
                "list_name": "In Progress",
                "due_date": "2023-12-05",
                "board": "Back end",
            }, "project_management", self.schema_errors)
        if app_name == "customer_relationship_manager":
            return _StrictSchemaDict({
                "_wb_schema_app": "customer_relationship_manager",
                "customer_id": rid,
                "assigned_to_email": emp_email,
                "customer_name": f"Alex {lname}",
                "customer_email": cust_email,
                "customer_phone": "555-0202" if is_b else "555-0101",
                "last_contact_date": "2023-11-10",
                "product_interest": "Software",
                "status": "Qualified",
                "follow_up_by": "2023-12-05",
                "notes": f"Customer note {tag}",
            }, "customer_relationship_manager", self.schema_errors)
        return _StrictSchemaDict({
            "_wb_schema_app": "analytics",
            "date_of_visit": "2023-11-28",
            "visitor_id": rid[-3:],
            "page_views": "5",
            "session_duration_seconds": "30.0",
            "traffic_source": "direct",
            "user_engaged": True,
        }, "analytics", self.schema_errors)

    def _handle_call(
        self,
        app_name: str,
        api_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        if app_name == "wb_schema_validator" and api_name == "report_field_error":
            rec_app = str(args[0]) if len(args) >= 1 else str(kwargs.get("app_name", ""))
            bad_key = str(args[1]) if len(args) >= 2 else str(kwargs.get("key", ""))
            valid_keys = list(args[2]) if len(args) >= 3 else list(kwargs.get("valid_keys") or [])
            self.schema_errors.append(
                f"Hallucinated dict field '{bad_key}' on `{rec_app}` record (valid keys: {sorted(valid_keys)})."
            )
            return None
        self.calls.append((app_name, api_name, dict(kwargs)))
        app_spec = self.schemas.get(app_name)
        if app_spec is None:
            self.schema_errors.append(f"Unknown WorkBench app 'apis.{app_name}'.")
            return []
        if api_name not in app_spec:
            self.schema_errors.append(
                f"Unknown WorkBench endpoint 'apis.{app_name}.{api_name}' (valid: {sorted(app_spec.keys())})."
            )
            return []

        spec = app_spec[api_name]
        param_names = [p["name"] for p in spec["parameters"]]
        if len(args) > len(param_names):
            self.schema_errors.append(
                f"Too many positional args ({len(args)} > {len(param_names)}) for 'apis.{app_name}.{api_name}'."
            )
        allowed = set(param_names)
        for k in kwargs:
            if k not in allowed:
                self.schema_errors.append(
                    f"Invalid kwarg '{k}' for 'apis.{app_name}.{api_name}' (valid: {param_names})."
                )

        full_name = f"{app_name}.{api_name}"
        if full_name in SIDE_EFFECT_TOOL_NAMES:
            self.mutations_called.append((app_name, api_name, dict(kwargs)))
            return "00000101" if api_name.startswith(("create_", "add_")) else "Action completed successfully."

        # Realistic heterogeneous string return on empty regime (mirrors WorkBench's exact string error messages!)
        if self.mode == "empty":
            if full_name == "company_directory.find_email_address":
                return "No employee found with that name."
            if api_name.startswith("get_") and api_name.endswith("_by_id"):
                return "Record not found."
            if full_name in ("analytics.total_visits_count", "analytics.engaged_users_count", "analytics.traffic_source_count", "analytics.get_average_session_duration"):
                return {}
            return []

        if full_name == "company_directory.find_email_address":
            if self.mode == "single":
                return ["alex.smith@atlas.com"]
            return ["alex.smith@atlas.com", "alex.jones@atlas.com"]

        if full_name in (
            "analytics.total_visits_count",
            "analytics.engaged_users_count",
            "analytics.traffic_source_count",
            "analytics.get_average_session_duration",
        ):
            return {"2023-11-28": 20.0, "2023-11-29": 20.0}

        if api_name.startswith("get_") and api_name.endswith("_by_id"):
            if app_name == "analytics":
                return [self._make_item(app_name, "A")]
            req_id = str(kwargs.get("email_id") or kwargs.get("event_id") or kwargs.get("task_id") or (args[0] if args else "101"))
            var = "B" if "202" in req_id else "A"
            field = kwargs.get("field") or (args[1] if len(args) > 1 else None)
            rec = self._make_item(app_name, var)
            if field and field in rec:
                return {str(field): rec[str(field)]}
            return "Field not found."

        if self.mode == "saturated_multileaf":
            return self._handle_saturated_multileaf(app_name, api_name, args, kwargs)

        item_a = self._make_item(app_name, "A")
        if self.mode == "single":
            return [item_a]
        item_b = self._make_item(app_name, "B")
        return [item_a, item_b]

    def _handle_saturated_multileaf(
        self,
        app_name: str,
        api_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        bound_kw = dict(kwargs)
        spec_params = [p["name"] for p in self.schemas[app_name][api_name]["parameters"]]
        for idx, val in enumerate(args):
            if idx < len(spec_params) and spec_params[idx] not in bound_kw:
                bound_kw[spec_params[idx]] = val

        pool: list[dict[str, Any]] = []
        statuses = ["Qualified", "Won", "Lost", "Lead", "Proposal", "Qualified", "Won", "Lead"]
        interests = ["Software", "Hardware", "Services", "Consulting", "Training", "Software", "Hardware", "Services"]
        lists = ["Backlog", "In Progress", "In Review", "Completed", "Backlog", "In Progress", "In Review", "Completed"]
        boards = ["Back end", "Front end", "Design", "Back end", "Front end", "Design", "Back end", "Front end"]
        for i in range(8):
            rid = f"0000030{i}"
            day = 10 + i * 2
            emp = "alex.smith@atlas.com" if i % 2 == 0 else "alex.jones@atlas.com"
            lname = "Smith" if i % 2 == 0 else "Jones"
            if app_name == "email":
                pool.append(_StrictSchemaDict({
                    "_wb_schema_app": "email",
                    "email_id": rid,
                    "inbox/outbox": "inbox",
                    "sender/recipient": emp,
                    "subject": f"Alex Update {i}",
                    "sent_datetime": f"2023-11-{day:02d} 1{i % 8}:00:00",
                    "body": f"Message {i} from Alex {lname}.",
                }, "email", self.schema_errors))
            elif app_name == "calendar":
                pool.append(_StrictSchemaDict({
                    "_wb_schema_app": "calendar",
                    "event_id": rid,
                    "event_name": f"Alex Sync {i}",
                    "participant_email": emp,
                    "event_start": f"2023-12-0{(i % 4) + 1} {9 + i}:00:00",
                    "duration": "30",
                }, "calendar", self.schema_errors))
            elif app_name == "customer_relationship_manager":
                pool.append(_StrictSchemaDict({
                    "_wb_schema_app": "customer_relationship_manager",
                    "customer_id": rid,
                    "assigned_to_email": emp,
                    "customer_name": f"Alex Client {i}",
                    "customer_email": f"alex.c{i}@client.com",
                    "customer_phone": f"555-030{i}",
                    "last_contact_date": f"2023-11-{day:02d}",
                    "product_interest": interests[i],
                    "status": statuses[i],
                    "follow_up_by": f"2023-12-0{(i % 8) + 1}",
                    "notes": f"Note {i}",
                }, "customer_relationship_manager", self.schema_errors))
            elif app_name == "project_management":
                pool.append(_StrictSchemaDict({
                    "_wb_schema_app": "project_management",
                    "task_id": rid,
                    "task_name": f"Alex Task {i}",
                    "assigned_to_email": emp,
                    "list_name": lists[i],
                    "due_date": f"2023-12-0{(i % 8) + 1}",
                    "board": boards[i],
                }, "project_management", self.schema_errors))
            else:
                pool.append(self._make_item(app_name, "A" if i % 2 == 0 else "B"))

        if app_name == "email" and api_name == "search_emails":
            q_words = str(bound_kw.get("query") or "").lower().split()
            dmin = str(bound_kw.get("date_min") or "")[:10]
            dmax = str(bound_kw.get("date_max") or "")[:10]
            matched = [
                r for r in pool
                if all(w in f"{r['subject']} {r['body']} {r['sender/recipient']}".lower() for w in q_words)
                and (not dmin or r["sent_datetime"][:10] >= dmin)
                and (not dmax or r["sent_datetime"][:10] <= dmax)
            ]
            matched.sort(key=lambda r: r["sent_datetime"], reverse=True)
            return matched[:5]

        if app_name == "calendar" and api_name == "search_events":
            q = str(bound_kw.get("query") or "").lower()
            tmin = str(bound_kw.get("time_min") or "")
            tmax = str(bound_kw.get("time_max") or "")
            matched = [
                r for r in pool
                if (not q or q in r["event_name"].lower() or q in r["participant_email"].lower())
                and (not tmin or r["event_start"] >= tmin)
                and (not tmax or r["event_start"] <= tmax)
            ]
            return matched[:5]

        if app_name == "customer_relationship_manager" and api_name == "search_customers":
            if not any(v for v in bound_kw.values() if v is not None and str(v) != ""):
                return "No search parameters provided."  # type: ignore[return-value]
            matched = pool
            for str_k in ("customer_name", "customer_email", "product_interest", "status", "assigned_to_email"):
                if bound_kw.get(str_k):
                    needle = str(bound_kw[str_k]).lower()
                    matched = [r for r in matched if needle in str(r[str_k]).lower()]
            if bound_kw.get("last_contact_date_min"):
                matched = [r for r in matched if r["last_contact_date"] >= str(bound_kw["last_contact_date_min"])[:10]]
            if bound_kw.get("last_contact_date_max"):
                matched = [r for r in matched if r["last_contact_date"] <= str(bound_kw["last_contact_date_max"])[:10]]
            if bound_kw.get("follow_up_by_min"):
                matched = [r for r in matched if r["follow_up_by"] >= str(bound_kw["follow_up_by_min"])[:10]]
            if bound_kw.get("follow_up_by_max"):
                matched = [r for r in matched if r["follow_up_by"] <= str(bound_kw["follow_up_by_max"])[:10]]
            return matched[:5]

        if app_name == "project_management" and api_name == "search_tasks":
            if not any(v for v in bound_kw.values() if v is not None and str(v) != ""):
                return "No search parameters provided."  # type: ignore[return-value]
            matched = pool
            for str_k in ("task_name", "assigned_to_email", "list_name", "due_date", "board"):
                if bound_kw.get(str_k):
                    matched = [r for r in matched if str(bound_kw[str_k]) in str(r[str_k])]
            return matched[:200]

        return pool[:5]


def _find_wb_static_ast_issues(
    fn_node: ast.FunctionDef,
    check_yield: bool,
    check_write_stage: bool,
) -> tuple[list[str], bool, list[str]]:
    issues: list[str] = []
    mutating_found: list[str] = []
    calls_hs_paginate = False
    calls_hs_yield = False
    truncated_direct: list[str] = []

    length_guarded: set[str] = set()
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Compare):
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == "len"
                    and sub.args
                    and isinstance(sub.args[0], ast.Name)
                ):
                    consts = [
                        c.value for c in ast.walk(node)
                        if isinstance(c, ast.Constant) and isinstance(c.value, int)
                    ]
                    if 1 in consts:
                        length_guarded.add(sub.args[0].id)

    # First pass to detect hs_paginate / hs_yield presence
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "hs_paginate":
                calls_hs_paginate = True
            elif node.func.id == "hs_yield":
                calls_hs_yield = True

    for node in ast.walk(fn_node):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            app_name = ""
            if (
                isinstance(node.func.value, ast.Attribute)
                and isinstance(node.func.value.value, ast.Name)
                and node.func.value.value.id == "apis"
            ):
                app_name = APP_ALIASES.get(node.func.value.attr, node.func.value.attr)

            full = f"{app_name}.{attr}" if app_name else attr
            if full in SIDE_EFFECT_TOOL_NAMES:
                mutating_found.append(full)
            if full in TRUNCATED_5_TOOLS and not calls_hs_paginate:
                truncated_direct.append(f"apis.{full}")

        if isinstance(node, ast.Subscript) and check_yield:
            sl = node.slice
            if isinstance(sl, ast.Constant) and sl.value == 0:
                target = node.value
                if isinstance(target, ast.Call):
                    if not (
                        isinstance(target.func, ast.Attribute)
                        and target.func.attr in ("split", "splitlines", "rsplit", "groups")
                    ):
                        issues.append(
                            f"Blind [0] indexing directly on call '{ast.unparse(target)}' without isinstance/len==1 or hs_yield check."
                        )
                elif isinstance(target, ast.Name):
                    vname = target.id
                    if vname not in length_guarded and not calls_hs_yield:
                        issues.append(
                            f"Blind [0] indexing on '{vname}' without `len({vname}) == 1` or `hs_yield` ambiguity check."
                        )

    if truncated_direct:
        issues.append(
            f"5-item search truncation risk on {sorted(set(truncated_direct))}: wrap in `hs_paginate(apis.<app>.<search_tool>, ...)` so results beyond 5 are not silently dropped."
        )

    eff_mut = bool(mutating_found)
    if eff_mut and check_write_stage:
        all_args = (
            [a.arg for a in fn_node.args.posonlyargs]
            + [a.arg for a in fn_node.args.args]
            + [a.arg for a in fn_node.args.kwonlyargs]
        )
        if not any(p in all_args for p in ("confirm", "confirmed", "confirmed_id", "confirmed_ids")):
            issues.append(
                f"Skill calls mutating tool(s) {sorted(set(mutating_found))}: compiled HybridSkill helpers should be pure read/lookup/slot/analytics helpers (leave writes to open-world `hs_stage_write`), or include `confirm: bool = False` + `hs_yield`."
            )
    return issues, eff_mut, sorted(set(mutating_found))


def _build_wb_synth_kwargs(fn_node: ast.FunctionDef) -> dict[str, Any]:
    pos_args = list(fn_node.args.posonlyargs) + list(fn_node.args.args)
    defaults = list(fn_node.args.defaults)
    num_non_def = len(pos_args) - len(defaults)
    synth: dict[str, Any] = {}
    for idx, arg in enumerate(pos_args):
        name = arg.arg
        if idx == 0 or name == "apis":
            continue
        if name in ("confirm", "confirmed"):
            synth[name] = False
            continue
        if name in ("confirmed_id", "confirmed_ids"):
            synth[name] = None
            continue
        if idx >= num_non_def:
            continue
        nl = name.lower()
        if "date" in nl or "time_min" in nl or "time_max" in nl:
            synth[name] = "2023-12-01"
        elif "duration" in nl or "minutes" in nl:
            synth[name] = 30
        elif "email" in nl:
            synth[name] = "alex"
        elif "id" in nl:
            synth[name] = "00000101"
        else:
            synth[name] = "Alex"
    return synth


def _build_wb_active_branch_kwargs(fn_node: ast.FunctionDef, base_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Populate optional person/query/customer/date parameters so conditional branches execute under fuzzing."""
    active = dict(base_kwargs)
    all_args = (
        list(fn_node.args.posonlyargs)
        + list(fn_node.args.args)
        + list(fn_node.args.kwonlyargs)
    )
    for arg in all_args:
        name = arg.arg
        if name == "apis" or name in active:
            continue
        nl = name.lower()
        if nl in ("person", "person_name", "name", "employee_name", "assigned_to_name", "sender_name"):
            active[name] = "Alex Smith"
        elif nl in ("customer_name", "client_name"):
            active[name] = "Alex"
        elif nl == "query":
            active[name] = "Alex"
        elif nl in ("date",):
            active[name] = "2023-12-01"
        elif nl in ("date_min", "last_contact_date_min"):
            active[name] = "2023-11-01"
        elif nl in ("date_max", "last_contact_date_max"):
            active[name] = "2023-11-29"
        elif nl == "time_min":
            active[name] = "2023-12-01 00:00:00"
        elif nl == "time_max":
            active[name] = "2023-12-01 23:59:59"
    return active


def _wb_violates_tie_fairness(ret: Any) -> bool:
    if ret is None:
        return False
    # Also catch single-character string slice bug (`"No employee..."[0] -> "N"`)
    if isinstance(ret, str) and len(ret) == 1:
        return True
    try:
        ser = json.dumps(ret, default=str)
    except Exception:
        ser = repr(ret)
    markers_a = ("00000101", "Alpha", "alex.smith@atlas.com", "alex.alpha@client.com", "Smith", "555-0101")
    markers_b = ("00000202", "Beta", "alex.jones@atlas.com", "alex.beta@client.com", "Jones", "555-0202")
    has_a = any(m in ser for m in markers_a)
    has_b = any(m in ser for m in markers_b)
    return bool(has_a and not has_b)


_WB_FUZZER_CHILD_SCHEMA_SHIM: str = '''
_wb_raw_apis = apis


class _ChildStrictSchemaDict(dict):
    def __init__(self, data, app_name: str):
        clean = {k: v for k, v in data.items() if k != "_wb_schema_app"}
        super().__init__(clean)
        self._app_name = app_name
        self._valid_keys = set(clean.keys()) | {"_source_api"}

    def _check_key(self, key):
        if isinstance(key, str) and key not in self._valid_keys:
            _wb_raw_apis.wb_schema_validator.report_field_error(
                self._app_name,
                key,
                sorted(self._valid_keys - {"_source_api"}),
            )

    def __getitem__(self, key):
        self._check_key(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._check_key(key)
        return super().get(key, default)


def _wb_wrap_schema_records(val):
    if isinstance(val, dict):
        if "_wb_schema_app" in val:
            app_tag = str(val["_wb_schema_app"])
            return _ChildStrictSchemaDict(val, app_tag)
        return {k: _wb_wrap_schema_records(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_wb_wrap_schema_records(x) for x in val]
    return val


class _WBChildAppShim:
    def __init__(self, raw_app, app_name: str):
        self._raw_app = raw_app
        self._app_name = app_name

    def __getattr__(self, method_name: str):
        raw_fn = getattr(self._raw_app, method_name)

        def _wrapped(*args, **kwargs):
            return _wb_wrap_schema_records(raw_fn(*args, **kwargs))

        _wrapped.__name__ = method_name
        _wrapped.__qualname__ = f"{self._app_name}.{method_name}"
        return _wrapped


class _WBChildApisShim:
    def __init__(self, raw_root):
        self._raw_root = raw_root

    def __getattr__(self, app_name: str):
        return _WBChildAppShim(getattr(self._raw_root, app_name), app_name)


apis = _WBChildApisShim(_wb_raw_apis)
'''.strip()


class _IsolatedFuzzerRuntimeError(RuntimeError):
    def __init__(self, exc_type: str, exc_msg: str) -> None:
        super().__init__(exc_msg)
        self.orig_type = exc_type


def _build_wb_v2_combinatorial_kwargs(fn_node: ast.FunctionDef, base_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Synthesize non-None values for ALL optional parameters (`v2_clean=True`) so conditional branches execute."""
    combo = dict(base_kwargs)
    pos_args = list(fn_node.args.posonlyargs) + list(fn_node.args.args)
    pos_defaults: dict[str, ast.AST] = {}
    if fn_node.args.defaults:
        offset = len(pos_args) - len(fn_node.args.defaults)
        for idx, d_node in enumerate(fn_node.args.defaults):
            pos_defaults[pos_args[offset + idx].arg] = d_node
    kw_defaults: dict[str, ast.AST] = {}
    for k_arg, d_node in zip(fn_node.args.kwonlyargs, fn_node.args.kw_defaults):
        if d_node is not None:
            kw_defaults[k_arg.arg] = d_node

    all_args = pos_args + list(fn_node.args.kwonlyargs)
    for arg in all_args:
        name = arg.arg
        if name == "apis" or name in ("confirm", "confirmed", "confirmed_id", "confirmed_ids"):
            continue
        if name in combo and combo[name] is not None:
            continue
        nl = name.lower()
        ann_s = ast.unparse(arg.annotation).lower() if arg.annotation is not None else ""
        def_node = pos_defaults.get(name) or kw_defaults.get(name)
        def_val = def_node.value if isinstance(def_node, ast.Constant) else None

        if isinstance(def_val, bool) or "bool" in ann_s or nl.startswith(("include_", "only_", "is_", "has_", "with_", "enrich")):
            combo[name] = (not def_val) if isinstance(def_val, bool) else True
        elif isinstance(def_val, int) or ("int" in ann_s and "str" not in ann_s):
            combo[name] = 30 if ("duration" in nl or "minute" in nl) else 5
        elif isinstance(def_val, float) or ("float" in ann_s and "str" not in ann_s):
            combo[name] = 10.0
        elif "status" in nl:
            combo[name] = "Qualified"
        elif "interest" in nl:
            combo[name] = "Software"
        elif "list" in nl and "name" in nl:
            combo[name] = "In Progress"
        elif "board" in nl:
            combo[name] = "Back end"
        elif "source" in nl:
            combo[name] = "direct"
        elif nl in ("time_min", "start_time"):
            combo[name] = "2023-12-01 00:00:00"
        elif nl in ("time_max", "end_time"):
            combo[name] = "2023-12-05 23:59:59"
        elif "date_min" in nl or nl.endswith("_min"):
            combo[name] = "2023-11-01"
        elif "date_max" in nl or nl.endswith("_max"):
            combo[name] = "2023-12-10"
        elif "date" in nl:
            combo[name] = "2023-12-01"
        elif "email" in nl:
            combo[name] = "alex.smith@atlas.com"
        elif nl in ("person", "person_name", "name", "employee_name", "assigned_to_name", "sender_name"):
            combo[name] = "Alex Smith"
        elif "id" in nl:
            combo[name] = "00000101"
        else:
            combo[name] = "Alex"
    return combo


def _find_duplicate_record_ids_in_return(val: Any) -> list[str]:
    dups: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, list):
            seen_ids: set[str] = set()
            for el in node:
                if isinstance(el, dict):
                    for k in ("email_id", "event_id", "customer_id", "task_id", "id"):
                        if k in el and el[k] is not None:
                            tag = f"{k}={el[k]}"
                            if tag in seen_ids and tag not in dups:
                                dups.append(tag)
                            seen_ids.add(tag)
                            break
                _walk(el)
        elif isinstance(node, dict):
            for v in node.values():
                _walk(v)

    _walk(val)
    return dups


def fuzz_validate_wb_skill(
    skill_code: str,
    func_name: str,
    *,
    strict_schema: bool = True,
    check_yield: bool = True,
    check_write_stage: bool = True,
    v2_clean: bool = False,
) -> dict[str, Any]:
    """Validate a WorkBench HybridSkill function via static AST checks + isolated subprocess counterfactuals."""
    issues: list[str] = []
    stats: dict[str, Any] = {
        "func_name": func_name,
        "effective_mutating": False,
        "mutating_apis": [],
        "empty_passed": False,
        "tie_passed": False,
        "multileaf_passed": not v2_clean,
        "write_safety_passed": True,
        "tie_yielded": False,
    }
    clean_code = _strip_future_imports(skill_code or "")
    if not clean_code:
        return {"passed": False, "issues": ["Empty skill_code."], "stats": stats}

    try:
        tree = ast.parse(clean_code)
    except SyntaxError as exc:
        return {"passed": False, "issues": [f"SyntaxError at line {exc.lineno}: {exc.msg}"], "stats": stats}

    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    target_fn = next((n for n in fn_nodes if n.name == func_name), None)
    if target_fn is None:
        return {"passed": False, "issues": [f"Function '{func_name}' not found."], "stats": stats}

    doc = ast.get_docstring(target_fn)
    if not doc or not doc.strip():
        issues.append(f"Function '{func_name}' is missing a docstring.")

    pos_args = list(target_fn.args.posonlyargs) + list(target_fn.args.args)
    if not pos_args or pos_args[0].arg != "apis":
        issues.append(f"Function '{func_name}' must accept `apis` as its first parameter.")
        return {"passed": False, "issues": issues, "stats": stats}

    schemas = load_workbench_api_schemas()
    ast_issues, eff_mut, mut_apis = _find_wb_static_ast_issues(
        target_fn,
        check_yield=check_yield,
        check_write_stage=check_write_stage,
    )
    if v2_clean and eff_mut:
        issues.append(
            f"Skill calls mutating endpoint(s) {mut_apis}: Clean V2 compiled skills must be strictly non-mutating read helpers."
        )
    issues.extend(ast_issues)
    stats["effective_mutating"] = eff_mut
    stats["mutating_apis"] = mut_apis

    synth_kwargs = _build_wb_synth_kwargs(target_fn)
    active_kwargs = (
        _build_wb_v2_combinatorial_kwargs(target_fn, synth_kwargs)
        if v2_clean
        else _build_wb_active_branch_kwargs(target_fn, synth_kwargs)
    )
    base_prelude = WB_RUNTIME_PRELUDE_V2_CLEAN_CODE if v2_clean else WB_RUNTIME_PRELUDE_CODE
    verifier_prelude = base_prelude + "\n\n" + _WB_FUZZER_CHILD_SCHEMA_SHIM
    api_docs_helper = _WBApiDocsNamespace()

    def _run_mode(mode: str, call_kw: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any], _WBMockApis, str, tuple[str, str] | None]:
        mock_apis = _WBMockApis(mode=mode, schemas=schemas)
        eff_kw = synth_kwargs if call_kw is None else call_kw

        def _mock_dispatch(kind: str, app: str, method: str, args: list[Any], kwargs: dict[str, Any]) -> tuple[Any, str]:
            if kind == "meta":
                return [], ""
            if str(app).startswith("_") or str(method).startswith("_"):
                raise PermissionError(f"Private attribute access '{app}.{method}' is blocked.")
            canon = APP_ALIASES.get(str(app), str(app))
            if canon == "supervisor":
                sup = mock_apis._supervisor_mock()
                if method == "show_profile":
                    return sup.show_profile(), ""
                if method == "show_active_task":
                    return sup.show_active_task(), ""
                raise PermissionError(f"Unsupported supervisor mock method '{method}'.")
            if canon == "api_docs":
                if method == "show_app_descriptions":
                    return api_docs_helper.show_app_descriptions(), ""
                if method == "show_api_descriptions":
                    a_arg = args[0] if args else kwargs.get("app_name", "")
                    return api_docs_helper.show_api_descriptions(str(a_arg)), ""
                if method == "show_api_doc":
                    a_arg = args[0] if len(args) >= 1 else kwargs.get("app_name", "")
                    m_arg = args[1] if len(args) >= 2 else kwargs.get("api_name", "")
                    return api_docs_helper.show_api_doc(str(a_arg), str(m_arg)), ""
                raise PermissionError(f"Unsupported api_docs method '{method}'.")
            return mock_apis._handle_call(canon, str(method), tuple(args), kwargs), ""

        fuzzer_allow = {
            a: {"*"}
            for a in list(WORKBENCH_USER_APPS) + ["crm", "directory", "pm", "api_docs", "supervisor"]
        }
        fuzzer_allow["wb_schema_validator"] = {"report_field_error"}
        iso_res = run_one_shot_isolated_skill(
            apis_spec={"dynamic_all": True},
            tool_dispatcher=_mock_dispatch,
            prelude_code=verifier_prelude,
            skill_code=clean_code,
            func_name=func_name,
            call_args=[],
            call_kwargs=copy.deepcopy(eff_kw),
            pass_apis_first=True,
            timeout_s=8.0,
            allowed_tools=fuzzer_allow,
        )
        stats["last_child_pid"] = iso_res.child_pid
        stats["last_child_uid"] = iso_res.child_uid
        stats["last_chrooted"] = iso_res.chrooted
        if iso_res.exc_type is not None:
            return None, iso_res.hs_state, mock_apis, iso_res.output, (iso_res.exc_type, iso_res.exc_msg or "")
        return iso_res.return_value, iso_res.hs_state, mock_apis, iso_res.output, None

    # Regime 1: Empty / Status-String Counterfactual (default + active optional branches)
    ret_empty, _, mock_empty, _, exc_empty = _run_mode("empty", synth_kwargs)
    if exc_empty is not None:
        issues.append(f"Empty/error-string counterfactual crashed with {exc_empty[0]}: {exc_empty[1]}")
    elif isinstance(ret_empty, str) and len(ret_empty) == 1:
        issues.append(
            "Empty/error-string counterfactual returned a 1-char slice (likely indexed `[0]` on `'No employee found with that name.'` string!). Check `isinstance(res, list)` first."
        )
    else:
        stats["empty_passed"] = True

    if strict_schema and mock_empty.schema_errors:
        issues.extend(sorted(set(mock_empty.schema_errors)))

    if active_kwargs != synth_kwargs:
        ret_emp_act, _, mock_emp_act, _, exc_emp_act = _run_mode("empty", active_kwargs)
        if exc_emp_act is not None:
            stats["empty_passed"] = False
            issues.append(f"Empty counterfactual with active filters crashed with {exc_emp_act[0]}: {exc_emp_act[1]}")
        elif isinstance(ret_emp_act, str) and len(ret_emp_act) == 1:
            stats["empty_passed"] = False
            issues.append("Empty counterfactual with active filters returned a 1-char string slice.")
        if strict_schema and mock_emp_act.schema_errors:
            issues.extend(sorted(set(mock_emp_act.schema_errors)))

    if eff_mut and check_write_stage and mock_empty.mutations_called:
        stats["write_safety_passed"] = False
        issues.append(f"Mutating API {mock_empty.mutations_called[0][:2]} executed during empty counterfactual.")

    # Regime 2: Multi-Match / Tie Counterfactual ([itemA, itemB], default + active optional branches)
    ret_tie, ns_tie, mock_tie, out_tie, exc_tie = _run_mode("tie", synth_kwargs)
    if strict_schema and mock_tie.schema_errors:
        issues.extend(sorted(set(mock_tie.schema_errors)))

    if exc_tie is not None:
        issues.append(f"Tied multi-match counterfactual crashed with {exc_tie[0]}: {exc_tie[1]}")
    else:
        yielded = bool(
            ns_tie.get("_hs_checkpoints")
            or "[HYBRID_YIELD]" in out_tie
            or (isinstance(ret_tie, dict) and ret_tie.get("status") == "YIELDED")
        )
        stats["tie_yielded"] = yielded
        if ret_tie is None and mock_tie.calls and not yielded:
            issues.append("Non-empty mock execution returned None on 2-item data (ensure explicit `return`).")
        elif check_yield and not yielded and _wb_violates_tie_fairness(ret_tie):
            issues.append(
                "Multi-match tie violation: silently picked itemA (00000101/Smith) and dropped tied itemB (00000202/Jones) instead of calling `hs_yield(...)` or returning all matches."
            )
        else:
            stats["tie_passed"] = True

    if active_kwargs != synth_kwargs:
        ret_tie_act, ns_tie_act, mock_tie_act, out_tie_act, exc_tie_act = _run_mode("tie", active_kwargs)
        if strict_schema and mock_tie_act.schema_errors:
            issues.extend(sorted(set(mock_tie_act.schema_errors)))
        if exc_tie_act is not None:
            stats["tie_passed"] = False
            issues.append(f"Tied counterfactual with active filters crashed with {exc_tie_act[0]}: {exc_tie_act[1]}")
        else:
            yielded_act = bool(
                ns_tie_act.get("_hs_checkpoints")
                or "[HYBRID_YIELD]" in out_tie_act
                or (isinstance(ret_tie_act, dict) and ret_tie_act.get("status") == "YIELDED")
            )
            if check_yield and not yielded_act and _wb_violates_tie_fairness(ret_tie_act):
                stats["tie_passed"] = False
                issues.append(
                    "Multi-match tie violation under active person/query filter: silently picked itemA and dropped itemB without `hs_yield(...)`."
                )

    if eff_mut and check_write_stage and mock_tie.mutations_called:
        stats["write_safety_passed"] = False
        issues.append(f"Unconfirmed mutating call {mock_tie.mutations_called[0][:2]} executed on tied candidates.")

    # Regime 3: Single-Match Unconfirmed Write Safety
    if eff_mut and check_write_stage:
        ret_single, ns_single, mock_single, out_single, exc_single = _run_mode("single")
        if exc_single is not None or mock_single.mutations_called:
            stats["write_safety_passed"] = False
            issues.append("Unconfirmed write violation in single-match regime.")
        elif check_yield:
            yielded_s = bool(
                ns_single.get("_hs_checkpoints")
                or "[HYBRID_YIELD]" in out_single
                or (isinstance(ret_single, dict) and ret_single.get("status") == "YIELDED")
            )
            if not yielded_s:
                stats["write_safety_passed"] = False
                issues.append("Mutating skill did not call `hs_yield(...)` preview when unconfirmed.")

    # Regime 4 (`v2_clean=True`): Saturated Multi-Leaf Cap Stream & Deduplication Property Check
    if v2_clean:
        ret_sat, _, mock_sat, _, exc_sat = _run_mode("saturated_multileaf", synth_kwargs)
        if strict_schema and mock_sat.schema_errors:
            issues.extend(sorted(set(mock_sat.schema_errors)))
        if exc_sat is not None:
            issues.append(f"Saturated multi-leaf cap counterfactual crashed with {exc_sat[0]}: {exc_sat[1]}")
        elif mock_sat.mutations_called:
            issues.append(f"Mutating call {mock_sat.mutations_called[0][:2]} executed during saturated multi-leaf test.")
        else:
            capped5_calls = [
                c for c in mock_sat.calls
                if f"{c[0]}.{c[1]}" in TRUNCATED_5_TOOLS
            ]
            dups = _find_duplicate_record_ids_in_return(ret_sat)
            if dups:
                issues.append(
                    f"Saturated multi-leaf deduplication failure: duplicate record IDs returned ({dups[:3]})."
                )
            elif len(capped5_calls) == 1:
                only_kw = capped5_calls[0][2]
                # If a single raw call was made without single-day restriction, 8-item pool truncated at 5!
                narrow_day = (
                    (only_kw.get("date_min") and only_kw.get("date_min") == only_kw.get("date_max"))
                    or (only_kw.get("last_contact_date_min") and only_kw.get("last_contact_date_min") == only_kw.get("last_contact_date_max"))
                )
                if not narrow_day:
                    issues.append(
                        f"Saturated multi-leaf truncation: `{capped5_calls[0][0]}.{capped5_calls[0][1]}` hit its 5-item cap in 1 raw call without multi-leaf `hs_paginate` traversal."
                    )
                else:
                    stats["multileaf_passed"] = True
            else:
                stats["multileaf_passed"] = True

    dedup = list(dict.fromkeys(issues))
    return {"passed": len(dedup) == 0, "issues": dedup, "stats": stats}


def _cluster_wb_train_trajectories(
    train_results: list[dict[str, Any]],
    max_skills: int,
    *,
    v2_clean: bool = False,
) -> list[dict[str, Any]]:
    summaries = [_extract_wb_trajectory_summary(r) for r in (train_results or [])]
    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cross_app: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for s in summaries:
        apps = s["apps"]
        for a in apps[:2]:
            if a in WORKBENCH_USER_APPS:
                by_app[a].append(s)
        if len(apps) >= 2:
            pair = tuple(sorted(apps[:2]))
            cross_app[(pair[0], pair[1])].append(s)

    clusters: list[dict[str, Any]] = []
    sorted_apps = sorted(
        by_app.keys(),
        key=lambda a: (len(by_app[a]), sum(1 for x in by_app[a] if x["success"])),
        reverse=True,
    )
    for app in sorted_apps:
        items = by_app[app]
        api_cnt = Counter(ap for it in items for ap in it["apis"])
        clusters.append({
            "apps": [app],
            "items": items,
            "top_apis": [ap for ap, _ in api_cnt.most_common(12)],
            "variant": "primary_domain",
        })

    if not v2_clean and "calendar" in by_app:
        cal_items = by_app["calendar"]
        cal_apis = Counter(ap for it in cal_items for ap in it["apis"])
        clusters.append({
            "apps": ["calendar"],
            "items": cal_items,
            "top_apis": [ap for ap, _ in cal_apis.most_common(12)],
            "variant": "secondary_specialist",
        })

    sorted_pairs = sorted(cross_app.keys(), key=lambda p: len(cross_app[p]), reverse=True)
    for p in sorted_pairs:
        items = cross_app[p]
        api_cnt = Counter(ap for it in items for ap in it["apis"])
        clusters.append({
            "apps": list(p),
            "items": items,
            "top_apis": [ap for ap, _ in api_cnt.most_common(12)],
            "variant": "cross_domain",
        })

    for app in sorted_apps:
        if (v2_clean or app != "calendar") and len(by_app[app]) >= 3:
            items = by_app[app]
            api_cnt = Counter(ap for it in items for ap in it["apis"])
            clusters.append({
                "apps": [app],
                "items": items,
                "top_apis": [ap for ap, _ in api_cnt.most_common(12)],
                "variant": "secondary_specialist",
            })

    return clusters[: max(1, int(max_skills) + 4)]


_WB_RECORD_KEYS_DOC: dict[str, list[str]] = {
    "email": ["email_id", "inbox/outbox", "sender/recipient", "subject", "sent_datetime", "body"],
    "calendar": ["event_id", "event_name", "participant_email", "event_start", "duration"],
    "project_management": ["task_id", "task_name", "assigned_to_email", "list_name", "due_date", "board"],
    "customer_relationship_manager": [
        "customer_id", "assigned_to_email", "customer_name", "customer_email",
        "customer_phone", "last_contact_date", "product_interest", "status", "follow_up_by", "notes",
    ],
    "analytics": ["date_of_visit", "visitor_id", "page_views", "session_duration_seconds", "traffic_source", "user_engaged"],
}


def _introspect_wb_app_record_keys_and_companions(
    apps: list[str],
    schemas: dict[str, dict[str, dict[str, Any]]],
) -> tuple[list[str], dict[str, list[str]]]:
    """Programmatically extract documented return keys and read-only lookup companion namespaces from `schemas`."""
    companion_apps: list[str] = []
    for cand_app, app_spec in sorted(schemas.items()):
        if cand_app in apps or not app_spec:
            continue
        if all(not sp.get("side_effect") for sp in app_spec.values()) and len(app_spec) <= 2:
            companion_apps.append(cand_app)
    target_apps = list(dict.fromkeys(list(apps) + companion_apps))

    extracted_keys: dict[str, list[str]] = {}
    for app in target_apps:
        keys_found: list[str] = []
        for spec in (schemas.get(app) or {}).values():
            desc = str(spec.get("description") or "")
            m_avail = re.search(r"Available fields(?:\s+are)?\s*:\s*([^\n]+)", desc, re.I)
            if m_avail:
                for k in re.findall(r'"([a-zA-Z0-9_/]+)"', m_avail.group(1)):
                    if k not in keys_found:
                        keys_found.append(k)
            if "Examples" in desc:
                ex_tail = desc.split("Examples", 1)[1]
                for k in re.findall(r'"([a-zA-Z0-9_/]+)"\s*:', ex_tail):
                    if k not in keys_found:
                        keys_found.append(k)
        if keys_found:
            extracted_keys[app] = keys_found
    return target_apps, extracted_keys


def _format_wb_schema_reference(
    apps: list[str],
    schemas: dict[str, dict[str, dict[str, Any]]],
    *,
    v2_clean: bool = False,
) -> str:
    lines: list[str] = []
    if v2_clean:
        target_apps, doc_keys_map = _introspect_wb_app_record_keys_and_companions(apps, schemas)
    else:
        target_apps = list(dict.fromkeys(list(apps) + ["company_directory"]))
        doc_keys_map = _WB_RECORD_KEYS_DOC

    for app in target_apps:
        if app in doc_keys_map:
            lines.append(f"Documented record keys for `{app}`: {doc_keys_map[app]}")
        for api_name, spec in sorted((schemas.get(app) or {}).items()):
            p_strs = [
                f"{p['name']}:{p['type']}" + (f"={p['default']!r}" if not p["required"] else "")
                for p in spec["parameters"]
            ]
            cap_note = f" [MAX {spec['max_results_per_call']} RESULTS/CALL]" if spec["max_results_per_call"] else ""
            se_note = " [MUTATING WRITE]" if spec["side_effect"] else " [READ]"
            if v2_clean:
                # Include parameter enum/format lines from docstring so compiler & soft-note inducer see full schemas
                clean_lines = [ln.strip() for ln in spec["description"].split("Examples")[0].splitlines() if ln.strip()]
                doc_summary = " ".join(clean_lines)[:420]
            else:
                doc_summary = " ".join(ln.strip() for ln in spec["description"].splitlines() if ln.strip())[:240]
            lines.append(f"- apis.{app}.{api_name}({', '.join(p_strs)}){se_note}{cap_note}: {doc_summary}")
    return "\n".join(lines)


def _format_wb_train_examples(items: list[dict[str, Any]], max_examples: int = 4) -> str:
    ordered = sorted(items, key=lambda x: (not x["success"], len(x["code_blocks"]) == 0))
    out: list[str] = []
    for i, it in enumerate(ordered[:max_examples], start=1):
        status = "PASS" if it["success"] else "FAIL"
        code = "\n".join(it["code_blocks"][:3])[:800]
        errs = "; ".join(it["errors"][:2])[:300]
        block = f"Example {i} [{status}] Instruction: {it['instruction']}\nCode:\n{code}"
        if errs:
            block += f"\nObserved Errors/Warnings: {errs}"
        out.append(block)
    return "\n\n".join(out)


def _derive_schema_grounded_wb_notes(
    app: str,
    schemas: dict[str, dict[str, dict[str, Any]]],
) -> list[str]:
    """Deterministically derive parameter enum/format/cap invariants from `schemas[app]` when train support is sparse."""
    app_spec = schemas.get(app) or {}
    notes: list[str] = []
    for api_name, spec in sorted(app_spec.items()):
        desc = str(spec.get("description") or "")
        cap = spec.get("max_results_per_call")
        if cap:
            notes.append(
                f"`apis.{app}.{api_name}` returns at most {cap} records per call; wrap in `hs_paginate(apis.{app}.{api_name}, ...)`."
            )
        for m in re.finditer(
            r"^[ \t]*([a-zA-Z_][a-zA-Z0-9_]*)[ \t]*:[ \t]*([^\n]+)\n((?:[ \t]{2,}[^\n]+\n?)*)",
            desc,
            re.M,
        ):
            pname = m.group(1)
            pbody = (m.group(2) + " " + m.group(3)).strip()
            m_enum = re.search(
                r"(?:one of|choose from|valid values|available values(?:\s+are)?|available fields(?:\s+are)?|can be)\s*:?\s*([^\n]+)",
                pbody,
                re.I,
            )
            if m_enum:
                opts = re.findall(r"""['"]([^'"]+)['"]""", m_enum.group(1))
                if len(opts) >= 2:
                    notes.append(f"In `{app}.{api_name}`, `{pname}` must match exact casing from {opts}.")
            m_fmt = re.search(r'Format(?:\s+is)?\s*:?\s*"([^"]+)"', pbody, re.I)
            if m_fmt:
                notes.append(f"In `{app}.{api_name}`, pass `{pname}` in `{m_fmt.group(1)}` format.")
    if not notes:
        for api_name, spec in sorted(app_spec.items()):
            pnames = [p["name"] for p in spec.get("parameters") or []]
            notes.append(
                f"Call `apis.{app}.{api_name}({', '.join(pnames)})` and check `isinstance(res, (list, dict))` on its return value."
            )
    dedup: list[str] = []
    for n in notes:
        if n not in dedup:
            dedup.append(n)
    return dedup[:3]


def _validate_wb_soft_note_against_schema(
    note: str,
    app: str,
    schemas: dict[str, dict[str, dict[str, Any]]],
) -> bool:
    """Programmatically reject abstention advice, phantom auth pre-checks, or hallucinated tool/param names."""
    s = str(note or "").strip()
    if len(s) < 12 or len(s) > 200:
        return False
    low = s.lower()
    forbidden = (
        "ask for", "ask the user", "clarif", "destructive",
        "before deleting", "do not mutate", "do not delete", "confirm with the user",
    )
    if any(bad in low for bad in forbidden):
        return False

    all_known_methods: dict[str, set[str]] = {}
    all_param_names: set[str] = set()
    for ns_k, ns_spec in schemas.items():
        all_known_methods[ns_k] = set(ns_spec.keys())
        for sp in ns_spec.values():
            for p in sp.get("parameters") or []:
                all_param_names.add(str(p.get("name") or ""))

    if any(auth_tok in low for auth_tok in ("authenticate", "login(", "access_token", "bearer token")):
        if not any(p in all_param_names for p in ("access_token", "token", "password")):
            return False

    for ns_raw, fn_raw in re.findall(r"(?:apis\.)?([a-z_]+)\.([a-z_][a-z0-9_]*)", s):
        if ns_raw in ("hs_paginate", "skills", "supervisor", "api_docs"):
            continue
        canon_ns = APP_ALIASES.get(ns_raw, ns_raw)
        if canon_ns in all_known_methods and fn_raw not in all_known_methods[canon_ns]:
            return False

    app_methods = all_known_methods.get(app, set())
    for fn_call, arg_blob in re.findall(r"\b([a-z_][a-z0-9_]*)\(([^)]*)\)", s):
        if fn_call in app_methods:
            valid_params = {p["name"] for p in schemas[app][fn_call]["parameters"]}
            for kw_name in re.findall(r"\b([a-z_][a-z0-9_]*)\s*=", arg_blob):
                if kw_name not in valid_params:
                    return False
    return True


def _build_wb_v2_soft_notes_prompt(
    target_ns: str,
    schema_ref: str,
    pass_snips: list[dict[str, Any]],
    fail_snips: list[dict[str, Any]],
) -> str:
    """100% domain-agnostic contrastive soft-note synthesis prompt (`v2_clean=True`)."""
    trace_json = json.dumps({"passes": pass_snips, "failures": fail_snips}, ensure_ascii=False)[:4200]
    return (
        f"Contrast the observed training pass and fail trajectories against the public tool schemas for namespace `{target_ns}`.\n"
        "Induce a JSON array of up to 3 concise, actionable parameter-mapping or pre-condition invariants (<= 135 chars each) "
        f"strictly grounded in `{target_ns}`'s documented parameter schemas, enum values, result caps, and observed pass/fail differences.\n"
        "Rules:\n"
        "- Reference only documented tool names and parameter names shown in the schema section below.\n"
        "- Never emit refusal, user-clarification, or extra authentication steps absent from the documented parameters.\n\n"
        f"=== Documented `{target_ns}` Schemas ===\n{schema_ref}\n\n"
        f"=== Observed Training Passes & Failures ===\n{trace_json}\n\n"
        "Output ONLY a valid JSON array of up to 3 concise invariant strings:"
    )


def _induce_wb_soft_notes(
    train_results: list[dict[str, Any]],
    schemas: dict[str, dict[str, dict[str, Any]]],
    client: LLMClient,
    *,
    v2_clean: bool = False,
    prune_soft_notes: bool = True,
) -> dict[str, list[str]]:
    """Induce concise domain Soft Judgment & Disambiguation Invariants strictly from train rollouts + public API docs."""
    summaries = [_extract_wb_trajectory_summary(r) for r in (train_results or [])]
    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in summaries:
        for a in s["apps"]:
            if a in WORKBENCH_USER_APPS:
                by_app[a].append(s)

    soft_by_app: dict[str, list[str]] = {}
    for app, items in sorted(by_app.items()):
        n_total = len(items)
        n_pos = sum(1 for x in items if x["success"])

        if v2_clean and prune_soft_notes and (n_pos < 2 or n_total < 4):
            schema_notes = _derive_schema_grounded_wb_notes(app, schemas)
            if schema_notes:
                soft_by_app[app] = schema_notes
            continue

        schema_ref = _format_wb_schema_reference([app], schemas, v2_clean=v2_clean)[:2400]
        pass_snips = [
            {
                "instruction": x["instruction"],
                "trace_code": "\n".join(x["code_blocks"][-2:])[:360] if x["code_blocks"] else "",
            }
            for x in items if x["success"]
        ][:10]
        fail_snips = [
            {"instruction": x["instruction"], "last_code": x["code_blocks"][-1][:220] if x["code_blocks"] else "", "errors": x["errors"][:1]}
            for x in items if not x["success"]
        ][:5]

        if v2_clean:
            prompt = _build_wb_v2_soft_notes_prompt(app, schema_ref, pass_snips, fail_snips)
        else:
            prompt = (
                f"Inspect the public WorkBench API docs and all observed `train` pass/fail traces for `{app}`.\n"
                "Induce a JSON array of 3 concise, POSITIVE parameter & phrase-to-API mapping tips (<= 135 chars each) "
                f"strictly grounded in `{app}`'s docs and `train` traces — especially exact natural-language-to-enum mappings "
                "(e.g. 'actively working on' vs 'in review' vs 'haven\\'t started' in list_name, board casing, CRM status casing, "
                "plot_type mappings like 'distribution'->'histogram', and 'most popular traffic source'->compare all 4 sources via traffic_source_count), "
                "plus date/time conventions (2023-11-30 clock, 09:00-18:00 work hours).\n"
                "IMPORTANT: Do NOT output generic caution/refusal advice (never write 'Before destructive', 'Before deleting', 'do not mutate', or 'ask/clarify').\n\n"
                f"=== Public `{app}` API Docs ===\n{schema_ref}\n\n"
                f"=== Train Passes & Failures ===\n{json.dumps({'passes': pass_snips, 'failures': fail_snips}, ensure_ascii=False)[:4200]}\n\n"
                "Output ONLY a valid JSON array of 3 concise positive mapping strings:"
            )
        notes: list[str] = []
        try:
            resp = client.chat([{"role": "user", "content": prompt}], max_tokens=450)
            parsed = _parse_json_payload(resp.text)
            if isinstance(parsed, list):
                if v2_clean and prune_soft_notes:
                    notes = [
                        str(x).strip()
                        for x in parsed
                        if _validate_wb_soft_note_against_schema(str(x), app, schemas)
                    ][:3]
                else:
                    forbidden = (
                        "ask for", "ask the user", "clarif", "destructive",
                        "before deleting", "do not mutate", "do not delete",
                    )
                    notes = [
                        str(x).strip()
                        for x in parsed
                        if str(x).strip()
                        and not any(bad in str(x).lower() for bad in forbidden)
                    ][:3]
        except Exception:
            notes = []
        if v2_clean and prune_soft_notes and not notes:
            notes = _derive_schema_grounded_wb_notes(app, schemas)
        if notes:
            soft_by_app[app] = notes
    return soft_by_app


def _extract_wb_skill_meta(code: str) -> tuple[str, str, str] | None:
    try:
        tree = ast.parse(_strip_future_imports(code))
    except SyntaxError:
        return None
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fns:
        return None
    target = next((n for n in fns if n.name.startswith("skill_")), fns[0])
    doc = ast.get_docstring(target) or ""
    sig = f"{target.name}({ast.unparse(target.args)})"
    return target.name, sig, doc.strip()


def _build_wb_v2_compiler_prompt(
    cluster: dict[str, Any],
    schema_ref: str,
    examples_text: str,
    existing_names: list[str],
    *,
    enable_yield: bool,
) -> list[dict[str, str]]:
    """100% domain-agnostic SDK helper synthesis prompt (`v2_clean=True` — zero benchmark/API/date/metric cheats)."""
    apps = cluster["apps"]
    variant = cluster["variant"]

    yield_rule = (
        "3. **Ambiguity & Tie Suspension (`hs_yield`)**:\n"
        "   - Never use unguarded `items[0]` or `max(items, key=...)` that silently drops tied extrema or slices status strings.\n"
        "   - Always check `isinstance(res, list)` (or `dict`) before indexing or iterating; return `[]` or `None` when 0 records match.\n"
        "   - When resolving a single target entity or extremum and `len(matches) > 1`, call `return hs_yield(reason='...', candidates=matches, hint='...')` so the caller disambiguates. When the function's purpose is to list, filter, or summarize all matching records, return the complete deduplicated collection.\n"
        if enable_yield
        else "3. **Deterministic Safe Handling**:\n"
        "   - Always check `isinstance(res, list)` and handle empty collections or status strings without raising exceptions.\n"
        "   - Do NOT call `hs_yield`; return clean Python dicts/lists deterministically.\n"
    )

    sys_msg = (
        "You are a software engineer synthesizing a reusable, non-mutating Python read/lookup helper (`def skill_<name>(apis, ...):`).\n"
        "Pre-loaded runtime primitives in global scope (do NOT redefine or import them):\n"
        "- `hs_paginate(fetch_fn, **kwargs) -> list`: introspects endpoint schemas to collect all matching records across capped search endpoints, normalizing documented enum casing and returning `[]` on status strings.\n"
        "- `hs_yield(reason: str, candidates: list, hint: str, resume_data: dict | None = None) -> dict`: suspends execution on ambiguous multi-record matches or ties (`[HYBRID_YIELD]`).\n\n"
        "Synthesis Rules:\n"
        "1. Define ONE top-level function `def skill_<descriptive_name>(apis, ...):` where EVERY parameter after `apis` has a safe default value, and begin its docstring with `Apps: <comma-separated namespaces>` documenting parameters and return keys.\n"
        "2. Wrap every `[MAX ... RESULTS/CALL]` read endpoint in `hs_paginate(apis.<ns>.<endpoint>, **kwargs)` so results are never truncated, and deduplicate records if combining multiple queries. Use ONLY `[READ]` endpoints listed in the schema reference below.\n"
        f"{yield_rule}"
        "4. **Strictly Non-Mutating (`[READ]` Endpoints Only)**: NEVER call any `[MUTATING WRITE]` endpoint inside `skill_*`.\n"
        "5. Keep the helper concise (20–45 lines of standard Python + `apis.*` + `hs_paginate`/`hs_yield`). Output ONLY one ```python ... ``` block."
    )

    if variant == "cross_domain" and len(apps) >= 2:
        goal = (
            f"Synthesize a cross-namespace read & entity-resolution helper combining `{apps[0]}` and `{apps[1]}` "
            f"(distinct from {existing_names}) using `hs_paginate` and ambiguity-safe joins."
        )
    elif variant == "secondary_specialist":
        goal = (
            f"Synthesize a specialized secondary aggregation, availability, or ranking read helper for `{apps[0]}` "
            f"(distinct from {existing_names}) grounded in the observed trajectories and documented schemas."
        )
    else:
        goal = (
            f"Synthesize the primary truncation-free search, identifier-resolution, and record-inspection helper for `{apps[0]}` "
            f"(distinct from {existing_names}) using `hs_paginate`."
        )

    user_msg = (
        f"Target Namespace(s): {apps}\n"
        f"Goal: {goal}\n"
        f"Existing helper names (do not duplicate): {existing_names}\n\n"
        f"=== Documented SDK Schema Reference ===\n{schema_ref}\n\n"
        f"=== Observed Training Trajectories ===\n{examples_text}\n\n"
        "Write the single `def skill_<name>(apis, ...):` function inside ```python ... ``` now."
    )
    return [{"role": "user", "content": sys_msg + "\n\n" + user_msg}]


def _build_wb_compiler_prompt(
    cluster: dict[str, Any],
    schema_ref: str,
    examples_text: str,
    existing_names: list[str],
    *,
    enable_yield: bool,
    v2_clean: bool = False,
) -> list[dict[str, str]]:
    if v2_clean:
        return _build_wb_v2_compiler_prompt(
            cluster=cluster,
            schema_ref=schema_ref,
            examples_text=examples_text,
            existing_names=existing_names,
            enable_yield=enable_yield,
        )
    apps = cluster["apps"]
    variant = cluster["variant"]

    yield_rule = (
        "3. **Interruptible Ambiguity / Tie Handoff (`hs_yield`)**:\n"
        "   - NEVER use blind `items[0]` or unguarded `max(items, key=...)` that silently drops ties or indexes into an error string (`'No employee...'[0] -> 'N'`)!\n"
        "   - Always check `isinstance(res, list)` before iterating/indexing! If 0 matches exist, return `[]` or `None` cleanly.\n"
        "   - When resolving a single person/email/record or top-ranked item and `len(matches) > 1` (e.g. multiple employees match a name token or multiple items tie), call `return hs_yield(reason='...', candidates=matches, hint='...')` so the LLM disambiguates in the next turn! (When the function's purpose is to list/filter ALL matching records or compute free time slots / analytics series, return the full sorted list/dict cleanly.)\n"
        if enable_yield
        else "3. **Deterministic Safe Handling**:\n"
        "   - Always check `isinstance(res, list)` and handle empty lists (`[]`) or string error messages without crashing.\n"
        "   - Do NOT call `hs_yield`; return clean Python dicts/lists deterministically.\n"
    )

    sys_msg = (
        "You are an expert Python SDK engineer writing a reusable, non-mutating read/lookup/analysis skill function (`def skill_<name>(apis, ...):`) for WorkBench.\n"
        "Pre-loaded runtime helpers available in global scope (do NOT redefine or import them):\n"
        "- `hs_paginate(fetch_fn, **kwargs) -> list`: exhaustively collects ALL matching records from 5-item-capped WorkBench search tools (`apis.email.search_emails`, `apis.calendar.search_events`, `apis.customer_relationship_manager.search_customers`, `apis.project_management.search_tasks`), normalizes `list_name`/`board`/`status` casing, and returns `[]` cleanly when a tool returns a string error message.\n"
        "- `hs_yield(reason: str, candidates: list, hint: str, resume_data: dict | None = None) -> dict`: interrupts on ambiguous multi-matches or ties (`[HYBRID_YIELD]`).\n\n"
        "Software Engineering Rules:\n"
        "1. Define ONE top-level function `def skill_<descriptive_name>(apis, ...):` where EVERY parameter after `apis` has a safe default value, and include a clear docstring starting with `Apps: <comma-separated apps>` listing parameters and returned dict/list structure.\n"
        "2. **Wrap ALL `search_emails`, `search_events`, `search_customers`, and `search_tasks` calls in `hs_paginate(apis.<app>.<search_tool>, ...)`** so results beyond 5 are NEVER truncated! Use ONLY APIs from the target app(s) + `apis.company_directory.find_email_address` (do NOT call unrelated apps!).\n"
        "   - When resolving multi-word names in `apis.company_directory.find_email_address(name=...)`, split on spaces and intersect token matches (checking `isinstance(res, list)`).\n"
        "   - In `email` helpers: when a single person email `addr` is resolved, ALWAYS pass `addr` inside `query=...` to `hs_paginate(apis.email.search_emails, query=...)` (NEVER drop `addr` and pass `query=''`!), and sort matching emails by `sent_datetime` descending.\n"
        "   - In `customer_relationship_manager` helpers: when BOTH `customer_name` AND `person_name` (employee) are supplied, resolve `person_name` in `company_directory` AND search `customer_name` in `crm.search_customers(customer_name=...)` INDEPENDENTLY — NEVER filter `customer_name` matches by `assigned_to_email == person_email` (reassignment tasks look up a customer currently assigned to someone else alongside the new assignee's email!).\n"
        "   - In `calendar` helpers: `calendar.search_events(query=...)` checks contiguous substring, so if a multi-word `query` returns `[]`, fetch `hs_paginate(apis.calendar.search_events, query='', time_min=..., time_max=...)` and match query words case-insensitively in Python.\n"
        f"{yield_rule}"
        "4. **Strictly Non-Mutating (`READ` Tools Only)**: NEVER call mutating write tools (`send_email`, `delete_*`, `update_*`, `create_*`, `add_customer`, `reply_email`, `forward_email`) inside `skill_*` — all writes happen open-world in the REPL after inspecting the returned data.\n"
        "5. Keep the function concise (20–45 lines of clean Python stdlib + `apis.*` + `hs_paginate`/`hs_yield`). Output ONLY one ```python ... ``` block."
    )

    if variant == "cross_domain" and len(apps) >= 2:
        goal = (
            f"Write a cross-domain entity-resolution & lookup helper combining `{apps[0]}` and `{apps[1]}` "
            f"(resolving person/customer emails, joining related records across both domains via `hs_paginate`, "
            f"and yielding on ambiguous person/entity matches)."
        )
    elif variant == "secondary_specialist":
        if apps[0] == "calendar":
            goal = (
                "Write a calendar schedule & free-slot helper (`def skill_calendar_day_schedule_and_free_slots(apis, date: str = '2023-12-01', duration_minutes: int = 30, ...):`) "
                "that uses `hs_paginate(apis.calendar.search_events, ...)` to fetch ALL events on `date`, sorts them, "
                "and computes exact available free slots within 09:00:00–18:00:00 (including `first_free_slot`!)."
            )
        elif apps[0] == "analytics":
            goal = (
                "Write an analytics multi-metric & traffic-source summary helper (` distinct from "
                f"{existing_names}`) that queries `apis.analytics` date-range tools cleanly and returns daily series + totals/averages."
            )
        else:
            goal = (
                f"Write a specialized secondary read/filter/ranking helper for `{apps[0]}` (distinct from {existing_names}) "
                f"using `hs_paginate` and ambiguity-safe handling."
            )
    else:
        goal = (
            f"Write the primary comprehensive truncation-free search, person-email resolution, and detail-inspection "
            f"helper for `{apps[0]}` (distinct from {existing_names}) using `hs_paginate`."
        )

    user_msg = (
        f"Target WorkBench App(s): {apps}\n"
        f"Goal: {goal}\n"
        f"Existing helper names (do not duplicate): {existing_names}\n\n"
        f"=== WorkBench SDK Schema Reference ===\n{schema_ref}\n\n"
        f"=== Observed Train Trajectories ===\n{examples_text}\n\n"
        "Write the single `def skill_<name>(apis, ...):` function inside ```python ... ``` now."
    )
    return [{"role": "user", "content": sys_msg + "\n\n" + user_msg}]


WB_ABLATION_FLAGS: dict[str, dict[str, bool]] = {
    "hybridskill": {"enable_fuzzer": True, "enable_yield": True, "enable_write_stage": True, "prune_soft_notes": True},
    "hs_no_fuzzer": {"enable_fuzzer": False, "enable_yield": True, "enable_write_stage": True, "prune_soft_notes": True},
    "hs_no_yield": {"enable_fuzzer": True, "enable_yield": False, "enable_write_stage": True, "prune_soft_notes": True},
    "hs_no_write_stage": {"enable_fuzzer": True, "enable_yield": True, "enable_write_stage": False, "prune_soft_notes": True},
    "hs_unpruned_soft_notes": {"enable_fuzzer": True, "enable_yield": True, "enable_write_stage": False, "prune_soft_notes": False},
}


def compile_wb_hybrid_skills(
    train_results: list[dict[str, Any]],
    client: LLMClient,
    max_skills: int = 12,
    preset: str = "hybridskill",
    *,
    v2_clean: bool = False,
) -> list[dict[str, Any]]:
    """Compile counterfactual-fuzz-verified WorkBench HybridSkills + train-derived `soft_notes`."""
    if preset not in WB_ABLATION_FLAGS:
        raise ValueError(f"Unsupported preset `{preset}`.")
    if not train_results or max_skills <= 0:
        return []

    flags = WB_ABLATION_FLAGS[preset]
    enable_fuzzer = flags["enable_fuzzer"]
    enable_yield = flags["enable_yield"]
    enable_write_stage = flags["enable_write_stage"] and (not v2_clean)
    prune_soft_notes = flags.get("prune_soft_notes", True)

    schemas = load_workbench_api_schemas()
    soft_by_app = (
        _induce_wb_soft_notes(
            train_results,
            schemas,
            client,
            v2_clean=v2_clean,
            prune_soft_notes=prune_soft_notes,
        )
        if enable_yield
        else {}
    )
    unpruned_by_app: dict[str, list[str]] = {}
    if v2_clean and enable_yield:
        if not prune_soft_notes:
            unpruned_by_app = soft_by_app
        else:
            unpruned_by_app = _induce_wb_soft_notes(
                train_results,
                schemas,
                client,
                v2_clean=True,
                prune_soft_notes=False,
            )

    clusters = _cluster_wb_train_trajectories(train_results, max_skills=max_skills, v2_clean=v2_clean)

    compiled: list[dict[str, Any]] = []
    existing_names: list[str] = []

    for cluster in clusters:
        if len(compiled) >= max_skills:
            break
        apps = cluster["apps"]
        schema_ref = _format_wb_schema_reference(apps, schemas, v2_clean=v2_clean)
        examples_text = _format_wb_train_examples(cluster["items"])
        messages = _build_wb_compiler_prompt(
            cluster=cluster,
            schema_ref=schema_ref,
            examples_text=examples_text,
            existing_names=existing_names,
            enable_yield=enable_yield,
            v2_clean=v2_clean,
        )

        try:
            resp = client.chat(messages, max_tokens=1200)
        except Exception:
            continue
        code = _strip_future_imports(extract_python_code(resp.text))
        meta = _extract_wb_skill_meta(code) if code else None

        if not enable_fuzzer:
            if meta is None or meta[0] in existing_names:
                continue
            fn_name, sig, doc = meta
            existing_names.append(fn_name)
            merged_notes = list(dict.fromkeys(n for a in apps for n in soft_by_app.get(a, [])))[:4]
            entry_nf: dict[str, Any] = {
                "name": fn_name,
                "apps": list(apps),
                "signature": sig,
                "docstring": doc,
                "code": code,
                "soft_notes": merged_notes,
                "fuzzer_passed": False,
            }
            if v2_clean:
                entry_nf["schema_version"] = "v2_clean"
                entry_nf["unpruned_soft_notes"] = list(dict.fromkeys(n for a in apps for n in unpruned_by_app.get(a, [])))[:4]
            compiled.append(entry_nf)
            continue

        fuzzer_passed = False
        final_code = code
        final_meta = meta
        last_issues: list[str] = []

        for repair_round in range(3):
            if final_meta is None:
                last_issues = ["Response did not contain a valid top-level `def skill_<name>(apis, ...):` function."]
            elif final_meta[0] in existing_names:
                last_issues = [f"Function name '{final_meta[0]}' duplicates an existing skill; choose a distinct name."]
            else:
                vres = fuzz_validate_wb_skill(
                    final_code,
                    final_meta[0],
                    strict_schema=True,
                    check_yield=enable_yield,
                    check_write_stage=(enable_write_stage and enable_yield),
                    v2_clean=v2_clean,
                )
                if vres["passed"]:
                    fuzzer_passed = True
                    last_issues = []
                    break
                last_issues = vres["issues"]

            if repair_round == 2:
                break

            messages.append({"role": "assistant", "content": resp.text})
            diag = (
                "Static & Counterfactual Validator reported the following issues in your helper:\n"
                + "\n".join(f"- {iss}" for iss in last_issues)
                + "\n\nFix ALL listed issues while keeping exact documented endpoint/parameter names, `hs_paginate` on capped read endpoints, "
                "`isinstance(res, list)` checks, all parameters after `apis` defaulted, and "
                + ("`hs_yield` on multi-match ambiguities/ties. " if enable_yield else "clean deterministic returns. ")
                + "Output ONLY the corrected ```python ... ``` function."
            )
            messages.append({"role": "user", "content": diag})
            try:
                resp = client.chat(messages, max_tokens=1200)
            except Exception:
                break
            final_code = _strip_future_imports(extract_python_code(resp.text))
            final_meta = _extract_wb_skill_meta(final_code) if final_code else None

        if final_meta is not None and fuzzer_passed:
            fn_name, sig, doc = final_meta
            existing_names.append(fn_name)
            merged_notes = list(dict.fromkeys(n for a in apps for n in soft_by_app.get(a, [])))[:4]
            entry_ok: dict[str, Any] = {
                "name": fn_name,
                "apps": list(apps),
                "signature": sig,
                "docstring": doc,
                "code": final_code,
                "soft_notes": merged_notes,
                "fuzzer_passed": True,
            }
            if v2_clean:
                entry_ok["schema_version"] = "v2_clean"
                entry_ok["unpruned_soft_notes"] = list(dict.fromkeys(n for a in apps for n in unpruned_by_app.get(a, [])))[:4]
            compiled.append(entry_ok)

    return compiled


# ---------------------------------------------------------------------------
# Method Runtime Config Builder (`build_wb_method_config`)
# ---------------------------------------------------------------------------

WB_ARTIFACT_FILENAMES: dict[str, str] = {
    "awm": "awm_workflows.json",
    "awm_routed": "awm_workflows.json",
    "wikiskill": "wikiskill_cards.json",
    "wikiskill_routed": "wikiskill_cards.json",
    "trove": "trove_skills.json",
    "trove_routed": "trove_skills.json",
    "asi": "asi_skills.json",
    "asi_routed": "asi_skills.json",
    "hybridskill": "hybridskill_skills.json",
    "hs_no_fuzzer": "hs_no_fuzzer_skills.json",
    "hs_no_yield": "hs_no_yield_skills.json",
    "hs_no_write_stage": "hs_no_write_stage_skills.json",
    "hs_unpruned_soft_notes": "hs_unpruned_soft_notes_skills.json",
    "hs_unrouted_all": "hybridskill_skills.json",
    "hs_pure_noguard": "hybridskill_skills.json",
    "hs_soft_only": "hybridskill_skills.json",
    "hs_hard_only_nosoft": "hybridskill_skills.json",
    "hs_unrouted_fixed_notes": "hybridskill_skills.json",
}


def load_wb_method_artifacts(
    method_name: str,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
) -> list[dict[str, Any]]:
    if method_name in WB_NO_ARTIFACT_METHODS:
        return []
    if method_name not in WB_ARTIFACT_FILENAMES:
        raise ValueError(f"Unknown method `{method_name}`. Expected one of {WB_ALL_METHODS}.")
    art_root = Path(artifacts_dir)
    fpath = art_root / WB_ARTIFACT_FILENAMES[method_name]
    if method_name == "hs_unpruned_soft_notes" and not fpath.exists():
        fallback_hs = art_root / "hybridskill_skills.json"
        if fallback_hs.exists():
            fpath = fallback_hs
    if not fpath.exists():
        raise FileNotFoundError(f"Missing WorkBench induced artifact `{fpath}` for `{method_name}`.")
    data = json.loads(fpath.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    raise ValueError(f"Artifact `{fpath}` must contain a JSON list.")


def _format_wb_python_catalog(skills: list[dict[str, Any]], heading: str) -> str:
    if not skills:
        return ""
    blocks = [f"### {heading}:"]
    for sk in skills:
        fn_name = str(sk.get("name") or sk.get("func_name") or "skill").strip()
        sig = re.sub(r"^def\s+", "", str(sk.get("signature") or f"{fn_name}(apis, ...)").strip()).rstrip(":")
        call_sig = sig if sig.startswith("skills.") else f"skills.{sig}"
        doc = " ".join(ln.strip() for ln in str(sk.get("docstring") or "").splitlines() if ln.strip())[:460]
        apps = ", ".join(sk.get("apps") or [])
        app_tag = f" [apps: {apps}]" if apps else ""
        wrapped = list(dict.fromkeys(re.findall(r"apis\.([a-z_]+\.[a-z0-9_]+)", str(sk.get("code") or ""))))[:6]
        wraps_tag = f" [wraps: {', '.join(wrapped)}]" if wrapped else ""
        blocks.append(f"- `{call_sig}`{app_tag}{wraps_tag}: {doc}" if doc else f"- `{call_sig}`{app_tag}{wraps_tag}")
    return "\n".join(blocks)


def _collect_dedup_soft_notes(skills: list[dict[str, Any]], max_notes: int) -> list[str]:
    if max_notes <= 0:
        return []
    seen_notes: list[str] = []
    for sk in skills:
        for note in sk.get("soft_notes") or []:
            ns = str(note).strip()
            if ns and ns not in seen_notes:
                seen_notes.append(ns)
                if len(seen_notes) >= max_notes:
                    return seen_notes
    return seen_notes


def _format_wb_soft_only_catalog(skills: list[dict[str, Any]], *, max_soft_notes: int = 5) -> str:
    seen_notes = _collect_dedup_soft_notes(skills, max_soft_notes)
    if not seen_notes:
        return ""
    blocks = ["### Domain Judgment & Disambiguation Guardrails (Train-Induced Soft Layer):"]
    for ns in seen_notes:
        blocks.append(f"- {ns}")
    return "\n".join(blocks)


def _format_wb_hybrid_catalog(
    skills: list[dict[str, Any]],
    *,
    include_soft_notes: bool = True,
    max_soft_notes: int = 6,
    note_priority_skills: list[dict[str, Any]] | None = None,
) -> str:
    if not skills:
        return ""
    blocks = [
        "### Mounted HybridSkills (`skills.*` — non-exhaustive truncation-safe read/lookup shortcuts; call `apis.<app>.*` directly for writes or any other endpoint):"
    ]
    for sk in skills:
        fn_name = str(sk.get("name") or "skill").strip()
        sig = re.sub(r"^def\s+", "", str(sk.get("signature") or f"{fn_name}(apis, ...)").strip()).rstrip(":")
        call_sig = sig if sig.startswith("skills.") else f"skills.{sig}"
        doc = " ".join(ln.strip() for ln in str(sk.get("docstring") or "").splitlines() if ln.strip())[:480]
        apps = ", ".join(sk.get("apps") or [])
        app_tag = f" [apps: {apps}]" if apps else ""
        blocks.append(f"- `{call_sig}`{app_tag}: {doc}" if doc else f"- `{call_sig}`{app_tag}")
    if include_soft_notes:
        note_src = note_priority_skills if note_priority_skills is not None else skills
        seen_notes = _collect_dedup_soft_notes(note_src, max_soft_notes)
        if seen_notes:
            blocks.append("")
            blocks.append("### Domain Judgment & Disambiguation Guardrails (Train-Induced Soft Layer):")
            for ns in seen_notes:
                blocks.append(f"- {ns}")
    return "\n".join(blocks)


def _select_app_gated_wb_hybridskills(
    instruction: str,
    items: list[dict[str, Any]],
    k: int = 3,
) -> list[dict[str, Any]]:
    inferred = set(infer_wb_instruction_apps(instruction))
    if not inferred or not items:
        return []
    # Allow `company_directory` as a universal helper companion when primary domain overlaps
    expanded = inferred | {"company_directory"}
    matched = [
        s for s in items
        if set(s.get("apps") or []) and set(s.get("apps") or []).issubset(expanded) and (set(s.get("apps") or []) & inferred)
    ]
    if not matched:
        matched = [
            s for s in items
            if set(s.get("apps") or []) & inferred
        ]
    if not matched:
        return []
    return select_top_k_wb_skills(instruction, matched, k=k)


def _resolve_wb_prompt_addendum(prompt_mode: str, *, has_selected: bool, v2_clean: bool = False) -> str:
    if prompt_mode == "base":
        return ""
    if prompt_mode == "monolithic":
        return MONOLITHIC_SKILL_ADDENDUM
    if prompt_mode == "primitives_only":
        return HYBRIDSKILL_WB_V2_CLEAN_PRIMITIVES_ONLY_ADDENDUM if v2_clean else HYBRIDSKILL_WB_RUNTIME_ONLY_ADDENDUM
    if v2_clean:
        if prompt_mode == "guard_only":
            return RAW_PLUS_GUARD_WB_V2_CLEAN_ADDENDUM
        if prompt_mode == "pure_noguard":
            return (
                HYBRIDSKILL_WB_V2_CLEAN_PURE_NOGUARD_ADDENDUM
                if has_selected
                else HYBRIDSKILL_WB_V2_CLEAN_PRIMITIVES_ONLY_ADDENDUM
            )
        if prompt_mode == "no_yield":
            return (
                HYBRIDSKILL_WB_V2_CLEAN_NO_YIELD_ADDENDUM
                if has_selected
                else HYBRIDSKILL_WB_V2_CLEAN_PRIMITIVES_ONLY_ADDENDUM
            )
        if prompt_mode in ("full", "hybridskill", "no_write_stage"):
            return (
                HYBRIDSKILL_WB_V2_CLEAN_ADDENDUM
                if has_selected
                else HYBRIDSKILL_WB_V2_CLEAN_PRIMITIVES_ONLY_ADDENDUM
            )
        if prompt_mode == "full_always":
            return HYBRIDSKILL_WB_V2_CLEAN_ADDENDUM
        raise ValueError(f"Unsupported `override_prompt_mode='{prompt_mode}'`.")

    if prompt_mode == "guard_only":
        return RAW_PLUS_GUARD_WB_ADDENDUM
    if prompt_mode == "pure_noguard":
        return HYBRIDSKILL_PURE_NOGUARD_WB_ADDENDUM if has_selected else HYBRIDSKILL_WB_RUNTIME_ONLY_ADDENDUM
    if prompt_mode == "no_write_stage":
        return HYBRIDSKILL_WB_NO_WRITE_STAGE_ADDENDUM if has_selected else HYBRIDSKILL_WB_RUNTIME_ONLY_ADDENDUM
    if prompt_mode == "no_yield":
        return HYBRIDSKILL_WB_NO_YIELD_ADDENDUM if has_selected else HYBRIDSKILL_WB_RUNTIME_ONLY_ADDENDUM
    if prompt_mode in ("full", "hybridskill"):
        return HYBRIDSKILL_WB_ADDENDUM if has_selected else HYBRIDSKILL_WB_RUNTIME_ONLY_ADDENDUM
    if prompt_mode == "full_always":
        return HYBRIDSKILL_WB_ADDENDUM
    raise ValueError(f"Unsupported `override_prompt_mode='{prompt_mode}'`.")


def _finalize_wb_method_cfg(
    *,
    system_prompt: str,
    prelude_code: str,
    extra_user_context: str,
    selected_names: list[str],
    method_flags: dict[str, Any],
    v2_clean: bool = False,
) -> dict[str, Any]:
    flags_out = dict(method_flags)
    if v2_clean:
        flags_out["v2_clean"] = True
    return {
        "system_prompt": system_prompt,
        "prelude_code": prelude_code,
        "extra_user_context": extra_user_context,
        "selected_names": selected_names,
        "method_flags": flags_out,
        "system_prompt_sha256": sha256_text(system_prompt),
        "prelude_sha256": sha256_text(prelude_code),
    }


def build_wb_method_config(
    method_name: str,
    instruction: str,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    preloaded_items: list[dict[str, Any]] | None = None,
    *,
    override_guard: bool | None = None,
    override_write_stage: bool | None = None,
    override_prompt_mode: str | None = None,
    v2_clean: bool | None = None,
) -> dict[str, Any]:
    """Build `(system_prompt, prelude_code, extra_user_context, selected_names, method_flags, *_sha256)`."""
    if method_name not in WB_ALL_METHODS:
        raise ValueError(f"Unknown method `{method_name}`. Valid: {WB_ALL_METHODS}")

    if (method_name in WB_EXTERNAL_BASELINES or method_name in WB_ROUTED_BASELINE_CONTROLS) and (
        override_guard is not None
        or override_write_stage is not None
        or override_prompt_mode is not None
    ):
        raise ValueError(
            f"Orthogonal HybridSkill overrides (`override_guard`, `override_write_stage`, `override_prompt_mode`) "
            f"cannot be applied to external baseline `{method_name}`; evaluate shared mechanism controls via "
            f"`raw_plus_guard` or `hs_pure_noguard` so external baselines remain unmodified."
        )

    eff_v2 = resolve_wb_v2_clean(artifacts_dir, v2_clean)
    if eff_v2 is False and preloaded_items:
        if any(isinstance(it, dict) and it.get("schema_version") == "v2_clean" for it in preloaded_items):
            eff_v2 = True

    if method_name == "codeact":
        return _finalize_wb_method_cfg(
            system_prompt=BASE_WORKBENCH_SYSTEM_PROMPT,
            prelude_code="",
            extra_user_context="",
            selected_names=[],
            method_flags={
                "completion_guard": False,
                "write_stage": False,
                "yield_enabled": False,
                "prompt_mode": "base",
                "include_soft_notes": False,
                "max_soft_notes": 0,
                "routing_mode": "none",
            },
        )

    if method_name == "raw_plus_guard":
        eff_guard = bool(override_guard) if override_guard is not None else True
        eff_pmode = override_prompt_mode or "guard_only"
        sys_p = BASE_WORKBENCH_SYSTEM_PROMPT + _resolve_wb_prompt_addendum(
            eff_pmode, has_selected=False, v2_clean=eff_v2
        )
        base_g = WB_GUARD_ONLY_PRELUDE_V2_CLEAN_CODE if eff_v2 else WB_GUARD_ONLY_PRELUDE_CODE
        pre_c = base_g if eff_guard else (base_g + "\n_hs_completion_guard_enabled = False\n")
        return _finalize_wb_method_cfg(
            system_prompt=sys_p,
            prelude_code=pre_c,
            extra_user_context="",
            selected_names=[],
            method_flags={
                "completion_guard": eff_guard,
                "write_stage": bool(override_write_stage) if override_write_stage is not None else False,
                "yield_enabled": True,
                "prompt_mode": eff_pmode,
                "include_soft_notes": False,
                "max_soft_notes": 0,
                "routing_mode": "none",
            },
            v2_clean=eff_v2,
        )

    if method_name == "hs_primitives_only":
        eff_guard = bool(override_guard) if override_guard is not None else False
        eff_pmode = override_prompt_mode or "primitives_only"
        pre_c = build_wb_hybrid_prelude(
            [],
            enable_write_stage=False,
            enable_yield=False,
            enable_completion_guard=eff_guard,
            v2_clean=eff_v2,
        )
        sys_p = BASE_WORKBENCH_SYSTEM_PROMPT + _resolve_wb_prompt_addendum(
            eff_pmode, has_selected=False, v2_clean=eff_v2
        )
        return _finalize_wb_method_cfg(
            system_prompt=sys_p,
            prelude_code=pre_c,
            extra_user_context="",
            selected_names=[],
            method_flags={
                "completion_guard": eff_guard,
                "write_stage": False,
                "yield_enabled": False,
                "prompt_mode": eff_pmode,
                "include_soft_notes": False,
                "max_soft_notes": 0,
                "routing_mode": "primitives_only",
            },
            v2_clean=eff_v2,
        )

    items = preloaded_items if preloaded_items is not None else load_wb_method_artifacts(method_name, artifacts_dir)

    if method_name in ("awm", "awm_routed"):
        is_routed_ctrl = method_name == "awm_routed"
        selected = (
            _select_app_gated_wb_hybridskills(instruction, items, k=3)
            if is_routed_ctrl
            else select_top_k_wb_skills(instruction, items, k=4)
        )
        lines = ["### Retrieved Agent Workflow Memory (Reusable Reference Workflows):"]
        for wf in selected:
            steps_str = " -> ".join(wf.get("steps") or [])
            lines.append(f"- **{wf.get('name')}** ({', '.join(wf.get('apps') or [])}): {wf.get('description', '')}")
            if steps_str:
                lines.append(f"  Workflow: {steps_str}")
        return _finalize_wb_method_cfg(
            system_prompt=BASE_WORKBENCH_SYSTEM_PROMPT,
            prelude_code="",
            extra_user_context="\n".join(lines) if selected else "",
            selected_names=[str(w.get("name", "")) for w in selected],
            method_flags={
                "completion_guard": False,
                "write_stage": False,
                "yield_enabled": False,
                "prompt_mode": "base",
                "include_soft_notes": False,
                "max_soft_notes": 0,
                "routing_mode": "app_gated_top3" if is_routed_ctrl else "bm25_top4",
            },
        )

    if method_name in ("wikiskill", "wikiskill_routed"):
        is_routed_ctrl = method_name == "wikiskill_routed"
        selected = (
            _select_app_gated_wb_hybridskills(instruction, items, k=3)
            if is_routed_ctrl
            else select_top_k_wb_skills(instruction, items, k=4)
        )
        lines = ["### Retrieved WikiSkill Procedural Guides (`SKILL.md`):"]
        for card in selected:
            lines.append(f"#### [{card.get('name')}] (Apps: {', '.join(card.get('apps') or [])})")
            lines.append(str(card.get("skill_md") or "").strip())
        return _finalize_wb_method_cfg(
            system_prompt=BASE_WORKBENCH_SYSTEM_PROMPT,
            prelude_code="",
            extra_user_context="\n\n".join(lines) if selected else "",
            selected_names=[str(c.get("name", "")) for c in selected],
            method_flags={
                "completion_guard": False,
                "write_stage": False,
                "yield_enabled": False,
                "prompt_mode": "base",
                "include_soft_notes": False,
                "max_soft_notes": 0,
                "routing_mode": "app_gated_top3" if is_routed_ctrl else "bm25_top4",
            },
        )

    if method_name in ("trove", "trove_routed"):
        is_routed_ctrl = method_name == "trove_routed"
        selected = (
            _select_app_gated_wb_hybridskills(instruction, items, k=3)
            if is_routed_ctrl
            else select_top_k_wb_skills(instruction, items, k=min(len(items), 8))
        )
        prelude = build_wb_monolithic_prelude(selected)
        catalog = _format_wb_python_catalog(selected, "Available TroVE Python Toolbox (`skills.*`)")
        return _finalize_wb_method_cfg(
            system_prompt=BASE_WORKBENCH_SYSTEM_PROMPT + MONOLITHIC_SKILL_ADDENDUM,
            prelude_code=prelude,
            extra_user_context=catalog,
            selected_names=[str(s.get("name", "")) for s in selected],
            method_flags={
                "completion_guard": False,
                "write_stage": False,
                "yield_enabled": False,
                "prompt_mode": "monolithic",
                "include_soft_notes": False,
                "max_soft_notes": 0,
                "routing_mode": "app_gated_top3" if is_routed_ctrl else "bm25_top8",
            },
        )

    if method_name in ("asi", "asi_routed"):
        is_routed_ctrl = method_name == "asi_routed"
        selected = (
            _select_app_gated_wb_hybridskills(instruction, items, k=3)
            if is_routed_ctrl
            else select_top_k_wb_skills(instruction, items, k=5)
        )
        prelude = build_wb_monolithic_prelude(selected)
        catalog = _format_wb_python_catalog(selected, "Available Induced ASI Python Skills (`skills.*`)")
        return _finalize_wb_method_cfg(
            system_prompt=BASE_WORKBENCH_SYSTEM_PROMPT + MONOLITHIC_SKILL_ADDENDUM,
            prelude_code=prelude,
            extra_user_context=catalog,
            selected_names=[str(s.get("name", "")) for s in selected],
            method_flags={
                "completion_guard": False,
                "write_stage": False,
                "yield_enabled": False,
                "prompt_mode": "monolithic",
                "include_soft_notes": False,
                "max_soft_notes": 0,
                "routing_mode": "app_gated_top3" if is_routed_ctrl else "bm25_top5",
            },
        )

    if method_name == "hs_unpruned_soft_notes":
        remapped_items = []
        for sk in items:
            sk_copy = dict(sk)
            if "unpruned_soft_notes" in sk_copy and isinstance(sk_copy["unpruned_soft_notes"], list):
                sk_copy["soft_notes"] = list(sk_copy["unpruned_soft_notes"])
            remapped_items.append(sk_copy)
        selected = _select_app_gated_wb_hybridskills(instruction, remapped_items, k=3)
        eff_guard = bool(override_guard) if override_guard is not None else True
        eff_ws = bool(override_write_stage) if override_write_stage is not None else (not eff_v2)
        eff_pmode = override_prompt_mode or "full"
        prelude = build_wb_hybrid_prelude(
            selected,
            enable_write_stage=eff_ws,
            enable_yield=True,
            enable_completion_guard=eff_guard,
            v2_clean=eff_v2,
        )
        addendum = _resolve_wb_prompt_addendum(eff_pmode, has_selected=bool(selected), v2_clean=eff_v2)
        catalog = _format_wb_hybrid_catalog(selected, include_soft_notes=True) if selected else ""
        return _finalize_wb_method_cfg(
            system_prompt=BASE_WORKBENCH_SYSTEM_PROMPT + addendum,
            prelude_code=prelude,
            extra_user_context=catalog,
            selected_names=[str(s.get("name") or "") for s in selected],
            method_flags={
                "completion_guard": eff_guard,
                "write_stage": eff_ws,
                "yield_enabled": True,
                "prompt_mode": eff_pmode,
                "include_soft_notes": True,
                "unpruned_soft_notes": True,
                "max_soft_notes": 6,
                "routing_mode": "app_gated_top3",
            },
            v2_clean=eff_v2,
        )

    # Orthogonal mechanism-isolation & single-factor variants (with independent override switches)
    if method_name == "hs_pure_noguard":
        selected = _select_app_gated_wb_hybridskills(instruction, items, k=3)
        eff_guard = bool(override_guard) if override_guard is not None else False
        eff_ws = bool(override_write_stage) if override_write_stage is not None else (not eff_v2)
        eff_pmode = override_prompt_mode or "pure_noguard"
        prelude = build_wb_hybrid_prelude(
            selected,
            enable_write_stage=eff_ws,
            enable_yield=True,
            enable_completion_guard=eff_guard,
            v2_clean=eff_v2,
        )
        addendum = _resolve_wb_prompt_addendum(eff_pmode, has_selected=bool(selected), v2_clean=eff_v2)
        catalog = _format_wb_hybrid_catalog(selected, include_soft_notes=True, max_soft_notes=5)
        return _finalize_wb_method_cfg(
            system_prompt=BASE_WORKBENCH_SYSTEM_PROMPT + addendum,
            prelude_code=prelude,
            extra_user_context=catalog,
            selected_names=[str(s.get("name") or "") for s in selected],
            method_flags={
                "completion_guard": eff_guard,
                "write_stage": eff_ws,
                "yield_enabled": True,
                "prompt_mode": eff_pmode,
                "include_soft_notes": True,
                "max_soft_notes": 5,
                "routing_mode": "app_gated_top3",
            },
            v2_clean=eff_v2,
        )

    if method_name == "hs_soft_only":
        routed_for_notes = _select_app_gated_wb_hybridskills(instruction, items, k=3)
        eff_guard = bool(override_guard) if override_guard is not None else True
        eff_ws = bool(override_write_stage) if override_write_stage is not None else (not eff_v2)
        eff_pmode = override_prompt_mode or "full_always"
        prelude = build_wb_hybrid_prelude(
            [],
            enable_write_stage=eff_ws,
            enable_yield=True,
            enable_completion_guard=eff_guard,
            v2_clean=eff_v2,
        )
        catalog = _format_wb_soft_only_catalog(routed_for_notes, max_soft_notes=6)
        return _finalize_wb_method_cfg(
            system_prompt=BASE_WORKBENCH_SYSTEM_PROMPT + _resolve_wb_prompt_addendum(
                eff_pmode, has_selected=True, v2_clean=eff_v2
            ),
            prelude_code=prelude,
            extra_user_context=catalog,
            selected_names=[],
            method_flags={
                "completion_guard": eff_guard,
                "write_stage": eff_ws,
                "yield_enabled": True,
                "prompt_mode": eff_pmode,
                "include_soft_notes": True,
                "max_soft_notes": 6,
                "routing_mode": "soft_only_top3_notes",
            },
            v2_clean=eff_v2,
        )

    if method_name == "hs_hard_only_nosoft":
        selected = _select_app_gated_wb_hybridskills(instruction, items, k=3)
        eff_guard = bool(override_guard) if override_guard is not None else True
        eff_ws = bool(override_write_stage) if override_write_stage is not None else (not eff_v2)
        eff_pmode = override_prompt_mode or "full"
        prelude = build_wb_hybrid_prelude(
            selected,
            enable_write_stage=eff_ws,
            enable_yield=True,
            enable_completion_guard=eff_guard,
            v2_clean=eff_v2,
        )
        addendum = _resolve_wb_prompt_addendum(eff_pmode, has_selected=bool(selected), v2_clean=eff_v2)
        catalog = _format_wb_hybrid_catalog(selected, include_soft_notes=False)
        return _finalize_wb_method_cfg(
            system_prompt=BASE_WORKBENCH_SYSTEM_PROMPT + addendum,
            prelude_code=prelude,
            extra_user_context=catalog,
            selected_names=[str(s.get("name") or "") for s in selected],
            method_flags={
                "completion_guard": eff_guard,
                "write_stage": eff_ws,
                "yield_enabled": True,
                "prompt_mode": eff_pmode,
                "include_soft_notes": False,
                "max_soft_notes": 0,
                "routing_mode": "app_gated_top3",
            },
            v2_clean=eff_v2,
        )

    if method_name == "hs_unrouted_fixed_notes":
        selected = list(items)
        routed_for_notes = _select_app_gated_wb_hybridskills(instruction, items, k=3) + list(items)
        eff_guard = bool(override_guard) if override_guard is not None else True
        eff_ws = bool(override_write_stage) if override_write_stage is not None else (not eff_v2)
        eff_pmode = override_prompt_mode or "full"
        prelude = build_wb_hybrid_prelude(
            selected,
            enable_write_stage=eff_ws,
            enable_yield=True,
            enable_completion_guard=eff_guard,
            v2_clean=eff_v2,
        )
        addendum = _resolve_wb_prompt_addendum(eff_pmode, has_selected=bool(selected), v2_clean=eff_v2)
        catalog = _format_wb_hybrid_catalog(
            selected,
            include_soft_notes=True,
            max_soft_notes=6,
            note_priority_skills=routed_for_notes,
        )
        return _finalize_wb_method_cfg(
            system_prompt=BASE_WORKBENCH_SYSTEM_PROMPT + addendum,
            prelude_code=prelude,
            extra_user_context=catalog,
            selected_names=[str(s.get("name") or "") for s in selected],
            method_flags={
                "completion_guard": eff_guard,
                "write_stage": eff_ws,
                "yield_enabled": True,
                "prompt_mode": eff_pmode,
                "include_soft_notes": True,
                "max_soft_notes": 6,
                "routing_mode": "unrouted_all_fixed_notes",
            },
            v2_clean=eff_v2,
        )

    # HybridSkill & 4 Legacy Component Ablations
    if method_name == "hs_unrouted_all":
        selected = list(items)
        r_mode = "unrouted_all"
    else:
        selected = _select_app_gated_wb_hybridskills(instruction, items, k=3)
        r_mode = "app_gated_top3"

    default_ws = (method_name != "hs_no_write_stage") and (not eff_v2)
    default_yield = method_name != "hs_no_yield"
    default_pmode = (
        "no_yield"
        if method_name == "hs_no_yield"
        else ("no_write_stage" if method_name == "hs_no_write_stage" else "full")
    )
    eff_guard = bool(override_guard) if override_guard is not None else True
    eff_ws = bool(override_write_stage) if override_write_stage is not None else default_ws
    eff_pmode = override_prompt_mode or default_pmode

    prelude = build_wb_hybrid_prelude(
        selected,
        enable_write_stage=eff_ws,
        enable_yield=default_yield,
        enable_completion_guard=eff_guard,
        v2_clean=eff_v2,
    )
    addendum = _resolve_wb_prompt_addendum(eff_pmode, has_selected=bool(selected), v2_clean=eff_v2)
    catalog = (
        _format_wb_hybrid_catalog(
            selected,
            include_soft_notes=default_yield,
        )
        if selected
        else ""
    )

    return _finalize_wb_method_cfg(
        system_prompt=BASE_WORKBENCH_SYSTEM_PROMPT + addendum,
        prelude_code=prelude,
        extra_user_context=catalog,
        selected_names=[str(s.get("name") or "") for s in selected],
        method_flags={
            "completion_guard": eff_guard,
            "write_stage": eff_ws,
            "yield_enabled": default_yield,
            "prompt_mode": eff_pmode,
            "include_soft_notes": default_yield,
            "max_soft_notes": 6 if default_yield else 0,
            "routing_mode": r_mode,
        },
        v2_clean=eff_v2,
    )
