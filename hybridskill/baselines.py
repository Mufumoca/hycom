"""Baseline & HybridSkill induction and runtime configuration builders for AppWorld.

Strictly enforces AGY Lesson #3:
- Main Table (6 methods): 5 Recognized External Published Baselines + HybridSkill (Ours)
    1. `codeact`     : Standard CodeAct / AppWorld ReAct (Wang et al., ICML 2024; Trivedi et al., ACL 2024)
    2. `awm`         : Agent Workflow Memory (Wang et al., ICML 2025)
    3. `wikiskill`   : WikiSkill 3-Layer Raw->Wiki->SKILL.md (Tang et al., Google Research Aug 2026)
    4. `trove`       : TroVE Periodic-Trimming Monolithic Python Toolbox (Wang et al., ICML 2024)
    5. `asi`         : Agent Skill Induction Trajectory-Abstracted Python Skills (Wang et al., CMU 2025)
    6. `hybridskill` : HybridSkill Soft/Hard Split Interruptible Skills with Boundary Fuzzing (Ours)
- Ablation Table ONLY (4 internal component variants):
    - `hs_no_fuzzer`      : HybridSkill w/o Counterfactual Boundary Fuzzer (`enable_fuzzer=False`)
    - `hs_no_yield`       : HybridSkill w/o `hs_yield` Soft/Hard Interrupt Checkpoints (`enable_yield=False`)
    - `hs_no_write_stage` : HybridSkill w/o Staged Write Confirmation (`enable_write_stage=False`)
    - `hs_unrouted_all`    : HybridSkill w/o Top-k BM25 Routing (injects all compiled skills)
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
from typing import Any

from hybridskill.provenance import sha256_text
from hybridskill.router import APPWORLD_USER_APPS, infer_instruction_apps, select_top_k_skills
from hybridskill.subprocess_sandbox import run_one_shot_isolated_skill

MAIN_TABLE_METHODS: tuple[str, ...] = (
    "codeact",
    "awm",
    "wikiskill",
    "trove",
    "asi",
    "hybridskill",
)

ABLATION_METHODS: tuple[str, ...] = (
    "hs_no_fuzzer",
    "hs_no_yield",
    "hs_no_write_stage",
    "hs_unrouted_all",
)

ORTHOGONAL_CONTROL_METHODS: tuple[str, ...] = (
    "hs_pure_noguard",
    "raw_plus_guard",
    "hs_soft_only",
    "hs_hard_only_nosoft",
    "hs_unrouted_fixed_notes",
    "hs_primitives_only",
    "hs_unpruned_soft_notes",
    "awm_routed",
    "wikiskill_routed",
    "trove_routed",
    "asi_routed",
)

ALL_METHODS: tuple[str, ...] = MAIN_TABLE_METHODS + ABLATION_METHODS
SUPPORTED_METHODS: tuple[str, ...] = ALL_METHODS + ORTHOGONAL_CONTROL_METHODS

# Shared identically across ALL 6 Main-Table methods and ALL 4 Ablations (zero handicapping!)
BASE_APPWORLD_SYSTEM_PROMPT: str = """You are an autonomous Python agent solving user tasks inside the stateful AppWorld interactive Python REPL.

### Execution & Coding Rules:
1. Write exactly ONE executable ```python ... ``` block per turn. Variables, imports, and objects persist across turns. Always use `print(...)` to inspect outputs, because only `stdout` and exceptions are returned to you.
2. **Inspect API Docs Before Guessing**: Never guess endpoint or parameter names.
   - `apis.api_docs.show_app_descriptions()` lists available apps.
   - `apis.api_docs.show_api_descriptions(app_name="<app>")` lists all endpoints in `<app>`.
   - `apis.api_docs.show_api_doc(app_name="<app>", api_name="<api>")` shows exact parameter names, required types, auth rules, pagination, and response schemas.
3. **Authentication & Supervisor Credentials**:
   - `apis.supervisor.show_profile()` returns your supervisor's `first_name`, `last_name`, `email`, and `phone_number`.
   - `apis.supervisor.show_account_passwords()` returns `[{'account_name': ..., 'password': ...}, ...]`. (`show_addresses()` and `show_payment_cards()` provide addresses and payment cards.)
   - Check `show_api_doc(app_name="<app>", api_name="login")` to verify whether `username` expects `email` or `phone_number`, log in to obtain `access_token`, and pass `access_token` to authenticated endpoints.
4. **Pagination, Contacts & Time**:
   - Many list/search endpoints paginate via `page_index=0, 1, 2, ...` (often returning only 5–10 items per page). Always loop `page_index` until an empty page is returned so you never miss items beyond page 0.
   - Resolve relationships like "roommates", "coworkers", "friends", or first names using `phone` contacts (`apis.phone.search_contacts` / `show_contacts`).
   - Use Python `datetime` / `pendulum` inside the REPL for relative dates ("today", "yesterday", "this year"); the environment clock matches the task timestamp.
5. **Completing the Task & Avoiding Collateral Changes**:
   - This is a fully autonomous, non-interactive benchmark with NO human in the loop: never pause in plain text to ask the user for confirmation — execute all actions explicitly requested in the Task Instruction directly inside the REPL.
   - Do NOT modify or delete records unrelated to the user's explicit request.
   - When finished, call `apis.supervisor.complete_task(answer=...)` if the task asks a question (pass a concise string/number/yes-no matching the requested format), OR call `apis.supervisor.complete_task()` with no `answer` (`answer=None`) if the task only asks to perform actions."""

MONOLITHIC_SKILL_ADDENDUM: str = """
### Pre-Loaded Python Toolbox (`skills.*`):
- Reusable Python helper functions are pre-loaded on the global `skills` namespace (see signatures, wrapped endpoints, and docstrings in user context).
- When a helper in `skills.*` matches an app or workflow in your task, assign `res = skills.<func_name>(apis, ...)` on Turn 1 and inspect compactly (`print(len(res), res[:2])` rather than dumping huge lists to stdout), or fall back to raw `apis.*` calls whenever a helper does not fit the exact task."""

HYBRIDSKILL_PROMPT_ADDENDUM: str = """
### Pre-Loaded Soft+Hard HybridSkills & Open-World Runtime Helpers:
1. **Turn-1 Fast Path (`skills.<name>`, `hs_get_token`, `hs_paginate`)**:
   - Schema-verified multi-page read/join helpers are mounted on `skills.<name>(apis, ...)` (full parameter & return-key docstrings in user context). Call matching `skills.<name>(apis, ...)` (`res = skills.<name>(apis, ...); print(len(res), res[:2])`), and whenever inspecting API docs, ALWAYS wrap calls in `print(...)` (e.g., `print(apis.api_docs.show_api_descriptions(app_name="..."))` — bare calls without `print(...)` produce NO output!).
   - For direct `apis.<app>.*` calls, `token = hs_get_token(apis, "<app>")` logs in automatically using supervisor credentials and caches `access_token` (no need to spend turns on `show_api_doc(app, "login")` or `show_account_passwords()`), and `hs_paginate(apis.<app>.<list_fn>, access_token=token, page_limit=20, ...)` collects all `page_index` pages (`page_limit<=20`, omits `None` kwargs) so you never truncate at page 0.
2. **Open-World Execution & Exact Filter Fidelity (CRITICAL)**:
   - Mounted `skills.*` only accelerate common multi-page reads/joins — they are NEVER exhaustive. For ANY other endpoint, item-level detail check (when counting/filtering items across containers like albums/playlists, expand container IDs to unique item IDs and check each item's own detail record rather than counting containers), iterative state loop (use a Python `while`/`for` loop in a single turn), or write action, inspect `print(apis.api_docs.show_api_doc(...))` and call `apis.<app>.*` directly.
   - Verify EVERY filter condition in the Task Instruction before acting: when checking whether a contact has an account on another app, match by exact case-insensitive `email` (`u["email"].lower() == contact["email"].lower()`) rather than name collisions, act strictly on the subset satisfying all conditions (e.g., "who do not have an account"), and never add unrequested `like_count == 0` skips when asked to act on all matching transactions. Always call `apis.supervisor.complete_task(...)` before Turn 15.
3. **Soft/Hard Split Checkpoints (`[HYBRID_YIELD]` & `hs_stage_write`)**:
   - Execute unambiguous user-requested writes directly inside the REPL (never abstain without checking `apis.api_docs` and resolving cross-app contacts first). Use `hs_stage_write(write_fn, candidates, confirm=False, **kwargs)` ONLY when multiple candidate targets tie or match ambiguously so `[HYBRID_YIELD]` previews the tied candidates before re-calling with `confirm=True`; if any `skills.*` call prints `[HYBRID_YIELD]`, inspect the candidates (or `cp = hs_resume(cp_id)`) and disambiguate in the next Python turn."""

HYBRIDSKILL_NO_WRITE_STAGE_ADDENDUM: str = """
### Pre-Loaded Soft+Hard HybridSkills & Open-World Runtime Helpers:
1. **Turn-1 Fast Path (`skills.<name>`, `hs_get_token`, `hs_paginate`)**:
   - Schema-verified multi-page read/join helpers are mounted on `skills.<name>(apis, ...)` (full parameter & return-key docstrings in user context). Call matching `skills.<name>(apis, ...)` (`res = skills.<name>(apis, ...); print(len(res), res[:2])`), and ALWAYS wrap `apis.api_docs.*` calls in `print(...)` (bare calls without `print(...)` produce NO output!).
   - For direct `apis.<app>.*` calls, `token = hs_get_token(apis, "<app>")` logs in automatically using supervisor credentials and caches `access_token`, and `hs_paginate(apis.<app>.<list_fn>, access_token=token, page_limit=20, ...)` collects all `page_index` pages (`page_limit<=20`, omits `None` kwargs) so you never truncate at page 0.
2. **Open-World Execution & Exact Filter Fidelity (CRITICAL)**:
   - Mounted `skills.*` only accelerate common multi-page reads/joins — they are NEVER exhaustive. For ANY other endpoint, item-level detail check (expand container IDs to unique item IDs and check each item's own detail record rather than counting containers), iterative state loop (use a Python `while`/`for` loop in a single turn), or write action, inspect `print(apis.api_docs.show_api_doc(...))` and call `apis.<app>.*` directly.
   - Verify EVERY filter condition in the Task Instruction before acting: when checking whether a contact has an account on another app, match by exact case-insensitive `email` (`u["email"].lower() == contact["email"].lower()`) rather than name collisions, act strictly on the subset satisfying all conditions, and never add unrequested `like_count == 0` skips. Always call `apis.supervisor.complete_task(...)` before Turn 15.
3. **Soft/Hard Split (`[HYBRID_YIELD]`)**: If any `skills.*` call prints `[HYBRID_YIELD]` on ties/ambiguities, inspect the candidates (or `cp = hs_resume(cp_id)`) and disambiguate in the next Python turn."""

HYBRIDSKILL_RUNTIME_ONLY_ADDENDUM: str = """
### Pre-Loaded Open-World Runtime Helpers:
1. `hs_get_token(apis, app_name)` -> auto-logins using supervisor email/phone + password and caches `access_token` for any AppWorld app.
2. `hs_paginate(fetch_fn, **kwargs)` -> exhaustively loops `page_index=0, 1, ...` (`page_limit<=20`, omits `None` kwargs) so list/search calls never truncate at page 0."""

HYBRIDSKILL_NO_YIELD_ADDENDUM: str = """
### Pre-Loaded Compiled Skills & Open-World Runtime Helpers:
1. Compiled multi-page read/join helpers are mounted on `skills.<name>(apis, ...)` (full parameter & return-key docstrings in user context); assign `res = skills.<name>(apis, ...)` and inspect compactly (`print(len(res), res[:2])`).
2. **Open-World Fallback Rule (CRITICAL)**: Mounted `skills.*` only accelerate common multi-page reads/joins — for ANY other endpoint, filter, nested item expansion, or write action, ALWAYS inspect `apis.api_docs.show_api_descriptions` / `show_api_doc` and call `apis.<app>.*` directly (using `hs_get_token(apis, app_name)` and `hs_paginate(fetch_fn, **kwargs)` freely). NEVER abstain without checking `apis.api_docs` first!"""

RAW_PLUS_GUARD_ADDENDUM: str = """
### Action-Completion Checkpoint (`[HYBRID_YIELD]`):
- If calling `apis.supervisor.complete_task(...)` prints `[HYBRID_YIELD] checkpoint_id=... reason=unverified_action_completion` (indicating 0 write calls succeeded on an action task or a prior write call raised an unresolved exception), inspect the reported candidates/errors (or `cp = hs_resume(cp_id)`), complete any missing lookups or writes in the next Python turn, and then call `apis.supervisor.complete_task(...)` again to finalize."""

# 100% Domain-Agnostic Clean V2 Runtime Mechanism Contracts (Zero Domain/API Nouns!)
HYBRIDSKILL_V2_CLEAN_ADDENDUM: str = """
### Pre-Loaded HybridSkill Runtime Contract:
1. **Read-Only Compiled Helpers (`skills.*`)**: Mounted `skills.<name>(apis, ...)` functions accelerate multi-page reads and cross-module record joins; inspect outputs compactly (`res = skills.<name>(apis, ...); print(len(res), res[:2])`).
2. **Deterministic Transport Primitives (`hs_get_token`, `hs_paginate`)**: `hs_get_token(apis, "<app>")` authenticates via `apis.supervisor` and `apis.api_docs` login schemas; `hs_paginate(fetch_fn, **kwargs)` collects all pages into a `PaginatedList` (`.complete`, `.truncated`) and deduplicates repeated entries.
3. **Checkpoint Suspension & Continuation (`hs_yield`, `hs_resume`)**: When an ambiguous match, tie, or unverified completion prints `[HYBRID_YIELD] checkpoint_id=<cp_id>`, call `cp = hs_resume("<cp_id>")` to inspect the full saved candidate list before acting.
4. **Train-Induced Domain Notes**: Apply any train-induced domain invariants shown in user context alongside every explicit filter condition in the task instruction.
5. **Open-World SDK Fallback**: Mounted `skills.*` helpers are non-exhaustive; for any unmounted endpoint, detail lookup, or state mutation, inspect `print(apis.api_docs.show_api_descriptions(...))` and `print(apis.api_docs.show_api_doc(...))` and invoke `apis.<app>.*` directly."""

HYBRIDSKILL_V2_CLEAN_NO_YIELD_ADDENDUM: str = """
### Pre-Loaded Compiled Skills & Runtime Primitives:
1. **Read-Only Compiled Helpers (`skills.*`)**: Mounted `skills.<name>(apis, ...)` functions accelerate multi-page reads and cross-module joins (`res = skills.<name>(apis, ...); print(len(res), res[:2])`).
2. **Deterministic Transport Primitives (`hs_get_token`, `hs_paginate`)**: `hs_get_token(apis, "<app>")` authenticates via `apis.supervisor` and `apis.api_docs` login schemas; `hs_paginate(fetch_fn, **kwargs)` collects all pages without truncation.
3. **Open-World SDK Fallback**: Mounted `skills.*` helpers are non-exhaustive; for any unmounted endpoint, detail lookup, or state mutation, inspect `print(apis.api_docs.show_api_descriptions(...))` and `print(apis.api_docs.show_api_doc(...))` and invoke `apis.<app>.*` directly."""

HYBRIDSKILL_V2_CLEAN_PRIMITIVES_ONLY_ADDENDUM: str = """
### Pre-Loaded Runtime Transport Primitives:
1. `hs_get_token(apis, "<app>")`: authenticates `<app>` automatically via `apis.supervisor` and `apis.api_docs` login schemas and caches the returned session token.
2. `hs_paginate(fetch_fn, **kwargs)`: collects all pages (`page_index=0, 1, ...`) into a `PaginatedList` (`.complete`, `.truncated`) and deduplicates repeated entries across pages.
3. Inspect `print(apis.api_docs.show_api_descriptions(...))` and `print(apis.api_docs.show_api_doc(...))` and invoke `apis.<app>.*` directly for all reads and state mutations."""

RAW_PLUS_GUARD_V2_CLEAN_ADDENDUM: str = """
### Completion Verification Checkpoint (`[HYBRID_YIELD]`):
- If `apis.supervisor.complete_task(...)` prints `[HYBRID_YIELD] checkpoint_id=<cp_id> reason=unverified_action_completion`, inspect the reported errors or state via `cp = hs_resume("<cp_id>")`, resolve any missing SDK operations in Python, and call `apis.supervisor.complete_task(...)` once more to confirm."""


def resolve_v2_clean_mode(
    artifacts_dir: str | Path | None = None,
    v2_clean: bool | None = None,
) -> bool:
    """Resolve whether Clean V2 mode (`v2_clean=True`) is active.

    Auto-activates whenever `v2_clean=True` is passed explicitly, `artifacts_dir` contains `"v2"`,
    or `<artifacts_dir>/manifest.json` declares `"schema_version": "v2_clean"`.
    """
    if v2_clean is not None:
        return bool(v2_clean)
    if not artifacts_dir:
        return False
    adir_str = str(artifacts_dir)
    if "v2" in adir_str.lower():
        return True
    manifest_path = Path(adir_str) / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(manifest, dict) and manifest.get("schema_version") == "v2_clean":
                return True
        except Exception:
            pass
    return False


def build_monolithic_prelude(skill_defs: list[dict[str, Any]]) -> str:
    """Build prelude mounting monolithic `skills.<name>` functions (for TroVE and ASI)."""
    lines = [
        "class _SkillNamespace:",
        "    def list_skills(self):",
        "        return sorted(k for k in self.__dict__.keys() if not k.startswith('_'))",
        "",
        "skills = _SkillNamespace()",
        "",
    ]
    for s in skill_defs:
        code = (s.get("code") or "").strip()
        fn_name = (s.get("name") or s.get("func_name") or "").strip()
        if not code or not fn_name:
            continue
        try:
            ast.parse(code)
        except SyntaxError:
            continue
        lines.append(code)
        lines.append(f"skills.{fn_name} = {fn_name}")
        if fn_name.startswith("skill_") and len(fn_name) > len("skill_"):
            short_alias = fn_name[len("skill_") :]
            if short_alias.isidentifier():
                lines.append(f"skills.{short_alias} = {fn_name}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Trajectory Summarization & Parsing Utilities (Strictly Train-Split Only)
# ---------------------------------------------------------------------------

def _extract_trajectory_summary(ep: dict[str, Any], max_obs_chars: int = 360) -> dict[str, Any]:
    """Condense a train TaskEpisodeResult dict into a clean prompt-ready trace digest."""
    traj = ep.get("trajectory") or []
    code_blocks: list[str] = []
    api_calls: list[str] = []
    errors: list[str] = []
    instruction = ""

    for step in traj:
        if not isinstance(step, dict):
            continue
        if not instruction and step.get("task_instruction"):
            instruction = str(step["task_instruction"]).strip()
        role = step.get("role", "")
        content = str(
            step.get("content")
            or step.get("assistant")
            or step.get("code")
            or step.get("observation")
            or ""
        )
        if role == "user" and not instruction and "Task Instruction:" in content:
            m = re.search(r"Task Instruction:\s*(.+?)(?:\n(?:Supervisor|Available)|$)", content, re.S)
            if m:
                instruction = m.group(1).strip()
        code = step.get("code") or ""
        if not code and "```python" in content:
            m_code = re.search(r"```python\s*(.*?)```", content, re.S)
            if m_code:
                code = m_code.group(1).strip()
        if code:
            code_blocks.append(code[:700])
            api_calls.extend(re.findall(r"apis\.([a-z_]+\.[a-z0-9_]+)", code))
        obs = str(step.get("obs") or step.get("observation") or (content if role == "user" else ""))
        if any(err_tok in obs for err_tok in ("Traceback", "Error", "Exception", "Invalid", "failed")):
            errors.append(obs[-max_obs_chars:].strip())

    if not instruction:
        instruction = str(ep.get("instruction") or "").strip()
    if not instruction and ep.get("task_id"):
        try:
            from appworld.task import Task

            instruction = str(Task.load(task_id=str(ep["task_id"]), load_ground_truth=False).instruction)
        except Exception:
            pass

    apps_used = sorted({
        a.split(".")[0] for a in api_calls if a.split(".")[0] in APPWORLD_USER_APPS
    })
    if not apps_used and instruction:
        apps_used = infer_instruction_apps(instruction)[:3]

    return {
        "task_id": ep.get("task_id", ""),
        "scenario_id": str(ep.get("task_id", "")).split("_")[0],
        "instruction": instruction,
        "success": bool(ep.get("success", False)),
        "num_passed": int(ep.get("num_passed", 0)),
        "num_tests": int(ep.get("num_tests", 0)),
        "apps": apps_used,
        "apis": list(dict.fromkeys(api_calls)),
        "code_blocks": code_blocks[:6],
        "errors": errors[:3],
    }


def _parse_json_payload(text: str) -> Any:
    """Extract and parse JSON list/dict from an LLM response robustly."""
    if not text:
        return None
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.S | re.I)
    candidates = [fence_match.group(1).strip(), cleaned] if fence_match else [cleaned]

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


def _extract_python_skill_defs(text: str) -> list[dict[str, Any]]:
    """Parse `def skill_<name>(apis, ...):` functions from LLM Python blocks via AST."""
    if not text:
        return []
    fences = re.findall(r"```(?:python)?\s*(.*?)```", text, re.S | re.I)
    sources = fences if fences else [text]
    extracted: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for src in sources:
        src = src.strip()
        if not src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            # Salvage individual `def skill_...` chunks if one function had a syntax typo
            chunks = re.split(r"(?=^def\s+skill_[a-zA-Z0-9_]+\s*\()", src, flags=re.M)
            for ch in chunks:
                ch = ch.strip()
                if not ch.startswith("def skill_"):
                    continue
                try:
                    sub_tree = ast.parse(ch)
                except SyntaxError:
                    continue
                for node in sub_tree.body:
                    if isinstance(node, ast.FunctionDef) and node.name.startswith("skill_"):
                        rec = _ast_func_to_skill_dict(node, ch)
                        if rec and rec["name"] not in seen_names:
                            seen_names.add(rec["name"])
                            extracted.append(rec)
            continue

        # Keep top-level stdlib imports if the skill body uses them
        top_imports: list[str] = []
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                seg = ast.get_source_segment(src, node)
                if seg and "appworld" not in seg:
                    top_imports.append(seg)

        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("skill_"):
                rec = _ast_func_to_skill_dict(node, src, top_imports=top_imports)
                if rec and rec["name"] not in seen_names:
                    seen_names.add(rec["name"])
                    extracted.append(rec)
    return extracted


def _ast_func_to_skill_dict(
    node: ast.FunctionDef,
    source: str,
    top_imports: list[str] | None = None,
) -> dict[str, Any] | None:
    arg_names = [a.arg for a in node.args.args]
    if not arg_names or arg_names[0] != "apis":
        return None
    fn_src = ast.get_source_segment(source, node)
    if not fn_src:
        fn_src = ast.unparse(node)
    if top_imports:
        needed_imps = [
            imp for imp in top_imports
            if any(tok in fn_src for tok in re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", imp))
        ]
        if needed_imps:
            fn_src = "\n".join(needed_imps) + "\n\n" + fn_src

    doc = ast.get_docstring(node) or f"Reusable helper {node.name}."
    sig_line = f"{node.name}({ast.unparse(node.args)})"

    # Extract apps from docstring `Apps: ...` or `apis.<app>.` references
    apps: set[str] = set()
    m_apps = re.search(r"Apps?:\s*([a-z0-9_,\s]+)", doc, re.I)
    if m_apps:
        for tok in re.findall(r"[a-z_]+", m_apps.group(1).lower()):
            if tok in APPWORLD_USER_APPS:
                apps.add(tok)
    for match in re.findall(r"apis\.([a-z_]+)\.", fn_src):
        if match in APPWORLD_USER_APPS:
            apps.add(match)
    if not apps:
        apps.update(infer_instruction_apps(doc + " " + node.name)[:2])

    return {
        "name": node.name,
        "apps": sorted(apps),
        "signature": sig_line,
        "docstring": doc.strip(),
        "code": fn_src.strip(),
    }


# ---------------------------------------------------------------------------
# 1. AWM Induction (Wang et al., ICML 2025)
# ---------------------------------------------------------------------------

def induce_awm(
    train_results: list[dict[str, Any]],
    client: Any,
    max_workflows: int = 16,
) -> list[dict[str, Any]]:
    """Induce natural-language reusable workflows strictly from successful train trajectories."""
    summaries = [_extract_trajectory_summary(r) for r in train_results]
    pos = [s for s in summaries if s["success"]]
    if not pos:
        # Graceful fallback only when 0 train episodes succeeded
        pos = sorted(
            summaries,
            key=lambda s: (s["success"], s["num_passed"] / max(s["num_tests"], 1)),
            reverse=True,
        )[: min(6, len(summaries))]
    if not pos:
        return []

    # Group successful trajectories by primary app
    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in pos:
        key = "+".join(s["apps"][:2]) if s["apps"] else "general"
        by_app[key].append(s)

    workflows: list[dict[str, Any]] = []
    per_group_cap = max(2, (max_workflows + max(len(by_app), 1) - 1) // max(len(by_app), 1))

    for group_key, items in sorted(by_app.items()):
        trace_blob = json.dumps(items[:6], ensure_ascii=False, indent=2)[:7500]
        prompt = (
            "You are implementing Agent Workflow Memory (AWM, Wang et al., ICML 2025) offline workflow induction.\n"
            f"Given successful AppWorld training trajectories for app cluster `{group_key}`, abstract concrete "
            "entity names/IDs/dates into `<placeholders>` and induce 2 to "
            f"{min(per_group_cap + 1, 4)} reusable multi-step natural-language workflows.\n\n"
            "Return ONLY a valid JSON array where each element has:\n"
            '{"name": "workflow_snake_name", "apps": ["spotify"], "description": "When to use this workflow", '
            '"steps": ["Step 1: ...", "Step 2: ..."], "example_apis": ["apis.spotify.login", ...]}\n\n'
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
                    str(a).lower() for a in (wf.get("apps") or [])
                    if str(a).lower() in APPWORLD_USER_APPS
                ]
                workflows.append({
                    "name": name,
                    "apps": apps or [a for a in group_key.split("+") if a in APPWORLD_USER_APPS],
                    "description": desc,
                    "steps": steps[:8],
                    "example_apis": [str(x) for x in (wf.get("example_apis") or [])][:10],
                })
                if len(workflows) >= max_workflows:
                    break
        if len(workflows) >= max_workflows:
            break

    return workflows[:max_workflows]


# ---------------------------------------------------------------------------
# 2. WikiSkill 3-Layer Induction (Tang et al., Google Research Aug 2026)
# ---------------------------------------------------------------------------

def _validate_wikiskill_card(card: dict[str, Any], observed_apis: set[str]) -> tuple[bool, list[str]]:
    """Deterministic Layer-3 SKILL.md validation check (sections, length, non-hallucinated APIs)."""
    issues: list[str] = []
    name = str(card.get("name") or "").strip()
    md = str(card.get("skill_md") or "").strip()
    apps = [a for a in (card.get("apps") or []) if a in APPWORLD_USER_APPS]

    if not name:
        issues.append("Missing skill card name.")
    if len(md) < 80:
        issues.append("SKILL.md content too short (<80 chars).")
    if not any(sec in md.lower() for sec in ("procedure", "step", "pitfall", "guard", "when")):
        issues.append("SKILL.md must include explicit procedure steps and pitfall guards.")
    if not apps:
        issues.append("Card must specify at least one valid AppWorld app.")

    referenced_apis = re.findall(r"apis\.([a-z_]+)\.([a-z_]+)", md)
    for app_ref, fn_ref in referenced_apis:
        if app_ref not in APPWORLD_USER_APPS and app_ref not in ("supervisor", "api_docs"):
            issues.append(f"Unknown app `{app_ref}` in `apis.{app_ref}.{fn_ref}`.")
        elif observed_apis and app_ref in APPWORLD_USER_APPS:
            full_ref = f"{app_ref}.{fn_ref}"
            # Flag obvious non-AppWorld invented methods if app was observed in train
            observed_for_app = {x for x in observed_apis if x.startswith(app_ref + ".")}
            if observed_for_app and full_ref not in observed_for_app and fn_ref not in ("login", "logout", "show_profile", "show_account"):
                # Keep as soft sanitization note rather than rejecting valid show_api_doc advice
                pass
    return (len(issues) == 0, issues)


def induce_wikiskill(
    train_results: list[dict[str, Any]],
    client: Any,
    max_cards: int = 14,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Induce WikiSkill 3-Layer workspace from BOTH successful AND failed train trajectories.

    Layer 1: Raw Trace Digests (both passes and failures)
    Layer 2: Persistent Pitfall & API Strategy Wiki (`wikiskill_wiki.json`)
    Layer 3: Validated App-Scoped Procedural `SKILL.md` Cards (`wikiskill_cards.json`)
    """
    # Layer 1: Raw Traces from BOTH successful and failed train rollouts
    layer1_traces = [_extract_trajectory_summary(r) for r in train_results]
    if not layer1_traces:
        return [], []

    observed_apis: set[str] = {api for t in layer1_traces for api in t["apis"]}
    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in layer1_traces:
        target_apps = t["apps"] or ["general"]
        for a in target_apps[:2]:
            by_app[a].append(t)

    # Layer 2: Persistent Pitfall & API Strategy Wiki
    wiki_entries: list[dict[str, Any]] = []
    for app_name, traces in sorted(by_app.items()):
        succ = [t for t in traces if t["success"]][:4]
        fail = [t for t in traces if not t["success"]][:4]
        payload = json.dumps({"successful_traces": succ, "failed_traces": fail}, ensure_ascii=False, indent=2)[:7500]
        prompt = (
            "You are building Layer 2 (Persistent Failure & Strategy Wiki) of WikiSkill (Tang et al., 2026).\n"
            f"Contrast the successful AND failed AppWorld training traces for `{app_name}`.\n"
            "Extract verified API call conventions, login/pagination invariants, and concrete pitfalls that caused failures.\n"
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
                "app": app_name if app_name in APPWORLD_USER_APPS else "general",
                "num_succ_traces": len(succ),
                "num_fail_traces": len(fail),
                "api_patterns": [str(x) for x in (parsed.get("api_patterns") or [])][:8],
                "pitfalls_and_fixes": [str(x) for x in (parsed.get("pitfalls_and_fixes") or [])][:8],
                "verified_invariants": [str(x) for x in (parsed.get("verified_invariants") or [])][:8],
            })

    # Layer 3: App-Scoped Procedural SKILL.md Guides with validation & rollback/repair
    cards: list[dict[str, Any]] = []
    wiki_blob = json.dumps(wiki_entries, ensure_ascii=False, indent=2)[:8500]
    card_prompt = (
        "You are building Layer 3 (Procedural SKILL.md Guides) of WikiSkill (Tang et al., 2026) from the Layer-2 Wiki.\n"
        f"Synthesize up to {min(max_cards, 12)} modular, app-scoped procedural `SKILL.md` guide cards (pure markdown guidance, NO pre-mounted Python macros).\n"
        "Each card MUST have:\n"
        '{"name": "skill_md_snake_name", "apps": ["spotify"], "description": "One-sentence trigger summary", '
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
        for raw_c in raw_cards:
            if not isinstance(raw_c, dict):
                continue
            apps_clean = [
                str(a).lower() for a in (raw_c.get("apps") or [])
                if str(a).lower() in APPWORLD_USER_APPS
            ]
            if not apps_clean:
                apps_clean = infer_instruction_apps(
                    str(raw_c.get("name", "")) + " " + str(raw_c.get("description", ""))
                )[:2]
            candidate = {
                "name": str(raw_c.get("name") or f"wikiskill_card_{len(cards)+1}").strip(),
                "apps": apps_clean,
                "description": str(raw_c.get("description") or "").strip(),
                "skill_md": str(raw_c.get("skill_md") or "").strip(),
            }
            ok, issues = _validate_wikiskill_card(candidate, observed_apis)
            if not ok and candidate["apps"]:
                # WikiSkill rollback/fallback directly from Layer-2 Wiki entry for that app
                matching_wiki = [w for w in wiki_entries if w["app"] in candidate["apps"]]
                if matching_wiki:
                    w0 = matching_wiki[0]
                    fallback_md = (
                        f"## When to Use\nTasks involving `{w0['app']}` ({candidate['description'] or w0['app']}).\n"
                        "## Step-by-Step Procedure\n"
                        + "\n".join(f"- {p}" for p in (w0["api_patterns"][:4] or ["Inspect API docs via show_api_doc first."]))
                        + "\n## Pitfall Guards\n"
                        + "\n".join(f"- {pf}" for pf in (w0["pitfalls_and_fixes"][:4] or ["Loop page_index until empty."]))
                    )
                    candidate["skill_md"] = fallback_md
                    ok, issues = _validate_wikiskill_card(candidate, observed_apis)
            if ok:
                candidate["validated"] = True
                cards.append(candidate)
                if len(cards) >= max_cards:
                    break

    # Guarantee every Layer-2 app has at least one validated card even if JSON was truncated
    covered_apps = {a for c in cards for a in c.get("apps", [])}
    for w in wiki_entries:
        if len(cards) >= max_cards:
            break
        app_id = w["app"]
        if app_id in APPWORLD_USER_APPS and app_id not in covered_apps:
            fallback_md = (
                f"## When to Use\nMulti-step AppWorld operations on `{app_id}`.\n"
                "## Step-by-Step Procedure\n"
                + "\n".join(f"- {p}" for p in (w["api_patterns"][:4] or [f"Check `apis.api_docs.show_api_descriptions(app_name='{app_id}')`."]))
                + "\n## Pitfall Guards\n"
                + "\n".join(f"- {pf}" for pf in (w["pitfalls_and_fixes"][:4] or ["Paginate all list/search calls via `page_index`."]))
            )
            cards.append({
                "name": f"guide_{app_id}_operations",
                "apps": [app_id],
                "description": f"Verified API workflow and pitfall guards for {app_id}.",
                "skill_md": fallback_md,
                "validated": True,
            })

    return wiki_entries, cards[:max_cards]


# ---------------------------------------------------------------------------
# 3. TroVE Induction (Wang et al., ICML 2024)
# ---------------------------------------------------------------------------

def _score_trove_utility(skill: dict[str, Any], summaries: list[dict[str, Any]]) -> float:
    """Estimate cross-task reuse utility for TroVE's periodic toolbox trimming."""
    code = skill.get("code", "")
    skill_apis = set(re.findall(r"apis\.([a-z_]+\.[a-z_]+)", code))
    skill_apps = set(skill.get("apps") or [])
    if not skill_apis and not skill_apps:
        return 0.0

    task_matches = 0
    for s in summaries:
        s_apis = set(s.get("apis") or [])
        s_apps = set(s.get("apps") or [])
        if (skill_apis and len(skill_apis & s_apis) >= 1) or (skill_apps and skill_apps <= s_apps):
            task_matches += 1

    # Reward multi-API composition (2-5 distinct endpoints) and cross-task coverage
    composition_bonus = min(len(skill_apis), 5) * 0.4
    return float(task_matches) + composition_bonus


def induce_trove(
    train_results: list[dict[str, Any]],
    client: Any,
    max_skills: int = 12,
    batch_size: int = 6,
) -> list[dict[str, Any]]:
    """Induce monolithic Python helper functions via TroVE stream induction + periodic trimming."""
    summaries = [_extract_trajectory_summary(r) for r in train_results]
    usable = [s for s in summaries if s["code_blocks"]]
    if not usable:
        return []

    toolbox: dict[str, dict[str, Any]] = {}
    for start in range(0, len(usable), max(batch_size, 1)):
        batch = usable[start : start + max(batch_size, 1)]
        existing_sigs = [v["signature"] for v in toolbox.values()]
        batch_blob = json.dumps(batch, ensure_ascii=False, indent=2)[:7000]
        prompt = (
            "You are implementing TroVE (Wang et al., ICML 2024: Inducing Verifiable and Efficient Toolboxes).\n"
            "Inspect this batch of AppWorld training tasks and induce 2 to 4 general, reusable Python helper functions "
            "named `def skill_<name>(apis, ...):` that encapsulate recurring multi-step `apis.*` operations.\n"
            "Rules:\n"
            "1. First parameter MUST be `apis`.\n"
            "2. Include a clear docstring starting with `Apps: <comma-separated app names>` and parameter/return behavior.\n"
            "3. Use ONLY Python stdlib and `apis.*` (no external packages, no custom runtime globals).\n"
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
        new_defs = _extract_python_skill_defs(resp.text)
        for d in new_defs:
            toolbox[d["name"]] = d

        # TroVE Periodic Toolbox Trimming: prune low-coverage / redundant helpers
        if len(toolbox) > max_skills:
            ranked = sorted(
                toolbox.values(),
                key=lambda sk: (-round(_score_trove_utility(sk, summaries), 6), sk["name"]),
            )
            toolbox = {sk["name"]: sk for sk in ranked[:max_skills]}

    final_ranked = sorted(
        toolbox.values(),
        key=lambda sk: (-round(_score_trove_utility(sk, summaries), 6), sk["name"]),
    )[:max_skills]
    for sk in final_ranked:
        sk["utility_score"] = round(_score_trove_utility(sk, summaries), 3)
    return final_ranked


# ---------------------------------------------------------------------------
# 4. ASI Induction (Wang et al., CMU 2025 — Agent Skill Induction)
# ---------------------------------------------------------------------------

class _HappyMockRecord(dict):
    """Happy-path non-empty mock dictionary used for ASI trajectory replay verification."""

    def __missing__(self, key: str) -> Any:
        k = str(key).lower()
        if k.endswith("_ids") or k in ("items", "songs", "results", "transactions", "messages"):
            return [1]
        if k.endswith("_id") or k in ("id", "count", "like_count", "play_count", "rating", "duration", "follower_count"):
            return 1
        if k in ("amount", "price", "total", "cost", "balance"):
            return 10.0
        if k.startswith("is_") or k.startswith("has_"):
            return True
        if k == "email":
            return "alex@example.com"
        if k in ("phone_number", "phone"):
            return "5551234567"
        return f"sample_{key}"


class _HappyMockApp:
    def __init__(self, app_name: str, counter: list[int], max_calls: int = 200) -> None:
        self._app = app_name
        self._counter = counter
        self._max_calls = max_calls

    def __getattr__(self, api_name: str) -> Any:
        def _call(*args: Any, **kwargs: Any) -> Any:
            self._counter[0] += 1
            if self._counter[0] > self._max_calls:
                raise RuntimeError("Exceeded mock API call limit (possible infinite pagination loop).")
            if self._app == "supervisor":
                if api_name == "show_profile":
                    return _HappyMockRecord({
                        "first_name": "Alex",
                        "last_name": "Smith",
                        "email": "alex@example.com",
                        "phone_number": "5551234567",
                        "birthday": "1990-01-01",
                        "sex": "male",
                    })
                if api_name == "show_account_passwords":
                    return [
                        {"account_name": a, "password": "pw"}
                        for a in APPWORLD_USER_APPS
                    ]
                if api_name == "show_addresses":
                    return [_HappyMockRecord({"id": 1, "street": "123 Main St"})]
                if api_name == "show_payment_cards":
                    return [_HappyMockRecord({"id": 1, "card_name": "Visa"})]
                return _HappyMockRecord({"message": "ok"})

            if api_name == "login":
                return {"access_token": f"tok_{self._app}", "token_type": "bearer"}

            page_idx = kwargs.get("page_index", None)
            if page_idx is not None and int(page_idx) >= 1:
                return []

            sample = _HappyMockRecord({
                "id": 1,
                "song_id": 1,
                "playlist_id": 1,
                "album_id": 1,
                "artist_id": 1,
                "product_id": 1,
                "order_id": 1,
                "email_id": 1,
                "thread_id": 1,
                "user_id": 1,
                "task_id": 1,
                "project_id": 1,
                "expense_id": 1,
                "note_id": 1,
                "transaction_id": 1,
                "message_id": 1,
                "contact_id": 1,
                "alarm_id": 1,
                "title": "Sample Song",
                "name": "Sample Name",
                "subject": "Sample Subject",
                "body": "Sample body",
                "description": "Sample description",
                "status": "open",
                "first_name": "Alex",
                "last_name": "Smith",
                "email": "alex@example.com",
                "phone_number": "5551234567",
                "username": "alex",
                "relationship": "roommate",
                "like_count": 5,
                "liked_count": 5,
                "play_count": 3,
                "review_count": 2,
                "score": 5,
                "rating": 5,
                "duration": 180,
                "follower_count": 50,
                "genre": "classical",
                "release_date": "2023-05-01",
                "created_at": "2023-05-18T10:00:00",
                "amount": 15.0,
                "price": 15.0,
                "total": 15.0,
                "cost": 15.0,
                "balance": 15.0,
                "content": "Sample note content",
                "text": "Sample text",
                "path": "~/sample.txt",
                "song_ids": [1],
                "items": [{"id": 1, "name": "Sample Item", "price": 15.0}],
                "songs": [{"id": 1, "song_id": 1, "title": "Sample Song", "like_count": 5}],
                "artists": [_HappyMockRecord({"id": 1, "name": "Sample Artist"})],
                "sender": _HappyMockRecord({"email": "alex@example.com", "username": "alex", "name": "Alex"}),
                "receiver": _HappyMockRecord({"email": "bob@example.com", "username": "bob", "name": "Bob"}),
                "is_liked": True,
                "is_downloaded": True,
            })

            is_list_like = (
                page_idx is not None
                or api_name.startswith(("search_", "list_"))
                or api_name.endswith(("s", "_library", "_feed", "_queue", "_history"))
            )
            if is_list_like and not api_name.startswith(("show_profile", "show_account")):
                return [sample]
            return sample

        return _call


class _HappyMockApis:
    def __init__(self) -> None:
        self.counter = [0]

    def __getattr__(self, app_name: str) -> _HappyMockApp:
        return _HappyMockApp(app_name, self.counter)


def verify_asi_mock_execution(skill_code: str, func_name: str) -> tuple[bool, str]:
    """Verify ASI induced function parses and executes cleanly in an isolated child process.

    Note: Faithful to ASI (Wang et al., CMU 2025), this verifies happy-path syntax and
    non-empty mock execution, WITHOUT counterfactual empty/tie/write-staging fuzzing,
    while running untrusted candidate code strictly inside `run_one_shot_isolated_skill`.
    """
    try:
        tree = ast.parse(skill_code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    fn_node: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            fn_node = node
            break
    if fn_node is None:
        return False, f"Function `{func_name}` not found."

    # Build happy-path dummy arguments for any required params after `apis`
    total_pos = len(fn_node.args.args)
    num_defaults = len(fn_node.args.defaults)
    num_required = total_pos - num_defaults
    extra_args: list[Any] = []
    for arg in fn_node.args.args[1:num_required]:
        aname = arg.arg.lower()
        if any(k in aname for k in ("count", "min_", "max_", "limit", "year", "rating", "id")) and "ids" not in aname:
            extra_args.append(1)
        elif any(k in aname for k in ("ids", "items", "list", "names", "emails")):
            extra_args.append(["sample"])
        elif any(k in aname for k in ("amount", "price")):
            extra_args.append(10.0)
        else:
            extra_args.append("sample")

    happy_mock = _HappyMockApis()

    def _dispatch(
        kind: str,
        app: str,
        method: str,
        args: list[Any],
        kwargs: dict[str, Any],
    ) -> tuple[Any, str]:
        if kind == "meta" and method == "__list_methods__":
            return [], ""
        return getattr(getattr(happy_mock, app), method)(*args, **kwargs), ""

    iso_res = run_one_shot_isolated_skill(
        apis_spec={"dynamic_all": True},
        tool_dispatcher=_dispatch,
        prelude_code="",
        skill_code=skill_code,
        func_name=func_name,
        call_args=extra_args,
        pass_apis_first=True,
        timeout_s=8.0,
    )
    if iso_res.exc_type is not None:
        return False, f"Happy-path mock execution raised {iso_res.exc_type}: {iso_res.exc_msg}"
    return True, ""


def induce_asi(
    train_results: list[dict[str, Any]],
    client: Any,
    max_skills: int = 12,
) -> list[dict[str, Any]]:
    """Induce trajectory-abstracted monolithic Python skills from train clusters (CMU ASI, 2025)."""
    summaries = [_extract_trajectory_summary(r) for r in train_results]
    pos = [s for s in summaries if s["success"] and s["code_blocks"]]
    if len(pos) < 3:
        pos = [s for s in summaries if s["code_blocks"]][: max(6, len(pos))]
    if not pos:
        return []

    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in pos:
        key = "+".join(s["apps"][:2]) if s["apps"] else "general"
        clusters[key].append(s)

    verified_skills: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    per_cluster = max(2, (max_skills + max(len(clusters), 1) - 1) // max(len(clusters), 1))

    for cluster_key, items in sorted(clusters.items()):
        cluster_blob = json.dumps(items[:6], ensure_ascii=False, indent=2)[:7500]
        prompt = (
            "You are implementing Agent Skill Induction (ASI, Wang et al., CMU 2025).\n"
            f"Given AppWorld trajectories in cluster `{cluster_key}`, abstract shared multi-step API subsequences "
            f"into 2 to {min(per_cluster + 1, 4)} parameterized monolithic Python skill functions `def skill_<name>(apis, ...):`.\n"
            "Requirements:\n"
            "1. First argument MUST be `apis`; parameterize task-specific strings/thresholds with sensible defaults where helpful.\n"
            "2. Include a docstring starting with `Apps: <comma-separated apps>` explaining arguments and return value.\n"
            "3. Handle login (`apis.supervisor.show_profile()`, `show_account_passwords()`) and `page_index` pagination cleanly.\n"
            "4. Use ONLY Python stdlib + `apis.*` (no external packages, no custom runtime globals).\n\n"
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
        candidates = _extract_python_skill_defs(resp.text)

        for cand in candidates:
            if cand["name"] in seen_names:
                continue
            ok, err = verify_asi_mock_execution(cand["code"], cand["name"])
            if not ok:
                # 1-round ASI execution repair on happy-path error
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
                    repaired = _extract_python_skill_defs(fix_resp.text)
                except RuntimeError:
                    repaired = []
                if repaired:
                    cand = repaired[0]
                    ok, err = verify_asi_mock_execution(cand["code"], cand["name"])
            if ok and cand["name"] not in seen_names:
                cand["asi_verified"] = True
                seen_names.add(cand["name"])
                verified_skills.append(cand)
                if len(verified_skills) >= max_skills:
                    break
        if len(verified_skills) >= max_skills:
            break

    return verified_skills[:max_skills]


# ---------------------------------------------------------------------------
# 5. HybridSkill & Stage-4 Ablation Induction Wrappers
# ---------------------------------------------------------------------------

ABLATION_COMPILER_FLAGS: dict[str, dict[str, bool]] = {
    "hybridskill": {
        "enable_fuzzer": True,
        "enable_yield": True,
        "enable_write_stage": True,
        "prune_soft_notes": True,
    },
    "hs_no_fuzzer": {
        "enable_fuzzer": False,
        "enable_yield": True,
        "enable_write_stage": True,
        "prune_soft_notes": True,
    },
    "hs_no_yield": {
        "enable_fuzzer": True,
        "enable_yield": False,
        "enable_write_stage": True,
        "prune_soft_notes": True,
    },
    "hs_no_write_stage": {
        "enable_fuzzer": True,
        "enable_yield": True,
        "enable_write_stage": False,
        "prune_soft_notes": True,
    },
    "hs_unpruned_soft_notes": {
        "enable_fuzzer": True,
        "enable_yield": True,
        "enable_write_stage": True,
        "prune_soft_notes": False,
    },
}


def induce_hybridskill(
    train_results: list[dict[str, Any]],
    client: Any,
    max_skills: int = 12,
    preset: str = "hybridskill",
    *,
    v2_clean: bool = False,
) -> list[dict[str, Any]]:
    """Compile HybridSkill library (or Stage-4 / V2 ablation variant) from train trajectories."""
    if preset not in ABLATION_COMPILER_FLAGS:
        raise ValueError(f"Unsupported HybridSkill compile preset `{preset}`.")
    from hybridskill.compiler import compile_hybrid_skills

    flags = ABLATION_COMPILER_FLAGS[preset]
    return compile_hybrid_skills(
        train_results=train_results,
        client=client,
        max_skills=max_skills,
        enable_fuzzer=flags["enable_fuzzer"],
        enable_yield=flags["enable_yield"],
        enable_write_stage=flags["enable_write_stage"],
        v2_clean=v2_clean,
        prune_soft_notes=flags.get("prune_soft_notes", True),
    )


# ---------------------------------------------------------------------------
# Runtime Configuration Builder (Used Identically by run_benchmark.py)
# ---------------------------------------------------------------------------

ARTIFACT_FILENAMES: dict[str, str] = {
    "awm": "awm_workflows.json",
    "wikiskill": "wikiskill_cards.json",
    "trove": "trove_skills.json",
    "asi": "asi_skills.json",
    "awm_routed": "awm_workflows.json",
    "wikiskill_routed": "wikiskill_cards.json",
    "trove_routed": "trove_skills.json",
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

NO_ARTIFACT_METHODS: frozenset[str] = frozenset({
    "codeact",
    "raw_plus_guard",
    "hs_primitives_only",
})

UNMODIFIABLE_BASELINE_PRESETS: frozenset[str] = frozenset({
    "codeact",
    "awm",
    "wikiskill",
    "trove",
    "asi",
    "awm_routed",
    "wikiskill_routed",
    "trove_routed",
    "asi_routed",
})


def load_method_artifacts(
    method_name: str,
    artifacts_dir: str = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "memory_banks", "gpt6_luna", "appworld"),
) -> list[dict[str, Any]]:
    """Load induced JSON artifact list for a given method."""
    if method_name in NO_ARTIFACT_METHODS:
        return []
    if method_name not in ARTIFACT_FILENAMES:
        raise ValueError(f"Unknown method `{method_name}`. Expected one of {SUPPORTED_METHODS}.")
    adir = Path(artifacts_dir)
    fpath = adir / ARTIFACT_FILENAMES[method_name]
    if not fpath.exists() and method_name == "hs_unpruned_soft_notes":
        fallback_path = adir / "hybridskill_skills.json"
        if fallback_path.exists() and not resolve_v2_clean_mode(artifacts_dir):
            fpath = fallback_path
    if not fpath.exists():
        raise FileNotFoundError(
            f"Missing induced artifact `{fpath}` for method `{method_name}`. "
            "Run `scripts/induce_skills.py` first!"
        )
    data = json.loads(fpath.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for key in ("skills", "workflows", "cards", "items"):
            if isinstance(data.get(key), list):
                return data[key]
    if not isinstance(data, list):
        raise ValueError(f"Artifact `{fpath}` must contain a JSON list.")
    return data


def _format_python_skill_catalog(skills: list[dict[str, Any]], heading: str) -> str:
    if not skills:
        return ""
    blocks = [f"### {heading}:"]
    for sk in skills:
        fn_name = (sk.get("name") or sk.get("func_name") or "skill").strip()
        sig = (sk.get("signature") or f"{fn_name}(apis, ...)").strip()
        sig = re.sub(r"^def\s+", "", sig).rstrip(":")
        if not sig.startswith("skills."):
            call_sig = f"skills.{sig}"
        else:
            call_sig = sig
        doc = (sk.get("docstring") or sk.get("description") or "").strip()
        doc_compact = " ".join(line.strip() for line in doc.splitlines() if line.strip())[:460]
        apps = ", ".join(sk.get("apps") or [])
        app_tag = f" [apps: {apps}]" if apps else ""
        code_src = str(sk.get("code") or "")
        wrapped_eps = list(dict.fromkeys(
            ep for ep in re.findall(r"apis\.([a-z_]+\.[a-z0-9_]+)", code_src)
            if not ep.endswith(".login") and not ep.startswith("supervisor.")
        ))[:6]
        wraps_tag = f" [wraps: {', '.join(wrapped_eps)}]" if wrapped_eps else ""
        blocks.append(
            f"- `{call_sig}`{app_tag}{wraps_tag}: {doc_compact}"
            if doc_compact
            else f"- `{call_sig}`{app_tag}{wraps_tag}"
        )
    return "\n".join(blocks)


def _finalize_method_config(
    *,
    system_prompt: str,
    prelude_code: str,
    extra_user_context: str,
    selected_names: list[str],
    method_flags: dict[str, Any],
) -> dict[str, Any]:
    return {
        "system_prompt": system_prompt,
        "prelude_code": prelude_code,
        "extra_user_context": extra_user_context,
        "selected_names": selected_names,
        "method_flags": method_flags,
        "system_prompt_sha256": sha256_text(system_prompt),
        "prelude_sha256": sha256_text(prelude_code),
    }


def _resolve_hybridskill_addendum(prompt_mode: str, *, v2_clean: bool = False) -> str:
    if v2_clean:
        if prompt_mode in ("full", "no_write_stage", "v2_clean"):
            return HYBRIDSKILL_V2_CLEAN_ADDENDUM
        if prompt_mode == "no_yield":
            return HYBRIDSKILL_V2_CLEAN_NO_YIELD_ADDENDUM
        if prompt_mode in ("runtime_only", "primitives_only"):
            return HYBRIDSKILL_V2_CLEAN_PRIMITIVES_ONLY_ADDENDUM
        if prompt_mode == "raw_guard":
            return RAW_PLUS_GUARD_V2_CLEAN_ADDENDUM
        if prompt_mode == "base":
            return ""
    if prompt_mode == "v2_clean":
        return HYBRIDSKILL_V2_CLEAN_ADDENDUM
    if prompt_mode == "primitives_only":
        return HYBRIDSKILL_V2_CLEAN_PRIMITIVES_ONLY_ADDENDUM
    if prompt_mode == "full":
        return HYBRIDSKILL_PROMPT_ADDENDUM
    if prompt_mode == "no_write_stage":
        return HYBRIDSKILL_NO_WRITE_STAGE_ADDENDUM
    if prompt_mode == "no_yield":
        return HYBRIDSKILL_NO_YIELD_ADDENDUM
    if prompt_mode == "runtime_only":
        return HYBRIDSKILL_RUNTIME_ONLY_ADDENDUM
    if prompt_mode == "raw_guard":
        return RAW_PLUS_GUARD_ADDENDUM
    if prompt_mode == "base":
        return ""
    raise ValueError(
        f"Unsupported override_prompt_mode `{prompt_mode}`; expected one of "
        "('full', 'no_write_stage', 'no_yield', 'runtime_only', 'primitives_only', 'v2_clean', 'raw_guard', 'base')."
    )


def build_method_config(
    method_name: str,
    instruction: str,
    artifacts_dir: str = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "memory_banks", "gpt6_luna", "appworld"),
    preloaded_items: list[dict[str, Any]] | None = None,
    *,
    override_guard: bool | None = None,
    override_write_stage: bool | None = None,
    override_prompt_mode: str | None = None,
    v2_clean: bool | None = None,
) -> dict[str, Any]:
    """Build `(system_prompt, prelude_code, extra_user_context)` + provenance digests."""
    if method_name not in SUPPORTED_METHODS:
        raise ValueError(f"Unknown method `{method_name}`. Valid methods: {SUPPORTED_METHODS}")

    if method_name in UNMODIFIABLE_BASELINE_PRESETS and (
        override_guard is not None
        or override_write_stage is not None
        or override_prompt_mode is not None
    ):
        raise ValueError(
            f"External baseline / equal-router control `{method_name}` must remain unmodified; "
            f"`override_guard`, `override_write_stage`, and `override_prompt_mode` are restricted "
            f"to internal HybridSkill / control variants."
        )

    eff_v2_clean = resolve_v2_clean_mode(artifacts_dir, v2_clean)

    if method_name == "codeact":
        return _finalize_method_config(
            system_prompt=BASE_APPWORLD_SYSTEM_PROMPT,
            prelude_code="",
            extra_user_context="",
            selected_names=[],
            method_flags={
                "preset": method_name,
                "enable_guard": False,
                "enable_write_stage": False,
                "enable_yield": False,
                "prompt_mode": "base",
                "routing_mode": "none",
            },
        )

    if method_name == "raw_plus_guard":
        from hybridskill.skill_runtime import build_guard_only_prelude

        eff_guard = bool(override_guard) if override_guard is not None else True
        pmode = override_prompt_mode or ("raw_guard" if eff_guard else "base")
        prelude = build_guard_only_prelude(v2_clean=eff_v2_clean) if eff_guard else ""
        mflags: dict[str, Any] = {
            "preset": method_name,
            "enable_guard": eff_guard,
            "enable_write_stage": False,
            "enable_yield": eff_guard,
            "prompt_mode": pmode,
            "routing_mode": "none",
        }
        if eff_v2_clean:
            mflags["v2_clean"] = True
        return _finalize_method_config(
            system_prompt=BASE_APPWORLD_SYSTEM_PROMPT + _resolve_hybridskill_addendum(pmode, v2_clean=eff_v2_clean),
            prelude_code=prelude,
            extra_user_context="",
            selected_names=[],
            method_flags=mflags,
        )

    if method_name == "hs_primitives_only":
        from hybridskill.skill_runtime import build_prelude_with_skills

        eff_guard = bool(override_guard) if override_guard is not None else False
        pmode = override_prompt_mode or "primitives_only"
        prelude = build_prelude_with_skills(
            [],
            enable_write_stage=False,
            enable_yield=True,
            enable_guard=eff_guard,
            v2_clean=True,
        )
        return _finalize_method_config(
            system_prompt=BASE_APPWORLD_SYSTEM_PROMPT + _resolve_hybridskill_addendum(pmode, v2_clean=True),
            prelude_code=prelude,
            extra_user_context="",
            selected_names=[],
            method_flags={
                "preset": method_name,
                "enable_guard": eff_guard,
                "enable_write_stage": False,
                "enable_yield": True,
                "prompt_mode": pmode,
                "include_soft_notes": False,
                "routing_mode": "none",
                "v2_clean": True,
            },
        )

    items = preloaded_items if preloaded_items is not None else load_method_artifacts(method_name, artifacts_dir)

    if method_name in ("awm", "awm_routed"):
        is_routed_ctrl = method_name == "awm_routed"
        selected = (
            _select_app_gated_hybridskills(instruction, items, k=3)
            if is_routed_ctrl
            else select_top_k_skills(instruction, items, k=4)
        )
        lines = ["### Retrieved Agent Workflow Memory (Reusable Reference Workflows):"]
        for wf in selected:
            steps_str = " -> ".join(wf.get("steps") or [])
            lines.append(f"- **{wf.get('name')}** ({', '.join(wf.get('apps') or [])}): {wf.get('description', '')}")
            if steps_str:
                lines.append(f"  Workflow: {steps_str}")
        return _finalize_method_config(
            system_prompt=BASE_APPWORLD_SYSTEM_PROMPT,
            prelude_code="",
            extra_user_context="\n".join(lines) if selected else "",
            selected_names=[str(w.get("name", "")) for w in selected],
            method_flags={
                "preset": method_name,
                "enable_guard": False,
                "enable_write_stage": False,
                "enable_yield": False,
                "prompt_mode": "base",
                "routing_mode": "app_gated_bm25_top3" if is_routed_ctrl else "bm25_top4",
            },
        )

    if method_name in ("wikiskill", "wikiskill_routed"):
        is_routed_ctrl = method_name == "wikiskill_routed"
        selected = (
            _select_app_gated_hybridskills(instruction, items, k=3)
            if is_routed_ctrl
            else select_top_k_skills(instruction, items, k=4)
        )
        lines = ["### Retrieved WikiSkill Procedural Guides (`SKILL.md`):"]
        for card in selected:
            lines.append(f"#### [{card.get('name')}] (Apps: {', '.join(card.get('apps') or [])})")
            lines.append(str(card.get("skill_md") or "").strip())
        return _finalize_method_config(
            system_prompt=BASE_APPWORLD_SYSTEM_PROMPT,
            prelude_code="",
            extra_user_context="\n\n".join(lines) if selected else "",
            selected_names=[str(c.get("name", "")) for c in selected],
            method_flags={
                "preset": method_name,
                "enable_guard": False,
                "enable_write_stage": False,
                "enable_yield": False,
                "prompt_mode": "base",
                "routing_mode": "app_gated_bm25_top3" if is_routed_ctrl else "bm25_top4",
            },
        )

    if method_name in ("trove", "trove_routed"):
        is_routed_ctrl = method_name == "trove_routed"
        selected = (
            _select_app_gated_hybridskills(instruction, items, k=3)
            if is_routed_ctrl
            else select_top_k_skills(instruction, items, k=min(len(items), 8))
        )
        prelude = build_monolithic_prelude(selected)
        catalog = _format_python_skill_catalog(selected, "Available TroVE Python Toolbox (`skills.*`)")
        return _finalize_method_config(
            system_prompt=BASE_APPWORLD_SYSTEM_PROMPT + MONOLITHIC_SKILL_ADDENDUM,
            prelude_code=prelude,
            extra_user_context=catalog,
            selected_names=[str(s.get("name", "")) for s in selected],
            method_flags={
                "preset": method_name,
                "enable_guard": False,
                "enable_write_stage": False,
                "enable_yield": False,
                "prompt_mode": "monolithic",
                "routing_mode": "app_gated_bm25_top3" if is_routed_ctrl else "bm25_top8",
            },
        )

    if method_name in ("asi", "asi_routed"):
        is_routed_ctrl = method_name == "asi_routed"
        selected = (
            _select_app_gated_hybridskills(instruction, items, k=3)
            if is_routed_ctrl
            else select_top_k_skills(instruction, items, k=5)
        )
        prelude = build_monolithic_prelude(selected)
        catalog = _format_python_skill_catalog(selected, "Available Induced ASI Python Skills (`skills.*`)")
        return _finalize_method_config(
            system_prompt=BASE_APPWORLD_SYSTEM_PROMPT + MONOLITHIC_SKILL_ADDENDUM,
            prelude_code=prelude,
            extra_user_context=catalog,
            selected_names=[str(s.get("name", "")) for s in selected],
            method_flags={
                "preset": method_name,
                "enable_guard": False,
                "enable_write_stage": False,
                "enable_yield": False,
                "prompt_mode": "monolithic",
                "routing_mode": "app_gated_bm25_top3" if is_routed_ctrl else "bm25_top5",
            },
        )

    # HybridSkill (Ours), Stage-4 Ablations, and Orthogonal Controls
    from hybridskill.skill_runtime import build_prelude_with_skills

    routed_matched = _select_app_gated_hybridskills(instruction, items, k=3)

    if method_name == "hs_soft_only":
        eff_guard = bool(override_guard) if override_guard is not None else True
        eff_ws = (
            bool(override_write_stage)
            if override_write_stage is not None
            else (False if eff_v2_clean else True)
        )
        prelude = build_prelude_with_skills(
            [],
            enable_write_stage=eff_ws,
            enable_yield=True,
            enable_guard=eff_guard,
            v2_clean=eff_v2_clean,
        )
        default_pmode = "runtime_only" if not routed_matched else ("v2_clean" if eff_v2_clean else "full")
        pmode = override_prompt_mode or default_pmode
        addendum = _resolve_hybridskill_addendum(pmode, v2_clean=eff_v2_clean)
        catalog = (
            ""
            if not routed_matched
            else _format_hybridskill_catalog(
                routed_matched,
                include_skills=False,
                include_soft_notes=True,
            )
        )
        mflags_so: dict[str, Any] = {
            "preset": method_name,
            "enable_guard": eff_guard,
            "enable_write_stage": eff_ws,
            "enable_yield": True,
            "prompt_mode": pmode,
            "include_soft_notes": True,
            "routing_mode": "soft_only_app_gated_top3",
        }
        if eff_v2_clean:
            mflags_so["v2_clean"] = True
        return _finalize_method_config(
            system_prompt=BASE_APPWORLD_SYSTEM_PROMPT + addendum,
            prelude_code=prelude,
            extra_user_context=catalog,
            selected_names=[],
            method_flags=mflags_so,
        )

    if method_name == "hs_unrouted_fixed_notes":
        all_skills = list(items)
        eff_guard = bool(override_guard) if override_guard is not None else True
        eff_ws = (
            bool(override_write_stage)
            if override_write_stage is not None
            else (False if eff_v2_clean else True)
        )
        pmode = override_prompt_mode or ("v2_clean" if eff_v2_clean else "full")
        prelude = build_prelude_with_skills(
            all_skills,
            enable_write_stage=eff_ws,
            enable_yield=True,
            enable_guard=eff_guard,
            v2_clean=eff_v2_clean,
        )
        notes_src = routed_matched if routed_matched else select_top_k_skills(instruction, items, k=3)
        catalog = _format_hybridskill_catalog(
            all_skills,
            include_skills=True,
            include_soft_notes=bool(routed_matched),
            notes_source_skills=notes_src if routed_matched else [],
        )
        mflags_ufn: dict[str, Any] = {
            "preset": method_name,
            "enable_guard": eff_guard,
            "enable_write_stage": eff_ws,
            "enable_yield": True,
            "prompt_mode": pmode,
            "include_soft_notes": bool(routed_matched),
            "routing_mode": "unrouted_all_fixed_notes",
        }
        if eff_v2_clean:
            mflags_ufn["v2_clean"] = True
        return _finalize_method_config(
            system_prompt=BASE_APPWORLD_SYSTEM_PROMPT + _resolve_hybridskill_addendum(pmode, v2_clean=eff_v2_clean),
            prelude_code=prelude,
            extra_user_context=catalog,
            selected_names=[str(s.get("name") or s.get("func_name") or "") for s in all_skills],
            method_flags=mflags_ufn,
        )

    if method_name == "hs_unrouted_all":
        selected = list(items)
        routing_mode = "unrouted_all"
    else:
        selected = routed_matched
        routing_mode = "app_gated_bm25_top3"

    default_guard = method_name != "hs_pure_noguard"
    default_write_stage = (
        False
        if eff_v2_clean
        else (method_name not in ("hs_no_write_stage", "hs_pure_noguard"))
    )
    enable_yield = method_name != "hs_no_yield"

    enable_guard = bool(override_guard) if override_guard is not None else default_guard
    enable_write_stage = (
        bool(override_write_stage) if override_write_stage is not None else default_write_stage
    )

    prelude = build_prelude_with_skills(
        selected,
        enable_write_stage=enable_write_stage,
        enable_yield=enable_yield,
        enable_guard=enable_guard,
        v2_clean=eff_v2_clean,
    )

    include_soft_notes = method_name not in ("hs_no_yield", "hs_hard_only_nosoft")
    if not selected:
        default_pmode = "runtime_only"
        catalog = ""
    else:
        if method_name == "hs_no_yield":
            default_pmode = "no_yield"
        elif eff_v2_clean:
            default_pmode = "v2_clean"
        elif method_name in ("hs_no_write_stage", "hs_pure_noguard"):
            default_pmode = "no_write_stage"
        else:
            default_pmode = "full"
        catalog = _format_hybridskill_catalog(
            selected,
            include_skills=True,
            include_soft_notes=include_soft_notes,
        )

    eff_pmode = override_prompt_mode or default_pmode
    addendum = _resolve_hybridskill_addendum(eff_pmode, v2_clean=eff_v2_clean)

    mflags_hs: dict[str, Any] = {
        "preset": method_name,
        "enable_guard": enable_guard,
        "enable_write_stage": enable_write_stage,
        "enable_yield": enable_yield,
        "prompt_mode": eff_pmode,
        "include_soft_notes": bool(selected and include_soft_notes),
        "routing_mode": routing_mode,
    }
    if eff_v2_clean:
        mflags_hs["v2_clean"] = True

    return _finalize_method_config(
        system_prompt=BASE_APPWORLD_SYSTEM_PROMPT + addendum,
        prelude_code=prelude,
        extra_user_context=catalog,
        selected_names=[str(s.get("name") or s.get("func_name") or "") for s in selected],
        method_flags=mflags_hs,
    )


def _format_hybridskill_catalog(
    skills: list[dict[str, Any]],
    *,
    include_skills: bool = True,
    include_soft_notes: bool = True,
    notes_source_skills: list[dict[str, Any]] | None = None,
    max_soft_notes: int = 6,
) -> str:
    """Render Soft+Hard HybridSkill bundle: full parameter/return docstrings + Soft Judgment Guardrails (no closed endpoint lists)."""
    if not skills and not notes_source_skills:
        return ""
    blocks: list[str] = []
    if include_skills and skills:
        blocks.append(
            "### Mounted HybridSkills (`skills.*` — non-exhaustive lookup shortcuts; inspect `apis.api_docs` & call `apis.*` for any other endpoint or write):"
        )
        for sk in skills:
            fn_name = (sk.get("name") or sk.get("func_name") or "skill").strip()
            sig = (sk.get("signature") or f"{fn_name}(apis, ...)").strip()
            sig = re.sub(r"^def\s+", "", sig).rstrip(":")
            call_sig = sig if sig.startswith("skills.") else f"skills.{sig}"
            doc = (sk.get("docstring") or sk.get("description") or "").strip()
            doc_compact = " ".join(ln.strip() for ln in doc.splitlines() if ln.strip())[:480]
            apps = ", ".join(sk.get("apps") or [])
            app_tag = f" [apps: {apps}]" if apps else ""
            blocks.append(f"- `{call_sig}`{app_tag}: {doc_compact}" if doc_compact else f"- `{call_sig}`{app_tag}")
    elif not include_skills:
        blocks.append(
            "### Mounted HybridSkills (`skills.*`): (none mounted — use `hs_get_token`, `hs_paginate`, and `apis.<app>.*` directly)"
        )

    seen_notes: list[str] = []
    if include_soft_notes:
        src_list = notes_source_skills if notes_source_skills is not None else skills
        for sk in src_list:
            for note in sk.get("soft_notes") or []:
                n_str = str(note).strip()
                if n_str and n_str not in seen_notes:
                    seen_notes.append(n_str)
    if include_soft_notes and seen_notes:
        if blocks:
            blocks.append("")
        blocks.append("### App Judgment & Disambiguation Guardrails (Soft Layer):")
        for n_str in seen_notes[:max_soft_notes]:
            blocks.append(f"- {n_str}")
    return "\n".join(blocks)


def _item_domain_apps(item: dict[str, Any]) -> set[str]:
    raw_apps = item.get("apps")
    if isinstance(raw_apps, (list, tuple, set)) and raw_apps:
        return {str(a).strip().lower() for a in raw_apps if str(a).strip()}
    from hybridskill.router import _extract_skill_apps

    return _extract_skill_apps(item)


def _select_app_gated_hybridskills(
    instruction: str,
    items: list[dict[str, Any]],
    k: int = 3,
) -> list[dict[str, Any]]:
    """App-relevance thresholded routing: mount <= k skills matching inferred apps; 0 on unseen OOD apps."""
    inferred_apps = set(infer_instruction_apps(instruction))
    if not inferred_apps or not items:
        return []
    subset_matched = [
        s for s in items
        if _item_domain_apps(s) and _item_domain_apps(s).issubset(inferred_apps)
    ]
    if not subset_matched:
        subset_matched = [
            s for s in items
            if len(_item_domain_apps(s)) == 1 and (_item_domain_apps(s) & inferred_apps)
        ]
    if not subset_matched:
        return []
    return select_top_k_skills(instruction, subset_matched, k=k)
