"""AppWorld episode runner with HybridSkill telemetry and automatic DB cleanup.

Strictly uses time.perf_counter() for wall-clock measurement because AppWorld
freezes time.time() and datetime.now() via freezegun.
"""

from __future__ import annotations

import ast
import dataclasses
from dataclasses import dataclass, field
import json
import os
import re
import shutil
import time
from typing import Any

try:
    from appworld import AppWorld
    from appworld.evaluator import evaluate_task
except ImportError:  # pragma: no cover - optional external AppWorld install
    AppWorld = None
    evaluate_task = None

from .client import LLMClient
from .concurrency import acquire_global_cpu_slot


_MAX_OBS_CHARS = 6000
_HEAD_OBS_CHARS = 4500
_TAIL_OBS_CHARS = 1200

_DEFAULT_APPS = [
    "api_docs",
    "supervisor",
    "amazon",
    "spotify",
    "venmo",
    "gmail",
    "splitwise",
    "simple_note",
    "todoist",
    "phone",
    "file_system",
]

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
    skill_yield_count: int = 0
    guard_intercept_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskEpisodeResult":
        valid_keys = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


def extract_python_code(text: str) -> str:
    """Extract executable Python code from an LLM response.

    Prefers ```python ... ``` fenced blocks, falls back to generic ``` ... ```
    blocks, and gracefully handles raw unfenced Python statements.
    """
    if not text or not text.strip():
        return ""

    py_blocks = [b.strip() for b in _FENCED_PY_RE.findall(text) if b.strip()]
    if py_blocks:
        if len(py_blocks) == 1:
            return py_blocks[0]
        valid_blocks = [b for b in py_blocks if _is_valid_python(b)]
        return "\n\n".join(valid_blocks if valid_blocks else py_blocks)

    any_blocks = [b.strip() for b in _FENCED_ANY_RE.findall(text) if b.strip()]
    if any_blocks:
        valid_any = [b for b in any_blocks if _is_valid_python(b)]
        if valid_any:
            return "\n\n".join(valid_any)
        return any_blocks[0]

    # Unclosed ```python fence fallback (e.g. if truncated at max_completion_tokens)
    unclosed_match = re.search(r"```(?:python|py)?\s*\n(.*)$", text, re.IGNORECASE | re.DOTALL)
    if unclosed_match:
        candidate = unclosed_match.group(1).strip().strip("`").strip()
        if candidate:
            return candidate

    # Raw unfenced text fallback
    stripped = text.strip()
    if _is_valid_python(stripped):
        return stripped

    # Attempt to strip leading natural-language thought lines before Python statements
    lines = stripped.splitlines()
    for start_idx in range(len(lines)):
        sub = "\n".join(lines[start_idx:]).strip()
        if sub and _is_valid_python(sub):
            # Ensure it's not just a single bare English word parsed as an identifier Name
            if not _is_bare_identifier_only(sub):
                return sub

    return ""


def _is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _is_bare_identifier_only(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
        val = tree.body[0].value
        if isinstance(val, (ast.Name, ast.Constant)):
            return True
    return False


def _truncate_observation(obs: str, max_chars: int = _MAX_OBS_CHARS) -> str:
    if len(obs) <= max_chars:
        return obs
    notice = (
        f"\n...[OUTPUT TRUNCATED: {len(obs)} total chars > {max_chars} limit; "
        f"showing first {_HEAD_OBS_CHARS} and last {_TAIL_OBS_CHARS} chars. "
        f"Filter or slice results in Python to inspect specific fields.]...\n"
    )
    return obs[:_HEAD_OBS_CHARS] + notice + obs[-_TAIL_OBS_CHARS:]


def _detect_collateral_fail(failures: list[dict[str, Any]]) -> bool:
    for item in failures or []:
        req = str(item.get("requirement") or "").lower()
        trace = str(item.get("trace") or "").lower()
        if "no model changes" in req or "no model changes" in trace:
            return True
        if "assert_only_these_models_changed" in trace:
            return True
        if "unchanged" in req or "unchanged" in trace:
            return True
        if "no other" in req or "unintended" in req:
            return True
        if "models.changed_records" in trace and any(
            kw in req
            for kw in (
                "0 ",
                "zero ",
                "were added or removed",
                "are updated or removed",
                "have been added or removed",
                "have been removed",
                "is deleted",
                "were deleted",
            )
        ):
            return True
    return False


def _fetch_app_descriptions_line(world: AppWorld) -> str:
    try:
        raw = world.execute(
            "import json as _hs_j; print(_hs_j.dumps(apis.api_docs.show_app_descriptions()))"
        )
        apps = json.loads((raw or "").strip())
        if isinstance(apps, list) and apps:
            names = [str(a.get("name", "")) for a in apps if isinstance(a, dict) and a.get("name")]
            details = "; ".join(
                f"{a.get('name')}: {a.get('description')}"
                for a in apps
                if isinstance(a, dict) and a.get("name")
            )
            return f"Available Apps: [{', '.join(names)}]\nApp Descriptions: {details}"
    except Exception:
        pass
    return f"Available Apps: [{', '.join(_DEFAULT_APPS)}]"


def _fetch_final_answer(world: AppWorld) -> str:
    try:
        raw = world.execute(
            "import json as _hs_j\n"
            "try:\n"
            "    print(_hs_j.dumps(apis.supervisor.show_active_task()))\n"
            "except Exception:\n"
            "    print('{}')"
        )
        lines = [ln.strip() for ln in (raw or "").splitlines() if ln.strip()]
        if lines:
            info = json.loads(lines[-1])
            if isinstance(info, dict) and info.get("answer") is not None:
                return str(info["answer"])
    except Exception:
        pass
    return ""


def _fetch_repl_yield_counters(world: AppWorld) -> tuple[int, int]:
    try:
        raw = world.execute(
            "import json as _hs_j\n"
            "print(_hs_j.dumps(["
            "int(globals().get('_hs_skill_yield_count', 0)), "
            "int(globals().get('_hs_guard_intercept_count', 0))"
            "]))"
        )
        lines = [ln.strip() for ln in (raw or "").splitlines() if ln.strip()]
        if lines:
            pair = json.loads(lines[-1])
            if isinstance(pair, list) and len(pair) == 2:
                return max(0, int(pair[0])), max(0, int(pair[1]))
    except Exception:
        pass
    return 0, 0


def _sanitize_non_jsonable_tracker_obj(obj: Any) -> Any:
    """Replace `Ellipsis` (`...`) singletons inside AppWorld request_tracker logs so FastAPI `jsonable_encoder` never crashes `save_logs()`."""
    if obj is Ellipsis:
        return "..."
    if isinstance(obj, dict):
        return {k: _sanitize_non_jsonable_tracker_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_non_jsonable_tracker_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize_non_jsonable_tracker_obj(v) for v in obj)
    if hasattr(obj, "__dict__"):
        for k, v in list(vars(obj).items()):
            try:
                setattr(obj, k, _sanitize_non_jsonable_tracker_obj(v))
            except Exception:
                pass
    return obj


def _execute_world_safe(world: AppWorld, code: str) -> str:
    """Execute `world.execute(code)`, recovering cleanly if model passes `Ellipsis` (`...`) into an AppWorld API call."""
    try:
        return str(world.execute(code) or "")
    except ValueError as exc:
        if "ellipsis" not in str(exc).lower():
            raise
        tracker = getattr(getattr(world, "requester", None), "request_tracker", None)
        if tracker is not None and hasattr(tracker, "requests"):
            tracker.requests = _sanitize_non_jsonable_tracker_obj(tracker.requests)
        try:
            world.save_logs()
        except Exception:
            pass
        return (
            f"Execution Error: Non-JSON-serializable `Ellipsis` (`...`) passed to API call ({exc}). "
            "Pass concrete string/int/bool/dict/list arguments instead of `...`."
        )


def _execute_prelude_resilient(world: AppWorld, prelude_code: str) -> str:
    """Execute prelude_code; if one helper fails sandbox checks, isolate & register valid sibling chunks."""
    prelude_obs = str(world.execute(prelude_code) or "")
    if not any(tok in prelude_obs for tok in ("Traceback", "SyntaxError", "not allowed")):
        return ""
    try:
        tree = ast.parse(prelude_code)
    except SyntaxError:
        return f"Prelude warning: {prelude_obs[:300]}"

    failed_chunks = 0
    first_err = ""
    for stmt in tree.body:
        chunk = ast.get_source_segment(prelude_code, stmt) or ast.unparse(stmt)
        if not chunk or not chunk.strip():
            continue
        obs = str(world.execute(chunk) or "")
        if any(tok in obs for tok in ("Traceback", "SyntaxError", "not allowed")):
            failed_chunks += 1
            if not first_err:
                first_err = obs.strip()[:200]
    if failed_chunks > 0:
        return f"Prelude partial warning ({failed_chunks}/{len(tree.body)} chunks skipped): {first_err}"
    return ""


def _cleanup_experiment_dirs(exp_name: str, base_out_dir: str | None) -> None:
    appworld_root = os.environ.get("APPWORLD_ROOT", os.path.expanduser("~/appworld-data"))
    candidates = [
        os.path.join(appworld_root, "experiments", exp_name),
        os.path.join(appworld_root, "experiments", "outputs", exp_name),
    ]
    if base_out_dir:
        candidates.append(base_out_dir)
    for path in candidates:
        if path and os.path.exists(path):
            shutil.rmtree(path, ignore_errors=True)


def run_appworld_episode(
    task_id: str,
    method_name: str,
    client: LLMClient,
    system_prompt: str,
    prelude_code: str = "",
    extra_user_context: str = "",
    max_turns: int = 15,
    experiment_tag: str = "hs_exp",
) -> TaskEpisodeResult:
    """Execute one stateful AppWorld episode and return rich evaluation + skill telemetry."""
    t_start = time.perf_counter()
    safe_exp_name = re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        f"{experiment_tag}_{method_name}_{task_id}",
    )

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
    difficulty = 0
    num_tests = 0
    num_passed = 0
    collateral_fail = False
    silent_misexec_flag = False
    base_out_dir: str | None = None

    try:
        with acquire_global_cpu_slot():
            with AppWorld(
                task_id=task_id,
                experiment_name=safe_exp_name,
                load_ground_truth=False,
            ) as world:
                base_out_dir = getattr(world, "base_output_directory", None)

                if prelude_code and prelude_code.strip():
                    error_msg = _execute_prelude_resilient(world, prelude_code)

                apps_header = _fetch_app_descriptions_line(world)
                sup_raw = getattr(world.task, "supervisor", None)
                sup_dict = dict(sup_raw) if sup_raw is not None else {}
                instruction = str(world.task.instruction)
                task_dt = getattr(world.task, "datetime", None)
                dt_str = (
                    task_dt.strftime("%Y-%m-%d %H:%M:%S (%A)")
                    if hasattr(task_dt, "strftime")
                    else str(task_dt or "")
                )

                user_sections = [
                    f"Task Instruction: {instruction}",
                ]
                if dt_str:
                    user_sections.append(f"Current Date & Time: {dt_str}")
                user_sections.extend([
                    f"Supervisor Profile: {json.dumps(sup_dict, ensure_ascii=False)}",
                    apps_header,
                ])
                if extra_user_context and extra_user_context.strip():
                    user_sections.append(extra_user_context.strip())

                messages: list[dict[str, str]] = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": "\n\n".join(user_sections)},
                ]

                last_raw_obs = ""
                turn_idx = 0
                format_retries_used = 0
                max_format_retries = 2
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
                    skill_yield_this_turn = False
                    guard_intercept_this_turn = False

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
                        if "skills." in code or "hs_stage_write(" in code:
                            used_skill = True
                            skill_calls += 1
                        raw_obs = _execute_world_safe(world, code)
                        obs = _truncate_observation(raw_obs)

                        if "[HYBRID_YIELD]" in raw_obs:
                            yielded_this_turn = True
                            yield_count += 1
                            pending_yields += 1
                            if (
                                "source=guard" in raw_obs
                                or "reason=unverified_action_completion" in raw_obs
                            ):
                                guard_intercept_this_turn = True
                                guard_intercept_count += 1
                            else:
                                skill_yield_this_turn = True
                                skill_yield_count += 1
                        elif pending_yields > 0:
                            resumed_or_confirmed = any(
                                tok in code
                                for tok in (
                                    "hs_resume",
                                    "hs_get_checkpoint",
                                    "_hs_checkpoints",
                                    "confirm=",
                                    "confirmed_id=",
                                )
                            )
                            if resumed_or_confirmed and "Traceback" not in raw_obs:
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
                        "skill_yield": skill_yield_this_turn,
                        "guard_intercept": guard_intercept_this_turn,
                    }
                    if turn_idx == 1:
                        step_record["task_instruction"] = instruction
                    trajectory.append(step_record)

                    messages.append({"role": "assistant", "content": resp.text})
                    rendered_obs = obs if obs.strip() else "[Executed cleanly with no stdout]"
                    messages.append({"role": "user", "content": f"Execution Output:\n{rendered_obs}"})

                    if world.task_completed():
                        break

                repl_sy, repl_gy = _fetch_repl_yield_counters(world)
                skill_yield_count = max(skill_yield_count, repl_sy)
                guard_intercept_count = max(guard_intercept_count, repl_gy)
                yield_count = max(yield_count, skill_yield_count + guard_intercept_count)
                final_answer = _fetch_final_answer(world)
                world.save_state()

            ev = evaluate_task(task_id=task_id, experiment_name=safe_exp_name).to_dict()
            success = bool(ev.get("success", False))
            difficulty = int(ev.get("difficulty") or 0)
            passes = ev.get("passes") or []
            failures = ev.get("failures") or []
            num_passed = len(passes)
            num_tests = int(ev.get("num_tests") or (len(passes) + len(failures)))
            collateral_fail = _detect_collateral_fail(failures)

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
        _cleanup_experiment_dirs(safe_exp_name, base_out_dir)

    wall_s = round(time.perf_counter() - t_start, 4)
    return TaskEpisodeResult(
        task_id=task_id,
        method=method_name,
        success=success,
        difficulty=difficulty,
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
        skill_yield_count=skill_yield_count,
        guard_intercept_count=guard_intercept_count,
    )
