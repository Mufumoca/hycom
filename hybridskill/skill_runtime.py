"""In-REPL runtime prelude and skill mounting helpers for HybridSkill.

Provides deterministic mechanics helpers inside AppWorld's Python execution
environment ("跑腿归代码，拿主意归模型"):
  - PaginatedList(list): list subclass carrying `.complete`, `.truncated`,
    `.unresolved_partitions`, and `.pagination_error`
  - hs_get_token(apis, app_name) / hs_login(apis, app_name)
  - hs_paginate(fetch_fn, page_key="page_index", max_pages=20, **kwargs)
  - hs_find_extremum(items, key_fn, mode="max", reason="tied_extremum")
  - hs_yield(reason, candidates, hint, resume_data=None)
  - hs_resume(checkpoint_id=None) / hs_get_checkpoint(checkpoint_id=None)
"""

from __future__ import annotations

import ast
from typing import Any


RUNTIME_PRELUDE_CODE: str = '''
import json as _hs_json

class _SkillNamespace:
    def list_skills(self):
        return sorted(k for k in self.__dict__.keys() if not k.startswith("_"))

    def __repr__(self):
        names = self.list_skills()
        return f"<HybridSkillNamespace skills={names}>"


class PaginatedList(list):
    """List subclass carrying explicit pagination completeness metadata."""

    def __init__(
        self,
        iterable=(),
        *,
        complete: bool = True,
        truncated: bool | None = None,
        unresolved_partitions: list | None = None,
        pagination_error: str | None = None,
    ):
        super().__init__(iterable)
        self.complete = bool(complete)
        self.truncated = (not self.complete) if truncated is None else bool(truncated)
        self.unresolved_partitions = list(unresolved_partitions or [])
        self.pagination_error = pagination_error

    def to_metadata(self) -> dict:
        return {
            "count": len(self),
            "complete": self.complete,
            "truncated": self.truncated,
            "unresolved_partitions": list(self.unresolved_partitions),
            "pagination_error": self.pagination_error,
        }


skills = _SkillNamespace()
_hs_checkpoints = {}
_hs_resumed_ids = set()
_hs_seq = 0
_hs_token_cache = {}
_hs_profile_cache = None
_hs_passwords_cache = None
_hs_write_stage_enabled = True
_hs_yield_enabled = True
_hs_write_successes = []
_hs_unhandled_write_errors = []
_hs_completion_confirmed = False
_hs_READ_PREFIXES = (
    "show_", "search_", "list_", "get_", "verify_", "check_", "is_", "has_",
    "download_transaction_receipt",
)
_hs_AUTH_NAMES = {
    "login", "logout", "send_verification_code", "send_password_reset_code",
}


def hs_get_token(apis, app_name: str) -> str:
    """Deterministically authenticate with AppWorld app_name and cache access_token."""
    global _hs_profile_cache, _hs_passwords_cache
    app = str(app_name or "").strip().lower()
    if not app or app in ("supervisor", "api_docs"):
        return ""
    cached = _hs_token_cache.get(app)
    if cached:
        return cached

    if _hs_profile_cache is None:
        _hs_profile_cache = apis.supervisor.show_profile() or {}
    if _hs_passwords_cache is None:
        raw_pws = apis.supervisor.show_account_passwords() or []
        if isinstance(raw_pws, dict):
            _hs_passwords_cache = dict(raw_pws)
        else:
            _hs_passwords_cache = {
                str(item.get("account_name", "")).strip().lower(): item.get("password", "")
                for item in raw_pws
                if isinstance(item, dict) and item.get("account_name")
            }

    if app not in _hs_passwords_cache:
        raise ValueError(f"No password found in supervisor account passwords for app '{app}'.")
    pw = _hs_passwords_cache[app]
    app_api = getattr(apis, app, None)
    if app_api is None or not hasattr(app_api, "login"):
        return ""

    # Verified AppWorld schema: phone.login uses phone_number; the other 8 apps use email.
    primary_user = (
        _hs_profile_cache.get("phone_number")
        if app == "phone"
        else _hs_profile_cache.get("email")
    )
    fallback_user = (
        _hs_profile_cache.get("email")
        if app == "phone"
        else _hs_profile_cache.get("phone_number")
    )

    resp = None
    last_exc = None
    for candidate_user in (primary_user, fallback_user):
        if not candidate_user:
            continue
        try:
            resp = app_api.login(username=candidate_user, password=pw)
            if isinstance(resp, dict) and resp.get("access_token"):
                token = str(resp["access_token"])
                _hs_token_cache[app] = token
                return token
            if isinstance(resp, str) and resp:
                _hs_token_cache[app] = resp
                return resp
        except Exception as exc:
            last_exc = exc

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Login failed for app '{app}': {resp}")


hs_login = hs_get_token


def _hs_extract_page_items(res):
    if res is None:
        return []
    if isinstance(res, list):
        return res
    if isinstance(res, tuple):
        return list(res)
    if isinstance(res, dict):
        for key in ("results", "items", "data", "records", "entries", "songs", "emails", "orders", "tasks", "notes", "transactions", "messages", "contacts", "users", "products", "playlists"):
            val = res.get(key)
            if isinstance(val, list):
                return val
        list_vals = [v for v in res.values() if isinstance(v, list)]
        if len(list_vals) == 1:
            return list_vals[0]
        if "message" in res and len(res) <= 2:
            return []
    return []


def _hs_item_sig(item) -> str:
    try:
        return _hs_json.dumps(item, sort_keys=True, default=str)
    except Exception:
        return repr(item)


def hs_paginate(fetch_fn, page_key: str = "page_index", max_pages: int = 20, **kwargs) -> PaginatedList:
    """Exhaustively paginate an AppWorld API endpoint with explicit completeness tracking."""
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    if "page_limit" in kwargs and not isinstance(kwargs["page_limit"], bool):
        try:
            kwargs["page_limit"] = max(1, min(20, int(kwargs["page_limit"])))
        except (TypeError, ValueError):
            kwargs.pop("page_limit", None)

    collected = []
    seen_item_sigs = set()
    prev_page_sig = None
    max_eff_pages = max(1, int(max_pages))
    exhausted_cleanly = False
    unresolved_partitions = []
    pagination_error = None

    for page_idx in range(max_eff_pages):
        call_kwargs = dict(kwargs)
        call_kwargs[page_key] = page_idx
        try:
            res = fetch_fn(**call_kwargs)
        except TypeError as exc:
            err_s = str(exc)
            # Graceful fallback if public endpoint rejects access_token or non-paginated endpoint rejects page_index
            if "access_token" in call_kwargs and "access_token" in err_s:
                call_kwargs.pop("access_token", None)
                kwargs.pop("access_token", None)
                try:
                    res = fetch_fn(**call_kwargs)
                except Exception as retry_exc:
                    if page_idx > 0:
                        pagination_error = f"{type(retry_exc).__name__}: {retry_exc}"
                        unresolved_partitions.append({page_key: page_idx, "error": pagination_error})
                        exhausted_cleanly = False
                        break
                    raise
            elif page_idx == 0 and page_key in err_s:
                res = fetch_fn(**kwargs)
                return PaginatedList(
                    list(_hs_extract_page_items(res)),
                    complete=True,
                    truncated=False,
                )
            elif page_idx > 0:
                pagination_error = f"{type(exc).__name__}: {exc}"
                unresolved_partitions.append({page_key: page_idx, "error": pagination_error})
                exhausted_cleanly = False
                break
            else:
                raise
        except Exception as exc:
            if page_idx > 0:
                pagination_error = f"{type(exc).__name__}: {exc}"
                unresolved_partitions.append({page_key: page_idx, "error": pagination_error})
                exhausted_cleanly = False
                break
            raise

        page_items = _hs_extract_page_items(res)
        if not page_items:
            exhausted_cleanly = True
            break

        page_sig = _hs_item_sig(page_items)
        if prev_page_sig is not None and page_sig == prev_page_sig:
            exhausted_cleanly = True
            break
        prev_page_sig = page_sig

        new_in_page = 0
        for item in page_items:
            isig = _hs_item_sig(item)
            if isig not in seen_item_sigs:
                seen_item_sigs.add(isig)
                collected.append(item)
                new_in_page += 1
        if new_in_page == 0:
            exhausted_cleanly = True
            break

    if not exhausted_cleanly and pagination_error is None:
        pagination_error = (
            f"Reached max_pages={max_eff_pages} while page {max_eff_pages - 1} still returned new items."
        )
        unresolved_partitions.append({page_key: max_eff_pages, "reason": "max_pages_reached"})

    return PaginatedList(
        collected,
        complete=exhausted_cleanly,
        truncated=(not exhausted_cleanly),
        unresolved_partitions=unresolved_partitions,
        pagination_error=pagination_error,
    )


def _hs_compact_preview(item, max_chars: int = 240) -> str:
    try:
        text = _hs_json.dumps(item, ensure_ascii=False, default=str)
    except Exception:
        text = repr(item)
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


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
    preview_limit = 12
    for idx, cand in enumerate(cand_list[:preview_limit]):
        lines.append(f"  [{idx}] {_hs_compact_preview(cand)}")
    if len(cand_list) > preview_limit:
        lines.append(f"  ... ({len(cand_list) - preview_limit} more candidates stored in checkpoint {cp_id})")
    lines.append(f"Hint: {hint}")
    lines.append(f"Resume helper: cp = hs_resume('{cp_id}')  # returns saved resume_data & candidates")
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
    return entry["resume_data"]


hs_get_checkpoint = hs_resume


def hs_find_extremum(items, key_fn, mode: str = "max", reason: str = "tied_extremum"):
    """Select unique global extremum from `items`, yielding on truncated pagination or ties."""
    if getattr(items, "truncated", False) and _hs_yield_enabled:
        return hs_yield(
            reason="truncated_pagination_incomplete",
            candidates=list(items)[:12],
            hint=(
                "Pagination did not complete (`items.truncated == True`); increase `max_pages` or narrow "
                "search filters before computing a global extremum."
            ),
            resume_data={
                "truncated": True,
                "unresolved_partitions": list(getattr(items, "unresolved_partitions", [])),
                "pagination_error": getattr(items, "pagination_error", None),
                "candidates": list(items),
            },
        )
    if not items:
        return None
    scored = [(key_fn(x), x) for x in items]
    is_min = str(mode or "max").strip().lower() == "min"
    best_val = min(v for v, _ in scored) if is_min else max(v for v, _ in scored)
    winners = [x for v, x in scored if v == best_val]
    if len(winners) > 1 and _hs_yield_enabled:
        return hs_yield(
            reason=reason,
            candidates=winners,
            hint=f"Multiple items ({len(winners)}) tie at {mode}={best_val!r}; inspect candidates via hs_resume.",
            resume_data={"mode": mode, "extremum_value": best_val, "candidates": winners},
        )
    return winners[0]


def hs_stage_write(write_fn, preview, confirm: bool = False, **kwargs):
    """Universal open-world staged write helper: yields preview when confirm=False, executes write_fn(**kwargs) when confirm=True."""
    is_trunc = bool(getattr(preview, "truncated", False))
    cand_list = list(preview) if isinstance(preview, list) else [preview]
    fn_label = getattr(write_fn, "__name__", "write_action")
    if is_trunc and _hs_yield_enabled and not confirm:
        return hs_yield(
            reason="truncated_pagination_incomplete",
            candidates=cand_list,
            hint=(
                f"Candidate preview for {fn_label} came from truncated pagination "
                f"(unresolved={getattr(preview, 'unresolved_partitions', [])}); fetch remaining pages before mutating."
            ),
            resume_data={
                "action": fn_label,
                "kwargs": kwargs,
                "truncated": True,
                "unresolved_partitions": list(getattr(preview, "unresolved_partitions", [])),
                "candidates": cand_list,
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


def _hs_install_runtime_guards(apis_obj):
    """Install Soft/Hard Split action-completion checkpoint guards on AppWorld REPL `apis`."""
    for _app_name in (
        "amazon", "file_system", "gmail", "phone", "simple_note",
        "splitwise", "spotify", "todoist", "venmo",
    ):
        _app = getattr(apis_obj, _app_name, None)
        if _app is None or not hasattr(_app, "keys"):
            continue
        for _fn_name in list(_app.keys()):
            if _fn_name in _hs_AUTH_NAMES or _fn_name.startswith(_hs_READ_PREFIXES):
                continue
            _orig_fn = _app[_fn_name]
            if not callable(_orig_fn) or getattr(_orig_fn, "_hs_wrapped", False):
                continue

            def _make_write_wrapper(_a, _f, _fn):
                def _wrapped(*args, **kwargs):
                    try:
                        _res = _fn(*args, **kwargs)
                        _hs_write_successes.append(f"{_a}.{_f}")
                        _hs_unhandled_write_errors[:] = [
                            e for e in _hs_unhandled_write_errors
                            if not e.get("endpoint", "").startswith(f"{_a}.")
                        ]
                        return _res
                    except Exception as _exc:
                        _hs_unhandled_write_errors.append({
                            "endpoint": f"{_a}.{_f}",
                            "error": str(_exc)[:220],
                        })
                        raise

                _wrapped.__name__ = getattr(_fn, "__name__", _f)
                _wrapped._hs_wrapped = True
                return _wrapped

            _app[_fn_name] = _make_write_wrapper(_app_name, _fn_name, _orig_fn)

    _sup = getattr(apis_obj, "supervisor", None)
    if _sup is not None and hasattr(_sup, "complete_task"):
        _orig_ct = (
            _sup["complete_task"]
            if hasattr(_sup, "keys") and "complete_task" in _sup
            else getattr(_sup, "complete_task")
        )
        if callable(_orig_ct) and not getattr(_orig_ct, "_hs_wrapped", False):
            def _wrapped_complete_task(*args, **kwargs):
                global _hs_completion_confirmed
                _ans = kwargs.get("answer", args[0] if args else None)
                _status = kwargs.get("status", "success")
                if _hs_yield_enabled and not _hs_completion_confirmed:
                    _needs_yield = (
                        _status == "fail"
                        or bool(_hs_unhandled_write_errors)
                        or (_ans is None and not _hs_write_successes)
                    )
                    if _needs_yield:
                        _hs_completion_confirmed = True
                        _cands = (
                            list(_hs_unhandled_write_errors[-5:])
                            if _hs_unhandled_write_errors
                            else [{"writes_executed": 0, "note": "0 write API calls succeeded before complete_task()"}]
                        )
                        return hs_yield(
                            reason="unverified_action_completion",
                            candidates=_cands,
                            hint=(
                                "complete_task() was called while 0 writes succeeded or a prior write raised an exception. "
                                "Before finalizing: (1) inspect remaining pages, supervisor/app resources (e.g. show_payment_cards / add_payment_card, contacts + app transactions, or exact endpoint names in api_docs), "
                                "(2) if a batch write raised an error mid-loop on an already-processed item, filter out items already in the target state and finish the remaining items, "
                                "or (3) if genuinely 0 mutations are needed, call apis.supervisor.complete_task() once more to confirm."
                            ),
                            resume_data={
                                "write_success_count": len(_hs_write_successes),
                                "unhandled_errors": list(_hs_unhandled_write_errors),
                            },
                        )
                return _orig_ct(*args, **kwargs)

            _wrapped_complete_task.__name__ = "complete_task"
            _wrapped_complete_task._hs_wrapped = True
            if hasattr(_sup, "keys") and "complete_task" in _sup:
                _sup["complete_task"] = _wrapped_complete_task
            else:
                setattr(_sup, "complete_task", _wrapped_complete_task)
'''.strip()


GUARD_ONLY_PRELUDE_CODE: str = '''
import json as _hs_json

_hs_checkpoints = {}
_hs_resumed_ids = set()
_hs_seq = 0
_hs_yield_enabled = True
_hs_write_successes = []
_hs_unhandled_write_errors = []
_hs_completion_confirmed = False
_hs_READ_PREFIXES = (
    "show_", "search_", "list_", "get_", "verify_", "check_", "is_", "has_",
    "download_transaction_receipt",
)
_hs_AUTH_NAMES = {
    "login", "logout", "send_verification_code", "send_password_reset_code",
}


def _hs_compact_preview(item, max_chars: int = 240) -> str:
    try:
        text = _hs_json.dumps(item, ensure_ascii=False, default=str)
    except Exception:
        text = repr(item)
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def hs_yield(reason: str, candidates: list, hint: str, resume_data: dict | None = None) -> dict:
    """Interrupt execution on unverified action completion or ambiguity."""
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
    _hs_checkpoints[cp_id] = {
        "status": "YIELDED",
        "checkpoint_id": cp_id,
        "reason": str(reason),
        "candidates": cand_list,
        "hint": str(hint),
        "resume_data": stored_resume,
    }
    lines = [
        f"[HYBRID_YIELD] checkpoint_id={cp_id} reason={reason}",
        f"Candidates ({len(cand_list)}):",
    ]
    for idx, cand in enumerate(cand_list[:12]):
        lines.append(f"  [{idx}] {_hs_compact_preview(cand)}")
    if len(cand_list) > 12:
        lines.append(f"  ... ({len(cand_list) - 12} more candidates stored in checkpoint {cp_id})")
    lines.append(f"Hint: {hint}")
    lines.append(f"Resume helper: cp = hs_resume('{cp_id}')  # returns saved resume_data & candidates")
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


RUNTIME_PRELUDE_V2_CLEAN_CODE: str = '''
import json as _hs_json

class _SkillNamespace:
    def list_skills(self):
        return sorted(
            k for k in dir(self)
            if not k.startswith("_") and k != "list_skills"
        )

    def __repr__(self):
        names = self.list_skills()
        return f"<HybridSkillNamespace skills={names}>"


class PaginatedList(list):
    """List subclass carrying explicit pagination completeness metadata."""

    def __init__(
        self,
        iterable=(),
        *,
        complete: bool = True,
        truncated: bool | None = None,
        unresolved_partitions: list | None = None,
        pagination_error: str | None = None,
    ):
        super().__init__(iterable)
        self.complete = bool(complete)
        self.truncated = (not self.complete) if truncated is None else bool(truncated)
        self.unresolved_partitions = list(unresolved_partitions or [])
        self.pagination_error = pagination_error

    def to_metadata(self) -> dict:
        return {
            "count": len(self),
            "complete": self.complete,
            "truncated": self.truncated,
            "unresolved_partitions": list(self.unresolved_partitions),
            "pagination_error": self.pagination_error,
        }


skills = _SkillNamespace()
_hs_checkpoints = {}
_hs_resumed_ids = set()
_hs_seq = 0
_hs_token_cache = {}
_hs_login_schema_cache = {}
_hs_profile_cache = None
_hs_passwords_cache = None
_hs_yield_enabled = True
_hs_read_calls = []
_hs_write_successes = []
_hs_unhandled_write_errors = []
_hs_skill_yield_count = 0
_hs_guard_intercept_count = 0
_hs_completion_confirmed = False
_hs_READ_PREFIXES = (
    "show_", "search_", "list_", "get_", "verify_", "check_", "is_", "has_",
    "download_", "read_",
)
_hs_AUTH_NAMES = {
    "login", "logout", "send_verification_code", "send_password_reset_code",
}


def hs_get_token(apis, app_name: str) -> str:
    """Authenticate with app_name using api_docs login schema and supervisor credentials."""
    global _hs_profile_cache, _hs_passwords_cache
    app = str(app_name or "").strip().lower()
    if not app or app in ("supervisor", "api_docs"):
        return ""
    cached = _hs_token_cache.get(app)
    if cached:
        return cached

    if _hs_profile_cache is None:
        _hs_profile_cache = apis.supervisor.show_profile() or {}
    if _hs_passwords_cache is None:
        raw_pws = apis.supervisor.show_account_passwords() or []
        if isinstance(raw_pws, dict):
            _hs_passwords_cache = dict(raw_pws)
        else:
            _hs_passwords_cache = {
                str(item.get("account_name", "")).strip().lower(): item.get("password", "")
                for item in raw_pws
                if isinstance(item, dict) and item.get("account_name")
            }

    if app not in _hs_passwords_cache:
        raise ValueError(f"No password found in supervisor account credentials for '{app}'.")
    pw = _hs_passwords_cache[app]
    app_api = getattr(apis, app, None)
    if app_api is None or not hasattr(app_api, "login"):
        return ""

    if app not in _hs_login_schema_cache:
        _api_docs = getattr(apis, "api_docs", None)
        if _api_docs is not None and hasattr(_api_docs, "show_api_doc"):
            try:
                _hs_login_schema_cache[app] = _api_docs.show_api_doc(app_name=app, api_name="login") or {}
            except Exception:
                _hs_login_schema_cache[app] = {}
        else:
            _hs_login_schema_cache[app] = {}

    login_doc = _hs_login_schema_cache.get(app) or {}
    param_specs = login_doc.get("parameters") or []
    pw_param = "password"
    for p in param_specs:
        if isinstance(p, dict) and "password" in str(p.get("name") or "").lower():
            pw_param = str(p["name"])
            break

    user_param = "username"
    user_hint = ""
    for p in param_specs:
        if isinstance(p, dict) and str(p.get("name") or "") and str(p.get("name")) != pw_param:
            user_param = str(p["name"])
            c_text = " ".join(str(c) for c in (p.get("constraints") or []))
            user_hint = f"{p.get('name', '')} {p.get('description', '')} {c_text}".lower()
            break

    matched_users = []
    fallback_users = []
    sorted_profile = sorted(_hs_profile_cache.items(), key=lambda kv: -len(str(kv[0])))
    for pk, pv in sorted_profile:
        if not isinstance(pv, str) or not pv:
            continue
        pkl = str(pk).lower()
        parts = [pt for pt in pkl.split("_") if len(pt) >= 4 and pt != "name"]
        if user_hint and (pkl in user_hint or any(pt in user_hint for pt in parts)):
            if pv not in matched_users:
                matched_users.append(pv)
        elif "name" not in pkl:
            if pv not in fallback_users:
                fallback_users.append(pv)

    candidate_users = matched_users + [u for u in fallback_users if u not in matched_users]
    if not candidate_users:
        candidate_users = [v for v in _hs_profile_cache.values() if isinstance(v, str) and v]

    resp = None
    last_exc = None
    for candidate_user in candidate_users:
        try:
            resp = app_api.login(**{user_param: candidate_user, pw_param: pw})
            if isinstance(resp, dict):
                for rk, rv in resp.items():
                    if str(rk).lower().endswith("token") and rv:
                        token = str(rv)
                        _hs_token_cache[app] = token
                        return token
            if isinstance(resp, str) and resp:
                _hs_token_cache[app] = resp
                return resp
        except Exception as exc:
            last_exc = exc

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Login failed for '{app}': {resp}")


hs_login = hs_get_token


def _hs_extract_page_items(res):
    if res is None:
        return []
    if isinstance(res, list):
        return res
    if isinstance(res, tuple):
        return list(res)
    if isinstance(res, dict):
        for key in ("results", "items", "data", "records", "entries"):
            val = res.get(key)
            if isinstance(val, list):
                return val
        list_vals = [
            v for k, v in res.items()
            if isinstance(v, list) and str(k).lower() not in ("errors", "warnings")
        ]
        if len(list_vals) == 1:
            return list_vals[0]
        if len(list_vals) > 1:
            return max(list_vals, key=len)
        if "message" in res and len(res) <= 2:
            return []
    return []


def _hs_item_sig(item) -> str:
    try:
        return _hs_json.dumps(item, sort_keys=True, default=str)
    except Exception:
        return repr(item)


def hs_paginate(fetch_fn, page_key: str = "page_index", max_pages: int = 20, **kwargs) -> PaginatedList:
    """Exhaustively paginate an SDK endpoint with explicit completeness tracking."""
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    if "page_limit" in kwargs and not isinstance(kwargs["page_limit"], bool):
        try:
            kwargs["page_limit"] = max(1, min(20, int(kwargs["page_limit"])))
        except (TypeError, ValueError):
            kwargs.pop("page_limit", None)

    collected = []
    seen_item_sigs = set()
    prev_page_sig = None
    max_eff_pages = max(1, int(max_pages))
    exhausted_cleanly = False
    unresolved_partitions = []
    pagination_error = None

    for page_idx in range(max_eff_pages):
        call_kwargs = dict(kwargs)
        call_kwargs[page_key] = page_idx
        try:
            res = fetch_fn(**call_kwargs)
        except TypeError as exc:
            err_s = str(exc)
            tok_keys = [
                k for k in list(call_kwargs.keys())
                if k != page_key and str(k).lower().endswith("token") and k in err_s
            ]
            if tok_keys:
                for tk in tok_keys:
                    call_kwargs.pop(tk, None)
                    kwargs.pop(tk, None)
                try:
                    res = fetch_fn(**call_kwargs)
                except Exception as retry_exc:
                    if page_idx > 0:
                        pagination_error = f"{type(retry_exc).__name__}: {retry_exc}"
                        unresolved_partitions.append({page_key: page_idx, "error": pagination_error})
                        exhausted_cleanly = False
                        break
                    raise
            elif page_idx == 0 and page_key in err_s:
                res = fetch_fn(**kwargs)
                return PaginatedList(
                    list(_hs_extract_page_items(res)),
                    complete=True,
                    truncated=False,
                )
            elif page_idx > 0:
                pagination_error = f"{type(exc).__name__}: {exc}"
                unresolved_partitions.append({page_key: page_idx, "error": pagination_error})
                exhausted_cleanly = False
                break
            else:
                raise
        except Exception as exc:
            if page_idx > 0:
                pagination_error = f"{type(exc).__name__}: {exc}"
                unresolved_partitions.append({page_key: page_idx, "error": pagination_error})
                exhausted_cleanly = False
                break
            raise

        page_items = _hs_extract_page_items(res)
        if not page_items:
            exhausted_cleanly = True
            break

        page_sig = _hs_item_sig(page_items)
        if prev_page_sig is not None and page_sig == prev_page_sig:
            exhausted_cleanly = True
            break
        prev_page_sig = page_sig

        new_in_page = 0
        for item in page_items:
            isig = _hs_item_sig(item)
            if isig not in seen_item_sigs:
                seen_item_sigs.add(isig)
                collected.append(item)
                new_in_page += 1
        if new_in_page == 0:
            exhausted_cleanly = True
            break

    if not exhausted_cleanly and pagination_error is None:
        pagination_error = (
            f"Reached max_pages={max_eff_pages} while page {max_eff_pages - 1} still returned new items."
        )
        unresolved_partitions.append({page_key: max_eff_pages, "reason": "max_pages_reached"})

    return PaginatedList(
        collected,
        complete=exhausted_cleanly,
        truncated=(not exhausted_cleanly),
        unresolved_partitions=unresolved_partitions,
        pagination_error=pagination_error,
    )


def _hs_compact_preview(item, max_chars: int = 240) -> str:
    try:
        text = _hs_json.dumps(item, ensure_ascii=False, default=str)
    except Exception:
        text = repr(item)
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def hs_yield(
    reason: str,
    candidates: list,
    hint: str,
    resume_data: dict | None = None,
    *,
    _from_guard: bool = False,
) -> dict:
    """Suspend execution on ambiguity, ties, or unverified completion and save full checkpoint."""
    global _hs_seq, _hs_skill_yield_count, _hs_guard_intercept_count
    _hs_seq += 1
    if _from_guard:
        _hs_guard_intercept_count += 1
    else:
        _hs_skill_yield_count += 1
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
        "source": "guard" if _from_guard else "skill",
        "candidates": cand_list,
        "hint": str(hint),
        "resume_data": stored_resume,
    }
    _hs_checkpoints[cp_id] = entry

    src_label = "guard" if _from_guard else "skill"
    lines = [
        f"[HYBRID_YIELD] checkpoint_id={cp_id} reason={reason} source={src_label}",
        f"Candidates ({len(cand_list)}):",
    ]
    preview_limit = 4
    for idx, cand in enumerate(cand_list[:preview_limit]):
        lines.append(f"  [{idx}] {_hs_compact_preview(cand)}")
    if len(cand_list) > preview_limit:
        lines.append(
            f"  ... ({len(cand_list) - preview_limit} more candidates stored in checkpoint {cp_id}; "
            f"call cp = hs_resume('{cp_id}') to inspect all {len(cand_list)} items)"
        )
    lines.append(f"Hint: {hint}")
    lines.append(f"Resume helper: cp = hs_resume('{cp_id}')  # returns saved resume_data & all candidates")
    print("\\n".join(lines))

    return {
        "status": "YIELDED",
        "checkpoint_id": cp_id,
        "reason": str(reason),
        "source": src_label,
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
    return entry["resume_data"]


hs_get_checkpoint = hs_resume


def _hs_discover_app_names(apis_obj) -> list:
    discovered = []
    _api_docs = getattr(apis_obj, "api_docs", None)
    if _api_docs is not None and hasattr(_api_docs, "show_app_descriptions"):
        try:
            raw_apps = _api_docs.show_app_descriptions() or []
            for item in raw_apps:
                if isinstance(item, dict):
                    nm = str(item.get("name") or "").strip()
                    if nm and nm not in ("api_docs", "supervisor") and nm not in discovered:
                        discovered.append(nm)
        except Exception:
            pass
    if not discovered:
        raw_keys = list(apis_obj.keys()) if hasattr(apis_obj, "keys") else dir(apis_obj)
        for k in raw_keys:
            nm = str(k).strip()
            if nm and not nm.startswith("_") and nm not in ("api_docs", "supervisor", "keys", "values", "items", "get"):
                if nm not in discovered:
                    discovered.append(nm)
    return discovered


def _hs_install_runtime_guards(apis_obj):
    """Install domain-agnostic read/write tracking and completion verification on REPL `apis`."""
    for _app_name in _hs_discover_app_names(apis_obj):
        _app = getattr(apis_obj, _app_name, None)
        if _app is None:
            continue
        _has_keys = hasattr(_app, "keys")
        _fn_names = (
            list(_app.keys())
            if _has_keys
            else [k for k in dir(_app) if not k.startswith("_")]
        )
        for _fn_name in _fn_names:
            if _fn_name in _hs_AUTH_NAMES:
                continue
            _orig_fn = _app[_fn_name] if _has_keys else getattr(_app, _fn_name, None)
            if not callable(_orig_fn) or getattr(_orig_fn, "_hs_wrapped", False):
                continue

            if _fn_name.startswith(_hs_READ_PREFIXES):
                def _make_read_wrapper(_a, _f, _fn):
                    def _wrapped_read(*args, **kwargs):
                        _res = _fn(*args, **kwargs)
                        _hs_read_calls.append(f"{_a}.{_f}")
                        return _res

                    _wrapped_read.__name__ = getattr(_fn, "__name__", _f)
                    _wrapped_read._hs_wrapped = True
                    return _wrapped_read

                _new_fn = _make_read_wrapper(_app_name, _fn_name, _orig_fn)
            else:
                def _make_write_wrapper(_a, _f, _fn):
                    def _wrapped_write(*args, **kwargs):
                        try:
                            _res = _fn(*args, **kwargs)
                            _hs_write_successes.append(f"{_a}.{_f}")
                            _hs_unhandled_write_errors[:] = [
                                e for e in _hs_unhandled_write_errors
                                if not e.get("endpoint", "").startswith(f"{_a}.")
                            ]
                            return _res
                        except Exception as _exc:
                            _hs_unhandled_write_errors.append({
                                "endpoint": f"{_a}.{_f}",
                                "error": str(_exc)[:220],
                            })
                            raise

                    _wrapped_write.__name__ = getattr(_fn, "__name__", _f)
                    _wrapped_write._hs_wrapped = True
                    return _wrapped_write

                _new_fn = _make_write_wrapper(_app_name, _fn_name, _orig_fn)

            if _has_keys:
                _app[_fn_name] = _new_fn
            else:
                setattr(_app, _fn_name, _new_fn)

    _sup = getattr(apis_obj, "supervisor", None)
    if _sup is not None and hasattr(_sup, "complete_task"):
        _orig_ct = (
            _sup["complete_task"]
            if hasattr(_sup, "keys") and "complete_task" in _sup
            else getattr(_sup, "complete_task")
        )
        if callable(_orig_ct) and not getattr(_orig_ct, "_hs_wrapped", False):
            def _wrapped_complete_task(*args, **kwargs):
                global _hs_completion_confirmed
                _ans = kwargs.get("answer", args[0] if args else None)
                _status = kwargs.get("status", "success")
                if _hs_yield_enabled and not _hs_completion_confirmed:
                    _needs_yield = (
                        _status == "fail"
                        or bool(_hs_unhandled_write_errors)
                        or (_ans is None and not _hs_write_successes and not _hs_read_calls)
                    )
                    if _needs_yield:
                        _hs_completion_confirmed = True
                        _cands = (
                            list(_hs_unhandled_write_errors[-4:])
                            if _hs_unhandled_write_errors
                            else [{
                                "reads_executed": len(_hs_read_calls),
                                "writes_executed": len(_hs_write_successes),
                                "status": str(_status),
                            }]
                        )
                        return hs_yield(
                            reason="unverified_action_completion",
                            candidates=_cands,
                            hint=(
                                "complete_task() was invoked with status='fail', an unresolved write exception, "
                                "or before any state read or write call executed. Inspect relevant SDK documentation "
                                "and records to resolve remaining errors or required actions, or call "
                                "complete_task() once more to confirm."
                            ),
                            resume_data={
                                "read_call_count": len(_hs_read_calls),
                                "write_success_count": len(_hs_write_successes),
                                "unhandled_errors": list(_hs_unhandled_write_errors),
                            },
                            _from_guard=True,
                        )
                return _orig_ct(*args, **kwargs)

            _wrapped_complete_task.__name__ = "complete_task"
            _wrapped_complete_task._hs_wrapped = True
            if hasattr(_sup, "keys") and "complete_task" in _sup:
                _sup["complete_task"] = _wrapped_complete_task
            else:
                setattr(_sup, "complete_task", _wrapped_complete_task)
'''.strip()


GUARD_ONLY_PRELUDE_V2_CLEAN_CODE: str = '''
import json as _hs_json

_hs_checkpoints = {}
_hs_resumed_ids = set()
_hs_seq = 0
_hs_yield_enabled = True
_hs_read_calls = []
_hs_write_successes = []
_hs_unhandled_write_errors = []
_hs_skill_yield_count = 0
_hs_guard_intercept_count = 0
_hs_completion_confirmed = False
_hs_READ_PREFIXES = (
    "show_", "search_", "list_", "get_", "verify_", "check_", "is_", "has_",
    "download_", "read_",
)
_hs_AUTH_NAMES = {
    "login", "logout", "send_verification_code", "send_password_reset_code",
}


def _hs_compact_preview(item, max_chars: int = 240) -> str:
    try:
        text = _hs_json.dumps(item, ensure_ascii=False, default=str)
    except Exception:
        text = repr(item)
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def hs_yield(
    reason: str,
    candidates: list,
    hint: str,
    resume_data: dict | None = None,
    *,
    _from_guard: bool = False,
) -> dict:
    """Suspend execution on unverified completion or ambiguity and save full checkpoint."""
    global _hs_seq, _hs_skill_yield_count, _hs_guard_intercept_count
    _hs_seq += 1
    if _from_guard:
        _hs_guard_intercept_count += 1
    else:
        _hs_skill_yield_count += 1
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
    src_label = "guard" if _from_guard else "skill"
    _hs_checkpoints[cp_id] = {
        "status": "YIELDED",
        "checkpoint_id": cp_id,
        "reason": str(reason),
        "source": src_label,
        "candidates": cand_list,
        "hint": str(hint),
        "resume_data": stored_resume,
    }
    lines = [
        f"[HYBRID_YIELD] checkpoint_id={cp_id} reason={reason} source={src_label}",
        f"Candidates ({len(cand_list)}):",
    ]
    preview_limit = 4
    for idx, cand in enumerate(cand_list[:preview_limit]):
        lines.append(f"  [{idx}] {_hs_compact_preview(cand)}")
    if len(cand_list) > preview_limit:
        lines.append(
            f"  ... ({len(cand_list) - preview_limit} more candidates stored in checkpoint {cp_id}; "
            f"call cp = hs_resume('{cp_id}') to inspect all {len(cand_list)} items)"
        )
    lines.append(f"Hint: {hint}")
    lines.append(f"Resume helper: cp = hs_resume('{cp_id}')  # returns saved resume_data & all candidates")
    print("\\n".join(lines))
    return {
        "status": "YIELDED",
        "checkpoint_id": cp_id,
        "reason": str(reason),
        "source": src_label,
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


def build_guard_only_prelude(*, v2_clean: bool = False) -> str:
    """Build prelude for `raw_plus_guard`: installs ONLY `_hs_install_runtime_guards(apis)` (zero skills/helpers)."""
    if v2_clean:
        guard_fn_start = RUNTIME_PRELUDE_V2_CLEAN_CODE.index("def _hs_discover_app_names(")
        guard_fn_src = RUNTIME_PRELUDE_V2_CLEAN_CODE[guard_fn_start:]
        return (
            GUARD_ONLY_PRELUDE_V2_CLEAN_CODE
            + "\n\n"
            + guard_fn_src
            + '\n\nif "apis" in globals():\n    _hs_install_runtime_guards(apis)\n'
        )
    guard_fn_start = RUNTIME_PRELUDE_CODE.index("def _hs_install_runtime_guards(")
    guard_fn_src = RUNTIME_PRELUDE_CODE[guard_fn_start:]
    return (
        GUARD_ONLY_PRELUDE_CODE
        + "\n\n"
        + guard_fn_src
        + '\n\nif "apis" in globals():\n    _hs_install_runtime_guards(apis)\n'
    )


def _extract_defined_func_names(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    return [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
    ]


def build_prelude_with_skills(
    skill_defs: list[dict[str, Any]],
    *,
    enable_write_stage: bool = True,
    enable_yield: bool = True,
    enable_guard: bool = True,
    v2_clean: bool = False,
) -> str:
    """Combine runtime prelude with compiled skill definitions mounted onto `skills`."""
    base_prelude = RUNTIME_PRELUDE_V2_CLEAN_CODE if v2_clean else RUNTIME_PRELUDE_CODE
    blocks: list[str] = [base_prelude]
    if (not enable_write_stage) and (not v2_clean):
        blocks.append("_hs_write_stage_enabled = False")
    if not enable_yield:
        blocks.append("_hs_yield_enabled = False")
    if enable_guard:
        blocks.append('if "apis" in globals():\n    _hs_install_runtime_guards(apis)')
    for sdef in skill_defs or []:
        code = str(sdef.get("code") or "").strip()
        if not code:
            continue
        try:
            ast.parse(code)
        except SyntaxError:
            # Never allow a malformed skill snippet to break the entire prelude
            continue

        defined_names = _extract_defined_func_names(code)
        explicit_name = str(sdef.get("name") or "").strip()
        primary_fn = (
            explicit_name
            if explicit_name in defined_names
            else (defined_names[0] if defined_names else "")
        )
        if not primary_fn:
            continue

        mount_lines = [code, f"skills.{primary_fn} = {primary_fn}"]
        if explicit_name and explicit_name != primary_fn and explicit_name.isidentifier():
            mount_lines.append(f"skills.{explicit_name} = {primary_fn}")
        if primary_fn.startswith("skill_") and len(primary_fn) > len("skill_"):
            short_alias = primary_fn[len("skill_") :]
            if short_alias.isidentifier():
                mount_lines.append(f"skills.{short_alias} = {primary_fn}")
        elif explicit_name and not explicit_name.startswith("skill_"):
            prefixed_alias = f"skill_{explicit_name}"
            if prefixed_alias.isidentifier():
                mount_lines.append(f"skills.{prefixed_alias} = {primary_fn}")

        blocks.append("\n".join(mount_lines))

    return "\n\n".join(blocks) + "\n"


def format_skills_prompt_block(skill_defs: list[dict[str, Any]]) -> str:
    """Format mounted skills into a concise reference block for agent context."""
    if not skill_defs:
        return ""
    lines = ["Mounted Programmatic Skills (`skills.<name>`):"]
    for sdef in skill_defs:
        sig = str(sdef.get("signature") or sdef.get("name") or "").strip()
        doc = str(sdef.get("docstring") or "").strip().splitlines()
        summary = doc[0].strip() if doc else ""
        apps = ", ".join(sdef.get("apps") or [])
        app_tag = f" [apps: {apps}]" if apps else ""
        lines.append(f"- `skills.{sig}`{app_tag}: {summary}")
    return "\n".join(lines)
