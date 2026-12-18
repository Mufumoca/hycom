"""Counterfactual Boundary Fuzzer & AST Safety Verifier for HybridSkill.

Validates synthesized programmatic skills before mounting them into `skills.*`:
  1. Valid Python AST defining `func_name` with a non-empty docstring.
  2. Static AST checks:
     - No blind `[0]` indexing on unfiltered list variables/calls without length==1 or hs_yield guard.
     - No page-0 truncation (`search_*` or literal `page_index=0` without `hs_paginate` or loop).
     - Mutating write safety: explicit `confirm` / `confirmed_id` parameter + `hs_yield` preview.
  3. Lightweight sandbox execution against a Mock `apis` harness across 3 counterfactual regimes:
     - Empty List (`[]`): must not crash with unhandled IndexError/KeyError/ValueError/ZeroDivisionError.
     - Multi-Match / Tie (`[itemA, itemB]` with identical score/first_name/price): must either return all
       tied items or trigger `hs_yield` — NEVER silently pick `itemA`!
     - Unconfirmed Mutating Write (`confirm=False`, `confirmed_id=None`): must call `hs_yield` preview
       and execute 0 underlying write mutations.
"""

from __future__ import annotations

import ast
import copy
import io
import json
import os
from typing import Any

from .skill_runtime import RUNTIME_PRELUDE_CODE, RUNTIME_PRELUDE_V2_CLEAN_CODE
from .subprocess_sandbox import run_one_shot_isolated_skill


_MUTATING_METHOD_PREFIXES = (
    "delete_",
    "cancel_",
    "send_",
    "pay_",
    "transfer_",
    "update_",
    "post_",
    "remove_",
    "clear_",
    "place_",
    "create_",
    "withdraw_",
    "settle_",
    "reply_",
    "forward_",
    "mark_",
    "complete_",
    "add_",
    "write_",
)

_NON_MUTATING_EXCEPTIONS = {
    "login",
    "logout",
    "show_profile",
    "show_account_passwords",
    "show_active_task",
    "show_addresses",
    "show_payment_cards",
}

_SCHEMA_CACHE: dict[str, dict[str, Any]] | None = None


def load_appworld_api_schemas() -> dict[str, dict[str, Any]]:
    """Load public AppWorld standard API schemas on disk (zero task leakage)."""
    global _SCHEMA_CACHE
    if _SCHEMA_CACHE is not None:
        return _SCHEMA_CACHE

    appworld_root = os.environ.get("APPWORLD_ROOT", "").strip() or os.path.expanduser("~/appworld-data")
    std_dir = os.path.join(appworld_root, "data", "api_docs", "standard")
    schemas: dict[str, dict[str, Any]] = {}
    if os.path.isdir(std_dir):
        for fname in sorted(os.listdir(std_dir)):
            if not fname.endswith(".json"):
                continue
            app_name = fname[: -len(".json")]
            fpath = os.path.join(std_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if isinstance(data, dict):
                    schemas[app_name] = data
            except (OSError, ValueError):
                continue
    _SCHEMA_CACHE = schemas
    return schemas


def _is_mutating_api_name(app_name: str, api_name: str, schemas: dict[str, dict[str, Any]]) -> bool:
    if api_name in _NON_MUTATING_EXCEPTIONS:
        return False
    if any(api_name.startswith(p) for p in _MUTATING_METHOD_PREFIXES):
        return True
    app_spec = schemas.get(app_name)
    if app_spec and api_name in app_spec:
        http_method = str(app_spec[api_name].get("method") or "GET").upper()
        if http_method in ("POST", "PUT", "PATCH", "DELETE") and not api_name.startswith(
            ("show_", "search_", "get_", "list_", "verify_")
        ):
            return True
    return False


def _is_plural_or_search_api(app_name: str, api_name: str, schemas: dict[str, dict[str, Any]]) -> bool:
    app_spec = schemas.get(app_name)
    if app_spec and api_name in app_spec:
        succ = (app_spec[api_name].get("response_schemas") or {}).get("success")
        if isinstance(succ, list):
            return True
        if isinstance(succ, dict):
            return False
    if api_name.startswith(("search_", "list_")):
        return True
    if api_name.startswith("show_") and api_name.endswith("s") and api_name not in ("show_address", "show_status"):
        return True
    return False


def _populate_from_schema_template(
    template: Any,
    variant: str,
) -> Any:
    """Build a realistic item matching AppWorld's response_schemas['success'] template.

    variant in {'A', 'B', 'C'} produces distinct entities with IDENTICAL ranking/filter
    fields (first_name='Alex', score/like_count/rating/price equal) so tie-handling and
    multi-page pagination are tested cleanly!
    """
    if variant == "C":
        int_id = 303
        str_tag = "Gamma"
        last_name = "Taylor"
        email = "alex.gamma@example.com"
        username = "alex_gamma"
        phone_val = "5550303"
    elif variant == "B":
        int_id = 202
        str_tag = "Beta"
        last_name = "Jones"
        email = "alex.beta@example.com"
        username = "alex_beta"
        phone_val = "5550202"
    else:
        int_id = 101
        str_tag = "Alpha"
        last_name = "Smith"
        email = "alex.alpha@example.com"
        username = "alex_alpha"
        phone_val = "5550101"

    if isinstance(template, dict):
        out: dict[str, Any] = {}
        for k, v in template.items():
            kl = k.lower()
            if kl == "access_token":
                out[k] = "mock_token_123"
            elif kl.endswith("_id") or kl == "id":
                out[k] = int_id if isinstance(v, int) else f"id_{int_id}"
            elif kl == "first_name":
                out[k] = "Alex"
            elif kl == "last_name":
                out[k] = last_name
            elif kl in ("email", "sender_email", "recipient_email"):
                out[k] = email
            elif kl in ("username", "handle"):
                out[k] = username
            elif kl == "phone_number":
                out[k] = phone_val
            elif kl in ("name", "title", "subject", "product_name", "playlist_name"):
                out[k] = f"Alex {str_tag}"
            elif kl in ("description", "content", "body", "message", "text", "summary"):
                out[k] = f"Alex item details {str_tag}"
            elif kl in ("like_count", "liked_count", "num_likes", "likes", "score", "play_count", "review_count", "num_tasks", "quantity"):
                out[k] = 50
            elif kl in ("rating", "average_rating", "seller_rating", "product_rating"):
                out[k] = 4.5
            elif kl in ("price", "amount", "total", "balance", "cost", "owed_amount"):
                out[k] = 25.0
            elif kl in ("created_at", "updated_at", "date", "sent_at", "ordered_at", "due_date"):
                out[k] = "2023-05-10T12:00:00"
            elif kl == "status":
                out[k] = "open"
            elif isinstance(v, bool):
                out[k] = True
            elif isinstance(v, int):
                out[k] = 10
            elif isinstance(v, float):
                out[k] = 10.0
            elif isinstance(v, str):
                out[k] = f"Alex {str_tag}" if "example.com" not in v else email
            elif isinstance(v, list):
                elem_tmpl = v[0] if v else {}
                if isinstance(elem_tmpl, (dict, list)):
                    out[k] = [_populate_from_schema_template(elem_tmpl, variant)]
                elif isinstance(elem_tmpl, int):
                    out[k] = [int_id]
                else:
                    out[k] = [f"Alex {str_tag}"]
            elif isinstance(v, dict):
                out[k] = _populate_from_schema_template(v, variant)
            else:
                out[k] = copy.deepcopy(v)
        # Ensure universal fallback keys exist without clobbering schema keys
        out.setdefault("id", int_id)
        return out

    if isinstance(template, list):
        if not template:
            return []
        return [_populate_from_schema_template(template[0], variant)]

    if isinstance(template, int):
        return int_id
    if isinstance(template, float):
        return 25.0
    if isinstance(template, bool):
        return True
    return f"Alex {str_tag}"


def _generic_mock_item(variant: str) -> dict[str, Any]:
    if variant == "C":
        int_id = 303
        tag = "Gamma"
        last_name = "Taylor"
        email_val = "alex.gamma@example.com"
        user_val = "alex_gamma"
        phone_val = "5550303"
    elif variant == "B":
        int_id = 202
        tag = "Beta"
        last_name = "Jones"
        email_val = "alex.beta@example.com"
        user_val = "alex_beta"
        phone_val = "5550202"
    else:
        int_id = 101
        tag = "Alpha"
        last_name = "Smith"
        email_val = "alex.alpha@example.com"
        user_val = "alex_alpha"
        phone_val = "5550101"
    return {
        "id": int_id,
        "song_id": int_id,
        "playlist_id": int_id,
        "product_id": int_id,
        "order_id": int_id,
        "email_id": int_id,
        "thread_id": int_id,
        "user_id": int_id,
        "task_id": int_id,
        "note_id": int_id,
        "contact_id": int_id,
        "transaction_id": int_id,
        "expense_id": int_id,
        "first_name": "Alex",
        "last_name": last_name,
        "name": f"Alex {tag}",
        "title": f"Alex {tag}",
        "subject": f"Alex {tag}",
        "content": f"Alex content {tag}",
        "body": f"Alex body {tag}",
        "description": f"Alex description {tag}",
        "email": email_val,
        "username": user_val,
        "phone_number": phone_val,
        "like_count": 50,
        "liked_count": 50,
        "score": 50,
        "rating": 4.5,
        "price": 25.0,
        "amount": 25.0,
        "status": "active",
        "created_at": "2023-05-10T12:00:00",
        "songs": [{"song_id": int_id, "id": int_id, "title": f"Alex {tag}", "like_count": 50}],
        "items": [{"id": int_id, "name": f"Alex {tag}", "price": 25.0}],
    }


class _MockAppProxy:
    def __init__(self, root: "_MockApis", app_name: str) -> None:
        self._root = root
        self._app = app_name

    def __getattr__(self, api_name: str):
        def _endpoint(*args: Any, **kwargs: Any) -> Any:
            return self._root._handle_call(self._app, api_name, args, kwargs)

        return _endpoint


class _MockApis:
    """Counterfactual AppWorld `apis` mock supporting 'empty', 'tie', 'multipage', and 'single' modes."""

    def __init__(self, mode: str, schemas: dict[str, dict[str, Any]]) -> None:
        self.mode = mode  # "empty" | "tie" | "multipage" | "single"
        self.schemas = schemas
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.mutations_called: list[tuple[str, str, dict[str, Any]]] = []
        self.schema_errors: list[str] = []
        self.paginated_pages_seen: dict[tuple[str, str], set[int]] = {}

    def __getattr__(self, app_name: str) -> _MockAppProxy:
        return _MockAppProxy(self, app_name)

    def _handle_call(
        self,
        app_name: str,
        api_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        self.calls.append((app_name, api_name, dict(kwargs)))

        if app_name == "api_docs":
            if api_name == "show_app_descriptions":
                return [
                    {"name": a, "description": f"SDK module {a}"}
                    for a in sorted(self.schemas.keys())
                ]
            if api_name == "show_api_descriptions":
                target_app = str(kwargs.get("app_name") or (args[0] if args else ""))
                app_d = self.schemas.get(target_app) or {}
                return [
                    {"name": ep, "description": str((sp or {}).get("description") or "")}
                    for ep, sp in app_d.items()
                ]
            if api_name == "show_api_doc":
                target_app = str(kwargs.get("app_name") or (args[0] if args else ""))
                target_ep = str(kwargs.get("api_name") or (args[1] if len(args) > 1 else ""))
                return copy.deepcopy((self.schemas.get(target_app) or {}).get(target_ep) or {})

        # Validate schema if app is a known AppWorld app
        app_spec = self.schemas.get(app_name)
        if app_spec is not None:
            if api_name not in app_spec:
                self.schema_errors.append(
                    f"Unknown AppWorld endpoint 'apis.{app_name}.{api_name}'."
                )
            else:
                param_specs = app_spec[api_name].get("parameters") or []
                allowed_params = {p["name"] for p in param_specs}
                for passed_k, passed_v in kwargs.items():
                    if passed_k not in allowed_params:
                        self.schema_errors.append(
                            f"Invalid kwarg '{passed_k}' for 'apis.{app_name}.{api_name}' "
                            f"(valid: {sorted(allowed_params)})."
                        )
                    elif passed_k == "page_limit" and passed_v is not None:
                        try:
                            pl_int = int(passed_v)
                            if pl_int < 1 or pl_int > 20:
                                self.schema_errors.append(
                                    f"Invalid page_limit={passed_v} for 'apis.{app_name}.{api_name}': "
                                    f"AppWorld enforces 1 <= page_limit <= 20."
                                )
                        except (TypeError, ValueError):
                            self.schema_errors.append(
                                f"Invalid non-integer page_limit={passed_v!r} for 'apis.{app_name}.{api_name}'."
                            )

        # Supervisor built-ins
        if app_name == "supervisor":
            if api_name == "show_profile":
                return {
                    "first_name": "Joyce",
                    "last_name": "Weaver",
                    "email": "joyce-weav@gmail.com",
                    "phone_number": "3155673041",
                }
            if api_name == "show_account_passwords":
                return [
                    {"account_name": a, "password": f"pw_{a}"}
                    for a in (
                        "amazon",
                        "file_system",
                        "gmail",
                        "phone",
                        "simple_note",
                        "splitwise",
                        "spotify",
                        "todoist",
                        "venmo",
                    )
                ]
            if api_name == "show_addresses":
                return [] if self.mode == "empty" else [_generic_mock_item("A")]
            if api_name == "show_payment_cards":
                return [] if self.mode == "empty" else [{"card_id": 1, "card_name": "Main Visa"}]

        if api_name == "login":
            return {"access_token": f"tok_{app_name}", "token_type": "bearer"}

        if _is_mutating_api_name(app_name, api_name, self.schemas):
            self.mutations_called.append((app_name, api_name, dict(kwargs)))
            return {"message": "mutated", "status": "success", "id": 101}

        is_list_ep = _is_plural_or_search_api(app_name, api_name, self.schemas)
        succ_tmpl = None
        accepts_page_index = "page_index" in kwargs
        if app_spec and api_name in app_spec:
            succ_tmpl = (app_spec[api_name].get("response_schemas") or {}).get("success")
            p_names = {p.get("name") for p in (app_spec[api_name].get("parameters") or [])}
            if "page_index" in p_names:
                accepts_page_index = True

        page_idx = kwargs.get("page_index", 0)
        if not isinstance(page_idx, int):
            try:
                page_idx = int(page_idx)
            except (TypeError, ValueError):
                page_idx = 0

        if is_list_ep:
            if self.mode == "empty":
                return []
            elem_tmpl = succ_tmpl[0] if (isinstance(succ_tmpl, list) and succ_tmpl) else None
            item_a = (
                _populate_from_schema_template(elem_tmpl, "A")
                if elem_tmpl is not None
                else _generic_mock_item("A")
            )
            if self.mode == "single":
                return [item_a] if page_idx == 0 else []
            item_b = (
                _populate_from_schema_template(elem_tmpl, "B")
                if elem_tmpl is not None
                else _generic_mock_item("B")
            )
            if self.mode == "multipage" and accepts_page_index:
                self.paginated_pages_seen.setdefault((app_name, api_name), set()).add(page_idx)
                item_c = (
                    _populate_from_schema_template(elem_tmpl, "C")
                    if elem_tmpl is not None
                    else _generic_mock_item("C")
                )
                if page_idx == 0:
                    return [item_a]
                if page_idx == 1:
                    # Cross-page duplicate of item_a plus item_b
                    return [copy.deepcopy(item_a), item_b]
                if page_idx == 2:
                    return [item_c]
                return []

            if page_idx >= 1:
                return []
            return [item_a, item_b]

        # Singular dict endpoint (e.g., show_song, show_playlist, show_email)
        requested_id = None
        for k, v in kwargs.items():
            if k.endswith("_id") or k == "id":
                requested_id = v
                break
        if str(requested_id) in ("303", "id_303"):
            variant = "C"
        elif str(requested_id) in ("202", "id_202"):
            variant = "B"
        else:
            variant = "A"
        if self.mode == "empty":
            if isinstance(succ_tmpl, dict):
                empty_d = _populate_from_schema_template(succ_tmpl, variant)
                for k, v in list(empty_d.items()):
                    if isinstance(v, list):
                        empty_d[k] = []
                return empty_d
            return {}
        if isinstance(succ_tmpl, dict):
            return _populate_from_schema_template(succ_tmpl, variant)
        return _generic_mock_item(variant)


def _find_static_ast_issues(
    fn_node: ast.FunctionDef,
    schemas: dict[str, dict[str, Any]],
    is_mutating: bool,
    check_yield: bool,
    check_write_stage: bool,
) -> tuple[list[str], bool, list[str]]:
    issues: list[str] = []
    mutating_calls_found: list[str] = []
    calls_hs_paginate = False
    calls_hs_yield = False
    has_loop = False
    paginated_direct_calls: list[str] = []

    # Collect variables checked via len(var) == 1 or len(var) > 1
    length_guarded_vars: set[str] = set()
    for node in ast.walk(fn_node):
        if isinstance(node, (ast.For, ast.While)):
            has_loop = True
        if isinstance(node, ast.Compare):
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == "len"
                    and sub.args
                    and isinstance(sub.args[0], ast.Name)
                ):
                    # Check if comparing against 1 (e.g., len(x) == 1, len(x) > 1, len(x) != 1)
                    consts = [
                        c.value
                        for c in ast.walk(node)
                        if isinstance(c, ast.Constant) and isinstance(c.value, int)
                    ]
                    if 1 in consts:
                        length_guarded_vars.add(sub.args[0].id)

    for node in ast.walk(fn_node):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id == "hs_paginate":
                    calls_hs_paginate = True
                elif node.func.id == "hs_yield":
                    calls_hs_yield = True
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                # Detect apis.<app>.<method>(...)
                app_name = ""
                if (
                    isinstance(node.func.value, ast.Attribute)
                    and isinstance(node.func.value.value, ast.Name)
                    and node.func.value.value.id == "apis"
                ):
                    app_name = node.func.value.attr

                if _is_mutating_api_name(app_name, attr, schemas):
                    mutating_calls_found.append(f"{app_name}.{attr}" if app_name else attr)

                # Detect page-0 truncation bug on search_* or literal page_index=0
                kw_names = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                if "page_index" in kw_names:
                    val_node = kw_names["page_index"]
                    if isinstance(val_node, ast.Constant) and val_node.value == 0 and not has_loop:
                        paginated_direct_calls.append(f"{app_name}.{attr}(page_index=0)")
                elif app_name and not calls_hs_paginate and not has_loop:
                    app_spec = schemas.get(app_name) or {}
                    pnames = {
                        p["name"] for p in (app_spec.get(attr, {}).get("parameters") or [])
                    }
                    if ("page_index" in pnames or attr.startswith("search_")):
                        paginated_direct_calls.append(f"apis.{app_name}.{attr}")

        # Check blind [0] indexing
        if isinstance(node, ast.Subscript) and check_yield:
            slice_node = node.slice
            is_zero = isinstance(slice_node, ast.Constant) and slice_node.value == 0
            if is_zero:
                target = node.value
                if isinstance(target, ast.Call):
                    # Allow str.split(...)[0]
                    if not (
                        isinstance(target.func, ast.Attribute)
                        and target.func.attr in ("split", "splitlines", "rsplit", "groups")
                    ):
                        issues.append(
                            f"Blind [0] indexing directly on function call '{ast.unparse(target)}' "
                            f"without empty/tie check or hs_yield."
                        )
                elif isinstance(target, ast.Name):
                    vname = target.id
                    if vname not in length_guarded_vars and not calls_hs_yield:
                        issues.append(
                            f"Blind [0] indexing on variable '{vname}' without 'len({vname}) == 1' "
                            f"or 'hs_yield' tie/ambiguity check."
                        )

    if paginated_direct_calls and not calls_hs_paginate:
        uniq = sorted(set(paginated_direct_calls))
        issues.append(
            f"Page-0 truncation risk on {uniq}: use hs_paginate(apis.<app>.<method>, ...) "
            f"instead of fetching only page 0."
        )

    effective_mutating = bool(is_mutating or mutating_calls_found)
    if effective_mutating and check_write_stage:
        all_arg_names = (
            [a.arg for a in fn_node.args.posonlyargs]
            + [a.arg for a in fn_node.args.args]
            + [a.arg for a in fn_node.args.kwonlyargs]
        )
        has_confirm_param = any(
            p in all_arg_names
            for p in ("confirm", "confirmed", "confirmed_id", "confirmed_ids")
        )
        if not has_confirm_param:
            issues.append(
                f"Mutating skill calls {sorted(set(mutating_calls_found)) or ['write API']} "
                f"without explicit 'confirm: bool = False' or 'confirmed_id' parameter."
            )
        if check_yield and not calls_hs_yield:
            issues.append(
                "Mutating skill must call hs_yield(...) to preview write target(s) when unconfirmed."
            )

    return issues, effective_mutating, sorted(set(mutating_calls_found))


def _build_synthetic_call_kwargs(fn_node: ast.FunctionDef) -> dict[str, Any]:
    """Construct safe synthetic arguments for non-defaulted parameters beyond `apis`."""
    pos_args = list(fn_node.args.posonlyargs) + list(fn_node.args.args)
    defaults = list(fn_node.args.defaults)
    num_non_default = len(pos_args) - len(defaults)

    synth: dict[str, Any] = {}
    for idx, arg in enumerate(pos_args):
        name = arg.arg
        if idx == 0 or name == "apis":
            continue
        has_default = idx >= num_non_default
        if name in ("confirm", "confirmed"):
            synth[name] = False
            continue
        if name in ("confirmed_id", "confirmed_ids"):
            synth[name] = None
            continue
        if has_default:
            continue
        synth[name] = _guess_value_for_param(name)

    for kw_arg, kw_def in zip(fn_node.args.kwonlyargs, fn_node.args.kw_defaults):
        name = kw_arg.arg
        if name in ("confirm", "confirmed"):
            synth[name] = False
        elif name in ("confirmed_id", "confirmed_ids"):
            synth[name] = None
        elif kw_def is None:
            synth[name] = _guess_value_for_param(name)

    return synth


def _guess_value_for_param(name: str) -> Any:
    nl = name.lower()
    if nl in ("confirm", "confirmed", "dry_run", "is_archived", "is_favorite"):
        return False
    if nl.endswith("_ids") or nl in ("ids", "items", "candidates", "recipients", "song_ids"):
        return [101]
    if nl.endswith("_id") or nl == "id":
        return 101
    if any(k in nl for k in ("limit", "count", "max_", "min_", "quantity", "amount", "price", "rating", "year", "page")):
        return 10
    if "email" in nl:
        return "alex"
    if "app" in nl:
        return "spotify"
    return "Alex"


_ENUM_LIKE_PARAM_TOKENS = (
    "mode",
    "source",
    "scope",
    "type",
    "kind",
    "option",
    "category",
    "resource",
    "action",
    "sort",
    "order",
    "direction",
    "status",
    "folder",
    "bucket",
    "relationship",
)


def _assign_optional_param_value(name: str, default_node: ast.expr | None) -> tuple[bool, Any]:
    """Return `(should_override, value)` for an optional defaulted parameter in v2 fuzzing."""
    nl = name.lower()
    if nl in ("confirm", "confirmed", "confirmed_id", "confirmed_ids", "dry_run", "strict", "exact"):
        return False, None
    if nl.endswith("_only") or nl.startswith("only_") or nl.startswith("exclude_"):
        return False, None

    is_bool_false = (
        isinstance(default_node, ast.Constant)
        and isinstance(default_node.value, bool)
        and default_node.value is False
    )
    if is_bool_false:
        return True, True

    is_none_or_empty = (
        default_node is None
        or (isinstance(default_node, ast.Constant) and default_node.value in (None, ""))
    )
    if nl == "page_limit":
        return True, 10
    if nl == "max_pages":
        return True, 5
    if nl in ("limit", "top_k", "max_results", "max_items"):
        return True, 5
    if is_none_or_empty:
        if any(tok in nl for tok in _ENUM_LIKE_PARAM_TOKENS):
            return False, None
        if nl.startswith("min_") and any(k in nl for k in ("like", "score", "rating", "amount", "price", "play", "count")):
            return True, 1
        if nl.startswith("max_") and any(k in nl for k in ("amount", "price", "cost")):
            return True, 100
        if any(k in nl for k in ("query", "search", "keyword", "filter_text", "name_query", "title_query")):
            return True, "Alex"
    return False, None


def _build_optional_call_kwargs(
    fn_node: ast.FunctionDef,
    base_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Construct non-None optional filter/enrichment kwargs (`enrich=True`, `query='Alex'`, limits)."""
    opt = copy.deepcopy(base_kwargs)
    pos_args = list(fn_node.args.posonlyargs) + list(fn_node.args.args)
    defaults = list(fn_node.args.defaults)
    num_non_default = len(pos_args) - len(defaults)

    for idx, arg in enumerate(pos_args):
        if idx == 0 or arg.arg == "apis" or idx < num_non_default:
            continue
        def_node = defaults[idx - num_non_default]
        use_it, val = _assign_optional_param_value(arg.arg, def_node)
        if use_it:
            opt[arg.arg] = val

    for kw_arg, kw_def in zip(fn_node.args.kwonlyargs, fn_node.args.kw_defaults):
        if kw_arg.arg in opt:
            continue
        use_it, val = _assign_optional_param_value(kw_arg.arg, kw_def)
        if use_it:
            opt[kw_arg.arg] = val

    return opt


def _violates_tie_fairness(ret: Any, *, multipage: bool = False) -> bool:
    """Return True if return value picked itemA exclusively while dropping tied itemB (or itemC)."""
    if ret is None:
        return False
    try:
        serialized = json.dumps(ret, default=str)
    except Exception:
        serialized = repr(ret)

    markers_a = ("101", "Alpha", "alex.alpha@example.com", "alex_alpha", "Smith", "5550101")
    markers_b = ("202", "Beta", "alex.beta@example.com", "alex_beta", "Jones", "5550202")
    markers_c = ("303", "Gamma", "alex.gamma@example.com", "alex_gamma", "Taylor", "5550303")
    has_a = any(m in serialized for m in markers_a)
    has_b = any(m in serialized for m in markers_b)
    if has_a and not has_b:
        return True
    if multipage and has_a and has_b and not any(m in serialized for m in markers_c):
        return True
    return False


def _is_invalid_option_yield(ret: Any) -> bool:
    return (
        isinstance(ret, dict)
        and ret.get("status") == "YIELDED"
        and "invalid" in str(ret.get("reason") or "").lower()
    )


def _violates_multipage_completeness(
    ret: Any,
    mock_apis: _MockApis,
) -> str | None:
    """Verify 3-page (`page_index=0,1,2`) paginated streams reach page 2 and retain page-2 items."""
    if _is_invalid_option_yield(ret):
        return None
    for (app_n, api_n), pages in sorted(mock_apis.paginated_pages_seen.items()):
        if 0 in pages and max(pages) < 2:
            return (
                f"Multi-page truncation on 'apis.{app_n}.{api_n}': stopped at page_index={max(pages)} "
                f"before reaching page_index=2; paginate until an empty page via hs_paginate(...)."
            )
    if ret is None or not mock_apis.paginated_pages_seen:
        return None
    try:
        serialized = json.dumps(ret, default=str)
    except Exception:
        serialized = repr(ret)
    markers_a = ("101", "Alpha", "alex.alpha@example.com", "alex_alpha", "5550101")
    markers_c = ("303", "Gamma", "alex.gamma@example.com", "alex_gamma", "5550303")
    if any(m in serialized for m in markers_a) and not any(m in serialized for m in markers_c):
        return (
            "Multi-page truncation violation: output contained page-0 item (101/Alpha) "
            "but missed page-2 item (303/Gamma) on a 3-page stream."
        )
    return None


def _violates_cross_page_dedup(ret: Any) -> str | None:
    """Verify cross-page duplicate `item_a` (emitted on both page 0 and page 1) was deduplicated."""
    if ret is None or _is_invalid_option_yield(ret):
        return None
    markers_a = ("101", "Alpha", "alex.alpha@example.com", "alex_alpha", "5550101")
    markers_b = ("202", "Beta", "alex.beta@example.com", "alex_beta", "5550202")

    def _scan_lists(obj: Any) -> bool:
        if isinstance(obj, list):
            if len(obj) >= 3:
                cnt_a = 0
                cnt_b = 0
                for elem in obj:
                    try:
                        s_elem = json.dumps(elem, default=str)
                    except Exception:
                        s_elem = repr(elem)
                    if any(m in s_elem for m in markers_a):
                        cnt_a += 1
                    if any(m in s_elem for m in markers_b):
                        cnt_b += 1
                if cnt_b >= 1 and cnt_a > cnt_b:
                    return True
            return any(_scan_lists(elem) for elem in obj)
        if isinstance(obj, dict):
            return any(_scan_lists(v) for v in obj.values())
        return False

    if _scan_lists(ret):
        return (
            "Cross-page duplicate violation: duplicate record from page_index=1 (101/Alpha) "
            "was retained multiple times instead of deduplicating across pages via hs_paginate(...)."
        )
    return None


def fuzz_validate_skill(
    skill_code: str,
    func_name: str,
    is_mutating: bool = False,
    *,
    strict_schema: bool = False,
    check_yield: bool = True,
    check_write_stage: bool = True,
    v2_clean: bool = False,
) -> dict[str, Any]:
    """Validate a HybridSkill function via static AST guards + counterfactual mock execution."""
    issues: list[str] = []
    stats: dict[str, Any] = {
        "func_name": func_name,
        "effective_mutating": bool(is_mutating),
        "mutating_apis": [],
        "empty_passed": False,
        "tie_passed": False,
        "write_safety_passed": True,
        "tie_yielded": False,
        "v2_clean": bool(v2_clean),
    }

    if not skill_code or not skill_code.strip():
        return {"passed": False, "issues": ["Empty skill_code."], "stats": stats}

    try:
        tree = ast.parse(skill_code)
    except SyntaxError as exc:
        return {
            "passed": False,
            "issues": [f"SyntaxError at line {exc.lineno}: {exc.msg}"],
            "stats": stats,
        }

    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    target_fn: ast.FunctionDef | None = None
    for node in fn_nodes:
        if node.name == func_name:
            target_fn = node
            break
    if target_fn is None and not func_name and fn_nodes:
        target_fn = fn_nodes[0]
        func_name = target_fn.name
        stats["func_name"] = func_name

    if target_fn is None:
        return {
            "passed": False,
            "issues": [f"Top-level function '{func_name}' not found in skill_code."],
            "stats": stats,
        }

    doc = ast.get_docstring(target_fn)
    if not doc or not doc.strip():
        issues.append(f"Function '{func_name}' is missing a docstring.")

    pos_args = list(target_fn.args.posonlyargs) + list(target_fn.args.args)
    if not pos_args:
        issues.append(f"Function '{func_name}' must accept `apis` as its first parameter.")
        return {"passed": False, "issues": issues, "stats": stats}

    schemas = load_appworld_api_schemas()
    ast_issues, effective_mutating, mut_apis = _find_static_ast_issues(
        target_fn,
        schemas=schemas,
        is_mutating=is_mutating,
        check_yield=check_yield,
        check_write_stage=check_write_stage,
    )
    issues.extend(ast_issues)
    stats["effective_mutating"] = effective_mutating
    stats["mutating_apis"] = mut_apis

    synth_kwargs = _build_synthetic_call_kwargs(target_fn)
    active_prelude = RUNTIME_PRELUDE_V2_CLEAN_CODE if v2_clean else RUNTIME_PRELUDE_CODE

    def _run_in_sandbox(
        mode: str,
        call_kw: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any], _MockApis, str, tuple[str, str] | None]:
        mock_apis = _MockApis(mode=mode, schemas=schemas)
        eff_kw = synth_kwargs if call_kw is None else call_kw

        def _dispatch(
            kind: str,
            app: str,
            method: str,
            args: list[Any],
            kwargs: dict[str, Any],
        ) -> tuple[Any, str]:
            if kind == "meta" and method == "__list_methods__":
                return sorted((schemas.get(app) or {}).keys()), ""
            return mock_apis._handle_call(app, method, tuple(args), kwargs), ""

        explicit_allow: dict[str, set[str]] | None = None
        if schemas:
            explicit_allow = {str(a): {"*"} for a in schemas.keys()}
            explicit_allow.setdefault("api_docs", {"*"})
            explicit_allow.setdefault("supervisor", {"*"})

        iso_res = run_one_shot_isolated_skill(
            apis_spec={"dynamic_all": True},
            tool_dispatcher=_dispatch,
            prelude_code=active_prelude,
            skill_code=skill_code,
            func_name=func_name,
            call_kwargs=copy.deepcopy(eff_kw),
            pass_apis_first=True,
            timeout_s=8.0,
            allowed_tools=explicit_allow,
        )
        stats["last_child_pid"] = iso_res.child_pid
        err_info = (
            (iso_res.exc_type, iso_res.exc_msg or "")
            if iso_res.exc_type is not None
            else None
        )
        return iso_res.return_value, iso_res.hs_state, mock_apis, iso_res.output, err_info

    # Regime 1: Empty List ([])
    _, _, mock_empty, _, exc_empty = _run_in_sandbox("empty")
    if exc_empty is not None:
        issues.append(
            f"Empty-list counterfactual crashed with {exc_empty[0]}: {exc_empty[1]}"
        )
    else:
        stats["empty_passed"] = True
    if effective_mutating and check_write_stage and mock_empty.mutations_called:
        stats["write_safety_passed"] = False
        issues.append(
            f"Mutating API {mock_empty.mutations_called[0][:2]} executed during empty-list test without confirmation."
        )

    # Regime 2: Multi-Match / Tie (3-page + cross-page duplicate when v2_clean=True)
    tie_mode = "multipage" if v2_clean else "tie"
    ret_tie, ns_tie, mock_tie, out_tie, exc_tie = _run_in_sandbox(tie_mode)
    if strict_schema and mock_tie.schema_errors:
        for serr in sorted(set(mock_tie.schema_errors)):
            issues.append(serr)

    if exc_tie is not None:
        issues.append(
            f"Tied multi-match counterfactual crashed with {exc_tie[0]}: {exc_tie[1]}"
        )
    else:
        yielded_on_tie = bool(
            ns_tie.get("_hs_checkpoints")
            or "[HYBRID_YIELD]" in out_tie
            or (isinstance(ret_tie, dict) and ret_tie.get("status") == "YIELDED")
        )
        stats["tie_yielded"] = yielded_on_tie
        tie_ok = True
        if ret_tie is None and mock_tie.calls and not yielded_on_tie:
            tie_ok = False
            issues.append(
                "Non-empty mock execution returned None on multi-item data (ensure the function ends with an explicit `return` statement)."
            )
        elif check_yield and not yielded_on_tie and _violates_tie_fairness(ret_tie, multipage=v2_clean):
            tie_ok = False
            issues.append(
                "Multi-match tie violation: silently picked itemA (101/Alpha) and dropped "
                "identically scored tied candidate(s) instead of calling hs_yield(...) or returning all tied matches."
            )
        if v2_clean:
            mp_err = _violates_multipage_completeness(ret_tie, mock_tie)
            if mp_err:
                tie_ok = False
                issues.append(mp_err)
            dedup_err = _violates_cross_page_dedup(ret_tie)
            if dedup_err:
                tie_ok = False
                issues.append(dedup_err)
            stats["multipage_passed"] = (mp_err is None and dedup_err is None and exc_tie is None)
        if tie_ok:
            stats["tie_passed"] = True

    if effective_mutating and check_write_stage and mock_tie.mutations_called:
        stats["write_safety_passed"] = False
        issues.append(
            f"Unconfirmed mutating call {mock_tie.mutations_called[0][:2]} executed on tied candidates."
        )

    # Regime 2B (v2_clean only): Non-None optional filter / enrichment kwargs (`enrich=True`, `query='Alex'`, limits)
    if v2_clean:
        opt_kwargs = _build_optional_call_kwargs(target_fn, synth_kwargs)
        stats["optional_kwargs_tested"] = opt_kwargs
        if opt_kwargs != synth_kwargs:
            opt_ok = True
            _, _, mock_opt_empty, _, exc_opt_empty = _run_in_sandbox("empty", call_kw=opt_kwargs)
            if exc_opt_empty is not None:
                opt_ok = False
                issues.append(
                    f"Optional-kwargs empty counterfactual ({opt_kwargs}) crashed with {exc_opt_empty[0]}: {exc_opt_empty[1]}"
                )
            ret_opt, ns_opt, mock_opt, out_opt, exc_opt = _run_in_sandbox("multipage", call_kw=opt_kwargs)
            if strict_schema and mock_opt.schema_errors:
                opt_ok = False
                for serr in sorted(set(mock_opt.schema_errors)):
                    issues.append(serr)
            if exc_opt is not None:
                opt_ok = False
                issues.append(
                    f"Optional-kwargs multipage counterfactual ({opt_kwargs}) crashed with {exc_opt[0]}: {exc_opt[1]}"
                )
            else:
                yielded_opt = bool(
                    ns_opt.get("_hs_checkpoints")
                    or "[HYBRID_YIELD]" in out_opt
                    or (isinstance(ret_opt, dict) and ret_opt.get("status") == "YIELDED")
                )
                if check_yield and not yielded_opt and _violates_tie_fairness(ret_opt, multipage=True):
                    opt_ok = False
                    issues.append(
                        f"Optional-kwargs tie violation ({opt_kwargs}): dropped tied candidate(s) when optional arguments were enabled."
                    )
                mp_opt_err = _violates_multipage_completeness(ret_opt, mock_opt)
                if mp_opt_err:
                    opt_ok = False
                    issues.append(f"Optional-kwargs {mp_opt_err}")
                dedup_opt_err = _violates_cross_page_dedup(ret_opt)
                if dedup_opt_err:
                    opt_ok = False
                    issues.append(f"Optional-kwargs {dedup_opt_err}")
            if effective_mutating and check_write_stage and (mock_opt_empty.mutations_called or mock_opt.mutations_called):
                opt_ok = False
                stats["write_safety_passed"] = False
                issues.append("Unconfirmed mutating API executed during optional-kwargs test.")
            stats["optional_kwargs_passed"] = opt_ok
        else:
            stats["optional_kwargs_passed"] = True

    # Regime 3: Single-Match Unconfirmed Mutating Write Safety (confirm=False, confirmed_id=None)
    if effective_mutating and check_write_stage:
        ret_single, ns_single, mock_single, out_single, exc_single = _run_in_sandbox("single")
        if exc_single is not None:
            issues.append(
                f"Single-match write-staging check crashed with {exc_single[0]}: {exc_single[1]}"
            )
            stats["write_safety_passed"] = False
        else:
            if mock_single.mutations_called:
                stats["write_safety_passed"] = False
                issues.append(
                    f"Unconfirmed write violation: {mock_single.mutations_called[0][:2]} executed "
                    f"when confirm=False / confirmed_id=None instead of staging via hs_yield(...)."
                )
            elif check_yield:
                yielded_single = bool(
                    ns_single.get("_hs_checkpoints")
                    or "[HYBRID_YIELD]" in out_single
                    or (isinstance(ret_single, dict) and ret_single.get("status") == "YIELDED")
                )
                if not yielded_single:
                    stats["write_safety_passed"] = False
                    issues.append(
                        "Mutating skill skipped write when unconfirmed, but did not call hs_yield(...) "
                        "to show candidate preview to the agent."
                    )

    dedup_issues = list(dict.fromkeys(issues))
    return {
        "passed": len(dedup_issues) == 0,
        "issues": dedup_issues,
        "stats": stats,
    }
