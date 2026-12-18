"""Soft/Hard Split Interruptible Programmatic Skill Compiler (`HybridSkill`).

Clusters `train` rollout trajectories by AppWorld app/API co-occurrence patterns,
injects exact public AppWorld API schemas for observed endpoints, synthesizes
modular `def skill_<name>(apis, ...)` functions via `gpt-6-luna`, validates them
through `fuzz_validate_skill`, and performs up to 2 diagnostic self-repair rounds.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
import json
import re
from typing import Any

from .client import LLMClient
from .env_runner import extract_python_code
from .fuzzer import fuzz_validate_skill, load_appworld_api_schemas


_DOMAIN_APPS = (
    "spotify",
    "amazon",
    "venmo",
    "gmail",
    "splitwise",
    "todoist",
    "simple_note",
    "phone",
    "file_system",
)

_API_CALL_RE = re.compile(r"\bapis\.([a-z_]+)\.([a-z0-9_]+)")


def _extract_trace_features(
    record: dict[str, Any],
    domain_apps: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    active_apps = domain_apps if domain_apps else _DOMAIN_APPS
    traj = record.get("trajectory") or []
    instruction = str(record.get("instruction") or "").strip()
    if not instruction and traj and isinstance(traj[0], dict):
        instruction = str(traj[0].get("task_instruction") or "").strip()

    apps_counter: Counter[str] = Counter()
    api_pairs: Counter[tuple[str, str]] = Counter()
    code_snippets: list[str] = []

    for step in traj:
        if not isinstance(step, dict):
            continue
        code = str(step.get("code") or "")
        if not code:
            continue
        code_snippets.append(code)
        for app_name, api_name in _API_CALL_RE.findall(code):
            if app_name == "api_docs":
                continue
            if app_name == "supervisor" and api_name == "complete_task":
                continue
            api_pairs[(app_name, api_name)] += 1
            if app_name in active_apps:
                apps_counter[app_name] += 1

    # Also infer mentioned domain apps from instruction if rollout failed early
    inst_low = instruction.lower()
    for dapp in active_apps:
        label = dapp.replace("_", " ")
        if label in inst_low and dapp not in apps_counter:
            apps_counter[dapp] += 1

    primary_apps = [app for app, _ in apps_counter.most_common(2)]
    return {
        "task_id": str(record.get("task_id") or ""),
        "success": bool(record.get("success", False)),
        "instruction": instruction,
        "primary_apps": primary_apps,
        "api_pairs": api_pairs,
        "code_snippets": code_snippets,
    }


def _cluster_train_trajectories(
    train_results: list[dict[str, Any]],
    max_skills: int,
    domain_apps: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Group train rollouts into high-frequency single-app and cross-app clusters."""
    parsed = [_extract_trace_features(r, domain_apps=domain_apps) for r in (train_results or [])]
    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cross_app: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for item in parsed:
        papps = item["primary_apps"]
        if not papps:
            continue
        by_app[papps[0]].append(item)
        if len(papps) >= 2:
            pair = tuple(sorted(papps[:2]))
            cross_app[(pair[0], pair[1])].append(item)

    clusters: list[dict[str, Any]] = []

    # Prioritize domain apps sorted by trajectory support so all active apps get coverage
    sorted_apps = sorted(
        by_app.keys(),
        key=lambda a: (len(by_app[a]), sum(1 for x in by_app[a] if x["success"])),
        reverse=True,
    )
    for app in sorted_apps:
        items = by_app[app]
        merged_apis: Counter[tuple[str, str]] = Counter()
        for it in items:
            merged_apis.update(it["api_pairs"])
        clusters.append(
            {
                "apps": [app],
                "items": items,
                "top_apis": [pair for pair, _ in merged_apis.most_common(14)],
                "variant": "read_aggregate",
            }
        )

    # Add top cross-app entity-resolution & lookup workflows (e.g. phone+venmo, simple_note+venmo, file_system+venmo)
    sorted_pairs = sorted(
        cross_app.keys(),
        key=lambda p: len(cross_app[p]),
        reverse=True,
    )
    for pair in sorted_pairs:
        items = cross_app[pair]
        merged_apis = Counter()
        for it in items:
            merged_apis.update(it["api_pairs"])
        clusters.append(
            {
                "apps": list(pair),
                "items": items,
                "top_apis": [ap for ap, _ in merged_apis.most_common(14)],
                "variant": "cross_app",
            }
        )

    # Add secondary detail/ranking read helpers for high-support apps (no closed-enum write wrappers)
    for app in sorted_apps:
        items = by_app[app]
        if len(items) < 2:
            continue
        merged_apis = Counter()
        for it in items:
            merged_apis.update(it["api_pairs"])
        clusters.append(
            {
                "apps": [app],
                "items": items,
                "top_apis": [ap for ap, _ in merged_apis.most_common(16)],
                "variant": "detail_ranking",
            }
        )

    return clusters[: max(1, int(max_skills) + 5)]


def _format_api_reference_for_cluster(
    apps: list[str],
    observed_apis: list[tuple[str, str]],
    schemas: dict[str, dict[str, Any]],
) -> str:
    """Format exact AppWorld parameter & response schemas for the cluster's APIs."""
    lines: list[str] = []
    selected: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for app, api in observed_apis:
        if (app, api) not in seen and api != "login":
            seen.add((app, api))
            selected.append((app, api))

    # Supplement with core library/search/show endpoints from those apps up to ~26 endpoints
    for app in apps:
        app_spec = schemas.get(app) or {}
        skip_auth = {
            "login", "logout", "signup", "delete_account", "update_account_name",
            "reset_password", "send_password_reset_code", "send_verification_code", "verify_account",
        }
        candidate_apis = sorted(
            (k for k in app_spec if k not in skip_auth and k.startswith(("search_", "show_"))),
            key=lambda k: (
                0 if k.endswith("_library") else (1 if k.startswith("search_") else 2),
                k,
            ),
        )
        for api_name in candidate_apis:
            if len(selected) >= 26:
                break
            if (app, api_name) not in seen:
                seen.add((app, api_name))
                selected.append((app, api_name))

    for app, api in selected[:26]:
        spec = (schemas.get(app) or {}).get(api)
        if not spec:
            continue
        params = spec.get("parameters") or []
        p_strs = []
        for p in params:
            pname = p["name"]
            ptype = p.get("type", "any")
            req_mark = "" if p.get("required") else "?"
            if pname == "page_limit":
                p_strs.append(f"{pname}{req_mark}:{ptype}(1..20)")
            else:
                p_strs.append(f"{pname}{req_mark}:{ptype}")
        succ = (spec.get("response_schemas") or {}).get("success")
        succ_preview = json.dumps(succ, ensure_ascii=False)
        if len(succ_preview) > 260:
            succ_preview = succ_preview[:257] + "..."
        method = spec.get("method", "GET")
        lines.append(
            f"- apis.{app}.{api}({', '.join(p_strs)}) [{method}] -> {succ_preview}"
        )
    return "\n".join(lines) if lines else "(Use standard AppWorld APIs via `apis.<app>.<method>`)"


def _select_stratified_scenarios(
    items: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Select up to `limit` items maximizing distinct scenario_id coverage and diagnostic signal."""
    if len(items) <= limit:
        return list(items)
    ranked = sorted(
        items,
        key=lambda it: (
            not bool(
                it.get("final_answer")
                and it.get("final_answer") not in ("", "<<NOT_GIVEN>>")
            ),
            not (0 < int(it.get("num_passed", 0)) < int(it.get("num_tests", 0))),
            not bool(it.get("err_lines")),
            len(it.get("code_snippets") or []) == 0,
        ),
    )
    chosen: list[dict[str, Any]] = []
    seen_scenarios: set[str] = set()
    overflow: list[dict[str, Any]] = []
    for it in ranked:
        scen = str(it.get("task_id") or "").split("_")[0]
        if scen and scen not in seen_scenarios:
            seen_scenarios.add(scen)
            chosen.append(it)
            if len(chosen) >= limit:
                return chosen
        else:
            overflow.append(it)
    for it in overflow:
        if len(chosen) >= limit:
            break
        chosen.append(it)
    return chosen


def _format_trajectory_examples(items: list[dict[str, Any]], max_examples: int = 5) -> str:
    # Prefer distinct scenarios across successful examples first, then informative failed ones
    succ_items = [x for x in items if x["success"] and x["code_snippets"]]
    fail_items = [x for x in items if not x["success"] and x["code_snippets"]]
    strat_succ = _select_stratified_scenarios(succ_items, max(1, max_examples - 1))
    strat_fail = _select_stratified_scenarios(fail_items, max_examples - len(strat_succ))
    ordered = strat_succ + strat_fail
    if not ordered:
        ordered = _select_stratified_scenarios(items, max_examples)
    out: list[str] = []
    for idx, it in enumerate(ordered[:max_examples], start=1):
        status = "SUCCESS" if it["success"] else "FAILED_ATTEMPT"
        joined_code = "\n".join(it["code_snippets"][:3])
        if len(joined_code) > 900:
            joined_code = joined_code[:897] + "..."
        out.append(
            f"Example {idx} [{status}] Task: {it['instruction']}\n"
            f"Observed Code:\n{joined_code}"
        )
    return "\n\n".join(out)


def _extract_skill_metadata(code: str) -> tuple[str, str, str] | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fn_nodes:
        return None
    # Prefer function starting with skill_
    target = next((n for n in fn_nodes if n.name.startswith("skill_")), fn_nodes[0])
    doc = ast.get_docstring(target) or ""
    args_src = ast.unparse(target.args)
    signature = f"{target.name}({args_src})"
    return target.name, signature, doc.strip()


def _build_compiler_prompt(
    cluster: dict[str, Any],
    api_ref: str,
    examples_text: str,
    existing_names: list[str],
    *,
    enable_yield: bool,
    enable_write_stage: bool,
) -> list[dict[str, str]]:
    apps = cluster["apps"]
    variant = cluster["variant"]

    yield_rules = (
        "3. **Interruptible Ambiguity / Tie Handoff (`hs_yield`)**:\n"
        "   - NEVER use blind `items[0]` or unguarded `max(items, key=...)` that silently drops ties!\n"
        "   - When selecting a single target match or top-ranked item: if `not matches`, return `[]` or `None` "
        "cleanly (NEVER crash on empty `[]`!). If multiple candidates tie on the ranking metric or match "
        "ambiguously (`len(tied) > 1`), call `return hs_yield(reason='...', candidates=tied, hint='...')` "
        "so the LLM disambiguates in the next turn!\n"
        if enable_yield
        else "3. **Deterministic Handling**:\n"
        "   - Handle empty lists (`[]`) safely without crashing (`if not items: return None` or `[]`).\n"
        "   - Do NOT call `hs_yield`; resolve selection deterministically in Python code.\n"
    )

    write_rules = (
        "4. **Pure Read / Search / Entity-Resolution Scope (No Closed-Enum Write Wrappers)**:\n"
        "   - Synthesize strictly non-mutating READ / MULTI-PAGE SEARCH / CROSS-APP ENTITY-RESOLUTION / TIE-AWARE RANKING helpers (`GET` endpoints only; do NOT wrap `POST`/`PUT`/`PATCH`/`DELETE` write endpoints in closed `action='...'` enums, because writes are executed open-world via `hs_stage_write`).\n"
    )

    sys_msg = (
        "You are an expert Python library author writing a reusable SDK read/lookup skill function (`def skill_<name>(apis, ...):`) for AppWorld.\n"
        "Pre-loaded SDK helpers available in global scope (do not redefine or import them):\n"
        "- `hs_get_token(apis, app_name: str) -> str`: returns the cached `access_token` for `app_name`.\n"
        "- `hs_paginate(fetch_fn, page_key='page_index', max_pages=20, **kwargs) -> list`: collects all pages of a paginated SDK endpoint (`1 <= page_limit <= 20` if passed).\n"
        "- `hs_yield(reason: str, candidates: list, hint: str, resume_data: dict | None = None) -> dict`: returns a checkpoint dict and prints `[HYBRID_YIELD]` with candidate summaries on ties/ambiguity.\n\n"
        "Software Engineering Rules:\n"
        "1. Define ONE top-level function `def skill_<descriptive_name>(apis, ...):` where EVERY parameter after `apis` has a safe default value, with a clear docstring explicitly listing valid parameter options/aliases, returned dict keys, and `_source_api`. Tag returned dict items (or returned summary dict) with `'_source_api': '<app>.<endpoint>'` so callers never confuse similar endpoints (e.g. `show_transactions` vs `show_social_feed`). When `enrich=True` fetches detail dicts (e.g. `show_song`, `show_album`, `show_playlist`, `show_note`), merge detail fields flatly onto each item dict (`{**item, **detail}`) rather than nesting under a `'details'` sub-key so fields like `release_date`, `play_count`, `genre`, `songs` are top-level keys.\n"
        "2. Use `hs_get_token(apis, '<app>')` ONLY for endpoints whose schema lists `access_token`, wrap paginated/search/list endpoints in `hs_paginate(apis.<app>.<endpoint>, ...)`, pass `page_limit=min(max(int(page_limit), 1), 20)` ONLY to endpoints whose schema lists `page_limit`, omit `None` kwargs, and NEVER pass `page_limit > 20`.\n"
        f"{yield_rules}"
        f"{write_rules}"
        + (
            "5. Use ONLY exact endpoint/parameter names from the SDK Schema Reference. Normalize obvious singular/plural option aliases (e.g. `'playlists'->'playlist_library'`, `'songs'->'song_library'`, `'albums'->'album_library'`), and if an unrecognized option string is passed, NEVER silently return `[]` — instead `return hs_yield(reason='invalid_option', candidates=[...valid_options...], hint='Choose a valid option.')`! Return `[]` ONLY when a valid API query matches 0 items.\n"
            if enable_yield
            else "5. Use ONLY exact endpoint/parameter names from the SDK Schema Reference. Normalize obvious singular/plural option aliases, and raise `ValueError` listing valid options if an unsupported option string is passed (return `[]` only when a valid API query matches 0 items).\n"
        )
        + "6. Keep the implementation concise and high-utility (20-45 lines of clean Python). Output ONLY one ```python ... ``` block."
    )

    if variant == "cross_app" and len(apps) >= 2:
        focus_desc = (
            f"Write a cross-module entity-resolution & lookup helper combining `{apps[0]}` and `{apps[1]}` "
            f"(e.g. resolving contacts/notes/files across both modules and joining related records) with all optional args defaulted, "
            f"full pagination, and tie/ambiguity handoff. When joining person/contact records across modules, match by case-insensitive "
            f"`email` whenever both records contain `email` (do not conflate two distinct emails that share a name), and when joining "
            f"contacts against user search with an empty `query`, search per contact's `email` (when `len(contacts) <= 25`) rather than calling user search with no query."
        )
    elif variant == "detail_ranking":
        focus_desc = (
            f"Write a secondary specialized read/detail/tie-ranking helper for `{apps[0]}` (distinct from {existing_names}, "
            f"covering secondary `{apps[0]}` entities such as artists/queue/albums, payment requests/friends, or contact relationships/alarms) "
            f"using `hs_paginate` and tie-aware `hs_yield`."
        )
    else:
        extra_hint = (
            " Include `song_library`, `album_library`, `playlist_library`, `liked_songs`, `recommendations`, and optional `include_privates: bool = False` (`show_song_privates`)!"
            if apps[0] == "spotify"
            else ""
        )
        focus_desc = (
            f"Write the primary comprehensive read/search/enrichment helper for `{apps[0]}` that fetches all pages, "
            f"enriches item details when requested, supports optional filter/ranking kwargs with safe defaults, "
            f"and handles empty lists and ranking ties cleanly.{extra_hint}"
        )

    user_msg = (
        f"Target Module(s): {apps}\n"
        f"Goal: {focus_desc}\n"
        f"Existing helper names (do not duplicate): {existing_names}\n\n"
        f"=== SDK Schema Reference ===\n{api_ref}\n\n"
        f"=== Sample Usage Patterns ===\n{examples_text}\n\n"
        f"Write the single `def skill_<name>(apis, ...):` function in ```python ... ``` now."
    )
    return [
        {"role": "user", "content": sys_msg + "\n\n" + user_msg},
    ]


def _collect_schema_scalar_keys(schema_obj: Any) -> set[str]:
    ignore = {"message", "status", "registered_at", "last_logged_in"}
    keys: set[str] = set()
    if isinstance(schema_obj, dict):
        for k, v in schema_obj.items():
            ks = str(k)
            if ks not in ignore and not ks.lower().endswith("token"):
                keys.add(ks)
            if isinstance(v, (dict, list)):
                keys.update(_collect_schema_scalar_keys(v))
    elif isinstance(schema_obj, list):
        for elem in schema_obj[:2]:
            keys.update(_collect_schema_scalar_keys(elem))
    return keys


def _introspect_cluster_schema_hints(
    apps: list[str],
    schemas: dict[str, dict[str, Any]],
) -> str:
    """Derive structural join, pagination, and detail-enrichment hints purely from api_docs schemas."""
    lines: list[str] = []
    app_field_sets: dict[str, set[str]] = {}

    for app in apps:
        app_spec = schemas.get(app) or {}
        if not app_spec:
            continue
        paginated_eps: list[str] = []
        public_read_eps: list[str] = []
        list_id_keys: dict[str, list[str]] = {}
        detail_by_id_param: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
        all_keys: set[str] = set()

        for ep, spec in sorted(app_spec.items()):
            if not isinstance(spec, dict):
                continue
            method = str(spec.get("method") or "GET").upper()
            params = spec.get("parameters") or []
            p_names = [str(p.get("name") or "") for p in params if isinstance(p, dict)]
            has_token_param = any(pn.lower().endswith("token") for pn in p_names)
            succ = (spec.get("response_schemas") or {}).get("success")
            all_keys.update(_collect_schema_scalar_keys(succ))

            if "page_index" in p_names:
                bound_note = ""
                for p in params:
                    if isinstance(p, dict) and p.get("name") == "page_limit":
                        c_str = "; ".join(str(c) for c in (p.get("constraints") or []))
                        if c_str:
                            bound_note = f" (page_limit: {c_str})"
                paginated_eps.append(f"{ep}{bound_note}")

            if method == "GET" and ep != "login" and not has_token_param:
                public_read_eps.append(ep)

            if method == "GET" and isinstance(succ, list) and succ and isinstance(succ[0], dict):
                id_ks = [k for k in succ[0].keys() if k == "id" or str(k).endswith("_id")]
                if id_ks:
                    list_id_keys[ep] = id_ks
            elif method == "GET" and isinstance(succ, dict) and ep not in ("show_account", "show_profile"):
                req_ids = [
                    str(p.get("name"))
                    for p in params
                    if isinstance(p, dict)
                    and p.get("required")
                    and (p.get("name") == "id" or str(p.get("name") or "").endswith("_id"))
                ]
                if len(req_ids) == 1:
                    detail_by_id_param[req_ids[0]].append((ep, sorted(succ.keys())))

        app_field_sets[app] = all_keys
        if paginated_eps:
            lines.append(f"- `{app}` paginated endpoints: {', '.join(paginated_eps[:8])}")
        if public_read_eps:
            lines.append(f"- `{app}` public read endpoints (no session token parameter): {', '.join(public_read_eps[:8])}")

        pair_notes: list[str] = []
        for list_ep, id_ks in list_id_keys.items():
            list_elem = ((app_spec[list_ep].get("response_schemas") or {}).get("success") or [{}])[0]
            list_fields = set(list_elem.keys()) if isinstance(list_elem, dict) else set()
            for ik in id_ks:
                for det_ep, det_keys in detail_by_id_param.get(ik, []):
                    extra_keys = [dk for dk in det_keys if dk not in list_fields][:6]
                    if extra_keys:
                        pair_notes.append(f"{list_ep}[{ik}] -> {det_ep} adds {extra_keys}")
        if pair_notes:
            lines.append(f"- `{app}` summary-to-detail enrichment pairs: {'; '.join(pair_notes[:5])}")

    if len(apps) >= 2:
        f0 = app_field_sets.get(apps[0], set())
        f1 = app_field_sets.get(apps[1], set())
        shared = sorted(f0 & f1)
        if shared:
            lines.append(
                f"- Shared schema fields across `{apps[0]}` and `{apps[1]}`: {shared[:10]}"
            )

    return "\n".join(lines) if lines else "(Inspect SDK Schema Reference below for parameter and return keys.)"


def _build_compiler_prompt_v2(
    cluster: dict[str, Any],
    api_ref: str,
    schema_introspection: str,
    examples_text: str,
    existing_names: list[str],
    *,
    enable_yield: bool,
) -> list[dict[str, str]]:
    """Build 100% domain-agnostic, schema-driven synthesis prompt for Clean V2."""
    apps = cluster["apps"]
    variant = cluster["variant"]

    yield_rules = (
        "3. **Interruptible Tie and Ambiguity Suspension (`hs_yield`)**:\n"
        "   - Never use unguarded `[0]` indexing or tie-dropping `max(...)` / `min(...)`.\n"
        "   - Return `[]` or `None` cleanly on empty results; when multiple candidates tie on a ranking criterion "
        "or match ambiguously (`len(tied) > 1`), call `return hs_yield(reason='...', candidates=tied, hint='...')` "
        "so all candidates remain accessible via `hs_resume`.\n"
        if enable_yield
        else "3. **Deterministic Empty and Selection Handling**:\n"
        "   - Return `[]` or `None` cleanly on empty results without raising exceptions.\n"
        "   - Do not call `hs_yield`; resolve selection deterministically in Python.\n"
    )

    option_rule = (
        "5. Use ONLY exact endpoint and parameter names from the SDK Schema Reference. Normalize singular/plural selector aliases where helpful, and if an unsupported selector value is passed, call `return hs_yield(reason='invalid_option', candidates=[...], hint='Select a supported option.')` rather than silently returning `[]`.\n"
        if enable_yield
        else "5. Use ONLY exact endpoint and parameter names from the SDK Schema Reference. Normalize singular/plural selector aliases where helpful, and raise `ValueError` listing supported options if an unrecognized selector value is passed.\n"
    )

    sys_msg = (
        "You are an expert Python SDK author synthesizing one reusable read-only helper function (`def skill_<name>(apis, ...):`).\n"
        "Pre-loaded runtime primitives available in global scope (do not redefine or import them):\n"
        "- `hs_get_token(apis, app_name: str) -> str`: authenticates `app_name` using supervisor credentials and login schema metadata, returning the cached session token.\n"
        "- `hs_paginate(fetch_fn, page_key='page_index', max_pages=20, **kwargs) -> PaginatedList`: collects all pages of a paginated endpoint and deduplicates repeated entries across pages.\n"
        "- `hs_yield(reason: str, candidates: list, hint: str, resume_data: dict | None = None) -> dict`: suspends execution on ties or ambiguity and stores full candidate state for `hs_resume(checkpoint_id)`.\n\n"
        "Engineering Rules:\n"
        "1. Define ONE top-level function `def skill_<descriptive_name>(apis, ...):` where EVERY parameter after `apis` has a safe default value, with a concise docstring documenting accepted parameters and returned keys. Tag returned record dicts with `'_source_api': '<module>.<endpoint>'`, and when an optional `enrich: bool = False` flag fetches singular detail records, merge detail fields flatly onto each item dict (`{**item, **detail}`).\n"
        "2. Pass a session token from `hs_get_token(apis, '<module>')` ONLY to endpoints whose schema lists that token parameter (omit it on public endpoints), wrap every paginated list/search endpoint in `hs_paginate(apis.<module>.<endpoint>, ...)`, honor documented `page_limit` bounds, and omit `None` keyword arguments.\n"
        f"{yield_rules}"
        "4. **Strictly Read-Only Scope**: Call ONLY non-mutating `GET` read/search/lookup endpoints; never invoke state-mutating write endpoints inside `skill_*`.\n"
        f"{option_rule}"
        "6. Keep the implementation concise (20-45 lines of clean Python) and output ONLY one ```python ... ``` block."
    )

    if variant == "cross_app" and len(apps) >= 2:
        focus_desc = (
            f"Write a cross-module entity-resolution and record-join helper combining `{apps[0]}` and `{apps[1]}` "
            f"using shared identifier fields from the schema introspection summary, exhaustive pagination, "
            f"defaulted optional filters, and tie-aware disambiguation."
        )
    elif variant == "detail_ranking":
        focus_desc = (
            f"Write a secondary read, detail-enrichment, and tie-aware ranking helper for `{apps[0]}` "
            f"(distinct from {existing_names}, covering secondary `{apps[0]}` read endpoints in the schema reference)."
        )
    else:
        focus_desc = (
            f"Write the primary multi-page read, optional filter, and `enrich: bool = False` detail-enrichment helper "
            f"for `{apps[0]}` with safe default parameters, empty-list safety, and tie-aware disambiguation."
        )

    user_msg = (
        f"Target Module(s): {apps}\n"
        f"Goal: {focus_desc}\n"
        f"Existing helper names (do not duplicate): {existing_names}\n\n"
        f"=== Automated Schema Introspection ===\n{schema_introspection}\n\n"
        f"=== SDK Schema Reference ===\n{api_ref}\n\n"
        f"=== Observed Training Trajectories ===\n{examples_text}\n\n"
        f"Write the single `def skill_<name>(apis, ...):` function in ```python ... ``` now."
    )
    return [{"role": "user", "content": sys_msg + "\n\n" + user_msg}]


def _build_repair_prompt_v2(last_issues: list[str], *, enable_yield: bool) -> str:
    tail_rule = (
        "`hs_yield` on ties or ambiguous matches. "
        if enable_yield
        else "deterministic non-crashing return values. "
    )
    return (
        "Automated Counterfactual Validator reported the following issues in your helper function:\n"
        + "\n".join(f"- {iss}" for iss in last_issues)
        + "\n\nUpdate the Python helper function to fix all listed issues while preserving exact "
        "endpoint and parameter names from the SDK Schema Reference, `hs_get_token`, `hs_paginate` "
        "across all pages without duplicates, empty-list safety, optional-kwarg safety, and "
        + tail_rule
        + "Return ONLY the corrected ```python ... ``` function."
    )


def _build_schema_grounded_app_notes(app: str, app_spec: dict[str, Any]) -> list[str]:
    """Derive deterministic, purely schema-grounded notes for sparse-support training modules."""
    if not app_spec:
        return []
    notes: list[str] = []

    login_spec = app_spec.get("login") or {}
    login_params = login_spec.get("parameters") or []
    user_desc = ""
    for p in login_params:
        if isinstance(p, dict) and "password" not in str(p.get("name") or "").lower():
            user_desc = str(p.get("description") or p.get("name") or "").strip().rstrip(".")
            break
    public_reads = sorted(
        ep for ep, sp in app_spec.items()
        if isinstance(sp, dict)
        and str(sp.get("method") or "GET").upper() == "GET"
        and ep != "login"
        and not any(str(p.get("name") or "").lower().endswith("token") for p in (sp.get("parameters") or []) if isinstance(p, dict))
    )
    if user_desc or public_reads:
        pub_part = f"; public read endpoints without token: {', '.join(public_reads[:4])}" if public_reads else ""
        login_part = f"`{app}.login` expects `{user_desc}`" if user_desc else f"Check `{app}` auth schema"
        notes.append(f"{login_part}{pub_part}."[:160])

    paginated = sorted(
        ep for ep, sp in app_spec.items()
        if isinstance(sp, dict)
        and any(isinstance(p, dict) and p.get("name") == "page_index" for p in (sp.get("parameters") or []))
    )
    if paginated:
        notes.append(
            f"Paginate `{app}` list/search endpoints ({', '.join(paginated[:5])}) across all `page_index` pages before filtering or counting."[:160]
        )

    mut_eps = []
    for ep, sp in sorted(app_spec.items()):
        if not isinstance(sp, dict):
            continue
        m = str(sp.get("method") or "GET").upper()
        if m in ("POST", "PUT", "PATCH", "DELETE") and ep not in ("login", "logout", "signup", "delete_account"):
            req_p = [
                str(p.get("name"))
                for p in (sp.get("parameters") or [])
                if isinstance(p, dict) and p.get("required") and not str(p.get("name") or "").lower().endswith("token")
            ]
            mut_eps.append(f"{ep}({', '.join(req_p[:3])})")
    if mut_eps:
        notes.append(
            f"Verify required parameters on `{app}` state-mutating calls ({'; '.join(mut_eps[:3])}) via `show_api_doc` before execution."[:160]
        )
    return notes[:3]


def _filter_notes_against_schema(
    notes: list[str],
    app: str,
    schemas: dict[str, dict[str, Any]],
) -> list[str]:
    """Reject induced soft notes that reference non-existent endpoints or contradict public schemas."""
    builtin_fns = {
        "hs_paginate",
        "hs_get_token",
        "hs_login",
        "hs_yield",
        "hs_resume",
        "hs_get_checkpoint",
        "complete_task",
        "show_api_doc",
        "show_api_descriptions",
        "show_app_descriptions",
    }
    app_spec = schemas.get(app) or {}
    all_known_eps: set[str] = set(builtin_fns)
    for sp_map in schemas.values():
        if isinstance(sp_map, dict):
            all_known_eps.update(sp_map.keys())

    public_no_token_eps = {
        ep for ep, sp in app_spec.items()
        if isinstance(sp, dict)
        and ep != "login"
        and not any(
            isinstance(p, dict) and str(p.get("name") or "").lower().endswith("token")
            for p in (sp.get("parameters") or [])
        )
    }

    valid: list[str] = []
    for raw_note in notes:
        n = str(raw_note or "").strip()
        if not n:
            continue
        # 1. Check qualified `apis.<mod>.<ep>` references
        bad_ref = False
        for mod_ref, ep_ref in re.findall(r"\bapis\.([a-z_]+)\.([a-z0-9_]+)", n):
            if mod_ref in ("api_docs", "supervisor") and ep_ref in all_known_eps:
                continue
            mod_spec = schemas.get(mod_ref)
            if mod_spec is not None and ep_ref not in mod_spec:
                bad_ref = True
                break
        if bad_ref:
            continue

        # 2. Check unqualified `<snake_fn>(` calls that look like SDK endpoints
        for fn_cand in re.findall(r"\b([a-z]+_[a-z0-9_]+)\s*\(", n):
            if fn_cand.startswith("skill_"):
                continue
            if fn_cand not in all_known_eps:
                bad_ref = True
                break
        if bad_ref:
            continue

        # 3. Reject notes claiming a public no-token endpoint requires login/token authentication
        n_low = n.lower()
        if any(ep in n_low for ep in public_no_token_eps) and (
            "must login before" in n_low
            or "requires login" in n_low
            or ("token" in n_low and ("pass " in n_low or "always " in n_low))
        ):
            auth_eps = set(app_spec.keys()) - public_no_token_eps - {"login", "logout"}
            if not any(aep in n_low for aep in auth_eps):
                continue

        if n not in valid:
            valid.append(n)
    return valid[:3]


def _build_soft_note_prompt_v2(
    app: str,
    ep_summaries: list[str],
    trace_summaries: list[str],
    global_ans_lines: list[str],
) -> str:
    """Build 100% domain-agnostic contrastive soft-note induction prompt (zero `vs` or domain cheats)."""
    return (
        f"Analyze the public `{app}` SDK documentation alongside the scenario-stratified PASSED and FAILED training trajectories below.\n"
        f"Induce up to 3 concise, general 1-line domain invariants (<= 140 chars each) for `{app}` covering:\n"
        "1. Endpoint and field selection (distinguishing summary list endpoints from detail endpoints and public endpoints from authenticated ones).\n"
        "2. Complete multi-page traversal, nested identifier expansion and deduplication before aggregation, and exact filter verification.\n"
        "3. Exact `complete_task(answer=...)` output formatting inferred by comparing `[PASS_ANSWER]` examples against `[FAIL_ANSWER]` examples.\n"
        f"Keep every rule strictly general to `{app}`, faithful to the public endpoint parameters below, and free of training-instance proper nouns.\n"
        "Output ONLY a JSON array of up to 3 strings: [\"Rule 1\", \"Rule 2\", \"Rule 3\"]\n\n"
        f"=== Public `{app}` Endpoints ({len(ep_summaries)}) ===\n" + "\n".join(ep_summaries) + "\n\n"
        f"=== Contrasted `{app}` Training Rollouts ===\n" + "\n".join(trace_summaries[:16]) + "\n\n"
        f"=== Contrasted Training `complete_task(answer=...)` Examples ===\n" + "\n".join(global_ans_lines)
    )


def _induce_app_soft_notes_v2(
    train_results: list[dict[str, Any]],
    schemas: dict[str, dict[str, Any]],
    client: LLMClient,
    *,
    prune_soft_notes: bool = True,
    domain_apps: tuple[str, ...] | None = None,
) -> dict[str, list[str]]:
    """Induce support-thresholded (`n_pos >= 2, n_total >= 4`) and schema-validated soft notes."""
    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_ft: list[dict[str, Any]] = []
    for raw_ep in (train_results or []):
        ft = _extract_trace_features(raw_ep, domain_apps=domain_apps)
        traj = raw_ep.get("trajectory") or []
        err_lines: list[str] = []
        final_ans = str(raw_ep.get("final_answer") or "")[:90]
        for step in traj:
            if not isinstance(step, dict):
                continue
            obs = str(step.get("observation") or "")
            if any(tok in obs for tok in ("Error:", "Exception:", "Traceback", "Invalid")):
                tail = [ln.strip() for ln in obs.splitlines() if ln.strip()]
                if tail:
                    err_lines.append(tail[-1][:120])
        ft["err_lines"] = err_lines[:2]
        ft["num_passed"] = int(raw_ep.get("num_passed", 0))
        ft["num_tests"] = int(raw_ep.get("num_tests", 0))
        ft["final_answer"] = final_ans
        all_ft.append(ft)
        for app in ft["primary_apps"]:
            by_app[app].append(ft)

    ans_succ = _select_stratified_scenarios(
        [
            x for x in all_ft
            if x["success"] and x.get("final_answer") not in ("", "<<NOT_GIVEN>>")
        ],
        4,
    )
    ans_fail = _select_stratified_scenarios(
        [
            x for x in all_ft
            if not x["success"] and x.get("final_answer") not in ("", "<<NOT_GIVEN>>")
        ],
        4,
    )
    global_ans_lines: list[str] = []
    for tag, grp in (("PASS_ANSWER", ans_succ), ("FAIL_ANSWER", ans_fail)):
        for it in grp:
            global_ans_lines.append(
                f"[{tag} {it['num_passed']}/{it['num_tests']}] Task={it['instruction'][:110]!r} -> answer={it['final_answer']!r}"
            )

    soft_by_app: dict[str, list[str]] = {}
    for app, items in sorted(by_app.items()):
        app_spec = schemas.get(app) or {}
        n_total = len(items)
        n_pos = sum(1 for it in items if it["success"])

        # Support gate: require n_pos >= 2 and n_total >= 4 for contrastive trajectory rule induction
        if prune_soft_notes and (n_pos < 2 or n_total < 4):
            schema_fallback = _build_schema_grounded_app_notes(app, app_spec)
            if schema_fallback:
                soft_by_app[app] = schema_fallback
            continue

        skip_admin = {
            "signup",
            "delete_account",
            "update_account_name",
            "reset_password",
            "send_password_reset_code",
            "send_verification_code",
            "verify_account",
        }
        ep_summaries: list[str] = []
        for ep, spec in list(app_spec.items()):
            if ep in skip_admin or not isinstance(spec, dict):
                continue
            p_sig = ", ".join(
                f"{p.get('name')}{'' if p.get('required') else '?'}"
                for p in (spec.get("parameters") or [])
                if isinstance(p, dict) and p.get("name")
            )
            desc = str(spec.get("description") or "").replace("private information", "account metadata")[:85]
            ep_summaries.append(f"{ep}({p_sig}): {desc}")

        succ = _select_stratified_scenarios([it for it in items if it["success"]], 8)
        fail = _select_stratified_scenarios([it for it in items if not it["success"]], 8)
        trace_summaries: list[str] = []
        for tag, grp in (("PASS", succ), ("FAIL", fail)):
            for it in grp:
                apis_seq = [f"{a}.{e}" for (a, e), _ in it["api_pairs"].most_common(8) if a != "supervisor"]
                err_note = f" | errors={it['err_lines']}" if it.get("err_lines") else ""
                ans_note = (
                    f" | answer={it['final_answer']!r}"
                    if it.get("final_answer") and it["final_answer"] != "<<NOT_GIVEN>>"
                    else ""
                )
                trace_summaries.append(
                    f"[{tag} {it['num_passed']}/{it['num_tests']}] Task={it['instruction'][:115]!r} | APIs={apis_seq}{err_note}{ans_note}"
                )

        prompt = _build_soft_note_prompt_v2(
            app=app,
            ep_summaries=ep_summaries,
            trace_summaries=trace_summaries,
            global_ans_lines=global_ans_lines,
        )
        notes: list[str] = []
        try:
            resp = client.chat([{"role": "user", "content": prompt}], max_tokens=450)
            txt = (resp.text or "").strip()
            try:
                raw_list = json.loads(txt)
                if isinstance(raw_list, list):
                    notes = [str(x).strip() for x in raw_list if str(x).strip()][:3]
            except Exception:
                notes = [m.strip() for m in re.findall(r'"([^"\n]{20,})"', txt) if m.strip()][:3]
        except Exception:
            notes = []

        if prune_soft_notes:
            notes = _filter_notes_against_schema(notes, app=app, schemas=schemas)
            if not notes:
                notes = _build_schema_grounded_app_notes(app, app_spec)

        if notes:
            soft_by_app[app] = notes[:3]
    return soft_by_app


def _induce_app_soft_notes(
    train_results: list[dict[str, Any]],
    schemas: dict[str, dict[str, Any]],
    client: LLMClient,
) -> dict[str, list[str]]:
    """Induce concise 1-line Soft Judgment & Disambiguation Invariants per train app strictly from train rollouts."""
    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_ft: list[dict[str, Any]] = []
    for raw_ep in (train_results or []):
        ft = _extract_trace_features(raw_ep)
        traj = raw_ep.get("trajectory") or []
        err_lines: list[str] = []
        final_ans = str(raw_ep.get("final_answer") or "")[:90]
        for step in traj:
            if not isinstance(step, dict):
                continue
            obs = str(step.get("observation") or "")
            if any(tok in obs for tok in ("Error:", "Exception:", "Traceback", "Invalid")):
                tail = [ln.strip() for ln in obs.splitlines() if ln.strip()]
                if tail:
                    err_lines.append(tail[-1][:120])
        ft["err_lines"] = err_lines[:2]
        ft["num_passed"] = int(raw_ep.get("num_passed", 0))
        ft["num_tests"] = int(raw_ep.get("num_tests", 0))
        ft["final_answer"] = final_ans
        all_ft.append(ft)
        for app in ft["primary_apps"]:
            by_app[app].append(ft)

    # Extract scenario-stratified global train answer-format contrasts (100% train-only)
    ans_succ = _select_stratified_scenarios(
        [
            x for x in all_ft
            if x["success"] and x.get("final_answer") not in ("", "<<NOT_GIVEN>>")
        ],
        4,
    )
    ans_fail = _select_stratified_scenarios(
        [
            x for x in all_ft
            if not x["success"] and x.get("final_answer") not in ("", "<<NOT_GIVEN>>")
        ],
        4,
    )
    global_ans_lines: list[str] = []
    for tag, grp in (("PASS_ANSWER", ans_succ), ("FAIL_ANSWER", ans_fail)):
        for it in grp:
            global_ans_lines.append(
                f"[{tag} {it['num_passed']}/{it['num_tests']}] Task={it['instruction'][:110]!r} -> answer={it['final_answer']!r}"
            )

    soft_by_app: dict[str, list[str]] = {}
    for app, items in sorted(by_app.items()):
        app_spec = schemas.get(app) or {}
        ep_summaries = [
            f"{ep}: {str((spec or {}).get('description') or '').replace('private information', 'account metadata')[:95]}"
            for ep, spec in list(app_spec.items())
            if ep not in ("signup", "delete_account", "update_account_name", "reset_password", "send_password_reset_code", "send_verification_code", "verify_account")
        ]
        succ = _select_stratified_scenarios([it for it in items if it["success"]], 8)
        fail = _select_stratified_scenarios([it for it in items if not it["success"]], 8)
        trace_summaries: list[str] = []
        for tag, grp in (("PASS", succ), ("FAIL", fail)):
            for it in grp:
                apis_seq = [f"{a}.{e}" for (a, e), _ in it["api_pairs"].most_common(8) if a != "supervisor"]
                err_note = f" | errors={it['err_lines']}" if it.get("err_lines") else ""
                ans_note = (
                    f" | answer={it['final_answer']!r}"
                    if it.get("final_answer") and it["final_answer"] != "<<NOT_GIVEN>>"
                    else ""
                )
                trace_summaries.append(
                    f"[{tag} {it['num_passed']}/{it['num_tests']}] Task={it['instruction'][:115]!r} | APIs={apis_seq}{err_note}{ans_note}"
                )

        prompt = (
            f"Analyze the public `{app}` API documentation and the scenario-stratified PASSED vs. FAILED training trajectories below.\n"
            f"Induce 3 concise, general 1-line domain judgment & disambiguation guardrails (<= 140 chars each) for `{app}` covering:\n"
            "1. Endpoint & field disambiguation (e.g., public vs. user-specific/account endpoints, list summaries vs. full detail endpoints, personal history vs. social feed).\n"
            "2. Exhaustive pagination, expanding & deduplicating nested IDs/items inside containers before counting or ranking, and checking every requested filter.\n"
            "3. Exact `complete_task(answer=...)` formatting contrasted between `[PASS_ANSWER]` and `[FAIL_ANSWER]` examples (e.g., plain numeric values without currency symbols or prose wrappers for numeric questions).\n"
            f"Keep every rule strictly general to `{app}` (never mention specific training user names or story topics, and NEVER restrict valid cross-app compositions).\n"
            "Output ONLY a JSON array of 3 strings: [\"Rule 1\", \"Rule 2\", \"Rule 3\"]\n\n"
            f"=== Public `{app}` Endpoints ({len(ep_summaries)}) ===\n" + "\n".join(ep_summaries) + "\n\n"
            f"=== Contrasted `{app}` Training Rollouts ===\n" + "\n".join(trace_summaries[:16]) + "\n\n"
            f"=== Contrasted Training `complete_task(answer=...)` Examples ===\n" + "\n".join(global_ans_lines)
        )
        notes: list[str] = []
        try:
            resp = client.chat([{"role": "user", "content": prompt}], max_tokens=450)
            txt = (resp.text or "").strip()
            try:
                raw_list = json.loads(txt)
                if isinstance(raw_list, list):
                    notes = [str(x).strip() for x in raw_list if str(x).strip()][:3]
            except Exception:
                notes = [m.strip() for m in re.findall(r'"([^"\n]{20,})"', txt) if m.strip()][:3]
        except Exception:
            notes = []
        if notes:
            soft_by_app[app] = notes
    return soft_by_app


def compile_hybrid_skills(
    train_results: list[dict[str, Any]],
    client: LLMClient,
    max_skills: int = 12,
    enable_fuzzer: bool = True,
    enable_yield: bool = True,
    enable_write_stage: bool = True,
    *,
    v2_clean: bool = False,
    prune_soft_notes: bool = True,
) -> list[dict[str, Any]]:
    """Compile verified HybridSkill functions + Soft Judgment Invariants from AppWorld `train` rollout results."""
    if not train_results or max_skills <= 0:
        return []

    schemas = load_appworld_api_schemas()
    dyn_apps: tuple[str, ...] | None = None
    if v2_clean and schemas:
        dyn_apps = tuple(sorted(k for k in schemas.keys() if k not in ("api_docs", "supervisor")))

    if enable_yield:
        if v2_clean:
            soft_by_app = _induce_app_soft_notes_v2(
                train_results,
                schemas,
                client,
                prune_soft_notes=prune_soft_notes,
                domain_apps=dyn_apps,
            )
        else:
            soft_by_app = _induce_app_soft_notes(train_results, schemas, client)
    else:
        soft_by_app = {}

    clusters = _cluster_train_trajectories(
        train_results,
        max_skills=max_skills,
        domain_apps=dyn_apps if v2_clean else None,
    )
    compiled_skills: list[dict[str, Any]] = []
    existing_names: list[str] = []

    for cluster in clusters:
        if len(compiled_skills) >= max_skills:
            break

        apps = cluster["apps"]
        api_ref = _format_api_reference_for_cluster(
            apps=apps,
            observed_apis=cluster["top_apis"],
            schemas=schemas,
        )
        examples_text = _format_trajectory_examples(cluster["items"])
        if v2_clean:
            schema_intro = _introspect_cluster_schema_hints(apps=apps, schemas=schemas)
            messages = _build_compiler_prompt_v2(
                cluster=cluster,
                api_ref=api_ref,
                schema_introspection=schema_intro,
                examples_text=examples_text,
                existing_names=existing_names,
                enable_yield=enable_yield,
            )
        else:
            messages = _build_compiler_prompt(
                cluster=cluster,
                api_ref=api_ref,
                examples_text=examples_text,
                existing_names=existing_names,
                enable_yield=enable_yield,
                enable_write_stage=enable_write_stage,
            )

        try:
            resp = client.chat(messages, max_tokens=1200)
        except Exception:
            # Skip cluster gracefully if an external safety classifier rejects a synthetic prompt
            continue
        code = extract_python_code(resp.text)
        meta = _extract_skill_metadata(code) if code else None

        if not enable_fuzzer:
            if meta is None:
                continue
            fn_name, signature, docstring = meta
            if fn_name in existing_names:
                continue
            existing_names.append(fn_name)
            merged_notes: list[str] = []
            for a in apps:
                for n in soft_by_app.get(a, []):
                    if n not in merged_notes:
                        merged_notes.append(n)
            compiled_skills.append(
                {
                    "name": fn_name,
                    "apps": list(apps),
                    "signature": signature,
                    "docstring": docstring,
                    "code": code,
                    "soft_notes": merged_notes[:6],
                    "fuzzer_passed": False,
                }
            )
            continue

        # Run counterfactual fuzzer + up to 2 diagnostic self-repair rounds
        fuzzer_passed = False
        final_code = code
        final_meta = meta
        last_issues: list[str] = []

        for repair_round in range(3):  # Initial check (0) + up to 2 repair rounds (1, 2)
            if final_meta is None:
                last_issues = ["Response did not contain a valid top-level `def skill_<name>(apis, ...):` function."]
            else:
                fn_name_cand = final_meta[0]
                if fn_name_cand in existing_names:
                    last_issues = [
                        f"Function name '{fn_name_cand}' duplicates an existing skill; choose a distinct name."
                    ]
                else:
                    vres = fuzz_validate_skill(
                        final_code,
                        fn_name_cand,
                        is_mutating=(cluster.get("variant") == "staged_action" and enable_write_stage and enable_yield),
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
            if v2_clean:
                diag_prompt = _build_repair_prompt_v2(last_issues, enable_yield=enable_yield)
            else:
                diag_prompt = (
                    "Static & Edge-Case Unit Validator reported the following issues in your helper function:\n"
                    + "\n".join(f"- {iss}" for iss in last_issues)
                    + "\n\nPlease update the Python helper function to fix ALL listed issues while keeping exact "
                    "AppWorld API/parameter names from the schema reference, `hs_get_token`, `hs_paginate`, "
                    "empty-list safety, `page_limit <= 20`, and "
                    + (
                        "`hs_yield` on ties/unconfirmed writes. "
                        if enable_yield
                        else "clean deterministic return values. "
                    )
                    + "Return ONLY the corrected ```python ... ``` function."
                )
            messages.append({"role": "user", "content": diag_prompt})
            try:
                resp = client.chat(messages, max_tokens=1200)
            except Exception:
                break
            final_code = extract_python_code(resp.text)
            final_meta = _extract_skill_metadata(final_code) if final_code else None

        if final_meta is not None and fuzzer_passed:
            fn_name, signature, docstring = final_meta
            existing_names.append(fn_name)
            merged_notes = []
            for a in apps:
                for n in soft_by_app.get(a, []):
                    if n not in merged_notes:
                        merged_notes.append(n)
            compiled_skills.append(
                {
                    "name": fn_name,
                    "apps": list(apps),
                    "signature": signature,
                    "docstring": docstring,
                    "code": final_code,
                    "soft_notes": merged_notes[:6],
                    "fuzzer_passed": True,
                }
            )

    return compiled_skills
