"""Comprehensive offline unit + optional live AppWorld smoke tests for HybridSkill core."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if not os.environ.get("APPWORLD_ROOT", "").strip():
    os.environ["APPWORLD_ROOT"] = os.path.expanduser("~/appworld-data")

try:
    from appworld import AppWorld, load_task_ids  # noqa: E402
except ImportError:
    AppWorld = None
    def load_task_ids(*_a, **_k):
        return []

from hybridskill import (  # noqa: E402
    LLMClient,
    LLMConfig,
    RUNTIME_PRELUDE_CODE,
    TaskEpisodeResult,
    build_prelude_with_skills,
    compile_hybrid_skills,
    extract_python_code,
    fuzz_validate_skill,
    run_appworld_episode,
)
from hybridskill.subprocess_sandbox import SubprocessREPLSandbox  # noqa: E402


SMOKE_SYSTEM_PROMPT = """You are an expert autonomous Python agent operating inside AppWorld's stateful Python REPL.
Pre-loaded in global scope:
- `apis`: AppWorld API client (`apis.api_docs`, `apis.supervisor`, `apis.spotify`, `apis.amazon`, `apis.venmo`, `apis.gmail`, `apis.splitwise`, `apis.simple_note`, `apis.todoist`, `apis.phone`, `apis.file_system`).
- `hs_get_token(apis, app_name)`: logs into `app_name` and returns `access_token`.
- `hs_paginate(fetch_fn, **kwargs)`: fetches all pages (`page_index=0, 1, ...`) of a paginated endpoint so you never miss items past page 0.
- `hs_yield(reason, candidates, hint)` / `hs_resume(checkpoint_id)`: checkpoint helpers, plus any mounted functions on `skills.*`.

Rules:
1. Always inspect exact API docs via `print(apis.api_docs.show_api_descriptions(app_name='...'))` and `print(apis.api_docs.show_api_doc(app_name='...', api_name='...'))` before guessing parameter or field names.
2. Output executable Python inside a single ```python ... ``` block per turn.
3. When you have verified the exact answer or state change, call `apis.supervisor.complete_task(answer=...)` (pass `answer=str_or_num` if the task asks a question, or no answer if it only asks for an action).
"""


class TestHybridSkillCore(unittest.TestCase):
    _scratch_dir: str = ""

    @classmethod
    def setUpClass(cls) -> None:
        candidates = []
        custom_tmp = os.environ.get("HYBRIDSKILL_TEST_TMPDIR", "").strip()
        if custom_tmp:
            candidates.append(custom_tmp)
        candidates.append(os.path.join(ROOT_DIR, "cache"))
        cls._scratch_dir = ""
        for base in candidates:
            try:
                os.makedirs(base, exist_ok=True)
                cls._scratch_dir = tempfile.mkdtemp(prefix="hs_test_core_", dir=base)
                break
            except OSError:
                continue
        if not cls._scratch_dir:
            cls._scratch_dir = tempfile.mkdtemp(prefix="hs_test_core_")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._scratch_dir and os.path.exists(cls._scratch_dir):
            shutil.rmtree(cls._scratch_dir, ignore_errors=True)

    def test_01_extract_python_code(self) -> None:
        fenced = "Let's check the docs first.\n```python\nx = 1 + 2\nprint(x)\n```\nDone."
        self.assertEqual(extract_python_code(fenced), "x = 1 + 2\nprint(x)")

        generic = "``` \nimport json\nprint(json.dumps({'a': 1}))\n```"
        self.assertIn("json.dumps", extract_python_code(generic))

        raw_py = "res = apis.supervisor.show_profile()\nprint(res)"
        self.assertEqual(extract_python_code(raw_py), raw_py)

        prose_only = "I am not sure what to do next, please clarify."
        self.assertEqual(extract_python_code(prose_only), "")

    def test_02_fuzzer_catches_all_four_bug_classes_and_enforces_subprocess_isolation(self) -> None:
        # Bug 1: Page-0 truncation (search_* without hs_paginate)
        bug_page0 = '''
def skill_bad_page0(apis, query: str = "love"):
    """Fetches only page 0 of Spotify songs."""
    tok = hs_get_token(apis, "spotify")
    songs = apis.spotify.search_songs(query=query, page_index=0, access_token=tok)
    return songs
'''
        r_page0 = fuzz_validate_skill(bug_page0, "skill_bad_page0")
        self.assertFalse(r_page0["passed"], f"Expected page-0 failure, got: {r_page0}")
        self.assertTrue(any("Page-0" in i or "hs_paginate" in i for i in r_page0["issues"]))

        # Bug 2: Blind [0] indexing + Empty-list IndexError crash + Silent Tie winner
        bug_blind_zero = '''
def skill_bad_index0(apis, query: str = "Alex"):
    """Blindly picks [0] without empty or tie check."""
    tok = hs_get_token(apis, "spotify")
    songs = hs_paginate(apis.spotify.search_songs, query=query, access_token=tok)
    return songs[0]["title"]
'''
        r_idx0 = fuzz_validate_skill(bug_blind_zero, "skill_bad_index0")
        self.assertFalse(r_idx0["passed"])
        joined_idx0 = " | ".join(r_idx0["issues"])
        self.assertIn("Blind [0]", joined_idx0)
        self.assertIn("IndexError", joined_idx0)

        # Bug 3: Silent tie-breaking via max() + ValueError crash on empty list
        bug_silent_tie = '''
def skill_bad_max_tie(apis):
    """Uses max() which crashes on empty list and silently drops tied song B."""
    tok = hs_get_token(apis, "spotify")
    songs = hs_paginate(apis.spotify.search_songs, query="Alex", access_token=tok)
    if not songs:
        return None
    winner = max(songs, key=lambda s: s.get("like_count", 0))
    return winner
'''
        r_tie = fuzz_validate_skill(bug_silent_tie, "skill_bad_max_tie")
        self.assertFalse(r_tie["passed"], f"Expected tie failure, got: {r_tie}")
        self.assertTrue(any("tie violation" in i.lower() for i in r_tie["issues"]))

        # Bug 4: Unconfirmed mutating write
        bug_blind_write = '''
def skill_bad_delete(apis, email_id: int = 101):
    """Deletes an email immediately without confirmation staging."""
    tok = hs_get_token(apis, "gmail")
    return apis.gmail.delete_email(email_id=email_id, access_token=tok)
'''
        r_write = fuzz_validate_skill(bug_blind_write, "skill_bad_delete", is_mutating=True)
        self.assertFalse(r_write["passed"])
        self.assertFalse(r_write["stats"]["write_safety_passed"])

        # Subprocess isolation check: `import os` and `open` MUST be blocked, and child_pid != host pid
        host_escape_skill = '''
def skill_try_host_escape(apis):
    """Attempts forbidden host module import."""
    import os
    return os.listdir("/")
'''
        r_esc = fuzz_validate_skill(host_escape_skill, "skill_try_host_escape")
        self.assertFalse(r_esc["passed"])
        self.assertIn("ImportError", " | ".join(r_esc["issues"]))
        self.assertNotEqual(r_esc["stats"].get("last_child_pid", 0), os.getpid())
        self.assertGreater(r_esc["stats"].get("last_child_pid", 0), 0)

        open_escape_skill = '''
def skill_try_open_file(apis):
    """Attempts forbidden builtin open()."""
    return open("/etc/hosts").read()
'''
        r_open = fuzz_validate_skill(open_escape_skill, "skill_try_open_file")
        self.assertFalse(r_open["passed"])
        self.assertIn("NameError", " | ".join(r_open["issues"]))

        # Valid Read/Rank HybridSkill (uses hs_get_token + hs_paginate + hs_yield on ties)
        valid_read_skill = '''
def skill_top_liked_playlist_songs(apis, query: str = "Alex"):
    """Fetch user's Spotify playlist library and search songs, yielding on tied top like_count."""
    tok = hs_get_token(apis, "spotify")
    _playlists = hs_paginate(apis.spotify.show_playlist_library, access_token=tok)
    songs = hs_paginate(apis.spotify.search_songs, query=query)
    return hs_find_extremum(songs, key_fn=lambda s: s.get("like_count", 0), mode="max", reason="tied_top_liked_songs")
'''
        r_valid_read = fuzz_validate_skill(
            valid_read_skill, "skill_top_liked_playlist_songs", strict_schema=True
        )
        self.assertTrue(r_valid_read["passed"], f"Valid read skill failed: {r_valid_read}")
        self.assertNotEqual(r_valid_read["stats"].get("last_child_pid"), os.getpid())

        # Valid Staged-Write HybridSkill (uses confirm: bool = False + hs_yield preview)
        valid_write_skill = '''
def skill_staged_send_venmo(apis, recipient_query: str = "Alex", amount: float = 10.0, confirm: bool = False, confirmed_email: str | None = None):
    """Search Venmo user and stage payment behind explicit hs_yield confirmation."""
    tok = hs_get_token(apis, "venmo")
    if confirm and confirmed_email:
        return apis.venmo.create_transaction(
            access_token=tok,
            receiver_email=confirmed_email,
            amount=amount,
            description="Approved payment",
        )
    users = hs_paginate(apis.venmo.search_users, query=recipient_query, access_token=tok)
    if not users:
        return None
    return hs_yield(
        reason="confirm_venmo_transfer",
        candidates=users,
        hint="Verify recipient email and re-call with confirm=True, confirmed_email=...",
    )
'''
        r_valid_write = fuzz_validate_skill(
            valid_write_skill,
            "skill_staged_send_venmo",
            is_mutating=True,
            strict_schema=True,
        )
        self.assertTrue(r_valid_write["passed"], f"Valid write skill failed: {r_valid_write}")

    def test_02b_paginated_list_completeness_contract_in_isolated_sandbox(self) -> None:
        def _dispatch(kind: str, app: str, method: str, args: list, kwargs: dict) -> tuple[object, str]:
            pidx = int(kwargs.get("page_index", 0))
            if method == "clean_three_pages":
                if pidx < 2:
                    return [{"id": pidx * 2 + 1, "score": 10}, {"id": pidx * 2 + 2, "score": 20}], ""
                return [], ""
            if method == "saturated_pages":
                return [{"id": pidx * 10 + 1, "score": pidx}], ""
            if method == "mid_page_error":
                if pidx == 0:
                    return [{"id": 1, "score": 5}], ""
                raise RuntimeError("transient backend timeout on page 1")
            if method == "mid_page_type_error":
                if pidx == 0:
                    return [{"id": 10, "score": 7}], ""
                raise TypeError("cursor schema mismatch on page 1")
            return [], ""

        sbx = SubprocessREPLSandbox(
            apis_spec={"dynamic_all": True},
            tool_dispatcher=_dispatch,
            auto_print_last_expr=False,
        )
        try:
            self.assertNotEqual(sbx.child_pid, os.getpid())
            if os.geteuid() == 0:
                self.assertEqual(sbx.child_uid, 65534)
                self.assertTrue(sbx.chrooted)
            out_pre = sbx.execute(RUNTIME_PRELUDE_CODE, record_as_prelude=True)
            self.assertNotIn("Traceback", out_pre)

            # Verify dunder reflection (`__subclasses__`) is blocked in untrusted REPL code
            out_refl = sbx.execute("print(object.__subclasses__())")
            self.assertIn("PermissionError", out_refl)

            out = sbx.execute(
                "r_ok = hs_paginate(apis.mock.clean_three_pages, max_pages=5)\n"
                "r_cap = hs_paginate(apis.mock.saturated_pages, max_pages=3)\n"
                "r_err = hs_paginate(apis.mock.mid_page_error, max_pages=5)\n"
                "r_terr = hs_paginate(apis.mock.mid_page_type_error, max_pages=5)\n"
                "ext_trunc = hs_find_extremum(r_cap, lambda x: x['score'])\n"
                "print('COMPLETE:', r_ok.complete, r_ok.truncated, len(r_ok))\n"
                "print('CAP_TRUNC:', r_cap.complete, r_cap.truncated, len(r_cap.unresolved_partitions) > 0)\n"
                "print('ERR_TRUNC:', r_err.complete, r_err.truncated, 'RuntimeError' in (r_err.pagination_error or ''))\n"
                "print('TERR_TRUNC:', r_terr.complete, r_terr.truncated, len(r_terr) == 1 and 'TypeError' in (r_terr.pagination_error or ''))\n"
                "print('EXT_YIELD:', isinstance(ext_trunc, dict) and ext_trunc.get('reason') == 'truncated_pagination_incomplete')\n"
            )
            self.assertIn("COMPLETE: True False 4", out)
            self.assertIn("CAP_TRUNC: False True True", out)
            self.assertIn("ERR_TRUNC: False True True", out)
            self.assertIn("TERR_TRUNC: False True True", out)
            self.assertIn("EXT_YIELD: True", out)
            self.assertIn("[HYBRID_YIELD]", out)
            self.assertIn("reason=truncated_pagination_incomplete", out)
        finally:
            sbx.close()

    def test_03_runtime_helpers_inside_real_appworld(self) -> None:
        appworld_root = os.environ.get("APPWORLD_ROOT", os.path.expanduser("~/appworld-data"))
        exp_outputs_root = os.path.join(appworld_root, "experiments", "outputs")
        if AppWorld is None:
            self.skipTest("Optional `appworld` package is not installed.")
        if not os.access(exp_outputs_root, os.W_OK):
            self.skipTest(f"AppWorld experiments directory `{exp_outputs_root}` is read-only.")

        tid = load_task_ids("train")[0]
        exp_name = f"test_core_runtime_helpers_{os.getpid()}"
        base_out = None
        try:
            with AppWorld(task_id=tid, experiment_name=exp_name) as world:
                base_out = getattr(world, "base_output_directory", None)
                sample_skill = {
                    "name": "skill_all_playlist_songs",
                    "code": (
                        "def skill_all_playlist_songs(apis):\n"
                        '    """Fetch all playlists and paginate their songs."""\n'
                        "    tok = hs_get_token(apis, 'spotify')\n"
                        "    pls = hs_paginate(apis.spotify.show_playlist_library, access_token=tok)\n"
                        "    return pls\n"
                    ),
                }
                prelude = build_prelude_with_skills([sample_skill])
                obs_prelude = world.execute(prelude)
                self.assertNotIn("Traceback", obs_prelude)

                obs_tokens = world.execute(
                    "t_spot = hs_get_token(apis, 'spotify')\n"
                    "t_phone = hs_get_token(apis, 'phone')\n"
                    "t_spot_cached = hs_login(apis, 'spotify')\n"
                    "pls = skills.skill_all_playlist_songs(apis)\n"
                    "all_songs = hs_paginate(apis.spotify.search_songs, query='a', page_limit=5)\n"
                    "y = hs_yield('ambiguous_test', [{'id': 1, 'title': 'A'}, {'id': 2, 'title': 'B'}], 'Pick one')\n"
                    "resumed = hs_resume(y['checkpoint_id'])\n"
                    "print('CHECKS:', bool(t_spot), bool(t_phone), t_spot == t_spot_cached, isinstance(pls, list), pls.complete, len(all_songs) > 5, len(resumed['candidates']) == 2)"
                )
                self.assertIn("[HYBRID_YIELD] checkpoint_id=cp_1 reason=ambiguous_test", obs_tokens)
                self.assertIn("CHECKS: True True True True True True True", obs_tokens)
        finally:
            if base_out:
                shutil.rmtree(base_out, ignore_errors=True)
            shutil.rmtree(os.path.join(appworld_root, "experiments", exp_name), ignore_errors=True)

    @unittest.skipUnless(
        os.environ.get("RUN_LIVE_LLM_TESTS") == "1",
        "Live paid LLM smoke test is disabled by default; set RUN_LIVE_LLM_TESTS=1 to run.",
    )
    def test_04_live_client_caching_and_two_task_appworld_smoke_and_compiler(self) -> None:
        cache_dir = os.path.join(self._scratch_dir, "http_cache")
        ledger_path = os.path.join(self._scratch_dir, "http_ledger.jsonl")
        cfg = LLMConfig(
            cache_dir=cache_dir,
            ledger_path=ledger_path,
            max_completion_tokens=900,
            temperature=0.0,
            reasoning_effort="none",
            run_id="smoke_test_04",
        )
        client = LLMClient(cfg)

        ping_msgs = [{"role": "user", "content": "Reply with the single word READY."}]
        r1 = client.chat(ping_msgs, max_tokens=32, bypass_cache=True, task_id="ping_1")
        self.assertFalse(r1.cached)
        self.assertTrue(len(r1.text.strip()) > 0)
        self.assertGreater(r1.prompt_tokens, 0)

        r2 = client.chat(ping_msgs, max_tokens=32, bypass_cache=False, task_id="ping_1")
        self.assertTrue(r2.cached)
        self.assertEqual(r1.text, r2.text)

        with open(ledger_path, "r", encoding="utf-8") as fh:
            ledger_lines = [json.loads(ln) for ln in fh if ln.strip()]
        self.assertEqual(len(ledger_lines), 2)
        self.assertFalse(ledger_lines[0]["cached"])
        self.assertTrue(ledger_lines[1]["cached"])
        for entry in ledger_lines:
            self.assertTrue(
                {
                    "ts_perf",
                    "model",
                    "response_model",
                    "temperature",
                    "reasoning_tokens",
                    "effective_payload_sha256",
                    "run_id",
                    "task_id",
                    "status",
                    "attempt",
                    "cached",
                    "prompt_tokens",
                    "completion_tokens",
                    "latency_s",
                }.issubset(set(entry.keys()))
            )

        train_ids = load_task_ids("train")[:2]
        episode_results: list[TaskEpisodeResult] = []
        for tid in train_ids:
            ep = run_appworld_episode(
                task_id=tid,
                method_name="smoke_hs",
                client=client,
                system_prompt=SMOKE_SYSTEM_PROMPT,
                prelude_code=RUNTIME_PRELUDE_CODE,
                max_turns=8,
                experiment_tag="test_core_smoke",
            )
            self.assertEqual(ep.error, "", f"Unexpected episode error on {tid}: {ep.error}")
            self.assertGreaterEqual(ep.turns_used, 1)
            self.assertGreater(ep.num_tests, 0)
            self.assertGreater(ep.wall_s, 0.0)
            exp_dir = os.path.join(appworld_root, "experiments", "outputs", f"test_core_smoke_smoke_hs_{tid}")
            self.assertFalse(os.path.exists(exp_dir), f"Experiment dir leaked: {exp_dir}")
            episode_results.append(ep)

        compiled = compile_hybrid_skills(
            train_results=[e.to_dict() for e in episode_results],
            client=client,
            max_skills=2,
            enable_fuzzer=True,
            enable_yield=True,
            enable_write_stage=True,
        )
        self.assertGreaterEqual(len(compiled), 1, "Expected >= 1 verified skill compiled from train episodes")
        for sk in compiled:
            self.assertTrue(sk["fuzzer_passed"])
            self.assertTrue(sk["name"].startswith("skill_"))
            self.assertTrue(len(sk["docstring"]) > 0)
            recheck = fuzz_validate_skill(sk["code"], sk["name"], strict_schema=True)
            self.assertTrue(recheck["passed"], f"Compiled skill failed recheck: {recheck}")

    def test_05_v2_clean_zero_domain_priors_regex_audit(self) -> None:
        import re as _re
        from hybridskill.baselines import (
            HYBRIDSKILL_V2_CLEAN_ADDENDUM,
            HYBRIDSKILL_V2_CLEAN_NO_YIELD_ADDENDUM,
            HYBRIDSKILL_V2_CLEAN_PRIMITIVES_ONLY_ADDENDUM,
            RAW_PLUS_GUARD_V2_CLEAN_ADDENDUM,
        )
        from hybridskill.compiler import (
            _build_compiler_prompt_v2,
            _build_repair_prompt_v2,
            _build_soft_note_prompt_v2,
        )
        from hybridskill.skill_runtime import (
            GUARD_ONLY_PRELUDE_V2_CLEAN_CODE,
            RUNTIME_PRELUDE_V2_CLEAN_CODE,
        )

        forbidden_cheat_pattern = _re.compile(
            r"(?:"
            r"\bemail\b|\bemails\b|\bphone_number\b|\blike_count\b|\bliked_count\b|"
            r"\bcontainer\b|\bcontainers\b|\bspotify\b|\bvenmo\b|\bamazon\b|\bgmail\b|"
            r"\bsplitwise\b|\btodoist\b|\bsimple_note\b|\bpayment_cards\b|"
            r"\bshow_payment_cards\b|\badd_payment_card\b|\b2023\b|13:00:00|14:00:00|"
            r"\bhistogram\b|most\s+popular|least\s+popular|\bparticipant_email\b|"
            r"\btravel_booking\b|\baccess_token\b|\bauthenticate_travel\b|\bUSR\b|"
            r"\bgorilla_file_system\b|\.pdf\b|\bTechnology\b|\bpressBrakePedal\b|"
            r"\bIATA\b|\btrading_bot\b|\bshow_transactions\b|\bshow_social_feed\b|"
            r"\brelease_date\b|\bplay_count\b|\bgenre\b|\bcontacts\b|\bsongs\b|"
            r"\bplaylists\b|\balbums\b|\borders\b|(?<![A-Za-z])vs(?:\.|(?![A-Za-z]))"
            r")",
            flags=_re.IGNORECASE,
        )

        targets = {
            "HYBRIDSKILL_V2_CLEAN_ADDENDUM": HYBRIDSKILL_V2_CLEAN_ADDENDUM,
            "HYBRIDSKILL_V2_CLEAN_NO_YIELD_ADDENDUM": HYBRIDSKILL_V2_CLEAN_NO_YIELD_ADDENDUM,
            "HYBRIDSKILL_V2_CLEAN_PRIMITIVES_ONLY_ADDENDUM": HYBRIDSKILL_V2_CLEAN_PRIMITIVES_ONLY_ADDENDUM,
            "RAW_PLUS_GUARD_V2_CLEAN_ADDENDUM": RAW_PLUS_GUARD_V2_CLEAN_ADDENDUM,
            "RUNTIME_PRELUDE_V2_CLEAN_CODE": RUNTIME_PRELUDE_V2_CLEAN_CODE,
            "GUARD_ONLY_PRELUDE_V2_CLEAN_CODE": GUARD_ONLY_PRELUDE_V2_CLEAN_CODE,
            "compiler_v2_read": _build_compiler_prompt_v2(
                {"apps": ["mod_alpha"], "variant": "read_aggregate"},
                "- apis.mod_alpha.list_entries(page_index?:int) [GET] -> [{'id': 1}]",
                "- `mod_alpha` paginated endpoints: list_entries",
                "Example 1 [SUCCESS] Task: Count entries",
                [],
                enable_yield=True,
            )[0]["content"],
            "compiler_v2_detail": _build_compiler_prompt_v2(
                {"apps": ["mod_alpha"], "variant": "detail_ranking"},
                "- apis.mod_alpha.show_entry(entry_id:int) [GET] -> {'id': 1}",
                "- `mod_alpha` summary-to-detail enrichment pairs: list_entries[entry_id] -> show_entry",
                "Example 1 [SUCCESS] Task: Rank entries",
                ["skill_alpha_base"],
                enable_yield=True,
            )[0]["content"],
            "compiler_v2_cross": _build_compiler_prompt_v2(
                {"apps": ["mod_alpha", "mod_beta"], "variant": "cross_app"},
                "- apis.mod_alpha.list_entries(page_index?:int) [GET] -> [{'id': 1}]",
                "- Shared schema fields across `mod_alpha` and `mod_beta`: ['account_key']",
                "Example 1 [SUCCESS] Task: Join alpha and beta",
                [],
                enable_yield=True,
            )[0]["content"],
            "soft_note_v2": _build_soft_note_prompt_v2(
                "mod_alpha",
                ["list_entries(page_index?): List entries"],
                ["[PASS 3/3] Task='Count entries' | APIs=['mod_alpha.list_entries']"],
                ["[PASS_ANSWER 3/3] Task='Count entries' -> answer='4'"],
            ),
            "repair_v2": _build_repair_prompt_v2(["Missing docstring."], enable_yield=True),
        }

        for name, text in targets.items():
            matches = [m.group(0) for m in forbidden_cheat_pattern.finditer(text)]
            self.assertEqual(
                matches,
                [],
                f"Forbidden domain-prior / `vs` token(s) {matches} found in `{name}`!",
            )

    def test_06_v2_clean_runtime_prelude_schema_login_yield_cap_and_zero_write_guard(self) -> None:
        import io
        from contextlib import redirect_stdout
        from hybridskill.skill_runtime import (
            RUNTIME_PRELUDE_V2_CLEAN_CODE,
            build_prelude_with_skills,
        )

        # 1. Verify dead functions are pruned in v2_clean prelude while present in v1
        v1_prelude = build_prelude_with_skills([], v2_clean=False)
        v2_prelude = build_prelude_with_skills([], v2_clean=True)
        self.assertIn("def hs_find_extremum(", v1_prelude)
        self.assertIn("def hs_stage_write(", v1_prelude)
        self.assertNotIn("hs_find_extremum", v2_prelude)
        self.assertNotIn("hs_stage_write", v2_prelude)

        # 2. Verify schema-driven hs_get_token (no `app == "phone"` hardcoding),
        #    generic _hs_extract_page_items, preview_limit=4, split yield counters,
        #    and zero-write G_comp false-positive fix!
        login_calls: list[tuple[str, dict]] = []
        completed_calls: list[tuple[tuple, dict]] = []

        class _MockApiDocs:
            def show_app_descriptions(self):
                return [
                    {"name": "api_docs", "description": "docs"},
                    {"name": "supervisor", "description": "sup"},
                    {"name": "sms_hub", "description": "sms"},
                    {"name": "cloud_drive", "description": "drive"},
                ]

            def show_api_doc(self, app_name: str, api_name: str):
                if api_name == "login":
                    if app_name == "sms_hub":
                        return {
                            "parameters": [
                                {"name": "username", "required": True, "description": "Your account phone_number.", "constraints": []},
                                {"name": "password", "required": True, "description": "Password.", "constraints": []},
                            ]
                        }
                    return {
                        "parameters": [
                            {"name": "username", "required": True, "description": "Your account email.", "constraints": []},
                            {"name": "password", "required": True, "description": "Password.", "constraints": []},
                        ]
                    }
                return {}

        class _MockSupervisor:
            def show_profile(self):
                return {
                    "first_name": "Dana",
                    "last_name": "Lee",
                    "email": "dana@example.org",
                    "phone_number": "9998887777",
                }

            def show_account_passwords(self):
                return [
                    {"account_name": "sms_hub", "password": "pw1"},
                    {"account_name": "cloud_drive", "password": "pw2"},
                ]

            def complete_task(self, *args, **kwargs):
                completed_calls.append((args, kwargs))
                return {"status": "completed"}

        class _MockSmsHub:
            def login(self, **kw):
                login_calls.append(("sms_hub", dict(kw)))
                if kw.get("username") != "9998887777":
                    raise ValueError("Expected phone_number!")
                return {"access_token": "tok_sms"}

            def show_messages(self, page_index: int = 0):
                if page_index == 0:
                    return {"custom_bucket_payload": [{"id": 1}, {"id": 2}]}
                return {"custom_bucket_payload": []}

            def delete_message(self, message_id: int):
                if message_id < 0:
                    raise RuntimeError("Invalid negative ID")
                return {"deleted": message_id}

        class _MockCloudDrive:
            def login(self, **kw):
                login_calls.append(("cloud_drive", dict(kw)))
                if kw.get("username") != "dana@example.org":
                    raise ValueError("Expected email!")
                return {"session_token": "tok_drive"}

        class _MockApisObj:
            def __init__(self):
                self.api_docs = _MockApiDocs()
                self.supervisor = _MockSupervisor()
                self.sms_hub = _MockSmsHub()
                self.cloud_drive = _MockCloudDrive()

        ns: dict = {"apis": _MockApisObj()}
        exec(v2_prelude, ns)

        # Schema-driven login picks phone_number for sms_hub on the VERY FIRST attempt!
        t_sms = ns["hs_get_token"](ns["apis"], "sms_hub")
        t_drv = ns["hs_get_token"](ns["apis"], "cloud_drive")
        self.assertEqual(t_sms, "tok_sms")
        self.assertEqual(t_drv, "tok_drive")
        self.assertEqual(len(login_calls), 2)
        self.assertEqual(login_calls[0][1]["username"], "9998887777")
        self.assertEqual(login_calls[1][1]["username"], "dana@example.org")

        # Premature 0-read + 0-write complete_task() IS intercepted by G_comp
        buf1 = io.StringIO()
        with redirect_stdout(buf1):
            res_premature = ns["apis"].supervisor.complete_task()
        self.assertEqual(res_premature["status"], "YIELDED")
        self.assertEqual(ns["_hs_guard_intercept_count"], 1)
        self.assertEqual(ns["_hs_skill_yield_count"], 0)
        self.assertEqual(len(completed_calls), 0)

        # Reset confirmation flag to test conditional no-op task AFTER a legitimate read!
        ns["_hs_completion_confirmed"] = False
        pages = ns["hs_paginate"](ns["apis"].sms_hub.show_messages)
        self.assertEqual(len(pages), 2)
        self.assertTrue(pages.complete)
        self.assertGreaterEqual(len(ns["_hs_read_calls"]), 1)

        # Now 0 writes succeeded, >=1 reads succeeded, 0 write errors -> complete_task() MUST NOT false-positive intercept!
        res_noop_ok = ns["apis"].supervisor.complete_task()
        self.assertEqual(res_noop_ok, {"status": "completed"})
        self.assertEqual(ns["_hs_guard_intercept_count"], 1)  # unchanged!
        self.assertEqual(len(completed_calls), 1)

        # Unhandled write exception STILL triggers G_comp even after reads!
        ns["_hs_completion_confirmed"] = False
        with self.assertRaises(RuntimeError):
            ns["apis"].sms_hub.delete_message(-1)
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            res_err_guard = ns["apis"].supervisor.complete_task()
        self.assertEqual(res_err_guard["status"], "YIELDED")
        self.assertEqual(ns["_hs_guard_intercept_count"], 2)

        # Skill hs_yield caps stdout preview at 4 items when len(candidates) > 4 and stores all 7 in hs_resume!
        seven_cands = [{"id": i, "label": f"cand_{i}"} for i in range(7)]
        buf3 = io.StringIO()
        with redirect_stdout(buf3):
            y_skill = ns["hs_yield"]("tied_items", seven_cands, "Disambiguate via hs_resume")
        out_y = buf3.getvalue()
        self.assertIn("[0]", out_y)
        self.assertIn("[3]", out_y)
        self.assertNotIn("[4]", out_y)
        self.assertIn("hs_resume", out_y)
        self.assertEqual(ns["_hs_skill_yield_count"], 1)
        self.assertEqual(ns["_hs_guard_intercept_count"], 2)
        resumed_all = ns["hs_resume"](y_skill["checkpoint_id"])
        self.assertEqual(len(resumed_all["candidates"]), 7)

    def test_07_v2_clean_fuzzer_multipage_dedup_and_optional_kwargs(self) -> None:
        # 1. Truncates after 2 pages (misses page_index=2 item 303/Gamma)
        bug_two_page_stop = '''
def skill_trunc_page1(apis, query: str = "Alex"):
    """Stops at page 1 instead of paginating until empty."""
    out = []
    seen = set()
    for page_index in range(2):
        rows = apis.spotify.search_songs(query=query, page_index=page_index)
        for r in rows:
            if r["song_id"] not in seen:
                seen.add(r["song_id"])
                out.append(r)
    return out
'''
        r_trunc = fuzz_validate_skill(bug_two_page_stop, "skill_trunc_page1", strict_schema=True, v2_clean=True)
        self.assertFalse(r_trunc["passed"], f"Expected multipage truncation failure: {r_trunc}")
        self.assertTrue(any("Multi-page truncation" in i for i in r_trunc["issues"]))

        # 2. Fetches all 3 pages but fails to deduplicate cross-page duplicate on page 1
        bug_dup_pages = '''
def skill_no_dedup(apis, query: str = "Alex"):
    """Loops all pages without deduplicating repeated cross-page records."""
    out = []
    page_index = 0
    while page_index < 5:
        rows = apis.spotify.search_songs(query=query, page_index=page_index)
        if not rows:
            break
        out.extend(rows)
        page_index += 1
    return out
'''
        r_dup = fuzz_validate_skill(bug_dup_pages, "skill_no_dedup", strict_schema=True, v2_clean=True)
        self.assertFalse(r_dup["passed"], f"Expected cross-page dedup failure: {r_dup}")
        self.assertTrue(any("duplicate" in i.lower() for i in r_dup["issues"]))

        # 3. Default enrich=False works, but enrich=True crashes / passes invalid schema param
        bug_opt_enrich = '''
def skill_broken_enrich(apis, query: str | None = None, enrich: bool = False):
    """Works when enrich=False, but passes invalid kwarg when enrich=True."""
    songs = hs_paginate(apis.spotify.search_songs, query=query or "Alex")
    if not enrich:
        return songs
    out = []
    for s in songs:
        det = apis.spotify.show_song(song_id=s["song_id"], nonexistent_flag=True)
        out.append({**s, **det})
    return out
'''
        r_opt_v1 = fuzz_validate_skill(bug_opt_enrich, "skill_broken_enrich", strict_schema=True, v2_clean=False)
        self.assertTrue(r_opt_v1["passed"])  # v1 default-only fuzzing missed enrich=True
        r_opt_v2 = fuzz_validate_skill(bug_opt_enrich, "skill_broken_enrich", strict_schema=True, v2_clean=True)
        self.assertFalse(r_opt_v2["passed"], f"Expected optional-kwarg schema failure in v2: {r_opt_v2}")
        self.assertTrue(any("nonexistent_flag" in i for i in r_opt_v2["issues"]))

        # 4. Clean V2 skill passes empty, 3-page + cross-page dedup, tie check, and optional enrich=True!
        clean_v2_skill = '''
def skill_clean_song_lookup(apis, query: str | None = None, enrich: bool = False, page_limit: int = 20):
    """Paginate public song search with optional detail enrichment and tie-aware ranking."""
    songs = hs_paginate(apis.spotify.search_songs, query=query or "Alex", page_limit=page_limit)
    if not songs:
        return []
    enriched = []
    for s in songs:
        base = dict(s)
        if enrich:
            det = apis.spotify.show_song(song_id=base["song_id"])
            if isinstance(det, dict):
                base = {**base, **det}
        base["_source_api"] = "spotify.search_songs"
        enriched.append(base)
    return enriched
'''
        r_clean = fuzz_validate_skill(clean_v2_skill, "skill_clean_song_lookup", strict_schema=True, v2_clean=True)
        self.assertTrue(r_clean["passed"], f"Clean V2 skill unexpectedly failed: {r_clean}")
        self.assertTrue(r_clean["stats"].get("multipage_passed"))
        self.assertTrue(r_clean["stats"].get("optional_kwargs_passed"))
        self.assertTrue(r_clean["stats"]["optional_kwargs_tested"].get("enrich"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
