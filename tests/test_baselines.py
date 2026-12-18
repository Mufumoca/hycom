"""Unit and integration tests for `router.py`, `baselines.py`, `induce_skills.py`, and `analyze_results.py`."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("APPWORLD_ROOT", os.path.expanduser("~/appworld-data"))

from hybridskill.baselines import (  # noqa: E402
    ABLATION_METHODS,
    ALL_METHODS,
    BASE_APPWORLD_SYSTEM_PROMPT,
    MAIN_TABLE_METHODS,
    build_method_config,
    build_monolithic_prelude,
    induce_asi,
    induce_awm,
    induce_trove,
    induce_wikiskill,
    verify_asi_mock_execution,
)
from hybridskill.router import infer_instruction_apps, select_top_k_skills, tokenize  # noqa: E402
from scripts.analyze_results import (  # noqa: E402
    analyze_directory,
    compute_paired_mcnemar,
    compute_scenario_goal_completion,
    exact_mcnemar_pvalue,
    holm_bonferroni_adjust,
)
from scripts.induce_skills import select_stratified_train_tasks  # noqa: E402


class _StubResp:
    def __init__(self, text: str) -> None:
        self.text = text
        self.prompt_tokens = 50
        self.completion_tokens = 50
        self.cached = False
        self.latency_s = 0.01


class _StubLLMClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def chat(self, messages: list[dict[str, str]], max_tokens: int | None = None, bypass_cache: bool = False) -> _StubResp:
        out = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return _StubResp(out)


class TestRouter(unittest.TestCase):
    def test_bm25_and_app_routing_determinism(self) -> None:
        sample_skills = [
            {
                "name": "skill_spotify_most_liked_playlist_song",
                "apps": ["spotify"],
                "signature": "def skill_spotify_most_liked_playlist_song(apis)",
                "docstring": "Find most liked songs across all paginated Spotify playlists.",
                "code": "def skill_spotify_most_liked_playlist_song(apis):\n    return apis.spotify.show_playlist_library()",
            },
            {
                "name": "skill_venmo_roommate_payments",
                "apps": ["phone", "venmo"],
                "signature": "def skill_venmo_roommate_payments(apis, since_date=None)",
                "docstring": "Lookup roommate emails in phone contacts and filter Venmo payment transactions.",
                "code": "def skill_venmo_roommate_payments(apis, since_date=None):\n    return apis.venmo.show_transactions()",
            },
            {
                "name": "skill_filesystem_zip_photos",
                "apps": ["file_system"],
                "signature": "def skill_filesystem_zip_photos(apis, directory)",
                "docstring": "Compress vacation photo subdirectories into zip archives.",
                "code": "def skill_filesystem_zip_photos(apis, directory):\n    return apis.file_system.compress_directory()",
            },
            {
                "name": "skill_simplenote_mark_item",
                "apps": ["simple_note"],
                "signature": "def skill_simplenote_mark_item(apis, note_title, item_text)",
                "docstring": "Update checklist item in Simple Note.",
                "code": "def skill_simplenote_mark_item(apis, note_title, item_text):\n    return apis.simple_note.show_notes()",
            },
        ]

        q1 = "What is the title of the most-liked song in my Spotify playlists?"
        top1 = select_top_k_skills(q1, sample_skills, k=2)
        self.assertEqual(len(top1), 2)
        self.assertEqual(top1[0]["name"], "skill_spotify_most_liked_playlist_song")
        # Deterministic across repeated calls
        self.assertEqual(top1, select_top_k_skills(q1, sample_skills, k=2))

        q2 = "How much money have I sent to my roommates on Venmo since January?"
        apps_q2 = infer_instruction_apps(q2)
        self.assertIn("venmo", apps_q2)
        self.assertIn("phone", apps_q2)
        top2 = select_top_k_skills(q2, sample_skills, k=2)
        self.assertEqual(top2[0]["name"], "skill_venmo_roommate_payments")

        self.assertEqual(select_top_k_skills(q1, sample_skills, k=0), [])
        self.assertEqual(select_top_k_skills(q1, [], k=5), [])
        self.assertIn("playlist", tokenize("playlists"))


class TestAnalyzeResultsMath(unittest.TestCase):
    def test_exact_mcnemar_and_holm(self) -> None:
        # Zero discordant pairs -> p = 1.0
        self.assertEqual(exact_mcnemar_pvalue(0, 0), 1.0)
        # Equal discordant pairs -> p = 1.0
        self.assertEqual(exact_mcnemar_pvalue(5, 5), 1.0)
        # (10, 0): 2 * (1/1024) = 0.001953125
        self.assertAlmostEqual(exact_mcnemar_pvalue(10, 0), 2.0 / 1024.0, places=12)
        # (8, 1): 2 * (C(9,0) + C(9,1)) / 512 = 2 * 10 / 512 = 20 / 512 = 0.0390625
        self.assertAlmostEqual(exact_mcnemar_pvalue(8, 1), 20.0 / 512.0, places=12)
        self.assertAlmostEqual(exact_mcnemar_pvalue(1, 8), 20.0 / 512.0, places=12)

        adj = holm_bonferroni_adjust({"b1": 0.004, "b2": 0.015, "b3": 0.020, "b4": 0.50})
        # m=4: b1: 4*0.004=0.016; b2: max(0.016, 3*0.015=0.045)=0.045;
        # b3: max(0.045, 2*0.020=0.040)=0.045 (monotonic!); b4: min(1.0, max(0.045, 1*0.50))=0.50
        self.assertAlmostEqual(adj["b1"], 0.016, places=9)
        self.assertAlmostEqual(adj["b2"], 0.045, places=9)
        self.assertAlmostEqual(adj["b3"], 0.045, places=9)
        self.assertAlmostEqual(adj["b4"], 0.50, places=9)

    def test_sgc_and_report_separation(self) -> None:
        eps = [
            {"task_id": "scenA_1", "success": True},
            {"task_id": "scenA_2", "success": True},
            {"task_id": "scenA_3", "success": True},
            {"task_id": "scenB_1", "success": True},
            {"task_id": "scenB_2", "success": True},
            {"task_id": "scenB_3", "success": False},
        ]
        sgc_pct, n_pass, n_scen = compute_scenario_goal_completion(eps)
        self.assertEqual((n_pass, n_scen), (1, 2))
        self.assertAlmostEqual(sgc_pct, 50.0, places=6)

        scratch_dir: Path | None = None
        for cand_base in (
            os.environ.get("HYBRIDSKILL_TEST_TMPDIR", "").strip(),
            str(ROOT_DIR / "cache"),
        ):
            if not cand_base:
                continue
            try:
                os.makedirs(cand_base, exist_ok=True)
                scratch_dir = Path(tempfile.mkdtemp(prefix="hs_test_analyze_", dir=cand_base))
                break
            except OSError:
                continue
        if scratch_dir is None:
            scratch_dir = Path(tempfile.mkdtemp(prefix="hs_test_analyze_"))
        try:
            for m_name, pass_flags in [
                ("codeact", [True, False, False, False, False, False]),
                ("asi", [True, True, False, False, False, False]),
                ("hybridskill", [True, True, True, True, True, True]),
                ("hs_no_fuzzer", [True, True, True, False, False, False]),
            ]:
                p = scratch_dir / f"{m_name}_episodes.jsonl"
                with p.open("w", encoding="utf-8") as fh:
                    for idx, ok in enumerate(pass_flags):
                        scen = "s1" if idx < 3 else "s2"
                        rec = {
                            "task_id": f"{scen}_{(idx % 3) + 1}",
                            "method": m_name,
                            "success": ok,
                            "difficulty": 2,
                            "num_tests": 4,
                            "num_passed": 4 if ok else 1,
                            "collateral_fail": not ok and m_name == "asi",
                            "turns_used": 4 if m_name == "hybridskill" else 8,
                            "prompt_tokens": 2000 if m_name == "hybridskill" else 4000,
                            "completion_tokens": 300 if m_name == "hybridskill" else 600,
                            "skill_calls": 1 if m_name != "codeact" else 0,
                            "yield_count": 1 if m_name == "hybridskill" and idx == 5 else 0,
                            "yield_resolved": 1 if m_name == "hybridskill" and idx == 5 else 0,
                            "silent_misexec_flag": not ok and m_name == "asi",
                            "wall_s": 1.2,
                        }
                        fh.write(json.dumps(rec) + "\n")

            summary, report_md = analyze_directory(scratch_dir)
            self.assertIn("codeact", summary["main_table_methods"])
            self.assertIn("hybridskill", summary["main_table_methods"])
            self.assertNotIn("hs_no_fuzzer", summary["main_table_methods"])
            self.assertIn("hs_no_fuzzer", summary["ablation_table_methods"])
            self.assertAlmostEqual(summary["metrics"]["hybridskill"]["sgc_pct"], 100.0)
            self.assertAlmostEqual(summary["metrics"]["hybridskill"]["token_savings_vs_codeact_pct"], 50.0)
            self.assertIn("## Table 1: Main Benchmark Comparison", report_md)
            self.assertIn("## Table 2: Stage-4 Component Ablation Study", report_md)
            self.assertIsNone(
                re.search(r"(?<![A-Za-z])vs(?:\.|(?![A-Za-z]))", report_md, flags=re.I),
                f"Forbidden vs token found in report_md:\n{report_md}",
            )

            # Verify partial-scenario SGC separation vs full 3-variant scenario SGC
            from scripts.analyze_results import compute_scenario_goal_completion_breakdown

            mixed_eps = [
                {"task_id": "fullA_1", "success": True},
                {"task_id": "fullA_2", "success": True},
                {"task_id": "fullA_3", "success": False},
                {"task_id": "partB_1", "success": True},
            ]
            bd = compute_scenario_goal_completion_breakdown(mixed_eps, full_scenario_size=3)
            self.assertEqual(bd["num_full_scenarios"], 1)
            self.assertEqual(bd["num_passed_full_scenarios"], 0)
            self.assertAlmostEqual(bd["full_sgc_pct"], 0.0)
            self.assertEqual(bd["num_partial_scenarios"], 1)
            self.assertEqual(bd["num_passed_partial_scenarios"], 1)
            self.assertAlmostEqual(bd["partial_sgc_pct"], 100.0)
            sgc_mixed, p_mixed, t_mixed = compute_scenario_goal_completion(mixed_eps)
            self.assertEqual((sgc_mixed, p_mixed, t_mixed), (0.0, 0, 1))

            # Verify strict JSONL loader rejects duplicate task_ids
            dup_file = scratch_dir / "dup_episodes.jsonl"
            dup_file.write_text(
                json.dumps({"task_id": "t_1", "success": True})
                + "\n"
                + json.dumps({"task_id": "t_1", "success": False})
                + "\n",
                encoding="utf-8",
            )
            from scripts.analyze_results import load_episodes_file

            with self.assertRaises(ValueError):
                load_episodes_file(dup_file)
        finally:
            shutil.rmtree(scratch_dir, ignore_errors=True)


class TestBaselinesAndStratifiedSampler(unittest.TestCase):
    def test_method_separation_and_stratified_train(self) -> None:
        self.assertEqual(len(MAIN_TABLE_METHODS), 6)
        self.assertEqual(len(ABLATION_METHODS), 4)
        self.assertEqual(set(MAIN_TABLE_METHODS) & set(ABLATION_METHODS), set())
        self.assertEqual(len(ALL_METHODS), 10)

        if importlib.util.find_spec("appworld") is not None:
            t30 = select_stratified_train_tasks(30)
            self.assertEqual(len(t30), 30)
            # All 30 scenarios in AppWorld train are distinct when num_train=30!
            self.assertEqual(len({tid.split("_")[0] for tid in t30}), 30)

    def test_induction_and_runtime_wiring(self) -> None:
        mock_train = [
            {
                "task_id": "82e2fac_1",
                "success": True,
                "num_passed": 3,
                "num_tests": 3,
                "trajectory": [
                    {"role": "user", "content": "Task Instruction: What is the most-liked song in my Spotify playlists?"},
                    {
                        "role": "assistant",
                        "code": (
                            "prof = apis.supervisor.show_profile()\n"
                            "pws = {x['account_name']: x['password'] for x in apis.supervisor.show_account_passwords()}\n"
                            "tok = apis.spotify.login(username=prof['email'], password=pws['spotify'])['access_token']\n"
                            "pls = apis.spotify.show_playlist_library(page_index=0, access_token=tok)"
                        ),
                    },
                ],
            },
            {
                "task_id": "2a163ab_1",
                "success": False,
                "num_passed": 1,
                "num_tests": 4,
                "trajectory": [
                    {"role": "user", "content": "Task Instruction: Like Venmo transactions involving my roommates."},
                    {
                        "role": "assistant",
                        "code": "apis.venmo.login(username='wrong', password='bad')",
                        "obs": "Traceback: AuthenticationError Invalid username",
                    },
                ],
            },
        ]

        awm_client = _StubLLMClient([
            json.dumps([
                {
                    "name": "spotify_paginated_playlist_scan",
                    "apps": ["spotify"],
                    "description": "Scan paginated Spotify playlists for target song metric.",
                    "steps": ["Login via supervisor email", "Loop show_playlist_library pages", "Inspect show_song"],
                    "example_apis": ["apis.spotify.login", "apis.spotify.show_playlist_library"],
                }
            ])
        ])
        wfs = induce_awm(mock_train, awm_client)
        self.assertEqual(len(wfs), 1)

        ws_client = _StubLLMClient([
            json.dumps({
                "app": "spotify",
                "api_patterns": ["Use apis.spotify.login with supervisor email"],
                "pitfalls_and_fixes": ["Pitfall: page 0 truncation -> Fix: loop page_index"],
                "verified_invariants": ["Check show_api_doc first"],
            }),
            json.dumps({
                "app": "venmo",
                "api_patterns": ["Resolve roommates via phone contacts first"],
                "pitfalls_and_fixes": ["Pitfall: phone login uses phone_number, venmo uses email"],
                "verified_invariants": ["Check supervisor passwords"],
            }),
            json.dumps([
                {
                    "name": "card_spotify_playlists",
                    "apps": ["spotify"],
                    "description": "Spotify playlist retrieval procedure and pagination guard.",
                    "skill_md": "## When to Use\nSpotify playlist queries.\n## Step-by-Step Procedure\n1. Login.\n2. Loop page_index.\n## Pitfall Guards\n- Never stop at page 0.",
                }
            ]),
        ])
        wiki, cards = induce_wikiskill(mock_train, ws_client)
        self.assertGreaterEqual(len(wiki), 1)
        self.assertGreaterEqual(len(cards), 2)

        py_skill_block = (
            "```python\n"
            "def skill_fetch_all_playlists(apis):\n"
            '    """Apps: spotify\n    Fetch all playlists across pages."""\n'
            "    prof = apis.supervisor.show_profile()\n"
            "    pws = {p['account_name']: p['password'] for p in apis.supervisor.show_account_passwords()}\n"
            "    tok = apis.spotify.login(username=prof['email'], password=pws['spotify'])['access_token']\n"
            "    out = []\n"
            "    for page_index in range(10):\n"
            "        page = apis.spotify.show_playlist_library(page_index=page_index, access_token=tok)\n"
            "        if not page:\n"
            "            break\n"
            "        out.extend(page)\n"
            "    return out\n"
            "```"
        )
        ok, err = verify_asi_mock_execution(py_skill_block.strip("`").replace("python\n", "", 1), "skill_fetch_all_playlists")
        self.assertTrue(ok, msg=err)

        trove_skills = induce_trove(mock_train, _StubLLMClient([py_skill_block]))
        self.assertEqual(len(trove_skills), 1)
        asi_skills = induce_asi(mock_train, _StubLLMClient([py_skill_block]))
        self.assertEqual(len(asi_skills), 1)

        # Verify monolithic prelude executes cleanly and attaches both full & short alias
        prelude = build_monolithic_prelude(asi_skills)
        ns: dict = {}
        exec(prelude, ns)
        self.assertTrue(hasattr(ns["skills"], "skill_fetch_all_playlists"))
        self.assertTrue(hasattr(ns["skills"], "fetch_all_playlists"))

        # Check runtime configs for codeact, awm, wikiskill, trove, asi
        ca_cfg = build_method_config("codeact", "Find my most played Spotify song")
        self.assertEqual(ca_cfg["system_prompt"], BASE_APPWORLD_SYSTEM_PROMPT)
        self.assertEqual(ca_cfg["prelude_code"], "")

        for m_name, items in [
            ("awm", wfs),
            ("wikiskill", cards),
            ("trove", trove_skills),
            ("asi", asi_skills),
        ]:
            cfg = build_method_config(m_name, "Find my most liked Spotify playlist song", preloaded_items=items)
            self.assertTrue(cfg["system_prompt"].startswith(BASE_APPWORLD_SYSTEM_PROMPT))
            self.assertIn("spotify", cfg["extra_user_context"].lower())

        # Verify HybridSkill + all 4 ablation configs and top-k vs unrouted_all behavior
        if importlib.util.find_spec("hybridskill.skill_runtime") is not None:
            many_skills = [
                {
                    "name": f"skill_spotify_helper_{i}",
                    "apps": ["spotify"],
                    "signature": f"skill_spotify_helper_{i}(apis)",
                    "docstring": f"Spotify helper {i} for playlist songs.",
                    "code": f"def skill_spotify_helper_{i}(apis):\n    \"\"\"Helper {i}.\"\"\"\n    return []",
                    "fuzzer_passed": True,
                }
                for i in range(8)
            ]
            routed_cfg = build_method_config("hybridskill", "Most liked Spotify playlist song", preloaded_items=many_skills)
            self.assertEqual(len(routed_cfg["selected_names"]), 3)
            self.assertIn("[HYBRID_YIELD]", routed_cfg["system_prompt"])

            ood_cfg = build_method_config("hybridskill", "Cancel my pending Amazon order", preloaded_items=many_skills)
            self.assertEqual(len(ood_cfg["selected_names"]), 0)
            self.assertEqual(ood_cfg["extra_user_context"], "")
            self.assertIn("hs_stage_write", ood_cfg["prelude_code"])

            unrouted_cfg = build_method_config("hs_unrouted_all", "Most liked Spotify playlist song", preloaded_items=many_skills)
            self.assertEqual(len(unrouted_cfg["selected_names"]), 8)

            noyield_cfg = build_method_config("hs_no_yield", "Most liked Spotify playlist song", preloaded_items=many_skills)
            self.assertNotIn("[HYBRID_YIELD]", noyield_cfg["system_prompt"])

            # Verify compatibility with exact `env_runner.TaskEpisodeResult` trajectory format
            from hybridskill.baselines import induce_hybridskill
            from hybridskill.env_runner import TaskEpisodeResult

            real_ep = TaskEpisodeResult(
                task_id="82e2fac_1",
                method="train_codeact",
                success=True,
                difficulty=1,
                num_tests=3,
                num_passed=3,
                collateral_fail=False,
                turns_used=2,
                prompt_tokens=500,
                completion_tokens=120,
                llm_calls=2,
                cached_calls=0,
                skill_calls=0,
                yield_count=0,
                yield_resolved=0,
                silent_misexec_flag=False,
                wall_s=1.5,
                final_answer="Song Title",
                error="",
                trajectory=[
                    {
                        "turn": 1,
                        "task_instruction": "What is the title of the most-liked song in my Spotify playlists.",
                        "assistant": "```python\nprint(apis.spotify.show_playlist_library(page_index=0, access_token='t'))\n```",
                        "code": "print(apis.spotify.show_playlist_library(page_index=0, access_token='t'))",
                        "observation": "[]",
                        "prompt_tokens": 250,
                        "completion_tokens": 60,
                        "cached": False,
                        "latency_s": 0.5,
                        "skill_call": False,
                        "yielded": False,
                    }
                ],
            )
            valid_hs_code = (
                "```python\n"
                "def skill_spotify_top_playlist_songs(apis):\n"
                '    """Fetch paginated Spotify playlist songs and yield on ties."""\n'
                "    tok = hs_get_token(apis, 'spotify')\n"
                "    playlists = hs_paginate(apis.spotify.show_playlist_library, access_token=tok)\n"
                "    if not playlists:\n"
                "        return None\n"
                "    if len(playlists) > 1:\n"
                "        return hs_yield(reason='multiple_playlists', candidates=playlists, hint='Pick playlist')\n"
                "    return playlists[0]\n"
                "```"
            )
            hs_compiled = induce_hybridskill(
                [real_ep.to_dict()],
                _StubLLMClient([valid_hs_code]),
                max_skills=2,
                preset="hybridskill",
            )
            self.assertEqual(len(hs_compiled), 1)
            self.assertTrue(hs_compiled[0]["fuzzer_passed"])

            # Verify verify_asi_mock_execution enforces subprocess isolation (`import os` blocked)
            asi_escape = (
                "def skill_asi_escape(apis):\n"
                "    import os\n"
                "    return os.getcwd()\n"
            )
            ok_esc, err_esc = verify_asi_mock_execution(asi_escape, "skill_asi_escape")
            self.assertFalse(ok_esc)
            self.assertIn("ImportError", err_esc)

            # Verify orthogonal single-switch toggles vs legacy `hs_pure_noguard`
            full_cfg = build_method_config("hybridskill", "Most liked Spotify playlist song", preloaded_items=many_skills)
            orth_noguard = build_method_config(
                "hybridskill",
                "Most liked Spotify playlist song",
                preloaded_items=many_skills,
                override_guard=False,
            )
            legacy_noguard = build_method_config(
                "hs_pure_noguard",
                "Most liked Spotify playlist song",
                preloaded_items=many_skills,
            )
            # Single-switch override_guard=False keeps system_prompt & write_stage IDENTICAL to hybridskill
            self.assertEqual(full_cfg["system_prompt_sha256"], orth_noguard["system_prompt_sha256"])
            self.assertNotEqual(full_cfg["prelude_sha256"], orth_noguard["prelude_sha256"])
            self.assertTrue(orth_noguard["method_flags"]["enable_write_stage"])
            self.assertFalse(orth_noguard["method_flags"]["enable_guard"])
            self.assertNotIn("_hs_install_runtime_guards(apis)", orth_noguard["prelude_code"].splitlines()[-20:])
            # External baselines MUST reject override_guard / override_write_stage / override_prompt_mode
            for ext_m in MAIN_TABLE_METHODS:
                if ext_m == "hybridskill":
                    continue
                with self.assertRaises(ValueError):
                    build_method_config(ext_m, "Spotify test", preloaded_items=many_skills, override_guard=True)
                with self.assertRaises(ValueError):
                    build_method_config(ext_m, "Spotify test", preloaded_items=many_skills, override_write_stage=True)
                with self.assertRaises(ValueError):
                    build_method_config(ext_m, "Spotify test", preloaded_items=many_skills, override_prompt_mode="full")

            # Legacy hs_pure_noguard preserves historical multi-flag behavior for reproducibility
            self.assertFalse(legacy_noguard["method_flags"]["enable_guard"])
            self.assertFalse(legacy_noguard["method_flags"]["enable_write_stage"])
            self.assertEqual(legacy_noguard["method_flags"]["prompt_mode"], "no_write_stage")

    def test_v2_clean_auto_activation_controls_support_gating_and_scaling(self) -> None:
        from hybridskill.baselines import (
            HYBRIDSKILL_V2_CLEAN_ADDENDUM,
            SUPPORTED_METHODS,
            resolve_v2_clean_mode,
        )
        from hybridskill.compiler import _induce_app_soft_notes_v2
        from hybridskill.env_runner import TaskEpisodeResult
        from hybridskill.fuzzer import load_appworld_api_schemas
        from scripts.induce_skills import (
            subsample_stratified_train_ids,
            subsample_stratified_train_results,
        )

        # 1. Auto-activation rules & 100% v1 backward compatibility
        self.assertFalse(resolve_v2_clean_mode(os.path.join(str(ROOT_DIR), "artifacts")))
        self.assertFalse(resolve_v2_clean_mode(os.path.join(str(ROOT_DIR), "artifacts_appworld_v3")))
        self.assertTrue(resolve_v2_clean_mode(os.path.join(str(ROOT_DIR), "artifacts_appworld_v2")))
        self.assertTrue(resolve_v2_clean_mode(os.path.join(str(ROOT_DIR), "artifacts"), v2_clean=True))

        tmp_base = Path(tempfile.mkdtemp(prefix="hs_test_manifest_", dir=str(ROOT_DIR / "cache")))
        try:
            plain_dir = tmp_base / "custom_plain_dir"
            plain_dir.mkdir(parents=True, exist_ok=True)
            self.assertFalse(resolve_v2_clean_mode(plain_dir))
            (plain_dir / "manifest.json").write_text(
                json.dumps({"schema_version": "v2_clean", "artifacts": {}}),
                encoding="utf-8",
            )
            self.assertTrue(resolve_v2_clean_mode(plain_dir))
            self.assertFalse(resolve_v2_clean_mode(plain_dir, v2_clean=False))

            sample_items = [
                {
                    "name": "skill_spotify_read",
                    "apps": ["spotify"],
                    "description": "Read Spotify library",
                    "docstring": "Read Spotify library.",
                    "signature": "skill_spotify_read(apis)",
                    "steps": ["Step 1"],
                    "skill_md": "## When to Use\nSpotify\n## Step-by-Step Procedure\n1. Read\n## Pitfall Guards\n- Paginate",
                    "code": "def skill_spotify_read(apis):\n    \"\"\"Apps: spotify\"\"\"\n    return []",
                    "soft_notes": ["Paginate Spotify library endpoints before counting."],
                },
                {
                    "name": "skill_venmo_offdomain",
                    "apps": ["venmo"],
                    "description": "Read Venmo feed",
                    "docstring": "Read Venmo feed.",
                    "signature": "skill_venmo_offdomain(apis)",
                    "steps": ["Step 1"],
                    "skill_md": "## When to Use\nVenmo\n## Step-by-Step Procedure\n1. Read\n## Pitfall Guards\n- Paginate",
                    "code": "def skill_venmo_offdomain(apis):\n    \"\"\"Apps: venmo\"\"\"\n    return []",
                    "soft_notes": ["Paginate Venmo transactions."],
                },
            ]

            # 2. Zero modification of all 5 external baselines across v1 and v2_clean
            for ext_m in ("codeact", "awm", "wikiskill", "trove", "asi"):
                c_v1 = build_method_config(ext_m, "Find my top Spotify song", preloaded_items=sample_items, v2_clean=False)
                c_v2 = build_method_config(ext_m, "Find my top Spotify song", preloaded_items=sample_items, v2_clean=True)
                self.assertEqual(c_v1["system_prompt_sha256"], c_v2["system_prompt_sha256"])
                self.assertEqual(c_v1["prelude_sha256"], c_v2["prelude_sha256"])
                self.assertEqual(c_v1["extra_user_context"], c_v2["extra_user_context"])

            # 3. Domain-routed external baseline controls (`+ C(q_t), K <= 3`) eliminate off-domain clutter
            for base_m, routed_m in (
                ("awm", "awm_routed"),
                ("wikiskill", "wikiskill_routed"),
                ("trove", "trove_routed"),
                ("asi", "asi_routed"),
            ):
                self.assertIn(routed_m, SUPPORTED_METHODS)
                c_base = build_method_config(base_m, "Find my top Spotify song", preloaded_items=sample_items)
                c_rt = build_method_config(routed_m, "Find my top Spotify song", preloaded_items=sample_items)
                self.assertIn("skill_venmo_offdomain", c_base["selected_names"])
                self.assertEqual(c_rt["selected_names"], ["skill_spotify_read"])
                # Unseen OOD app ("amazon" not in sample_items) mounts 0 items under C(q_t)
                c_ood = build_method_config(routed_m, "Cancel my pending Amazon order", preloaded_items=sample_items)
                self.assertEqual(c_ood["selected_names"], [])
                with self.assertRaises(ValueError):
                    build_method_config(routed_m, "Find my top Spotify song", preloaded_items=sample_items, override_guard=True)

            # 4. `hs_primitives_only` mounts v2 clean prelude without G_comp, 0 skills, 0 soft notes
            c_prim = build_method_config("hs_primitives_only", "Find my top Spotify song", preloaded_items=sample_items)
            self.assertEqual(c_prim["selected_names"], [])
            self.assertEqual(c_prim["extra_user_context"], "")
            self.assertFalse(c_prim["method_flags"]["enable_guard"])
            self.assertTrue(c_prim["method_flags"]["v2_clean"])
            self.assertNotIn("hs_find_extremum", c_prim["prelude_code"])
            self.assertNotIn("hs_stage_write", c_prim["prelude_code"])
            self.assertNotIn("_hs_install_runtime_guards(apis)", c_prim["prelude_code"].splitlines()[-5:])

            # 5. `hybridskill` with v2_clean=True uses HYBRIDSKILL_V2_CLEAN_ADDENDUM
            c_hs_v2 = build_method_config("hybridskill", "Find my top Spotify song", artifacts_dir=str(plain_dir), preloaded_items=sample_items)
            self.assertIn(HYBRIDSKILL_V2_CLEAN_ADDENDUM.strip(), c_hs_v2["system_prompt"])
            self.assertTrue(c_hs_v2["method_flags"]["v2_clean"])

            # 6. Support-gated & schema-validated soft notes (`n_pos >= 2, n_total >= 4` vs sparse schema fallback)
            schemas = load_appworld_api_schemas()
            synth_train = []
            # spotify: 4 total, 2 successes (meets n_pos >= 2, n_total >= 4)
            for idx, ok in enumerate([True, True, False, False], start=1):
                synth_train.append({
                    "task_id": f"sp{idx}_1",
                    "success": ok,
                    "num_passed": 3 if ok else 0,
                    "num_tests": 3,
                    "final_answer": "42",
                    "trajectory": [{"turn": 1, "task_instruction": "Count Spotify playlists", "code": "apis.spotify.show_playlist_library(page_index=0)"}],
                })
            # venmo: only 2 total, 1 success (below threshold -> schema fallback when pruned!)
            for idx, ok in enumerate([True, False], start=1):
                synth_train.append({
                    "task_id": f"vm{idx}_1",
                    "success": ok,
                    "num_passed": 2 if ok else 0,
                    "num_tests": 2,
                    "final_answer": "10",
                    "trajectory": [{"turn": 1, "task_instruction": "Check Venmo balance", "code": "apis.venmo.show_account()"}],
                })

            stub_notes_resp = json.dumps([
                "Call apis.spotify.nonexistent_hallucinated_api() before ranking.",
                "Always pass access_token to search_songs on Spotify.",
                "Paginate show_playlist_library across all page_index pages before counting items.",
            ])
            stub_pruned = _StubLLMClient([stub_notes_resp, stub_notes_resp])
            pruned_map = _induce_app_soft_notes_v2(synth_train, schemas, stub_pruned, prune_soft_notes=True)
            # Only spotify (`1` call) hit LLM; venmo used deterministic schema fallback (`0` LLM calls)!
            self.assertEqual(stub_pruned._idx, 1)
            self.assertEqual(
                pruned_map["spotify"],
                ["Paginate show_playlist_library across all page_index pages before counting items."],
            )
            self.assertGreaterEqual(len(pruned_map.get("venmo", [])), 1)

            stub_unpruned = _StubLLMClient([stub_notes_resp, stub_notes_resp])
            unpruned_map = _induce_app_soft_notes_v2(synth_train, schemas, stub_unpruned, prune_soft_notes=False)
            self.assertEqual(stub_unpruned._idx, 2)  # Both spotify and sparse venmo queried LLM
            self.assertEqual(len(unpruned_map["spotify"]), 3)

            # 7. Deterministic nested train-fraction subsampling (`0.25`, `0.50`, `1.0`)
            if importlib.util.find_spec("appworld") is not None:
                full_90 = select_stratified_train_tasks(90)
                self.assertEqual(len(full_90), 90)
            else:
                full_90 = [f"scen{i:02d}_{k}" for i in range(30) for k in range(1, 4)]
            ids_25 = subsample_stratified_train_ids(full_90, 0.25)
            ids_50 = subsample_stratified_train_ids(full_90, 0.50)
            ids_100 = subsample_stratified_train_ids(full_90, 1.0)
            self.assertEqual(len(ids_50), 45)
            self.assertEqual(len(ids_100), 90)
            self.assertTrue(set(ids_25) < set(ids_50) < set(ids_100))
            self.assertEqual(len({t.split("_")[0] for t in ids_25}), len(ids_25))
            self.assertEqual(len({t.split("_")[0] for t in ids_50}), 30)
            sub_recs = subsample_stratified_train_results([{"task_id": t} for t in full_90], 0.50)
            self.assertEqual([r["task_id"] for r in sub_recs], ids_50)

            # 8. TaskEpisodeResult backward-compatible split yield telemetry
            legacy_ep = TaskEpisodeResult.from_dict({
                "task_id": "t_1",
                "method": "hybridskill",
                "success": True,
                "difficulty": 1,
                "num_tests": 2,
                "num_passed": 2,
                "collateral_fail": False,
                "turns_used": 3,
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "llm_calls": 3,
                "cached_calls": 0,
                "skill_calls": 1,
                "yield_count": 1,
                "yield_resolved": 1,
                "silent_misexec_flag": False,
                "wall_s": 0.5,
                "final_answer": "ok",
                "error": "",
                "trajectory": [],
            })
            self.assertEqual(legacy_ep.skill_yield_count, 0)
            self.assertEqual(legacy_ep.guard_intercept_count, 0)
            d_ep = legacy_ep.to_dict()
            self.assertIn("skill_yield_count", d_ep)
            self.assertIn("guard_intercept_count", d_ep)
        finally:
            shutil.rmtree(tmp_base, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
