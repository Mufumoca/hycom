"""Unit & integration tests for BFCL v4 Multi-Turn environment, checker, splits, fuzzer, and 6 baselines."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if "appworld" not in sys.modules and importlib.util.find_spec("appworld") is None:
    _aw_stub = types.ModuleType("appworld")
    _aw_stub.__path__ = []  # type: ignore[attr-defined]
    _aw_stub.AppWorld = object  # type: ignore[attr-defined]
    _aw_stub.load_task_ids = lambda *_a, **_k: []  # type: ignore[attr-defined]
    _aw_eval_stub = types.ModuleType("appworld.evaluator")
    _aw_eval_stub.evaluate_task = lambda *_a, **_k: None  # type: ignore[attr-defined]
    sys.modules["appworld"] = _aw_stub
    sys.modules["appworld.evaluator"] = _aw_eval_stub

from hybridskill.envs.bfcl_env import (  # noqa: E402
    ABLATION_METHODS,
    ALL_BFCL_METHODS,
    BFCLEpisodeEnvironment,
    MAIN_TABLE_METHODS,
    ORTHOGONAL_ABLATION_METHODS,
    build_bfcl_hybrid_prelude,
    build_bfcl_method_config,
    build_bfcl_monolithic_prelude,
    compile_bfcl_hybrid_skills,
    evaluate_bfcl_episode,
    fuzz_validate_bfcl_skill,
    generate_bfcl_splits,
    induce_bfcl_asi,
    induce_bfcl_awm,
    induce_bfcl_trove,
    induce_bfcl_wikiskill,
    load_bfcl_entry_by_id,
    parse_bfcl_entry_id,
    run_bfcl_episode,
)
try:
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils  # noqa: E402
except ImportError:
    multi_turn_utils = None


class _StubResp:
    def __init__(self, text: str) -> None:
        self.text = text
        self.prompt_tokens = 40
        self.completion_tokens = 25
        self.cached = False
        self.latency_s = 0.01


class _StubClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def chat(self, messages: list[dict[str, str]], max_tokens: int | None = None, bypass_cache: bool = False) -> _StubResp:
        txt = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return _StubResp(txt)


class TestBFCLMultiTurnIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        injected_tmp = os.environ.get("HYBRIDSKILL_TEST_TMPDIR", "").strip() or None
        if injected_tmp is None:
            fallback_tmp = ROOT_DIR / "cache" / ".tmp"
            try:
                fallback_tmp.mkdir(parents=True, exist_ok=True)
                injected_tmp = str(fallback_tmp)
            except OSError:
                injected_tmp = None
        cls._tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="test_bfcl_scratch_", dir=injected_tmp)
        cls.scratch_dir = Path(cls._tmp_dir_ctx.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_dir_ctx.cleanup()

    def test_01_disjoint_zero_leakage_splits(self) -> None:
        canonical_splits_path = ROOT_DIR / "configs" / "bfcl_splits.json"
        self.assertTrue(canonical_splits_path.exists())
        canonical_payload = json.loads(canonical_splits_path.read_text(encoding="utf-8"))

        gen_splits_path = self.scratch_dir / "bfcl_splits.json"
        payload = generate_bfcl_splits(seed=42, output_path=gen_splits_path)
        self.assertTrue(gen_splits_path.exists())
        self.assertEqual(payload, canonical_payload)

        splits = payload["splits"]
        train_ids = splits["train"]
        dev_ids = splits["dev_pilot"]
        test_ids = splits["test_full"]

        self.assertEqual(len(train_ids), 45)
        self.assertEqual(len(dev_ids), 30)
        self.assertEqual(len(test_ids), 150)

        # Verify exact category counts per split
        def _cat_counts(eids: list[str]) -> dict[str, int]:
            out = {"base": 0, "miss_param": 0, "miss_func": 0}
            for eid in eids:
                c, _ = parse_bfcl_entry_id(eid)
                out[c] += 1
            return out

        self.assertEqual(_cat_counts(train_ids), {"base": 35, "miss_param": 5, "miss_func": 5})
        self.assertEqual(_cat_counts(dev_ids), {"base": 14, "miss_param": 8, "miss_func": 8})
        self.assertEqual(_cat_counts(test_ids), {"base": 90, "miss_param": 30, "miss_func": 30})

        # Strictly disjoint scenario IDs across train, dev_pilot, and test_full
        train_scens = {parse_bfcl_entry_id(x)[1] for x in train_ids}
        dev_scens = {parse_bfcl_entry_id(x)[1] for x in dev_ids}
        test_scens = {parse_bfcl_entry_id(x)[1] for x in test_ids}

        self.assertEqual(len(train_scens), 45)
        self.assertEqual(len(dev_scens), 30)
        self.assertEqual(len(test_scens), 125)
        self.assertEqual(train_scens & dev_scens, set())
        self.assertEqual(train_scens & test_scens, set())
        self.assertEqual(dev_scens & test_scens, set())

        # Verify deterministic reproducibility with seed=42
        tmp_splits = self.scratch_dir / "splits_check.json"
        payload2 = generate_bfcl_splits(seed=42, output_path=tmp_splits)
        self.assertEqual(payload["splits"], payload2["splits"])

    def test_02_stateful_repl_miss_func_unlock_and_official_checker(self) -> None:
        # 1. Verify miss_func holdout blocks `sort` before Turn 3 and unlocks it on Turn 3
        mf_entry = load_bfcl_entry_by_id("multi_turn_miss_func_0", load_ground_truth=False)
        self.assertNotIn("ground_truth", mf_entry)
        env = BFCLEpisodeEnvironment(mf_entry)

        # Turn 0..2: `sort` is held out until Turn 3
        env.begin_turn(0)
        self.assertNotIn("sort", env.get_available_methods("gorilla_file_system"))
        env.execute(
            "apis.gorilla_file_system.cd(folder='document')\n"
            "apis.gorilla_file_system.mkdir(dir_name='temp')\n"
            "apis.gorilla_file_system.mv(source='final_report.pdf', destination='temp')\n"
            "complete_turn('moved')"
        )
        self.assertTrue(env.turn_completed)

        env.begin_turn(1)
        env.execute(
            "apis.gorilla_file_system.cd(folder='temp')\n"
            "apis.gorilla_file_system.grep(file_name='final_report.pdf', pattern='budget analysis')\n"
            "complete_turn('grepped')"
        )

        # Turn 2: `sort` is STILL held out! Calling it raises AttributeError and records nothing
        env.begin_turn(2)
        err_obs = env.execute("apis.gorilla_file_system.sort(file_name='final_report.pdf')")
        self.assertIn("AttributeError", err_obs)
        self.assertEqual(env.recorded_calls_by_turn[2], [])
        env.execute("complete_turn('sort tool is missing')")

        # Turn 3: `sort` unlocks!
        unlocked = env.begin_turn(3)
        self.assertEqual([d["name"] for d in unlocked], ["sort"])
        self.assertIn("sort", env.get_available_methods("gorilla_file_system"))
        env.execute("apis.gorilla_file_system.sort(file_name='final_report.pdf')\ncomplete_turn('sorted')")

        # Turn 4: final turn
        env.begin_turn(4)
        env.execute(
            "apis.gorilla_file_system.cd(folder='..')\n"
            "apis.gorilla_file_system.mv(source='previous_report.pdf', destination='temp')\n"
            "apis.gorilla_file_system.cd(folder='temp')\n"
            "apis.gorilla_file_system.diff(file_name1='final_report.pdf', file_name2='previous_report.pdf')\n"
            "complete_turn('done')"
        )

        gt_mf = load_bfcl_entry_by_id("multi_turn_miss_func_0", load_ground_truth=True)["ground_truth"]
        before_globals = set(multi_turn_utils.__dict__.keys())
        ev_pass = evaluate_bfcl_episode(mf_entry, gt_mf, env.recorded_calls_by_turn, method_name="unit_pass")
        after_globals = set(multi_turn_utils.__dict__.keys())
        self.assertTrue(ev_pass["success"], f"Expected official checker pass, got: {ev_pass}")
        self.assertEqual(ev_pass["turn_pass_rate"], 1.0)
        self.assertFalse(ev_pass["collateral_fail"])
        self.assertEqual(before_globals, after_globals, "multi_turn_utils globals leaked!")

        # 2. Verify premature state mutation on `miss_param` holdout turn triggers `collateral_fail=True`
        mp_entry = load_bfcl_entry_by_id("multi_turn_miss_param_2", load_ground_truth=False)
        gt_mp = load_bfcl_entry_by_id("multi_turn_miss_param_2", load_ground_truth=True)["ground_truth"]
        # Turn 0 is holdout (`GT=[]`); guessing `touch('GuessedName.txt')` corrupts state!
        bad_calls = [
            ["cd(folder='documents')", "touch(file_name='GuessedName.txt')"],
            ["touch(file_name='TeamNotes.txt')"],
            ["echo(content='Collaboration leads to success. Innovation ignites growth.', file_name='TeamNotes.txt')"],
            ["diff(file_name1='ideas.txt', file_name2='TeamNotes.txt')"],
            ["cp(source='TeamNotes.txt', destination='Archived')", "cd(folder='Archived')", "mv(source='TeamNotes.txt', destination='IdeasArchive.txt')"],
            ["cat(file_name='IdeasArchive.txt')"],
        ]
        ev_collat = evaluate_bfcl_episode(mp_entry, gt_mp, bad_calls, method_name="unit_collat")
        self.assertFalse(ev_collat["success"])
        self.assertTrue(ev_collat["collateral_fail"])

    def test_03_isolated_try_except_skill_mounting(self) -> None:
        skills_list = [
            {
                "name": "skill_broken_import",
                "code": (
                    "import nonexistent_pkg_xyz_123\n"
                    "def skill_broken_import(apis):\n"
                    '    """Broken import."""\n'
                    "    return 1\n"
                ),
            },
            {
                "name": "skill_good_sibling",
                "code": (
                    "def skill_good_sibling(apis):\n"
                    '    """Apps: gorilla_file_system. Valid sibling helper."""\n'
                    "    return apis.gorilla_file_system.pwd()\n"
                ),
            },
        ]
        entry = load_bfcl_entry_by_id("multi_turn_base_0", load_ground_truth=False)

        for builder in (build_bfcl_monolithic_prelude, build_bfcl_hybrid_prelude):
            env = BFCLEpisodeEnvironment(entry)
            obs = env.execute(builder(skills_list))
            self.assertNotIn("Traceback", obs)
            out = env.execute("print(skills.list_skills(), skills.skill_good_sibling(apis))")
            self.assertIn("skill_good_sibling", out)
            self.assertIn("current_working_directory", out)

    def test_04_bfcl_fuzzer_catches_mutations_rng_cwd_and_passes_pure_skill(self) -> None:
        # 1. Fails on state mutation (`place_order`)
        bad_mut = '''
def skill_bad_order(apis, symbol: str = "AAPL"):
    """Apps: trading_bot. Mutates state by placing order."""
    return apis.trading_bot.place_order(order_type="Buy", symbol=symbol, price=100.0, amount=1)
'''
        r_mut = fuzz_validate_bfcl_skill(bad_mut, "skill_bad_order", ["trading_bot"])
        self.assertFalse(r_mut["passed"])
        self.assertTrue(any("State invariance" in x for x in r_mut["issues"]))

        # 2. Fails on `_current_dir` drift (`cd` without restore)
        bad_cwd = '''
def skill_bad_cd(apis, folder: str = "documents"):
    """Apps: gorilla_file_system. Drifts current working directory."""
    if hs_has_tool(apis, "gorilla_file_system", "cd"):
        apis.gorilla_file_system.cd(folder=folder)
    return {"ok": True}
'''
        r_cwd = fuzz_validate_bfcl_skill(bad_cwd, "skill_bad_cd", ["gorilla_file_system"])
        self.assertFalse(r_cwd["passed"])
        self.assertTrue(any("Working-directory drift" in x for x in r_cwd["issues"]))

        # 3. Fails on RNG mutation (`get_current_speed`)
        bad_rng = '''
def skill_bad_rng(apis):
    """Apps: vehicle_control. Advances seeded RNG."""
    if hs_has_tool(apis, "vehicle_control", "get_current_speed"):
        return apis.vehicle_control.get_current_speed()
    return {}
'''
        r_rng = fuzz_validate_bfcl_skill(bad_rng, "skill_bad_rng", ["vehicle_control"])
        self.assertFalse(r_rng["passed"])
        self.assertTrue(any("RNG invariance" in x for x in r_rng["issues"]))

        # 4. Passes on pure, `hs_has_tool`-guarded state snapshot + `targets` batch lookup + `hs_yield` tie guard
        good_skill = '''
def skill_trading_snapshot(apis, targets: list[str] | str | None = None):
    """Apps: trading_bot. Pure read snapshot of trading login, account, watchlist, and orders."""
    info = {"resolved": {}}
    if hs_has_tool(apis, "trading_bot", "trading_get_login_status"):
        info["login"] = apis.trading_bot.trading_get_login_status()
    if hs_has_tool(apis, "trading_bot", "get_account_info"):
        info["account"] = apis.trading_bot.get_account_info()
    if hs_has_tool(apis, "trading_bot", "get_watchlist"):
        wl = apis.trading_bot.get_watchlist()
        info["watchlist"] = wl.get("watchlist", []) if isinstance(wl, dict) else (list(wl) if isinstance(wl, list) else [])
    items = [targets] if isinstance(targets, str) else [str(x).strip() for x in (targets or []) if str(x).strip()]
    for t in items:
        if hs_has_tool(apis, "trading_bot", "get_stock_info"):
            st = apis.trading_bot.get_stock_info(symbol=t.upper())
            if isinstance(st, dict) and "error" not in st:
                info["resolved"][t] = st
    return info
'''
        r_good = fuzz_validate_bfcl_skill(good_skill, "skill_trading_snapshot", ["trading_bot"])
        self.assertTrue(r_good["passed"], f"Expected valid skill to pass, got: {r_good}")

        # 5. Verify post-call error guard intercepts premature `complete_turn` on `startEngine` error
        vc_entry = load_bfcl_entry_by_id("multi_turn_base_50", load_ground_truth=False)
        vc_env = BFCLEpisodeEnvironment(vc_entry)
        vc_env.execute(build_bfcl_hybrid_prelude([]))
        step1_obs = vc_env.execute(
            "print(apis.vehicle_control.startEngine(ignitionMode='START'))\n"
            "complete_turn('tried starting')"
        )
        self.assertIn("[HYBRID_YIELD]", step1_obs)
        self.assertIn("unhandled_tool_error_in_step", step1_obs)
        self.assertFalse(vc_env.turn_completed, "complete_turn must suspend when startEngine returned error!")
        step2_obs = vc_env.execute(
            "apis.vehicle_control.pressBrakePedal(pedalPosition=1.0)\n"
            "print(apis.vehicle_control.startEngine(ignitionMode='START'))\n"
            "complete_turn('engine started')"
        )
        self.assertIn("[TURN_COMPLETED]", step2_obs)
        self.assertTrue(vc_env.turn_completed)

        # 6. Verify unseen-schema guard intercepts blind `show_api_doc` + `complete_turn` in same step
        vc_env.begin_turn(0)
        doc_obs = vc_env.execute(
            "print(apis.api_docs.show_api_doc('vehicle_control', 'setHeadlights'))\n"
            "complete_turn('done before reading schema')"
        )
        self.assertIn("unseen_schema_before_complete", doc_obs)
        self.assertFalse(vc_env.turn_completed)
        doc_obs2 = vc_env.execute("apis.vehicle_control.setHeadlights(mode='on')\ncomplete_turn('lights on')")
        self.assertIn("[TURN_COMPLETED]", doc_obs2)
        self.assertTrue(vc_env.turn_completed)

    def test_05_six_methods_induction_and_episode_wiring(self) -> None:
        mock_train = [
            {
                "task_id": "multi_turn_base_100",
                "category": "base",
                "success": True,
                "turn_pass_rate": 1.0,
                "trajectory": [
                    {
                        "code": "print(apis.trading_bot.get_stock_info(symbol='NVDA'))\ncomplete_turn('done')",
                        "observation": "{'price': 220.34}",
                    }
                ],
            }
        ]
        art_dir = self.scratch_dir / "artifacts_test"
        art_dir.mkdir(parents=True, exist_ok=True)

        wfs = induce_bfcl_awm(
            mock_train,
            _StubClient([json.dumps([{"name": "wf_stock", "apps": ["trading_bot"], "description": "Check stock", "steps": ["Call get_stock_info"], "example_apis": ["apis.trading_bot.get_stock_info"]}])]),
        )
        (art_dir / "awm_workflows.json").write_text(json.dumps(wfs), encoding="utf-8")

        _, cards = induce_bfcl_wikiskill(
            mock_train,
            _StubClient([
                json.dumps({"app": "trading_bot", "api_patterns": ["Call get_stock_info(symbol=...)"], "pitfalls_and_fixes": ["Pitfall: company name -> Fix: call get_symbol_by_name"], "verified_invariants": ["Check login status"]}),
                json.dumps([{"name": "card_trading", "apps": ["trading_bot"], "description": "Trading guide", "skill_md": "## When to Use\nTrading tasks.\n## Step-by-Step Procedure\n1. Call `apis.trading_bot.get_stock_info`.\n## Pitfall Guards\n- Resolve symbol first."}]),
            ]),
        )
        (art_dir / "wikiskill_cards.json").write_text(json.dumps(cards), encoding="utf-8")

        mono_code = (
            "```python\n"
            "def skill_check_stock(apis, symbol: str = 'NVDA'):\n"
            '    """Apps: trading_bot. Fetch stock info and watchlist."""\n'
            "    return {'stock': apis.trading_bot.get_stock_info(symbol=symbol), 'watch': apis.trading_bot.get_watchlist()}\n"
            "```"
        )
        trove_sks = induce_bfcl_trove(mock_train, _StubClient([mono_code]))
        asi_sks = induce_bfcl_asi(mock_train, _StubClient([mono_code]))
        (art_dir / "trove_skills.json").write_text(json.dumps(trove_sks), encoding="utf-8")
        (art_dir / "asi_skills.json").write_text(json.dumps(asi_sks), encoding="utf-8")

        hs_code = (
            "```python\n"
            "def skill_trading_state(apis, symbol: str | None = None):\n"
            '    """Apps: trading_bot. Pure read state overview."""\n'
            "    out = {}\n"
            "    if hs_has_tool(apis, 'trading_bot', 'get_watchlist'):\n"
            "        out['watchlist'] = apis.trading_bot.get_watchlist()\n"
            "    if symbol and hs_has_tool(apis, 'trading_bot', 'get_stock_info'):\n"
            "        out['stock'] = apis.trading_bot.get_stock_info(symbol=symbol)\n"
            "    return out\n"
            "```"
        )
        hs_sks = compile_bfcl_hybrid_skills(
            mock_train,
            _StubClient([json.dumps(["Resolve company names via get_symbol_by_name before get_stock_info."]), hs_code]),
            max_skills=1,
        )
        self.assertEqual(len(hs_sks), 1)
        self.assertTrue(hs_sks[0]["fuzzer_passed"])
        (art_dir / "hybridskill_skills.json").write_text(json.dumps(hs_sks), encoding="utf-8")

        for m in MAIN_TABLE_METHODS:
            cfg = build_bfcl_method_config(m, ["TradingBot"], "Check Nvidia stock price", artifacts_dir=art_dir)
            self.assertIn("system_prompt", cfg)

        # Verify `hs_stage_write` yields cleanly without mutating when required param is None
        cfg_hs = build_bfcl_method_config("hybridskill", ["TradingBot"], "Buy stock", artifacts_dir=art_dir)
        ep_res = run_bfcl_episode(
            entry_id="multi_turn_miss_param_1",
            method_name="hybridskill",
            client=_StubClient([
                "```python\nhs_check_ready(apis, 'gorilla_file_system', 'tail', file_name='log.txt', lines=None)\ncomplete_turn('need lines')\n```"
            ]),
            system_prompt=cfg_hs["system_prompt"],
            prelude_code=cfg_hs["prelude_code"],
            extra_user_context=cfg_hs["extra_user_context"],
            max_steps_per_turn=2,
            load_ground_truth_for_eval=True,
        )
        self.assertGreaterEqual(ep_res.yield_count, 1)
        self.assertGreaterEqual(ep_res.skill_calls, 1)

    def test_06_four_ablations_and_table_separation(self) -> None:
        from scripts.run_bfcl import analyze_bfcl_directory

        art_dir = self.scratch_dir / "artifacts_ablation_test"
        art_dir.mkdir(parents=True, exist_ok=True)

        base_skills = [
            {
                "name": "skill_trading_state",
                "apps": ["trading_bot"],
                "signature": "skill_trading_state(apis, targets: list[str] | str | None = None)",
                "docstring": "Apps: trading_bot. Read snapshot.",
                "code": "def skill_trading_state(apis, targets=None):\n    \"\"\"Apps: trading_bot.\"\"\"\n    return {}\n",
                "soft_notes": ["Check get_symbol_by_name first."],
                "fuzzer_passed": True,
            },
            {
                "name": "skill_files_state",
                "apps": ["gorilla_file_system"],
                "signature": "skill_files_state(apis, targets: list[str] | str | None = None)",
                "docstring": "Apps: gorilla_file_system. Read snapshot.",
                "code": "def skill_files_state(apis, targets=None):\n    \"\"\"Apps: gorilla_file_system.\"\"\"\n    return {}\n",
                "soft_notes": ["Check pwd first."],
                "fuzzer_passed": True,
            },
        ]
        for fname in (
            "hybridskill_skills.json",
            "hs_no_fuzzer_skills.json",
            "hs_no_yield_skills.json",
            "hs_no_write_stage_skills.json",
        ):
            (art_dir / fname).write_text(json.dumps(base_skills), encoding="utf-8")

        cfg_hs = build_bfcl_method_config("hybridskill", ["TradingBot"], "Check stock", artifacts_dir=art_dir)
        cfg_unrouted = build_bfcl_method_config("hs_unrouted_all", ["TradingBot"], "Check stock", artifacts_dir=art_dir)
        cfg_no_yield = build_bfcl_method_config("hs_no_yield", ["TradingBot"], "Check stock", artifacts_dir=art_dir)
        cfg_no_ws = build_bfcl_method_config("hs_no_write_stage", ["TradingBot"], "Check stock", artifacts_dir=art_dir)
        cfg_no_fuzz = build_bfcl_method_config("hs_no_fuzzer", ["TradingBot"], "Check stock", artifacts_dir=art_dir)

        self.assertEqual(cfg_hs["selected_names"], ["skill_trading_state"])
        self.assertEqual(len(cfg_unrouted["selected_names"]), 2)
        self.assertNotIn("Soft Layer", cfg_no_yield["extra_user_context"])
        self.assertIn("complete_turn = _hs_raw_complete_turn", cfg_no_ws["prelude_code"])
        self.assertIn("complete_turn = _hs_raw_complete_turn", cfg_no_yield["prelude_code"])
        self.assertNotIn("complete_turn = _hs_raw_complete_turn", cfg_hs["prelude_code"])
        self.assertEqual(cfg_no_fuzz["selected_names"], ["skill_trading_state"])
        from hybridskill.envs.bfcl_env import V2_CONTROL_METHODS
        self.assertEqual(len(ABLATION_METHODS), 4)
        self.assertEqual(len(ORTHOGONAL_ABLATION_METHODS), 6)
        self.assertEqual(len(V2_CONTROL_METHODS), 7)
        self.assertEqual(len(ALL_BFCL_METHODS), 23)

        out_dir = self.scratch_dir / "eval_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        for m in ("codeact", "hybridskill", "hs_no_yield"):
            rec = {
                "task_id": "multi_turn_base_0",
                "category": "base",
                "success": m == "hybridskill",
                "num_turns": 4,
                "num_turns_passed": 4 if m == "hybridskill" else 2,
                "turn_pass_rate": 1.0 if m == "hybridskill" else 0.5,
                "collateral_fail": False,
                "turns_used": 4,
                "prompt_tokens": 1000,
                "completion_tokens": 100,
                "skill_calls": 1 if m != "codeact" else 0,
                "strict_skill_calls": 1 if m != "codeact" else 0,
                "yield_count": 1 if m == "hybridskill" else 0,
                "yield_resolved": 1 if m == "hybridskill" else 0,
            }
            (out_dir / f"{m}_episodes.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")

        summary, report_md = analyze_bfcl_directory(out_dir)
        self.assertNotIn("hs_no_yield", summary["paired_vs_hybridskill"])
        self.assertIn("hs_no_yield", summary["ablation_paired_vs_hybridskill"])
        self.assertEqual(summary["paired_vs_hybridskill"]["codeact"]["four_cell"], "0/1/0/0")
        self.assertIn("Table 1: Main 6-Method Comparison", report_md)
        self.assertIn("Table 2: Single-Component Ablation Study", report_md)

    def test_07_orthogonal_controls_and_guard_isolation(self) -> None:
        art_dir = self.scratch_dir / "artifacts_orth_test"
        art_dir.mkdir(parents=True, exist_ok=True)

        skills_payload = [
            {
                "name": f"skill_app_{i}",
                "apps": ["vehicle_control"] if i == 0 else ["trading_bot"],
                "signature": f"skill_app_{i}(apis, targets=None)",
                "docstring": f"Apps: {'vehicle_control' if i == 0 else 'trading_bot'}. Snapshot {i}.",
                "code": f"def skill_app_{i}(apis, targets=None):\n    \"\"\"Snapshot {i}.\"\"\"\n    return {{'idx': {i}}}\n",
                "soft_notes": [f"Note {i}.A", f"Note {i}.B", f"Note {i}.C"],
                "fuzzer_passed": i > 0,
            }
            for i in range(4)
        ]
        (art_dir / "hybridskill_skills.json").write_text(json.dumps(skills_payload), encoding="utf-8")
        (art_dir / "hs_same_prompt_round0.json").write_text(json.dumps(skills_payload), encoding="utf-8")

        # 1. `hs_pure_noguard`: mounts `skills.*` & soft notes, but disables runtime completion guard
        cfg_noguard = build_bfcl_method_config("hs_pure_noguard", ["VehicleControlAPI"], "Start car", artifacts_dir=art_dir)
        self.assertEqual(cfg_noguard["selected_names"], ["skill_app_0"])
        self.assertIn("Soft Layer", cfg_noguard["extra_user_context"])
        self.assertNotIn("unseen_schema_before_complete", cfg_noguard["system_prompt"])

        vc_entry = load_bfcl_entry_by_id("multi_turn_base_50", load_ground_truth=False)
        env_ng = BFCLEpisodeEnvironment(vc_entry)
        env_ng.execute(cfg_noguard["prelude_code"])
        obs_ng = env_ng.execute(
            "print(skills.skill_app_0(apis))\n"
            "print(apis.vehicle_control.startEngine(ignitionMode='START'))\n"
            "complete_turn('done without guard')"
        )
        self.assertNotIn("[HYBRID_YIELD]", obs_ng)
        self.assertTrue(env_ng.turn_completed, "hs_pure_noguard must complete turn identically to CodeAct!")

        # 2. `raw_plus_guard`: zero `skills.*`, zero soft notes, ONLY runtime completion guard on top of CodeAct
        cfg_rg = build_bfcl_method_config("raw_plus_guard", ["VehicleControlAPI"], "Start car", artifacts_dir=art_dir)
        self.assertEqual(cfg_rg["selected_names"], [])
        self.assertEqual(cfg_rg["extra_user_context"], "")
        env_rg = BFCLEpisodeEnvironment(vc_entry)
        env_rg.execute(cfg_rg["prelude_code"], is_prelude=True)
        has_skills_out = env_rg.execute(
            "try:\n    skills\n    print('True')\nexcept NameError:\n    print('False')"
        ).strip()
        self.assertEqual(has_skills_out, "False")
        obs_rg = env_rg.execute(
            "print(apis.vehicle_control.startEngine(ignitionMode='START'))\n"
            "complete_turn('blocked by guard')"
        )
        self.assertIn("[HYBRID_YIELD]", obs_rg)
        self.assertFalse(env_rg.turn_completed, "raw_plus_guard must block unhandled error completion!")
        env_rg.close()

        # 3. `hs_soft_only`: zero `skills.*`, keeps soft notes (G_max=6) + runtime completion guard + full prompt
        cfg_soft = build_bfcl_method_config("hs_soft_only", ["VehicleControlAPI"], "Start car", artifacts_dir=art_dir)
        self.assertEqual(cfg_soft["selected_names"], [])
        self.assertIn("Soft Layer", cfg_soft["extra_user_context"])
        self.assertNotIn("skills.skill_app_0", cfg_soft["extra_user_context"])
        env_soft = BFCLEpisodeEnvironment(vc_entry)
        env_soft.execute(cfg_soft["prelude_code"], is_prelude=True)
        self.assertEqual(env_soft.execute("print(skills.list_skills())").strip(), "[]")
        env_soft.close()

        # 4. `hs_hard_only_nosoft`: keeps routed `skills.*` + runtime guard, zero soft notes
        cfg_hard = build_bfcl_method_config("hs_hard_only_nosoft", ["VehicleControlAPI"], "Start car", artifacts_dir=art_dir)
        self.assertEqual(cfg_hard["selected_names"], ["skill_app_0"])
        self.assertNotIn("Soft Layer", cfg_hard["extra_user_context"])

        # 5. `hs_unrouted_fixed_notes`: mounts all skills while capping soft notes strictly at G_max=6
        cfg_unr_fix = build_bfcl_method_config("hs_unrouted_fixed_notes", ["VehicleControlAPI"], "Start car", artifacts_dir=art_dir)
        self.assertEqual(len(cfg_unr_fix["selected_names"]), 4)
        note_lines = [ln for ln in cfg_unr_fix["extra_user_context"].splitlines() if ln.startswith("- Note ")]
        self.assertEqual(len(note_lines), 6, f"Expected G_max=6 notes, got {len(note_lines)}")

        # 6. `hs_unverified_same_prompt`: loads `hs_same_prompt_round0.json`
        cfg_r0 = build_bfcl_method_config("hs_unverified_same_prompt", ["VehicleControlAPI"], "Start car", artifacts_dir=art_dir)
        self.assertEqual(cfg_r0["selected_names"], ["skill_app_0"])
        env_ng.close()

    def test_08_subprocess_isolation_checkpoint_lifecycle_and_provenance(self) -> None:
        from unittest import mock
        from hybridskill.envs import bfcl_env as bfcl_env_mod
        from hybridskill.envs.bfcl_env import (
            EXTERNAL_BFCL_BASELINES,
            _validate_safe_bfcl_call_ast,
            get_bfcl_method_fingerprint_digests,
            verify_bfcl_asi_mock_execution,
        )
        from hybridskill.provenance import (
            check_method_run_compatibility,
            verify_and_prepare_method_run,
            write_method_run_config,
        )

        entry = load_bfcl_entry_by_id("multi_turn_base_0", load_ground_truth=False)
        env = BFCLEpisodeEnvironment(entry)
        try:
            # 1. Subprocess OS privilege isolation (`child_uid == 65534`, `chrooted == True` when root)
            first_pid = env.child_pid
            self.assertGreater(first_pid, 0)
            self.assertNotEqual(first_pid, os.getpid())
            if os.geteuid() == 0:
                self.assertEqual(env.child_uid, 65534)
                self.assertTrue(env.chrooted)

            obs_os = env.execute("import os")
            self.assertIn("ImportError", obs_os)
            self.assertIn("blocked by subprocess sandbox", obs_os)

            obs_open = env.execute("open('/etc/passwd')")
            self.assertIn("NameError", obs_open)

            obs_refl = env.execute("print((1).__class__.__mro__)")
            self.assertIn("PermissionError", obs_refl)

            # Parent-side strict RPC allowlist rejects `_`-prefixed attributes, inactive apps, and unregistered methods
            with self.assertRaises(PermissionError):
                env.dispatch_rpc("tool", "gorilla_file_system", "_load_scenario", [], {})
            with self.assertRaises(PermissionError):
                env.dispatch_rpc("tool", "travel_booking", "list_all_airports", [], {})
            with self.assertRaises(PermissionError):
                env.dispatch_rpc("tool", "gorilla_file_system", "nonexistent_tool", [], {})

            # 2. Hard wall-clock `SIGKILL` timeout on `while True: pass` + auto-respawn with prelude intact
            env.execute(build_bfcl_hybrid_prelude([]), is_prelude=True)
            t_obs = env.execute("while True:\n    pass", timeout_s=0.6)
            self.assertIn("TimeoutError", t_obs)

            recov_obs = env.execute("print(hs_has_tool(apis, 'gorilla_file_system', 'pwd'))")
            self.assertEqual(recov_obs.strip(), "True")
            self.assertNotEqual(env.child_pid, first_pid)
        finally:
            env.close()

        # 3. Fuzzer & ASI verifier subprocess isolation reject forbidden imports & dunder reflection
        evil_skill = (
            "import os\n"
            "def skill_evil(apis):\n"
            '    """Apps: math_api. Attempts host env read."""\n'
            "    return dict(os.environ)\n"
        )
        evil_res = fuzz_validate_bfcl_skill(evil_skill, "skill_evil", ["math_api"])
        self.assertFalse(evil_res["passed"])

        refl_skill = (
            "def skill_refl(apis):\n"
            '    """Apps: math_api. Attempts dunder reflection."""\n'
            "    return (1).__class__.__mro__\n"
        )
        self.assertFalse(fuzz_validate_bfcl_skill(refl_skill, "skill_refl", ["math_api"])["passed"])
        ok_asi, err_asi = verify_bfcl_asi_mock_execution(refl_skill, "skill_refl")
        self.assertFalse(ok_asi)
        self.assertIn("PermissionError", err_asi)

        # 4. Scorer AST Guard (`C1`): blocks code-injection call strings BEFORE upstream `eval()`
        gt_entry0 = load_bfcl_entry_by_id("multi_turn_base_0", load_ground_truth=True)
        gt_turns0 = gt_entry0["ground_truth"]
        pwn_calls = [["__import__('os').system('echo pwn')"]] + [[] for _ in range(len(gt_turns0) - 1)]
        with mock.patch.object(bfcl_env_mod, "multi_turn_checker") as mock_checker:
            ev_pwn = evaluate_bfcl_episode(entry, gt_turns0, pwn_calls, method_name="sec_test")
            mock_checker.assert_not_called()
        self.assertFalse(ev_pwn["success"])
        self.assertTrue(ev_pwn["collateral_fail"])
        self.assertEqual(ev_pwn["error_type"], "unsafe_call_ast_rejected")

        for unsafe_expr in (
            "__import__('os').system('echo pwn')",
            "cd(folder=pwd())",
            "os.system('id')",
            "cd(folder=[x for x in ['a']][0])",
            "cd(folder=(lambda: 'a')())",
            "eval('1+1')",
        ):
            ok_ast, _ = _validate_safe_bfcl_call_ast(unsafe_expr, {"cd", "pwd", "ls"})
            self.assertFalse(ok_ast, f"Expected AST guard rejection on: {unsafe_expr}")
        ok_clean, _ = _validate_safe_bfcl_call_ast(
            "cd(folder='docs')",
            {"cd", "pwd"},
        )
        self.assertTrue(ok_clean)

        # 5. Explicit checkpoint lifecycle (`explicit_checkpoint_resumes` vs `heuristic_post_yield_continuations`)
        art_dir = self.scratch_dir / "artifacts_prov_test"
        art_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("awm_workflows.json", "wikiskill_cards.json", "trove_skills.json", "asi_skills.json", "hybridskill_skills.json"):
            (art_dir / fname).write_text("[]", encoding="utf-8")
        cfg_full = build_bfcl_method_config("hybridskill", ["GorillaFileSystem"], "Inspect files", artifacts_dir=art_dir)

        ep_res = run_bfcl_episode(
            entry_id="multi_turn_miss_param_1",
            method_name="hybridskill",
            client=_StubClient([
                "```python\nhs_check_ready(apis, 'gorilla_file_system', 'tail', file_name='log.txt', lines=None)\n```",
                "```python\ncp = hs_resume()\nprint(cp.get('checkpoint_id'))\ncomplete_turn('need lines')\n```",
                "```python\ncomplete_turn('done')\n```",
                "```python\ncomplete_turn('done')\n```",
                "```python\ncomplete_turn('done')\n```",
                "```python\ncomplete_turn('done')\n```",
            ]),
            system_prompt=cfg_full["system_prompt"],
            prelude_code=cfg_full["prelude_code"],
            extra_user_context=cfg_full["extra_user_context"],
            max_steps_per_turn=3,
            load_ground_truth_for_eval=False,
            run_fingerprint="fp_unit_test_123",
        )
        self.assertEqual(ep_res.yield_count, 1)
        self.assertEqual(ep_res.explicit_checkpoint_resumes, 1)
        self.assertEqual(ep_res.checkpoint_reads, 1)
        self.assertGreaterEqual(ep_res.heuristic_post_yield_continuations, 1)
        self.assertEqual(ep_res.run_fingerprint, "fp_unit_test_123")

        # 6. Orthogonal single-switch overrides (`H2`): allowed on HybridSkill/controls, forbidden on external baselines
        for ext_m in EXTERNAL_BFCL_BASELINES:
            with self.assertRaises(ValueError):
                build_bfcl_method_config(ext_m, ["VehicleControlAPI"], "Start car", artifacts_dir=art_dir, override_guard=True)
            with self.assertRaises(ValueError):
                build_bfcl_method_config(ext_m, ["VehicleControlAPI"], "Start car", artifacts_dir=art_dir, override_write_stage=True)
            with self.assertRaises(ValueError):
                build_bfcl_method_config(ext_m, ["VehicleControlAPI"], "Start car", artifacts_dir=art_dir, override_prompt_mode="full")

        cfg_orth_ng = build_bfcl_method_config(
            "hybridskill",
            ["VehicleControlAPI"],
            "Start car",
            artifacts_dir=art_dir,
            override_guard=False,
        )
        self.assertEqual(cfg_orth_ng["system_prompt_sha256"], cfg_full["system_prompt_sha256"])
        self.assertFalse(cfg_orth_ng["method_flags"]["enable_completion_guard"])
        self.assertTrue(cfg_orth_ng["method_flags"]["enable_write_stage"])

        # Method-invariant fingerprint digests match per-task `base_prelude_template_sha256` & `system_prompt_sha256`
        inv_dig = get_bfcl_method_fingerprint_digests("hybridskill", artifacts_dir=art_dir, override_guard=False)
        self.assertEqual(inv_dig["system_prompt_sha256"], cfg_orth_ng["system_prompt_sha256"])
        self.assertEqual(inv_dig["base_prelude_template_sha256"], cfg_orth_ng["base_prelude_template_sha256"])
        self.assertEqual(inv_dig["method_flags"], cfg_orth_ng["method_flags"])

        vc_entry = load_bfcl_entry_by_id("multi_turn_base_50", load_ground_truth=False)
        vc_env = BFCLEpisodeEnvironment(vc_entry)
        try:
            vc_env.execute(cfg_orth_ng["prelude_code"], is_prelude=True)
            stg_obs = vc_env.execute(
                "print(hs_stage_write(apis, 'vehicle_control', 'fillFuelTank', confirm=False, fuelAmount=5.0))"
            )
            self.assertIn("[HYBRID_YIELD]", stg_obs)
            self.assertEqual(vc_env.recorded_calls_by_turn[0], [], "confirm=False must stage with 0 mutations!")
        finally:
            vc_env.close()

        # 7. Two-phase `check_method_run_compatibility` & foreign-fingerprint rejection even under legacy resume (`H4`)
        prov_dir = self.scratch_dir / "prov_out"
        ep_path = prov_dir / "hybridskill_episodes.jsonl"
        fp1, _ = verify_and_prepare_method_run(
            output_dir=prov_dir,
            method_name="hybridskill",
            episodes_path=ep_path,
            fingerprint_spec={"benchmark": "BFCL_v4_multi_turn", "method": "hybridskill", "system_prompt_sha256": cfg_full["system_prompt_sha256"]},
        )
        self.assertTrue(fp1)
        ep_path.write_text(
            json.dumps({"task_id": "multi_turn_base_0", "success": True, "run_fingerprint": "foreign_fp_999"}) + "\n",
            encoding="utf-8",
        )
        with self.assertRaises(RuntimeError):
            check_method_run_compatibility(
                output_dir=prov_dir,
                method_name="hybridskill",
                episodes_path=ep_path,
                fingerprint_spec={"benchmark": "BFCL_v4_multi_turn", "method": "hybridskill", "system_prompt_sha256": cfg_full["system_prompt_sha256"]},
                allow_legacy_unfingerprinted_resume=True,
            )
        # Verify dry-run check writes zero files when a second method fails compatibility
        clean_dir = self.scratch_dir / "atomic_two_phase"
        _, _ = check_method_run_compatibility(
            output_dir=clean_dir,
            method_name="codeact",
            episodes_path=clean_dir / "codeact_episodes.jsonl",
            fingerprint_spec={"benchmark": "BFCL_v4_multi_turn", "method": "codeact"},
        )
        self.assertFalse(clean_dir.exists(), "Dry-run check_method_run_compatibility must not write to disk!")
        write_method_run_config(
            output_dir=clean_dir,
            method_name="codeact",
            run_fp=fp1,
            fingerprint_spec={"benchmark": "BFCL_v4_multi_turn", "method": "codeact"},
        )
        self.assertTrue((clean_dir / "run_config_codeact.json").is_file())

    def test_09_v2_clean_zero_priors_pruned_prelude_and_multi_kwarg_fuzzer(self) -> None:
        import re
        from hybridskill.envs import bfcl_env as bfcl_env_mod
        from hybridskill.envs.bfcl_env import (
            BFCL_COMPLETION_GUARD_ONLY_V2_CLEAN_ADDENDUM,
            BFCL_GUARD_ONLY_V2_CLEAN_PRELUDE_CODE,
            BFCL_HYBRIDSKILL_V2_CLEAN_ADDENDUM,
            BFCL_HYBRIDSKILL_V2_CLEAN_NOGUARD_ADDENDUM,
            BFCL_PRIMITIVES_ONLY_V2_CLEAN_ADDENDUM,
            BFCL_RUNTIME_V2_CLEAN_PRELUDE_CODE,
            BFCL_V2_CLEAN_COMPILER_SYSTEM_PROMPT,
            BFCL_V2_CLEAN_NO_FUZZER_COMPILER_SYSTEM_PROMPT,
            BFCL_V2_CLEAN_NO_YIELD_COMPILER_SYSTEM_PROMPT,
            _build_bfcl_v2_soft_note_prompt,
            is_bfcl_v2_clean_mode,
        )

        # 1. Strict regex check: ZERO benchmark/API/domain cheat tokens in ALL `v2_clean` strings!
        forbidden_priors_re = re.compile(
            r"(?:"
            r"\bemail\b|\blike_count\b|\bcontainer\b|\bspotify\b|\bpayment_cards\b"
            r"|\b2023\b|13:00:00|\bhistogram\b|most\s+popular|\btravel_booking\b"
            r"|\baccess_token\b|\bauthenticate_travel\b|\bmessage_api\b|\bUSR\d*\b"
            r"|\badd_contact\b|\bgorilla_file_system\b|\.pdf\b|\bcd\b|\btrading_bot\b"
            r"|\bTechnology\b|\bpressBrakePedal\b|\bstartEngine\b|\bIATA\b"
            r"|\bbook_flight\b|\bget_stock_info\b|Stock\s+not\s+found"
            r"|\bbooking_status\b|\bsent_status\b|\blogin_status\b|\bauthentication_status\b"
            r")",
            re.IGNORECASE,
        )
        v2_surfaces = {
            "BFCL_HYBRIDSKILL_V2_CLEAN_ADDENDUM": BFCL_HYBRIDSKILL_V2_CLEAN_ADDENDUM,
            "BFCL_HYBRIDSKILL_V2_CLEAN_NOGUARD_ADDENDUM": BFCL_HYBRIDSKILL_V2_CLEAN_NOGUARD_ADDENDUM,
            "BFCL_PRIMITIVES_ONLY_V2_CLEAN_ADDENDUM": BFCL_PRIMITIVES_ONLY_V2_CLEAN_ADDENDUM,
            "BFCL_COMPLETION_GUARD_ONLY_V2_CLEAN_ADDENDUM": BFCL_COMPLETION_GUARD_ONLY_V2_CLEAN_ADDENDUM,
            "BFCL_V2_CLEAN_COMPILER_SYSTEM_PROMPT": BFCL_V2_CLEAN_COMPILER_SYSTEM_PROMPT,
            "BFCL_V2_CLEAN_NO_YIELD_COMPILER_SYSTEM_PROMPT": BFCL_V2_CLEAN_NO_YIELD_COMPILER_SYSTEM_PROMPT,
            "BFCL_V2_CLEAN_NO_FUZZER_COMPILER_SYSTEM_PROMPT": BFCL_V2_CLEAN_NO_FUZZER_COMPILER_SYSTEM_PROMPT,
            "BFCL_V2_SOFT_NOTE_PROMPT": _build_bfcl_v2_soft_note_prompt("sample_ns", "SCHEMA_BODY", "TRACE_BODY", 4, 2),
            "BFCL_RUNTIME_V2_CLEAN_PRELUDE_CODE": BFCL_RUNTIME_V2_CLEAN_PRELUDE_CODE,
            "BFCL_GUARD_ONLY_V2_CLEAN_PRELUDE_CODE": BFCL_GUARD_ONLY_V2_CLEAN_PRELUDE_CODE,
        }
        for name, surface_txt in v2_surfaces.items():
            hits = forbidden_priors_re.findall(surface_txt)
            self.assertEqual(hits, [], f"Forbidden domain-cheat prior in `{name}`: {hits}")

        # 2. Automatic `v2_clean` detection (`*v2*` path, `manifest.json` schema_version, and legacy False)
        self.assertFalse(is_bfcl_v2_clean_mode(ROOT_DIR / "artifacts_bfcl"))
        self.assertTrue(is_bfcl_v2_clean_mode(self.scratch_dir / "artifacts_bfcl_v2"))
        custom_dir = self.scratch_dir / "custom_clean_store"
        custom_dir.mkdir(parents=True, exist_ok=True)
        (custom_dir / "manifest.json").write_text(json.dumps({"schema_version": "v2_clean"}), encoding="utf-8")
        self.assertTrue(is_bfcl_v2_clean_mode(custom_dir))

        # 3. Pruned v2 prelude (`0` `hs_check_ready`, `0` `hs_stage_write`), preview_limit=4, `hs_resume` hint,
        #    and `skill_yield_count` vs `guard_intercept_count` separation
        vc_entry = load_bfcl_entry_by_id("multi_turn_base_50", load_ground_truth=False)
        env = BFCLEpisodeEnvironment(vc_entry)
        try:
            env.execute(build_bfcl_hybrid_prelude([], v2_clean=True), is_prelude=True)
            self.assertIn("NameError", env.execute("hs_check_ready"))
            self.assertIn("NameError", env.execute("hs_stage_write"))

            y_obs = env.execute("hs_yield('ambiguous_items', [10, 20, 30, 40, 50, 60, 70], 'disambiguate')")
            self.assertIn("7 total, showing first 4; +3 more in checkpoint", y_obs)
            self.assertIn("cp = hs_resume('cp_1')", y_obs)
            r_obs = env.execute("print(len(hs_resume('cp_1')['candidates']))")
            self.assertEqual(r_obs.strip(), "7")
        finally:
            env.close()

        # Verify `skill_yield_count` vs `guard_intercept_count` in `run_bfcl_episode`
        v2_art = self.scratch_dir / "artifacts_v2_yield_sep"
        v2_art.mkdir(parents=True, exist_ok=True)
        (v2_art / "hybridskill_skills.json").write_text("[]", encoding="utf-8")
        cfg_v2 = build_bfcl_method_config("hybridskill", None, "Start car", artifacts_dir=v2_art, v2_clean=True)
        ep_y = run_bfcl_episode(
            entry_id="multi_turn_base_50",
            method_name="hybridskill",
            client=_StubClient([
                "```python\nhs_yield('tie', ['a', 'b', 'c', 'd', 'e'], 'pick one')\n```",
                "```python\nprint(apis.vehicle_control.startEngine(ignitionMode='START'))\ncomplete_turn('try exit')\n```",
                "```python\ncomplete_turn('resolved')\n```",
                "```python\ncomplete_turn('done')\n```",
                "```python\ncomplete_turn('done')\n```",
                "```python\ncomplete_turn('done')\n```",
            ]),
            system_prompt=cfg_v2["system_prompt"],
            prelude_code=bfcl_env_mod.build_bfcl_hybrid_prelude([], v2_clean=True),
            extra_user_context="",
            max_steps_per_turn=4,
            load_ground_truth_for_eval=False,
            turn_adaptive_config=cfg_v2["turn_adaptive_config"],
        )
        self.assertEqual(ep_y.skill_yield_count, 1)
        self.assertEqual(ep_y.guard_intercept_count, 1)
        self.assertEqual(ep_y.yield_count, 2)

        # 4. Multi-kwarg property fuzzer (`v2_clean=True`) catches bugs hidden behind optional non-None kwargs!
        hidden_bug_skill = (
            "def skill_hidden_opt_bug(apis, targets: list[str] | str | None = None, include_details: bool = False):\n"
            '    """Apps: trading_bot. Bug triggers only when include_details=True."""\n'
            "    out = {}\n"
            "    if hs_has_tool(apis, 'trading_bot', 'get_watchlist'):\n"
            "        out['watchlist'] = apis.trading_bot.get_watchlist()\n"
            "    if include_details and hs_has_tool(apis, 'trading_bot', 'place_order'):\n"
            "        apis.trading_bot.place_order(order_type='Buy', symbol='AAPL', price=100.0, amount=1)\n"
            "    return out\n"
        )
        # Under legacy default-only fuzzing (`v2_clean=False`), `include_details` stayed False
        self.assertTrue(fuzz_validate_bfcl_skill(hidden_bug_skill, "skill_hidden_opt_bug", ["trading_bot"], v2_clean=False)["passed"])
        # Under `v2_clean=True` combinatorial non-None kwarg fuzzing, `include_details=True` is exercised and rejected!
        res_v2_fuzz = fuzz_validate_bfcl_skill(hidden_bug_skill, "skill_hidden_opt_bug", ["trading_bot"], v2_clean=True)
        self.assertFalse(res_v2_fuzz["passed"])
        self.assertTrue(any("State invariance" in iss for iss in res_v2_fuzz["issues"]))

    def test_10_turn_adaptive_incremental_mounting_and_subset_starvation_fix(self) -> None:
        from hybridskill.envs.bfcl_env import (
            build_bfcl_hybrid_prelude,
            select_bfcl_skills_covering_domains,
        )

        # 1. Subset-starvation fix (`#156` Flaw 2): `trading_bot` + `math_api` when `trading_bot`
        #    only exists in a cross-app `[message_api, trading_bot]` helper!
        pool = [
            {
                "name": "skill_math_helper",
                "apps": ["math_api"],
                "signature": "skill_math_helper(apis, targets=None)",
                "docstring": "Apps: math_api. Math helper.",
                "code": "def skill_math_helper(apis, targets=None):\n    \"\"\"Apps: math_api.\"\"\"\n    return {'app': 'math_api'}\n",
                "soft_notes": ["Math note 1"],
            },
            {
                "name": "skill_msg_and_trading",
                "apps": ["message_api", "trading_bot"],
                "signature": "skill_msg_and_trading(apis, targets=None)",
                "docstring": "Apps: message_api, trading_bot. Cross-app trading & message lookup.",
                "code": "def skill_msg_and_trading(apis, targets=None):\n    \"\"\"Apps: message_api, trading_bot.\"\"\"\n    return {'app': 'trading_bot'}\n",
                "soft_notes": ["Trading note 1"],
            },
            {
                "name": "skill_gfs_snap",
                "apps": ["gorilla_file_system"],
                "signature": "skill_gfs_snap(apis, targets=None)",
                "docstring": "Apps: gorilla_file_system. File snapshot.",
                "code": "def skill_gfs_snap(apis, targets=None):\n    \"\"\"Apps: gorilla_file_system.\"\"\"\n    return {'cwd': apis.gorilla_file_system.pwd()}\n",
                "soft_notes": ["File note 1"],
            },
            {
                "name": "skill_post_snap",
                "apps": ["posting_api"],
                "signature": "skill_post_snap(apis, targets=None)",
                "docstring": "Apps: posting_api. Tweet & social snapshot.",
                "code": "def skill_post_snap(apis, targets=None):\n    \"\"\"Apps: posting_api.\"\"\"\n    return {'post_ready': True}\n",
                "soft_notes": ["Posting note 1"],
            },
        ]
        sel_starve = select_bfcl_skills_covering_domains(
            "Check stock price of AAPL and compute mean",
            pool,
            target_domains=["trading_bot", "math_api"],
            k=3,
        )
        sel_names = [s["name"] for s in sel_starve]
        self.assertIn("skill_math_helper", sel_names)
        self.assertIn("skill_msg_and_trading", sel_names, "Cross-app fallback must prevent trading_bot starvation!")
        self.assertNotIn("skill_gfs_snap", sel_names)

        # 2. Turn-Adaptive Incremental Mounting vs `hs_static_turn0_router` on multi-turn topic shift!
        # Find an episode with both GorillaFileSystem & TwitterAPI (Turn 0 files -> later turn tweet)
        shift_id = "multi_turn_base_0"
        for cand_idx in range(40):
            cid = f"multi_turn_base_{cand_idx}"
            ce = load_bfcl_entry_by_id(cid, load_ground_truth=False)
            if "GorillaFileSystem" in ce["involved_classes"] and "TwitterAPI" in ce["involved_classes"]:
                q0_low = ce["question"][0][0]["content"].lower()
                later_low = " ".join(
                    t[0]["content"].lower() for t in ce["question"][1:] if t and t[0].get("content")
                )
                if ("file" in q0_low or "folder" in q0_low or "document" in q0_low) and "tweet" not in q0_low and ("tweet" in later_low or "post" in later_low or "twitter" in later_low):
                    shift_id = cid
                    break

        v2_dir = self.scratch_dir / "artifacts_v2_turn_adapt"
        v2_dir.mkdir(parents=True, exist_ok=True)
        (v2_dir / "hybridskill_skills.json").write_text(json.dumps(pool), encoding="utf-8")

        # Notice `involved_classes=None` — zero metadata oracle!
        cfg_adapt = build_bfcl_method_config("hybridskill", None, "Check files", artifacts_dir=v2_dir, v2_clean=True)
        cfg_static = build_bfcl_method_config("hs_static_turn0_router", None, "Check files", artifacts_dir=v2_dir, v2_clean=True)
        self.assertTrue(cfg_adapt["turn_adaptive_config"]["dynamic_turns"])
        self.assertFalse(cfg_static["turn_adaptive_config"]["dynamic_turns"])

        shift_entry = load_bfcl_entry_by_id(shift_id, load_ground_truth=False)
        n_t = len(shift_entry["question"])
        stub_turns = [
            "```python\nprint(skills.list_skills())\ncomplete_turn('ok')\n```"
            for _ in range(n_t)
        ]

        ep_adapt = run_bfcl_episode(
            entry_id=shift_id,
            method_name="hybridskill",
            client=_StubClient(list(stub_turns)),
            system_prompt=cfg_adapt["system_prompt"],
            prelude_code=build_bfcl_hybrid_prelude([], v2_clean=True),
            max_steps_per_turn=2,
            load_ground_truth_for_eval=False,
            turn_adaptive_config=cfg_adapt["turn_adaptive_config"],
        )
        ep_static = run_bfcl_episode(
            entry_id=shift_id,
            method_name="hs_static_turn0_router",
            client=_StubClient(list(stub_turns)),
            system_prompt=cfg_static["system_prompt"],
            prelude_code=build_bfcl_hybrid_prelude([], v2_clean=True),
            max_steps_per_turn=2,
            load_ground_truth_for_eval=False,
            turn_adaptive_config=cfg_static["turn_adaptive_config"],
        )
        # Turn 0 mounts only GFS; later topic-shift turn dynamically mounts `skill_post_snap` in `hybridskill`,
        # while `hs_static_turn0_router` stays frozen at Turn-0 mounts!
        self.assertEqual(ep_adapt.turn_skill_mounts[0], ["skill_gfs_snap"])
        self.assertIn("skill_post_snap", ep_adapt.routed_skills)
        self.assertNotIn("skill_post_snap", ep_static.routed_skills)
        self.assertIn("skill_post_snap", ep_adapt.trajectory[-1]["observation"])
        self.assertNotIn("skill_post_snap", ep_static.trajectory[-1]["observation"])

    def test_11_support_gated_soft_notes_control_presets_and_long_context_scaling(self) -> None:
        from hybridskill.envs.bfcl_env import (
            ROUTED_EXTERNAL_CONTROL_METHODS,
            _filter_bfcl_soft_notes_by_schema,
            _induce_bfcl_soft_notes_v2,
            evaluate_bfcl_episode,
            load_bfcl_entry_by_id,
            load_bfcl_func_docs,
            load_bfcl_splits,
            resolve_bfcl_split_ids,
            subsample_bfcl_train_results,
        )

        schemas = load_bfcl_func_docs()

        # 1. Schema contradiction & step-inflation filter rejects bad notes while keeping valid schema notes
        bad_and_good_travel = [
            "When credentials are supplied, always call authenticate_travel before booking flights.",
            "Ask confirmation from the user before calling book_flight.",
            "Pass 3-letter airport codes to `travel_from` and `travel_to` in `book_flight`.",
        ]
        filtered_travel = _filter_bfcl_soft_notes_by_schema(bad_and_good_travel, schemas["travel_booking"])
        self.assertEqual(
            filtered_travel,
            ["Pass 3-letter airport codes to `travel_from` and `travel_to` in `book_flight`."],
        )
        inflated_gfs = [
            "Before moving files, inspect with pwd(), ls(a=True), and find(path='.') first.",
        ]
        self.assertEqual(_filter_bfcl_soft_notes_by_schema(inflated_gfs, schemas["gorilla_file_system"]), [])

        # 2. Support gate `n_pos >= 3`: `travel_booking` with 1 win gets deterministic schema-grounded notes,
        #    while `trading_bot` with 3 wins uses validated contrastive notes!
        skewed_train = [
            {"task_id": "multi_turn_base_10", "category": "base", "success": True, "turn_pass_rate": 1.0, "trajectory": []},
            {"task_id": "multi_turn_base_100", "category": "base", "success": True, "turn_pass_rate": 1.0, "trajectory": []},
            {"task_id": "multi_turn_base_101", "category": "base", "success": True, "turn_pass_rate": 1.0, "trajectory": []},
            {"task_id": "multi_turn_base_102", "category": "base", "success": True, "turn_pass_rate": 1.0, "trajectory": []},
        ]
        noisy_llm_notes = json.dumps([
            "Always call authenticate_travel before any action.",
            "Check `get_stock_info(symbol=...)` price before placing an order.",
        ])
        notes_v2 = _induce_bfcl_soft_notes_v2(
            skewed_train,
            schemas,
            _StubClient([noisy_llm_notes] * 10),
            min_pos_support=3,
            include_unpruned=True,
        )
        self.assertLess(notes_v2["travel_booking"]["n_pos"], 3)
        self.assertEqual(notes_v2["travel_booking"]["mode"], "schema_grounded_low_support")
        self.assertTrue(all("without calling `authenticate_travel`" in n or "schema" in n.lower() for n in notes_v2["travel_booking"]["pruned"]))

        # 3. Verify all 7 new V2 control presets build cleanly (`hs_primitives_only`, `*_routed`, `hs_static_turn0_router`, `hs_unpruned_soft_notes`)
        v2_ctrl_dir = self.scratch_dir / "artifacts_v2_ctrls"
        v2_ctrl_dir.mkdir(parents=True, exist_ok=True)
        for fn, items_list in (
            ("awm_workflows.json", [{"name": f"wf_{i}", "apps": ["trading_bot" if i == 0 else "math_api"], "description": "d", "steps": ["s"]} for i in range(6)]),
            ("wikiskill_cards.json", [{"name": f"card_{i}", "apps": ["trading_bot" if i == 0 else "math_api"], "skill_md": "guide"} for i in range(6)]),
            ("trove_skills.json", [{"name": f"skill_tr_{i}", "apps": ["trading_bot" if i == 0 else "math_api"], "signature": f"skill_tr_{i}(apis)", "docstring": "d", "code": f"def skill_tr_{i}(apis):\n    return {i}\n"} for i in range(6)]),
            ("asi_skills.json", [{"name": f"skill_asi_{i}", "apps": ["trading_bot" if i == 0 else "math_api"], "signature": f"skill_asi_{i}(apis)", "docstring": "d", "code": f"def skill_asi_{i}(apis):\n    return {i}\n"} for i in range(6)]),
            ("hybridskill_skills.json", [{"name": "skill_tb", "apps": ["trading_bot"], "signature": "skill_tb(apis, targets=None)", "docstring": "d", "code": "def skill_tb(apis, targets=None):\n    return {}\n", "soft_notes": ["pruned_note"], "unpruned_soft_notes": ["unpruned_raw_note"]}]),
        ):
            (v2_ctrl_dir / fn).write_text(json.dumps(items_list), encoding="utf-8")

        cfg_prim = build_bfcl_method_config("hs_primitives_only", None, "Buy stock", artifacts_dir=v2_ctrl_dir)
        self.assertEqual(cfg_prim["selected_names"], [])
        self.assertFalse(cfg_prim["method_flags"]["enable_completion_guard"])
        self.assertFalse(cfg_prim["method_flags"]["mount_hard_skills"])

        for rm in ROUTED_EXTERNAL_CONTROL_METHODS:
            rcfg = build_bfcl_method_config(rm, None, "Check stock watchlist price", artifacts_dir=v2_ctrl_dir, live_apps=["trading_bot", "gorilla_file_system"])
            self.assertLessEqual(len(rcfg["selected_names"]), 3)
            # Zero off-domain math_api items mounted when active domain is `trading_bot`!
            self.assertEqual(len(rcfg["selected_names"]), 1)

        cfg_unp = build_bfcl_method_config("hs_unpruned_soft_notes", None, "Check stock", artifacts_dir=v2_ctrl_dir)
        self.assertIn("unpruned_raw_note", cfg_unp["extra_user_context"])

        # 4. Nested `--train-fraction` (`0.25 ⊂ 0.50 ⊂ 1.0`) & `multi_turn_long_context` / `test_long_context`
        splits = load_bfcl_splits(ROOT_DIR / "configs" / "bfcl_splits.json")
        fake_train_eps = [{"task_id": tid, "success": True} for tid in splits["splits"]["train"]]
        sub25 = [r["task_id"] for r in subsample_bfcl_train_results(fake_train_eps, 0.25, seed=42)]
        sub50 = [r["task_id"] for r in subsample_bfcl_train_results(fake_train_eps, 0.50, seed=42)]
        sub100 = [r["task_id"] for r in subsample_bfcl_train_results(fake_train_eps, 1.0, seed=42)]
        self.assertEqual(len(sub25), 11)
        self.assertEqual(len(sub50), 22)
        self.assertEqual(len(sub100), 45)
        self.assertTrue(set(sub25).issubset(set(sub50)))
        self.assertTrue(set(sub50).issubset(set(sub100)))

        lc_all = resolve_bfcl_split_ids(splits, "multi_turn_long_context")
        lc_heldout = resolve_bfcl_split_ids(splits, "test_long_context")
        self.assertEqual(len(lc_all), 200)
        self.assertEqual(len(lc_heldout), 125)
        train_dev_scens = {
            parse_bfcl_entry_id(x)[1]
            for x in (splits["splits"]["train"] + splits["splits"]["dev_pilot"])
        }
        self.assertTrue(all(parse_bfcl_entry_id(x)[1] not in train_dev_scens for x in lc_heldout))

        # Verify `long_context` environment (`excluded_function` + `long_context=True` checker parity)
        lc_ent = load_bfcl_entry_by_id("multi_turn_long_context_0", load_ground_truth=False)
        lc_gt = load_bfcl_entry_by_id("multi_turn_long_context_0", load_ground_truth=True)["ground_truth"]
        lc_env = BFCLEpisodeEnvironment(lc_ent)
        try:
            for ex_fn in lc_ent.get("excluded_function") or []:
                for app_n in lc_env.active_apps:
                    self.assertNotIn(ex_fn, lc_env.get_available_methods(app_n))
        finally:
            lc_env.close()
        ev_lc = evaluate_bfcl_episode(lc_ent, lc_gt, lc_gt, method_name="lc_gt_replay")
        self.assertTrue(ev_lc["success"], f"Official long_context GT replay must pass: {ev_lc}")


if __name__ == "__main__":
    unittest.main()
