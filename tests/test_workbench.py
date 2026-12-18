"""Comprehensive unit & sandbox integration tests for WorkBench (`workbench_env.py` & `run_workbench.py`)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if "hybridskill" not in sys.modules and importlib.util.find_spec("appworld") is None:
    _pkg = types.ModuleType("hybridskill")
    _pkg.__path__ = [str(ROOT_DIR / "hybridskill")]
    _pkg.__package__ = "hybridskill"
    sys.modules["hybridskill"] = _pkg

from hybridskill.envs.workbench_env import (  # noqa: E402
    BASE_WORKBENCH_SYSTEM_PROMPT,
    CSV_TASK_DOMAINS,
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_SPLITS_PATH,
    HYBRIDSKILL_WB_ADDENDUM,
    HYBRIDSKILL_WB_V2_CLEAN_ADDENDUM,
    HYBRIDSKILL_WB_V2_CLEAN_NO_YIELD_ADDENDUM,
    HYBRIDSKILL_WB_V2_CLEAN_PRIMITIVES_ONLY_ADDENDUM,
    HYBRIDSKILL_WB_V2_CLEAN_PURE_NOGUARD_ADDENDUM,
    RAW_PLUS_GUARD_WB_V2_CLEAN_ADDENDUM,
    WB_ABLATION_METHODS,
    WB_ALL_METHODS,
    WB_GUARD_ONLY_PRELUDE_V2_CLEAN_CODE,
    WB_MAIN_METHODS,
    WB_ORTHOGONAL_METHODS,
    WB_RUNTIME_PRELUDE_CODE,
    WB_RUNTIME_PRELUDE_V2_CLEAN_CODE,
    WB_V2_CONTROL_METHODS,
    WB_V2_ZERO_CALL_GUARD_HINT_NO_SKILLS,
    WB_V2_ZERO_CALL_GUARD_HINT_WITH_SKILLS,
    WorkBenchSandbox,
    _build_wb_v2_compiler_prompt,
    _build_wb_v2_soft_notes_prompt,
    _induce_wb_soft_notes,
    _load_all_raw_tasks_internal,
    build_wb_hybrid_prelude,
    build_wb_method_config,
    build_wb_monolithic_prelude,
    compile_wb_hybrid_skills,
    ensure_workbench_splits,
    evaluate_workbench_state,
    fuzz_validate_wb_skill,
    generate_workbench_splits,
    induce_wb_asi,
    induce_wb_awm,
    induce_wb_trove,
    induce_wb_wikiskill,
    infer_wb_instruction_apps,
    load_workbench_api_schemas,
    load_workbench_split_ids,
    load_workbench_task,
    replay_workbench_actions,
    resolve_wb_v2_clean,
    run_workbench_episode,
    subsample_wb_train_ids,
)
from hybridskill.provenance import (  # noqa: E402
    compute_run_fingerprint,
    load_strict_episodes_jsonl,
    verify_and_prepare_method_run,
)
from scripts.run_workbench import analyze_wb_directory, cmd_eval, cmd_induce  # noqa: E402


def _resolve_test_tmpdir() -> str:
    """Resolve non-`/tmp` scratch base directory (`HYBRIDSKILL_TEST_TMPDIR` or workspace `.locks/wb_test_tmp`)."""
    env_dir = os.environ.get("HYBRIDSKILL_TEST_TMPDIR", "").strip()
    target = Path(env_dir) if env_dir else (ROOT_DIR / ".locks" / "wb_test_tmp")
    target.mkdir(parents=True, exist_ok=True)
    return str(target)


class _StubResp:
    def __init__(self, text: str) -> None:
        self.text = text
        self.prompt_tokens = 40
        self.completion_tokens = 30
        self.cached = False
        self.latency_s = 0.01


class _StubClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def chat(self, messages, max_tokens=None, bypass_cache=False) -> _StubResp:
        txt = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return _StubResp(txt)


class TestWorkBenchIntegration(unittest.TestCase):
    def test_01_splits_zero_leakage_and_stratification(self) -> None:
        sp1 = json.loads(DEFAULT_SPLITS_PATH.read_text(encoding="utf-8"))
        sp2 = generate_workbench_splits(seed=42)
        self.assertEqual(sp1["splits_sha256"], sp2["splits_sha256"])
        self.assertEqual(sp1["total_pool_size"], 690)

        with tempfile.TemporaryDirectory(dir=_resolve_test_tmpdir()) as tmp_d:
            tmp_sp_path = Path(tmp_d) / "workbench_splits.json"
            sp_written = ensure_workbench_splits(tmp_sp_path)
            self.assertEqual(sp_written["splits_sha256"], sp1["splits_sha256"])

        train_ids = load_workbench_split_ids("train")
        dev_ids = load_workbench_split_ids("dev_pilot")
        test_ids = load_workbench_split_ids("test_full")

        self.assertEqual(len(train_ids), 60)
        self.assertEqual(len(dev_ids), 30)
        self.assertEqual(len(test_ids), 180)

        # Strict disjointness
        self.assertEqual(set(train_ids) & set(dev_ids), set())
        self.assertEqual(set(train_ids) & set(test_ids), set())
        self.assertEqual(set(dev_ids) & set(test_ids), set())

        # Exact per-CSV stratification (10 / 5 / 30) and 100% template coverage in test_full (69/69)
        for dom in CSV_TASK_DOMAINS:
            self.assertEqual(sp1["per_csv_counts"][dom]["train"], 10)
            self.assertEqual(sp1["per_csv_counts"][dom]["dev_pilot"], 5)
            self.assertEqual(sp1["per_csv_counts"][dom]["test_full"], 30)

        catalog = _load_all_raw_tasks_internal()
        all_templates = {r["template_id"] for r in catalog.values()}
        test_templates = {catalog[tid]["template_id"] for tid in test_ids}
        self.assertEqual(len(all_templates), 69)
        self.assertEqual(test_templates, all_templates)

        # Zero ground-truth leakage when load_ground_truth=False
        t_clean = load_workbench_task(train_ids[0], load_ground_truth=False)
        self.assertNotIn("ground_truth_actions", t_clean)
        self.assertNotIn("_ground_truth_actions", t_clean)

    def test_02_sandbox_isolation_and_hs_paginate_defeats_5_limit(self) -> None:
        with WorkBenchSandbox("email_000", "Test isolation 1") as sb1, WorkBenchSandbox("email_001", "Test isolation 2") as sb2:
            self.assertNotEqual(sb1.child_pid, os.getpid())
            self.assertNotEqual(sb2.child_pid, os.getpid())
            self.assertNotEqual(sb1.child_pid, sb2.child_pid)

            n_orig = len(sb2.state.emails)
            obs1 = sb1.execute('print(apis.email.send_email("test@atlas.com", "Subj", "Body"))')
            self.assertIn("Email sent successfully.", obs1)
            self.assertEqual(len(sb1.state.emails), n_orig + 1)
            self.assertEqual(len(sb2.state.emails), n_orig)  # Zero cross-episode state leakage!

            # Verify api_docs works cleanly
            obs_docs = sb2.execute(
                "apps = apis.api_docs.show_app_descriptions()\n"
                "em_apis = apis.api_docs.show_api_descriptions('email')\n"
                "doc = apis.api_docs.show_api_doc('crm', 'search_customers')\n"
                "print(len(apps), len(em_apis), doc['max_results_per_call'])"
            )
            self.assertIn("8 6 5", obs_docs)

            # Verify hs_paginate retrieves ALL 500/500 unique email_ids with complete=True & provably_exhaustive=False
            # (since single-day saturation required character-alphabet sub-queries), while date-bounded queries with <5
            # per day have provably_exhaustive=True!
            expected_email_ids = sorted(set(sb2.state.emails["email_id"].tolist()))
            self.assertEqual(len(expected_email_ids), 500)
            sb2.execute(WB_RUNTIME_PRELUDE_CODE, record_as_prelude=True)
            obs_pag = sb2.execute(
                "import json as _j\n"
                "raw_em = apis.email.search_emails(query='')\n"
                "all_em = hs_paginate(apis.email.search_emails, query='')\n"
                "sparse_em = hs_paginate(apis.email.search_emails, query='nadia.moreau@atlas.com', date_min='2023-11-25', date_max='2023-11-30')\n"
                "all_crm = hs_paginate(apis.customer_relationship_manager.search_customers)\n"
                "all_cal = hs_paginate(apis.calendar.search_events, query='')\n"
                "all_pm = hs_paginate(apis.project_management.search_tasks)\n"
                "empty_dir = hs_paginate(apis.company_directory.find_email_address, name='nonexistent_person_xyz')\n"
                "print('PAG_META:', _j.dumps({\n"
                "    'raw_em': len(raw_em),\n"
                "    'em_len': len(all_em),\n"
                "    'em_ids': sorted({m['email_id'] for m in all_em}),\n"
                "    'em_complete': all_em.complete,\n"
                "    'em_truncated': all_em.truncated,\n"
                "    'em_provably_exhaustive': all_em.provably_exhaustive,\n"
                "    'em_heuristic_n': len(all_em.heuristic_subquery_partitions),\n"
                "    'em_unresolved': all_em.unresolved_partitions,\n"
                "    'sparse_complete': sparse_em.complete,\n"
                "    'sparse_provably_exhaustive': sparse_em.provably_exhaustive,\n"
                "    'crm_len': len(all_crm),\n"
                "    'crm_complete': all_crm.complete,\n"
                "    'crm_exhaustive': all_crm.provably_exhaustive,\n"
                "    'cal_len': len(all_cal),\n"
                "    'cal_complete': all_cal.complete,\n"
                "    'cal_exhaustive': all_cal.provably_exhaustive,\n"
                "    'pm_len': len(all_pm),\n"
                "    'pm_complete': all_pm.complete,\n"
                "    'empty_eq': empty_dir == [],\n"
                "    'empty_complete': empty_dir.complete,\n"
                "}))",
                timeout_s=30.0,
            )
            marker = "PAG_META: "
            self.assertIn(marker, obs_pag, f"Unexpected pagination output: {obs_pag}")
            pag_meta = json.loads(obs_pag.split(marker, 1)[1].splitlines()[0])
            self.assertEqual(pag_meta["raw_em"], 5)
            self.assertEqual(pag_meta["em_len"], 500)
            self.assertEqual(pag_meta["em_ids"], expected_email_ids)
            self.assertTrue(pag_meta["em_complete"])
            self.assertFalse(pag_meta["em_truncated"])
            self.assertFalse(pag_meta["em_provably_exhaustive"])
            self.assertGreaterEqual(pag_meta["em_heuristic_n"], 1)
            self.assertEqual(pag_meta["em_unresolved"], [])
            self.assertTrue(pag_meta["sparse_complete"])
            self.assertTrue(pag_meta["sparse_provably_exhaustive"])
            self.assertEqual(pag_meta["crm_len"], 200)
            self.assertTrue(pag_meta["crm_complete"])
            self.assertTrue(pag_meta["crm_exhaustive"])
            self.assertEqual(pag_meta["cal_len"], 300)
            self.assertTrue(pag_meta["cal_complete"])
            self.assertTrue(pag_meta["cal_exhaustive"])
            self.assertEqual(pag_meta["pm_len"], 300)
            self.assertTrue(pag_meta["pm_complete"])
            self.assertTrue(pag_meta["empty_eq"])
            self.assertTrue(pag_meta["empty_complete"])

            # Verify complete_task defers if [HYBRID_YIELD] fired in the exact same turn
            obs_defer = sb2.execute(
                "hs_stage_write(apis.email.delete_email, preview={'email_id': '00000001'}, confirm=False, email_id='00000001')\n"
                "apis.supervisor.complete_task()"
            )
            self.assertIn("[HYBRID_YIELD]", obs_defer)
            self.assertIn("TASK NOT COMPLETED YET", obs_defer)
            self.assertFalse(sb2.task_completed())

            # Next turn resolves & completes cleanly
            sb2.execute("apis.supervisor.complete_task(answer='done')")
            self.assertTrue(sb2.task_completed())

    def test_03_official_state_diff_grading_and_collateral_detection(self) -> None:
        # Verify chart end-date 2023-11-30 == 2023-11-29 equivalence
        sb_plot = WorkBenchSandbox("analytics_000", "Plot test")
        sb_plot.execute(
            'apis.analytics.create_plot(time_min="2023-11-21", time_max="2023-11-30", value_to_plot="total_visits", plot_type="bar")'
        )
        ev_plot = evaluate_workbench_state(
            sb_plot.state,
            ['analytics.create_plot.func(time_min="2023-11-21", time_max="2023-11-29", value_to_plot="total_visits", plot_type="bar")'],
            sb_plot.recorded_calls,
        )
        self.assertTrue(ev_plot["success"])
        self.assertFalse(ev_plot["collateral_fail"])

        # Verify unintended mutation sets collateral_fail=True and success=False
        sb_bad = WorkBenchSandbox("email_000", "Delete wrong email")
        sb_bad.execute('apis.email.delete_email(email_id="00000001")')
        ev_bad = evaluate_workbench_state(
            sb_bad.state,
            ['email.delete_email.func(email_id="00000479")'],
            sb_bad.recorded_calls,
        )
        self.assertFalse(ev_bad["success"])
        self.assertTrue(ev_bad["collateral_fail"])
        self.assertGreaterEqual(ev_bad["unintended_mutations"], 1)

        # Verify harmless failure (0 state mutations when GT required 1 mutation) sets collateral_fail=False
        sb_noop = WorkBenchSandbox("email_000", "Noop")
        ev_noop = evaluate_workbench_state(
            sb_noop.state,
            ['email.delete_email.func(email_id="00000479")'],
            sb_noop.recorded_calls,
        )
        self.assertFalse(ev_noop["success"])
        self.assertFalse(ev_noop["collateral_fail"])

        # Verify 100% of all 690 WorkBench tasks match official evaluator via structured replay,
        # and verify representative live subprocess execution across all 6 CSV domains!
        cat = _load_all_raw_tasks_internal()
        self.assertEqual(len(cat), 690)
        rep_by_dom: dict[str, str] = {}
        for tid, rec in cat.items():
            ok_gt, gt_norm = replay_workbench_actions(rec["_ground_truth_actions"])
            self.assertTrue(ok_gt, f"GT replay failed on {tid}")
            if rec["csv_domain"] not in rep_by_dom and rec["_ground_truth_actions"]:
                rep_by_dom[rec["csv_domain"]] = tid

        self.assertEqual(len(rep_by_dom), 6)
        for dom, tid in rep_by_dom.items():
            rec = cat[tid]
            with WorkBenchSandbox(tid, rec["instruction"]) as sb_gt:
                for act in rec["_ground_truth_actions"]:
                    py_act = "apis." + act.replace(".func(", "(").replace("\n", "\\n")
                    obs_gt = sb_gt.execute(py_act)
                    self.assertNotIn("Traceback", obs_gt, f"GT replay traceback on {tid}: {obs_gt}")
                ev_gt = evaluate_workbench_state(sb_gt.state, rec["_ground_truth_actions"], sb_gt.recorded_calls)
                self.assertTrue(ev_gt["success"], f"GT replay failed on {tid}: {ev_gt}")
                self.assertFalse(ev_gt["collateral_fail"], f"GT replay flagged collateral on {tid}: {ev_gt}")
        sb_plot.close()
        sb_bad.close()
        sb_noop.close()

    def test_04_per_skill_try_except_isolation_and_counterfactual_fuzzer(self) -> None:
        # 1. Broken baseline skill (e.g. non-existent import) must NOT block sibling skills
        skills_mix = [
            {
                "name": "skill_broken_import",
                "code": "import nonexistent_pkg_xyz123\ndef skill_broken_import(apis):\n    return 1",
            },
            {
                "name": "skill_good_sibling",
                "code": "from __future__ import annotations\ndef skill_good_sibling(apis):\n    return 42",
            },
        ]
        prelude = build_wb_monolithic_prelude(skills_mix)
        with WorkBenchSandbox("email_000", "Mount test") as sb:
            sb.execute(prelude, record_as_prelude=True)
            obs = sb.execute("print('MOUNTED:', skills.list_skills(), skills.good_sibling(apis))")
            self.assertNotIn("Traceback", obs)
            self.assertIn("skill_good_sibling", obs)
            self.assertIn("42", obs)

        # 2. Fuzzer catches 5-item truncation, 1-char string indexing ('N'), silent tie drop, and unconfirmed write
        bad_trunc = '''
def skill_bad_trunc(apis, q: str = "Alex"):
    """Truncates at 5 emails."""
    return apis.email.search_emails(query=q)
'''
        r1 = fuzz_validate_wb_skill(bad_trunc, "skill_bad_trunc")
        self.assertFalse(r1["passed"])
        self.assertTrue(any("5-item" in i for i in r1["issues"]))

        bad_str_idx = '''
def skill_bad_dir_idx(apis, name: str = "Alex"):
    """Indexes [0] on string 'No employee found...' -> 'N'."""
    res = apis.company_directory.find_email_address(name=name)
    return res[0]
'''
        r2 = fuzz_validate_wb_skill(bad_str_idx, "skill_bad_dir_idx")
        self.assertFalse(r2["passed"])

        bad_write = '''
def skill_bad_mut(apis, eid: str = "00000101"):
    """Mutates without confirmation."""
    return apis.email.delete_email(email_id=eid)
'''
        r3 = fuzz_validate_wb_skill(bad_write, "skill_bad_mut")
        self.assertFalse(r3["passed"])

        valid_wb_skill = '''
def skill_resolve_employee_emails(apis, name: str = "Alex", query: str = ""):
    """Apps: company_directory, email
    Resolve employee email safely and fetch all matching emails without 5-item truncation."""
    tokens = [t.strip() for t in str(name or "").split() if t.strip()]
    candidates = None
    for tok in tokens:
        res = apis.company_directory.find_email_address(name=tok)
        matched = res if isinstance(res, list) else []
        candidates = matched if candidates is None else [c for c in candidates if c in matched]
    candidates = candidates or []
    if len(candidates) > 1:
        return hs_yield(
            reason="ambiguous_employee_email",
            candidates=candidates,
            hint="Multiple directory emails matched; choose the intended address.",
        )
    all_emails = hs_paginate(apis.email.search_emails, query=query)
    if len(candidates) == 1:
        target = candidates[0].lower()
        all_emails = [e for e in all_emails if target in str(e.get("sender/recipient", "")).lower()]
    return {"resolved_email": candidates[0] if candidates else None, "emails": all_emails}
'''
        r_ok = fuzz_validate_wb_skill(valid_wb_skill, "skill_resolve_employee_emails")
        self.assertTrue(r_ok["passed"], f"Expected valid WB skill to pass fuzzer, got: {r_ok}")

        # 3. Verify _StrictSchemaDict + active-branch fuzzing catches dead-branch hallucinated dict keys & kwargs!
        bad_dead_branch = '''
def skill_dead_branch_bug(apis, person_name: str = ""):
    """Apps: email, customer_relationship_manager
    Has invalid kwarg `name=` and hallucinated `email.get('sender')` inside `if person_name:`."""
    emails = hs_paginate(apis.email.search_emails, query="")
    if person_name:
        _c = hs_paginate(apis.customer_relationship_manager.search_customers, name=person_name)
        emails = [e for e in emails if person_name.lower() in str(e.get("sender", "")).lower()]
    return emails
'''
        r_dead = fuzz_validate_wb_skill(bad_dead_branch, "skill_dead_branch_bug")
        self.assertFalse(r_dead["passed"])
        dead_joined = " | ".join(r_dead["issues"])
        self.assertIn("Invalid kwarg 'name'", dead_joined)
        self.assertIn("Hallucinated dict field 'sender'", dead_joined)

    def test_05_all_methods_induction_routing_and_episode_loop(self) -> None:
        self.assertEqual(len(WB_MAIN_METHODS), 6)
        self.assertEqual(len(WB_ABLATION_METHODS), 4)
        self.assertEqual(len(WB_ORTHOGONAL_METHODS), 5)
        self.assertEqual(len(WB_V2_CONTROL_METHODS), 6)
        self.assertEqual(len(WB_ALL_METHODS), 21)

        apps_inf = infer_wb_instruction_apps("If we haven't spoke to Cameron Anderson in CRM, book a meeting tomorrow")
        self.assertIn("customer_relationship_manager", apps_inf)
        self.assertIn("calendar", apps_inf)

        # Run a mocked deterministic episode on train[0] verifying acquire_global_cpu_slot + state grading
        t0_id = load_workbench_split_ids("train")[0]
        stub_ep_client = _StubClient([
            "```python\nprint(apis.api_docs.show_app_descriptions())\napis.supervisor.complete_task()\n```"
        ])
        ep = run_workbench_episode(
            task_id=t0_id,
            method_name="codeact",
            client=stub_ep_client,  # type: ignore[arg-type]
            system_prompt="Solve task.",
            max_turns=3,
        )
        self.assertEqual(ep.error, "")
        self.assertEqual(ep.turns_used, 1)

        # Verify all induction pipelines with stub responses
        mock_train = [
            {
                "task_id": "email_001",
                "success": True,
                "collateral_fail": False,
                "num_passed": 5,
                "num_tests": 5,
                "trajectory": [
                    {
                        "turn": 1,
                        "task_instruction": "Delete my last email from nadia",
                        "code": "addrs = apis.company_directory.find_email_address(name='nadia')\nemails = apis.email.search_emails(query=addrs[0])",
                        "observation": "[{'email_id': '00000479'}]",
                    }
                ],
            }
        ]
        wfs = induce_wb_awm(mock_train, _StubClient([  # type: ignore[arg-type]
            json.dumps([{"name": "wf_email_lookup", "apps": ["email", "company_directory"], "description": "Lookup email by sender", "steps": ["Find address", "Search emails"]}])
        ]))
        self.assertEqual(len(wfs), 1)

        wiki, cards = induce_wb_wikiskill(mock_train, _StubClient([  # type: ignore[arg-type]
            json.dumps({"app": "email", "api_patterns": ["Use search_emails"], "pitfalls_and_fixes": ["Pitfall: 5 limit -> Fix: narrow date"], "verified_invariants": ["Check list"]}),
            json.dumps({"app": "company_directory", "api_patterns": ["Use find_email_address"], "pitfalls_and_fixes": ["Pitfall: space in name -> Fix: split tokens"], "verified_invariants": ["Check list"]}),
            json.dumps([{"name": "card_email", "apps": ["email"], "description": "Email guide", "skill_md": "## When to Use\nEmail tasks.\n## Step-by-Step Procedure\n1. Search.\n## Pitfall Guards\n- Check isinstance list."}]),
        ]))
        self.assertGreaterEqual(len(cards), 1)

        valid_py = (
            "```python\n"
            "def skill_email_by_person(apis, name: str = 'nadia'):\n"
            '    """Apps: company_directory, email\n    Lookup person emails safely."""\n'
            "    res = apis.company_directory.find_email_address(name=name)\n"
            "    addrs = res if isinstance(res, list) else []\n"
            "    if len(addrs) > 1:\n"
            "        return hs_yield('ambiguous_person', addrs, 'Choose one email')\n"
            "    q = addrs[0] if len(addrs) == 1 else name\n"
            "    return hs_paginate(apis.email.search_emails, query=q)\n"
            "```"
        )
        mono_py = valid_py.replace("hs_paginate(apis.email.search_emails, query=q)", "apis.email.search_emails(query=q)").replace(
            "return hs_yield('ambiguous_person', addrs, 'Choose one email')", "return addrs"
        )
        tr_sk = induce_wb_trove(mock_train, _StubClient([mono_py]))  # type: ignore[arg-type]
        self.assertEqual(len(tr_sk), 1)
        asi_sk = induce_wb_asi(mock_train, _StubClient([mono_py]))  # type: ignore[arg-type]
        self.assertEqual(len(asi_sk), 1)

        hs_sk = compile_wb_hybrid_skills(
            mock_train,
            _StubClient([json.dumps(["Check list or str"]), json.dumps(["Split names"]), valid_py]),  # type: ignore[arg-type]
            max_skills=2,
            preset="hybridskill",
        )
        self.assertGreaterEqual(len(hs_sk), 1)
        self.assertTrue(hs_sk[0]["fuzzer_passed"])

        cfg_hs = build_wb_method_config("hybridskill", "Delete my last email from nadia", preloaded_items=hs_sk)
        self.assertIn("skill_email_by_person", cfg_hs["prelude_code"])
        self.assertIn("[HYBRID_YIELD]", cfg_hs["system_prompt"])

        # Verify analyze_wb_directory produces clean markdown report using injectable non-`/tmp` temp dir
        with tempfile.TemporaryDirectory(dir=_resolve_test_tmpdir()) as tmp_s:
            scratch = Path(tmp_s)
            for m, ok in [("codeact", False), ("hybridskill", True)]:
                (scratch / f"{m}_episodes.jsonl").write_text(
                    json.dumps({
                        "task_id": "email_000",
                        "csv_domain": "email",
                        "template_id": "email_t00",
                        "method": m,
                        "success": ok,
                        "collateral_fail": not ok,
                        "unintended_mutations": 0 if ok else 1,
                        "executed_tool_calls": [],
                        "turns_used": 3,
                        "prompt_tokens": 1000,
                        "completion_tokens": 200,
                        "skill_calls": 1 if m == "hybridskill" else 0,
                        "yield_count": 0,
                        "yield_resolved": 0,
                        "silent_misexec_flag": False,
                        "wall_s": 1.0,
                    }) + "\n",
                    encoding="utf-8",
                )
            summary, md = analyze_wb_directory(scratch)
            self.assertEqual(summary["metrics"]["hybridskill"]["tgc_pct"], 100.0)
            self.assertIn("Per-Domain TGC (%) Breakdown", md)
            self.assertNotIn(" vs.", md)
            self.assertNotIn(" vs ", md)

    def test_06_lossless_none_tool_call_serialization_and_orthogonal_variants(self) -> None:
        # 1. Explicit `notes=None` in `add_customer` (where default is `notes=""`) must serialize `notes=None`
        #    and replay 1-to-1 with runtime DataFrame state (Codex Audit P2).
        sb_none = WorkBenchSandbox("customer_relationship_manager_000", "Add Sam with notes=None")
        sb_none.execute(
            'apis.customer_relationship_manager.add_customer("Sam NoneTest", "sam@atlas.com", "Lead", notes=None)'
        )
        self.assertEqual(len(sb_none.recorded_calls), 1)
        rec_call = sb_none.recorded_calls[0]
        self.assertIn("notes=None", rec_call)
        self.assertNotIn('notes="None"', rec_call)

        ok_rep, rep_norm = replay_workbench_actions(sb_none.recorded_calls)
        self.assertTrue(ok_rep)
        runtime_crm = sb_none.state.crm_data.iloc[-1]
        self.assertIsNone(runtime_crm["notes"])
        # Replaying recorded_calls against runtime state must evaluate to 100% match!
        ev_self = evaluate_workbench_state(sb_none.state, sb_none.recorded_calls, sb_none.recorded_calls)
        self.assertTrue(ev_self["success"], f"Expected lossless 1-to-1 replay match, got {ev_self}")
        self.assertEqual(ev_self["unintended_mutations"], 0)

        # Whereas omitting `notes` (default `notes=""`) differs from `notes=None`!
        ev_default_empty = evaluate_workbench_state(
            sb_none.state,
            ['customer_relationship_manager.add_customer.func(customer_name="Sam NoneTest", assigned_to_email="sam@atlas.com", status="Lead")'],
            sb_none.recorded_calls,
        )
        self.assertFalse(ev_default_empty["success"])

        # 2. Verify all 5 orthogonal experimental variants isolate their single factor cleanly!
        sample_instr = "Delete my last email from Nadia and check Sofia's CRM leads"
        cfg_full = build_wb_method_config("hybridskill", sample_instr, artifacts_dir=DEFAULT_ARTIFACTS_DIR)
        cfg_noguard = build_wb_method_config("hs_pure_noguard", sample_instr, artifacts_dir=DEFAULT_ARTIFACTS_DIR)
        cfg_raw_guard = build_wb_method_config("raw_plus_guard", sample_instr, artifacts_dir=DEFAULT_ARTIFACTS_DIR)
        cfg_soft = build_wb_method_config("hs_soft_only", sample_instr, artifacts_dir=DEFAULT_ARTIFACTS_DIR)
        cfg_hard = build_wb_method_config("hs_hard_only_nosoft", sample_instr, artifacts_dir=DEFAULT_ARTIFACTS_DIR)
        cfg_unrouted_fix = build_wb_method_config("hs_unrouted_fixed_notes", sample_instr, artifacts_dir=DEFAULT_ARTIFACTS_DIR)

        # (a) hs_pure_noguard: same K=3 routed skills, soft notes <= 5, zero-call completion guard DISABLED!
        self.assertEqual(cfg_noguard["selected_names"], cfg_full["selected_names"])
        self.assertNotIn("premature completion", cfg_noguard["system_prompt"])
        self.assertNotIn("13:00:00", cfg_noguard["system_prompt"])
        sb_ng = WorkBenchSandbox("email_000", sample_instr)
        sb_ng.execute(cfg_noguard["prelude_code"], record_as_prelude=True)
        obs_ng = sb_ng.execute("apis.supervisor.complete_task()")
        self.assertNotIn("[HYBRID_YIELD]", obs_ng)
        self.assertTrue(sb_ng.task_completed())

        # (b) raw_plus_guard: zero skills.*, zero hs_paginate, zero soft notes, completion guard ENABLED!
        self.assertEqual(cfg_raw_guard["selected_names"], [])
        self.assertEqual(cfg_raw_guard["extra_user_context"], "")
        sb_rg = WorkBenchSandbox("email_000", sample_instr)
        sb_rg.execute(cfg_raw_guard["prelude_code"], record_as_prelude=True)
        self.assertNotIn("skills", sb_rg.namespace)
        self.assertNotIn("hs_paginate", sb_rg.namespace)
        obs_rg = sb_rg.execute("apis.supervisor.complete_task()")
        self.assertIn("[HYBRID_YIELD]", obs_rg)
        self.assertFalse(sb_rg.task_completed())

        # (c) hs_soft_only: identical system_prompt + guard to Full HS, soft notes <= 5, ZERO compiled skills.*!
        self.assertEqual(cfg_soft["system_prompt"], BASE_WORKBENCH_SYSTEM_PROMPT + HYBRIDSKILL_WB_ADDENDUM)
        self.assertEqual(cfg_soft["selected_names"], [])
        self.assertNotIn("### Mounted HybridSkills", cfg_soft["extra_user_context"])
        self.assertIn("### Domain Judgment & Disambiguation Guardrails", cfg_soft["extra_user_context"])
        sb_so = WorkBenchSandbox("email_000", sample_instr)
        sb_so.execute(cfg_soft["prelude_code"], record_as_prelude=True)
        self.assertEqual(sb_so.namespace["skills"].list_skills(), [])

        # (d) hs_hard_only_nosoft: identical system_prompt + guard + K=3 skills to Full HS, ZERO soft notes!
        self.assertEqual(cfg_hard["system_prompt"], cfg_full["system_prompt"])
        self.assertEqual(cfg_hard["selected_names"], cfg_full["selected_names"])
        self.assertIn("### Mounted HybridSkills", cfg_hard["extra_user_context"])
        self.assertNotIn("Domain Judgment & Disambiguation Guardrails", cfg_hard["extra_user_context"])

        # (e) hs_unrouted_fixed_notes: mounts all M=12 compiled skills, system_prompt identical to Full HS, soft notes <= 6!
        self.assertEqual(len(cfg_unrouted_fix["selected_names"]), 12)
        self.assertEqual(cfg_unrouted_fix["system_prompt"], cfg_full["system_prompt"])
        note_lines = [
            ln for ln in cfg_unrouted_fix["extra_user_context"].split("### Domain Judgment")[1].splitlines()
            if ln.strip().startswith("- ")
        ]
        self.assertLessEqual(len(note_lines), 6)
        self.assertGreaterEqual(len(note_lines), 1)
        sb_none.close()
        sb_ng.close()
        sb_rg.close()
        sb_so.close()

    def test_07_subprocess_isolation_pagination_truncation_and_provenance(self) -> None:
        # 1. Subprocess OS & AST isolation: child_uid == 65534, chrooted == True (when root),
        #    dunder reflection `(1).__class__.__mro__` -> PermissionError, `import os`/`open` blocked,
        #    private tool attribute RPC blocked, timeout + auto-respawn
        with WorkBenchSandbox("email_000", "Isolation check") as sb:
            sb.execute(WB_RUNTIME_PRELUDE_CODE, record_as_prelude=True)
            first_pid = sb.child_pid
            self.assertGreater(first_pid, 0)
            self.assertNotEqual(first_pid, os.getpid())
            if os.geteuid() == 0:
                self.assertEqual(sb.child_uid, 65534)
                self.assertTrue(sb.chrooted)

            obs_mro = sb.execute("print((1).__class__.__mro__)")
            self.assertIn("PermissionError", obs_mro)

            obs_os = sb.execute("import os\nprint(os.environ)")
            self.assertIn("ImportError", obs_os)
            self.assertIn("blocked by subprocess sandbox policy", obs_os)

            obs_open = sb.execute("open('/etc/hosts', 'r')")
            self.assertIn("NameError", obs_open)

            obs_priv_tool = sb.execute("apis.supervisor._mark_completed_direct(answer='bypass')")
            self.assertIn("Error", obs_priv_tool)
            self.assertFalse(sb.task_completed())

            # Hard wall-clock timeout kills infinite loop in child and auto-respawns cleanly on next turn!
            t0 = time.perf_counter()
            obs_loop = sb.execute("while True:\n    pass", timeout_s=0.6)
            elapsed = time.perf_counter() - t0
            self.assertIn("TimeoutError", obs_loop)
            self.assertLess(elapsed, 4.0)

            obs_recover = sb.execute("print('RECOVERED:', callable(hs_paginate), 21 * 2)")
            self.assertIn("RECOVERED: True 42", obs_recover)
            self.assertNotEqual(sb.child_pid, first_pid)

            # 2. Codex H1: 6-email `!` local-part synthetic test (`5/5` regular + 6th `bang!@atlas.com`)
            #    PLUS saturated-leaf & mid-pagination RuntimeError/TypeError completeness tracking!
            obs_trunc = sb.execute(
                "import json as _j\n"
                "bang_rows = [\n"
                "    {'email_id': f'0000700{i}', 'sender/recipient': f'user_{ch}@atlas.com',\n"
                "     'sent_datetime': f'2023-11-08 1{i}:00:00', 'subject': 'hello', 'body': 'msg'}\n"
                "    for i, ch in enumerate(['a', 'b', 'c', 'd', 'e'])\n"
                "] + [{\n"
                "    'email_id': '00007005', 'sender/recipient': 'bang!@atlas.com',\n"
                "    'sent_datetime': '2023-11-08 09:00:00', 'subject': 'special', 'body': 'punct'\n"
                "}]\n"
                "def search_emails_bang(query='', date_min=None, date_max=None):\n"
                "    words = str(query or '').lower().split()\n"
                "    matched = [\n"
                "        r for r in bang_rows\n"
                "        if all(w in f\"{r['subject']} {r['body']} {r['sender/recipient']}\".lower() for w in words)\n"
                "        and (not date_min or r['sent_datetime'][:10] >= date_min)\n"
                "        and (not date_max or r['sent_datetime'][:10] <= date_max)\n"
                "    ]\n"
                "    matched.sort(key=lambda r: r['sent_datetime'], reverse=True)\n"
                "    return matched[:5]\n"
                "bang_res = hs_paginate(search_emails_bang, query='')\n"
                "def search_emails(query='', date_min=None, date_max=None):\n"
                "    return [\n"
                "        {'email_id': f'0000900{i}', 'sender/recipient': 'same@atlas.com',\n"
                "         'sent_datetime': '2023-11-08 10:00:00', 'subject': 'dup', 'body': 'dup'}\n"
                "        for i in range(5)\n"
                "    ]\n"
                "sat_res = hs_paginate(search_emails, query='')\n"
                "calls_made = [0]\n"
                "def search_events(query='', time_min=None, time_max=None):\n"
                "    calls_made[0] += 1\n"
                "    if calls_made[0] > 1:\n"
                "        raise TypeError('simulated mid-bisection TypeError')\n"
                "    return [{'event_id': f'0000800{i}', 'event_start': '2023-12-01 10:00:00'} for i in range(5)]\n"
                "err_res = hs_paginate(search_events, query='')\n"
                "ext_yield = hs_find_extremum(sat_res, key_fn=lambda x: x['email_id'])\n"
                "stg_yield = hs_stage_write(lambda **kw: 'ok', preview=err_res, confirm=False, event_id='00008001')\n"
                "print('TRUNC_META:', _j.dumps({\n"
                "    'bang_ids': sorted(r['email_id'] for r in bang_res),\n"
                "    'bang_complete': bang_res.complete,\n"
                "    'bang_truncated': bang_res.truncated,\n"
                "    'bang_exhaustive': bang_res.provably_exhaustive,\n"
                "    'sat_complete': sat_res.complete,\n"
                "    'sat_truncated': sat_res.truncated,\n"
                "    'sat_exhaustive': sat_res.provably_exhaustive,\n"
                "    'sat_unresolved_n': len(sat_res.unresolved_partitions),\n"
                "    'err_complete': err_res.complete,\n"
                "    'err_truncated': err_res.truncated,\n"
                "    'err_msg': err_res.pagination_error,\n"
                "    'ext_reason': ext_yield.get('reason'),\n"
                "    'stg_reason': stg_yield.get('reason'),\n"
                "}))"
            )
            self.assertIn("TRUNC_META: ", obs_trunc, f"Unexpected trunc output: {obs_trunc}")
            tm = json.loads(obs_trunc.split("TRUNC_META: ", 1)[1].splitlines()[0])
            self.assertEqual(tm["bang_ids"], [f"0000700{i}" for i in range(6)])
            self.assertTrue(tm["bang_complete"])
            self.assertFalse(tm["bang_truncated"])
            self.assertFalse(tm["bang_exhaustive"])
            self.assertFalse(tm["sat_complete"])
            self.assertTrue(tm["sat_truncated"])
            self.assertFalse(tm["sat_exhaustive"])
            self.assertGreaterEqual(tm["sat_unresolved_n"], 1)
            self.assertFalse(tm["err_complete"])
            self.assertTrue(tm["err_truncated"])
            self.assertIn("simulated mid-bisection TypeError", str(tm["err_msg"]))
            self.assertEqual(tm["ext_reason"], "truncated_pagination_incomplete")
            self.assertEqual(tm["stg_reason"], "truncated_pagination_incomplete")

        # 3. Fuzzer blocks `import os` & dunder reflection inside isolated child, AND all 12/12
        #    compiled HybridSkill functions in `artifacts_workbench/hybridskill_skills.json` pass!
        hostile_skill = '''
def skill_hostile(apis, q: str = ""):
    """Attempts forbidden import."""
    import os
    return os.listdir("/")
'''
        f_hostile = fuzz_validate_wb_skill(hostile_skill, "skill_hostile")
        self.assertFalse(f_hostile["passed"])
        self.assertNotEqual(f_hostile["stats"].get("last_child_pid"), os.getpid())
        if os.geteuid() == 0:
            self.assertEqual(f_hostile["stats"].get("last_child_uid"), 65534)
            self.assertTrue(f_hostile["stats"].get("last_chrooted"))

        wb_skills = json.loads((DEFAULT_ARTIFACTS_DIR / "hybridskill_skills.json").read_text(encoding="utf-8"))
        self.assertEqual(len(wb_skills), 12)
        for sk in wb_skills:
            vr = fuzz_validate_wb_skill(sk["code"], sk["name"])
            self.assertTrue(vr["passed"], f"Artifact skill {sk['name']} failed isolated fuzzer: {vr}")

        # 4. Orthogonal single-switch overrides, external-baseline override rejection (Codex H2),
        #    and `run_fingerprint` + foreign-fingerprint conflict enforcement (Codex H4)
        instr = "Delete my last email from Nadia"
        for ext_m in ("codeact", "awm", "wikiskill", "trove", "asi"):
            with self.assertRaises(ValueError):
                build_wb_method_config(ext_m, instr, artifacts_dir=DEFAULT_ARTIFACTS_DIR, override_write_stage=True)
            with self.assertRaises(ValueError):
                build_wb_method_config(ext_m, instr, artifacts_dir=DEFAULT_ARTIFACTS_DIR, override_guard=True)
            with self.assertRaises(ValueError):
                build_wb_method_config(ext_m, instr, artifacts_dir=DEFAULT_ARTIFACTS_DIR, override_prompt_mode="guard_only")

        c_base = build_wb_method_config("hybridskill", instr, artifacts_dir=DEFAULT_ARTIFACTS_DIR)
        c_only_noguard = build_wb_method_config(
            "hybridskill", instr, artifacts_dir=DEFAULT_ARTIFACTS_DIR, override_guard=False
        )
        c_only_nows = build_wb_method_config(
            "hybridskill", instr, artifacts_dir=DEFAULT_ARTIFACTS_DIR, override_write_stage=False
        )
        # Pure guard toggle keeps system_prompt & write_stage 100% identical!
        self.assertEqual(c_base["system_prompt_sha256"], c_only_noguard["system_prompt_sha256"])
        self.assertTrue(c_only_noguard["method_flags"]["write_stage"])
        self.assertFalse(c_only_noguard["method_flags"]["completion_guard"])
        self.assertNotEqual(c_base["prelude_sha256"], c_only_noguard["prelude_sha256"])
        # Pure write_stage toggle keeps system_prompt & completion_guard 100% identical!
        self.assertEqual(c_base["system_prompt_sha256"], c_only_nows["system_prompt_sha256"])
        self.assertTrue(c_only_nows["method_flags"]["completion_guard"])
        self.assertFalse(c_only_nows["method_flags"]["write_stage"])

        with tempfile.TemporaryDirectory(dir=_resolve_test_tmpdir()) as tmp_p:
            pdir = Path(tmp_p)
            ep_path = pdir / "hybridskill_episodes.jsonl"
            spec_a = {"benchmark": "WorkBench", "split": "dev_pilot", "method": "hybridskill", "method_flags": c_base["method_flags"]}
            spec_b = {"benchmark": "WorkBench", "split": "dev_pilot", "method": "hybridskill", "method_flags": c_only_noguard["method_flags"]}
            fp_a, done_a = verify_and_prepare_method_run(
                output_dir=pdir, method_name="hybridskill", episodes_path=ep_path, fingerprint_spec=spec_a
            )
            self.assertEqual(done_a, {})
            ep_path.write_text(json.dumps({"task_id": "email_000", "success": True, "run_fingerprint": fp_a}) + "\n", encoding="utf-8")
            fp_a2, done_a2 = verify_and_prepare_method_run(
                output_dir=pdir, method_name="hybridskill", episodes_path=ep_path, fingerprint_spec=spec_a
            )
            self.assertEqual(fp_a, fp_a2)
            self.assertIn("email_000", done_a2)
            with self.assertRaises(RuntimeError):
                verify_and_prepare_method_run(
                    output_dir=pdir, method_name="hybridskill", episodes_path=ep_path, fingerprint_spec=spec_b
                )
            # Even with allow_legacy_unfingerprinted_resume=True, foreign non-empty run_fingerprint MUST fail!
            (pdir / "run_config_hybridskill.json").unlink(missing_ok=True)
            with self.assertRaises(RuntimeError):
                verify_and_prepare_method_run(
                    output_dir=pdir,
                    method_name="hybridskill",
                    episodes_path=ep_path,
                    fingerprint_spec=spec_b,
                    allow_legacy_unfingerprinted_resume=True,
                )
            # Verify two-phase dry-run in `cmd_eval`: conflict on 2nd method writes ZERO config for 1st method!
            eval_dir = pdir / "two_phase_eval"
            eval_dir.mkdir(parents=True, exist_ok=True)
            (eval_dir / "hybridskill_episodes.jsonl").write_text(
                json.dumps({"task_id": "analytics_000", "success": True, "run_fingerprint": "foreign_fp_deadbeef"}) + "\n",
                encoding="utf-8",
            )
            eval_args = types.SimpleNamespace(
                split="dev_pilot",
                splits_path=str(DEFAULT_SPLITS_PATH),
                methods="codeact,hybridskill",
                limit=1,
                task_ids_file="",
                workers=1,
                max_turns=12,
                output_dir=str(eval_dir),
                artifacts_dir=str(DEFAULT_ARTIFACTS_DIR),
                base_url="https://api.openai.com/v1",
                model="gpt-6-luna",
                cache_dir=str(pdir / "cache"),
                ledger_path=str(pdir / "ledger.jsonl"),
                override_guard="",
                override_write_stage="",
                override_prompt_mode="",
                allow_legacy_resume=True,
            )
            with self.assertRaises(RuntimeError):
                cmd_eval(eval_args)
            self.assertFalse((eval_dir / "run_config_codeact.json").exists())
            self.assertFalse((eval_dir / "run_config_hybridskill.json").exists())

            # Verify `cmd_induce` rejects foreign `run_fingerprint` on train rollouts even with allow_legacy_resume!
            ind_rollouts = pdir / "train_rollouts.jsonl"
            ind_rollouts.write_text(
                json.dumps({"task_id": "analytics_000", "success": True, "run_fingerprint": "foreign_train_fp_123"}) + "\n",
                encoding="utf-8",
            )
            ind_args = types.SimpleNamespace(
                splits_path=str(DEFAULT_SPLITS_PATH),
                num_train=1,
                workers=1,
                max_turns=12,
                max_skills=2,
                methods="awm",
                rollouts_path=str(ind_rollouts),
                artifacts_dir=str(pdir / "ind_arts"),
                base_url="https://api.openai.com/v1",
                model="gpt-6-luna",
                cache_dir=str(pdir / "cache"),
                ledger_path=str(pdir / "ledger.jsonl"),
                skip_rollouts=False,
                allow_legacy_resume=True,
            )
            with self.assertRaises(RuntimeError):
                cmd_induce(ind_args)

            with self.assertRaises(ValueError):
                bad_p = pdir / "corrupt_episodes.jsonl"
                bad_p.write_text("{not_json}\n", encoding="utf-8")
                load_strict_episodes_jsonl(bad_p)

    def test_08_v2_clean_zero_domain_priors_generic_paginate_fuzzer_splits_and_controls(self) -> None:
        import hashlib
        import re

        # 1. Strict regex domain-cheat & negative-vocabulary audit across ALL v2 prompts, addenda, preludes & guards!
        cheat_re = re.compile(
            r"(?:"
            r"\b(?:email|emails|calendar|analytics|project_management|customer_relationship_manager|"
            r"company_directory|like_count|container|spotify|payment_cards|2023|histogram|"
            r"participant_email|search_emails|search_events|search_customers|search_tasks|"
            r"find_email_address|create_plot|travel_booking|access_token|USR|"
            r"gorilla_file_system|Technology|pressBrakePedal|IATA)\b"
            r"|13:00:00|14:00:00|09:00|18:00|duration\s*=\s*['\"]?90|most\s+popular|least\s+popular"
            r"|sender/recipient|\.pdf\b|(?<![A-Za-z])vs(?:\.|(?![A-Za-z]))"
            r")",
            re.IGNORECASE,
        )
        v2_compiler_msg = _build_wb_v2_compiler_prompt(
            cluster={"apps": ["ns_alpha", "ns_beta"], "variant": "cross_domain"},
            schema_ref="- apis.ns_alpha.list_items(query:str='')[READ][MAX 5 RESULTS/CALL]: Lists items.",
            examples_text="Example 1 [PASS] Instruction: Check items\nCode:\nres = hs_paginate(apis.ns_alpha.list_items)",
            existing_names=["skill_prev"],
            enable_yield=True,
        )[0]["content"]
        v2_soft_msg = _build_wb_v2_soft_notes_prompt(
            target_ns="ns_alpha",
            schema_ref="- apis.ns_alpha.list_items(query:str='')[READ]: Lists items.",
            pass_snips=[{"instruction": "Check items", "trace_code": "apis.ns_alpha.list_items()"}],
            fail_snips=[],
        )
        v2_text_surfaces = {
            "HYBRIDSKILL_WB_V2_CLEAN_ADDENDUM": HYBRIDSKILL_WB_V2_CLEAN_ADDENDUM,
            "HYBRIDSKILL_WB_V2_CLEAN_PURE_NOGUARD_ADDENDUM": HYBRIDSKILL_WB_V2_CLEAN_PURE_NOGUARD_ADDENDUM,
            "HYBRIDSKILL_WB_V2_CLEAN_NO_YIELD_ADDENDUM": HYBRIDSKILL_WB_V2_CLEAN_NO_YIELD_ADDENDUM,
            "HYBRIDSKILL_WB_V2_CLEAN_PRIMITIVES_ONLY_ADDENDUM": HYBRIDSKILL_WB_V2_CLEAN_PRIMITIVES_ONLY_ADDENDUM,
            "RAW_PLUS_GUARD_WB_V2_CLEAN_ADDENDUM": RAW_PLUS_GUARD_WB_V2_CLEAN_ADDENDUM,
            "WB_V2_ZERO_CALL_GUARD_HINT_WITH_SKILLS": WB_V2_ZERO_CALL_GUARD_HINT_WITH_SKILLS,
            "WB_V2_ZERO_CALL_GUARD_HINT_NO_SKILLS": WB_V2_ZERO_CALL_GUARD_HINT_NO_SKILLS,
            "WB_RUNTIME_PRELUDE_V2_CLEAN_CODE": WB_RUNTIME_PRELUDE_V2_CLEAN_CODE,
            "WB_GUARD_ONLY_PRELUDE_V2_CLEAN_CODE": WB_GUARD_ONLY_PRELUDE_V2_CLEAN_CODE,
            "v2_compiler_prompt": v2_compiler_msg,
            "v2_soft_notes_prompt": v2_soft_msg,
        }
        for label, txt in v2_text_surfaces.items():
            m = cheat_re.search(txt)
            self.assertIsNone(m, f"Forbidden domain-cheat token `{m.group(0) if m else ''}` found in `{label}`!")

        # 2. Pruned dead functions (`hs_find_extremum`, `hs_stage_write`), preview cap <= 4,
        #    clean `G_comp` stdout, and separate `skill_yield_count` / `guard_intercept_count`!
        with WorkBenchSandbox("email_000", "V2 prelude & guard test") as sb_v2:
            sb_v2.execute(WB_RUNTIME_PRELUDE_V2_CLEAN_CODE, record_as_prelude=True)
            self.assertNotIn("hs_find_extremum", sb_v2.namespace)
            self.assertNotIn("hs_stage_write", sb_v2.namespace)
            self.assertIn("hs_paginate", sb_v2.namespace)

            # Turn-1 zero-tool-call premature completion triggers clean G_comp (`guard_intercept_count == 1`)
            obs_g = sb_v2.execute("apis.supervisor.complete_task()")
            self.assertIn("[HYBRID_YIELD]", obs_g)
            self.assertFalse(sb_v2.task_completed())
            self.assertIsNone(cheat_re.search(obs_g), f"G_comp leaked domain cheat in stdout: {obs_g}")

            # Skill yield with 7 candidates caps stdout preview at 4 (`[0]..[3]`, omits `[4]..[6]`)
            obs_y = sb_v2.execute("hs_yield('ambiguous_entity', [f'cand_{i}' for i in range(7)], 'Disambiguate entity')")
            self.assertIn("  [0] ", obs_y)
            self.assertIn("  [3] ", obs_y)
            self.assertNotIn("  [4] ", obs_y)
            self.assertIn("3 more candidates omitted; call cp = hs_resume('cp_2') to inspect all 7", obs_y)
            obs_r = sb_v2.execute("print('RESUMED_LEN:', len(hs_resume('cp_2')['candidates']))")
            self.assertIn("RESUMED_LEN: 7", obs_r)

            snap_counts = sb_v2.get_state(["_hs_skill_yield_count", "_hs_guard_intercept_count"])
            self.assertEqual(snap_counts["_hs_guard_intercept_count"], 1)
            self.assertEqual(snap_counts["_hs_skill_yield_count"], 1)

            # Generic schema-introspective `hs_paginate` (`0` hardcoded tool names / enums / dates):
            # verifies 500/500 inbox, 300/300 calendar, 200/200 CRM, 300/300 PM, + 6-item `!` local-part!
            obs_pag = sb_v2.execute(
                "import json as _j\n"
                "em = hs_paginate(apis.email.search_emails, query='')\n"
                "cal = hs_paginate(apis.calendar.search_events, query='')\n"
                "crm_all = hs_paginate(apis.customer_relationship_manager.search_customers)\n"
                "crm_q = hs_paginate(apis.customer_relationship_manager.search_customers, status='qualified')\n"
                "pm_all = hs_paginate(apis.project_management.search_tasks)\n"
                "bang_rows = [\n"
                "    {'email_id': f'0000700{i}', 'sender/recipient': f'user_{ch}@atlas.com',\n"
                "     'sent_datetime': f'2023-11-08 1{i}:00:00', 'subject': 'hello', 'body': 'msg'}\n"
                "    for i, ch in enumerate(['a', 'b', 'c', 'd', 'e'])\n"
                "] + [{'email_id': '00007005', 'sender/recipient': 'bang!@atlas.com',\n"
                "      'sent_datetime': '2023-11-08 09:00:00', 'subject': 'special', 'body': 'punct'}]\n"
                "def custom_fetch(query='', date_min=None, date_max=None):\n"
                "    words = str(query or '').lower().split()\n"
                "    m = [r for r in bang_rows if all(w in f\"{r['subject']} {r['body']} {r['sender/recipient']}\".lower() for w in words)\n"
                "         and (not date_min or r['sent_datetime'][:10] >= date_min)\n"
                "         and (not date_max or r['sent_datetime'][:10] <= date_max)]\n"
                "    m.sort(key=lambda r: r['sent_datetime'], reverse=True)\n"
                "    return m[:5]\n"
                "bang = hs_paginate(custom_fetch, query='')\n"
                "print('V2_PAG:', _j.dumps({\n"
                "    'em_n': len(em), 'em_comp': em.complete, 'em_exh': em.provably_exhaustive,\n"
                "    'cal_n': len(cal), 'cal_comp': cal.complete, 'cal_exh': cal.provably_exhaustive,\n"
                "    'crm_n': len(crm_all), 'crm_comp': crm_all.complete, 'crm_q_ok': len(crm_q) > 0,\n"
                "    'pm_n': len(pm_all), 'pm_comp': pm_all.complete,\n"
                "    'bang_ids': sorted(r['email_id'] for r in bang), 'bang_comp': bang.complete,\n"
                "}))"
            )
            self.assertIn("V2_PAG: ", obs_pag, f"Unexpected v2 pagination output: {obs_pag}")
            pm = json.loads(obs_pag.split("V2_PAG: ", 1)[1].splitlines()[0])
            self.assertEqual(pm["em_n"], 500)
            self.assertTrue(pm["em_comp"])
            self.assertFalse(pm["em_exh"])
            self.assertEqual(pm["cal_n"], 300)
            self.assertTrue(pm["cal_comp"])
            self.assertTrue(pm["cal_exh"])
            self.assertEqual(pm["crm_n"], 200)
            self.assertTrue(pm["crm_comp"])
            self.assertTrue(pm["crm_q_ok"])
            self.assertEqual(pm["pm_n"], 300)
            self.assertTrue(pm["pm_comp"])
            self.assertEqual(pm["bang_ids"], [f"0000700{i}" for i in range(6)])
            self.assertTrue(pm["bang_comp"])

        # 3. Episode telemetry records separate `skill_yield_count` and `guard_intercept_count`
        cfg_v2_rg = build_wb_method_config("raw_plus_guard", "Check tasks", v2_clean=True)
        ep_rg = run_workbench_episode(
            task_id="email_000",
            method_name="raw_plus_guard",
            client=_StubClient([  # type: ignore[arg-type]
                "```python\napis.supervisor.complete_task()\n```",
                "```python\nprint(apis.email.search_emails(query='nadia'))\napis.supervisor.complete_task()\n```",
            ]),
            system_prompt=cfg_v2_rg["system_prompt"],
            prelude_code=cfg_v2_rg["prelude_code"],
            max_turns=3,
        )
        self.assertEqual(ep_rg.guard_intercept_count, 1)
        self.assertEqual(ep_rg.skill_yield_count, 0)
        self.assertEqual(ep_rg.yield_count, 1)

        # 4. Support-gated (`n_pos >= 2, n_total >= 4`) + schema-validated soft notes & multi-leaf fuzzer (`v2_clean=True`)
        schemas = load_workbench_api_schemas()
        sparse_and_rich_train = [
            # `analytics`: only 1 win / 2 total -> fails support gate (`n_pos < 2, n_total < 4`) -> 0 LLM calls when pruned!
            {"task_id": "analytics_002", "success": True, "trajectory": [{"turn": 1, "task_instruction": "Count visits", "code": "apis.analytics.total_visits_count()", "observation": "{}"}]},
            {"task_id": "analytics_029", "success": False, "trajectory": [{"turn": 1, "task_instruction": "Plot visits", "code": "apis.analytics.create_plot()", "observation": "err"}]},
            # `email`: 2 wins / 4 total -> passes support gate -> runs contrastive LLM + schema validation!
            {"task_id": "email_003", "success": True, "trajectory": [{"turn": 1, "task_instruction": "Search Nadia", "code": "apis.email.search_emails(query='nadia')", "observation": "[]"}]},
            {"task_id": "email_009", "success": True, "trajectory": [{"turn": 1, "task_instruction": "Search Sam", "code": "apis.email.search_emails(query='sam')", "observation": "[]"}]},
            {"task_id": "email_014", "success": False, "trajectory": [{"turn": 1, "task_instruction": "Delete", "code": "apis.email.delete_email()", "observation": "err"}]},
            {"task_id": "email_021", "success": False, "trajectory": [{"turn": 1, "task_instruction": "Send", "code": "apis.email.send_email()", "observation": "err"}]},
        ]
        stub_notes_pruned = _StubClient([
            json.dumps([
                "Call `apis.email.fake_nonexistent_tool()` first.",
                "Authenticate with `access_token` before calling `apis.email.search_emails`.",
                "Pass `YYYY-MM-DD` dates to `date_min`/`date_max` in `apis.email.search_emails`.",
            ])
        ])
        pruned_map = _induce_wb_soft_notes(
            sparse_and_rich_train, schemas, stub_notes_pruned, v2_clean=True, prune_soft_notes=True  # type: ignore[arg-type]
        )
        # Only 1 LLM call made (for `email`; `analytics` used deterministic schema-grounded fallback!)
        self.assertEqual(stub_notes_pruned._idx, 1)
        self.assertGreaterEqual(len(pruned_map["analytics"]), 1)
        self.assertEqual(
            pruned_map["email"],
            ["Pass `YYYY-MM-DD` dates to `date_min`/`date_max` in `apis.email.search_emails`."],
        )

        # Multi-leaf + non-None optional kwarg fuzzer (`v2_clean=True`)
        bad_opt_kw_skill = '''
def skill_opt_kw_bug(apis, query: str = "", include_extra: bool = False):
    """Apps: email
    Buggy optional branch `if include_extra:` accesses hallucinated key `sender_address`."""
    rows = hs_paginate(apis.email.search_emails, query=query)
    if include_extra:
        return [r["sender_address"] for r in rows]
    return rows
'''
        f_opt_v2 = fuzz_validate_wb_skill(bad_opt_kw_skill, "skill_opt_kw_bug", v2_clean=True)
        self.assertFalse(f_opt_v2["passed"])
        self.assertIn("sender_address", " | ".join(f_opt_v2["issues"]))

        bad_dup_skill = '''
def skill_dup_multileaf(apis, query: str = ""):
    """Apps: email
    Concatenates overlapping pages without deduplication."""
    rows = hs_paginate(apis.email.search_emails, query=query)
    return list(rows) + list(rows[:1])
'''
        f_dup_v2 = fuzz_validate_wb_skill(bad_dup_skill, "skill_dup_multileaf", v2_clean=True)
        self.assertFalse(f_dup_v2["passed"])
        self.assertIn("duplicate record IDs", " | ".join(f_dup_v2["issues"]))

        clean_v2_skill = '''
def skill_clean_v2_crm(apis, status: str | None = None, include_count: bool = False):
    """Apps: customer_relationship_manager
    Truncation-free CRM lookup with optional summary flag."""
    rows = hs_paginate(apis.customer_relationship_manager.search_customers, status=status)
    if include_count:
        return {"count": len(rows), "customers": list(rows)}
    return list(rows)
'''
        f_ok_v2 = fuzz_validate_wb_skill(clean_v2_skill, "skill_clean_v2_crm", v2_clean=True)
        self.assertTrue(f_ok_v2["passed"], f"Expected clean v2 skill to pass, got: {f_ok_v2}")
        self.assertTrue(f_ok_v2["stats"]["multileaf_passed"])

        # 5. Expanded splits (`test_remaining420`, `test_all600`), nested `train_fraction` (`0.25 < 0.50 < 1.0`),
        #    auto `v2_clean` detection, 100% v1 backward compatibility, and all 6 new control presets!
        splits_bytes_before = DEFAULT_SPLITS_PATH.read_bytes()
        s_train = set(load_workbench_split_ids("train"))
        s_dev = set(load_workbench_split_ids("dev_pilot"))
        s_test180 = set(load_workbench_split_ids("test_full"))
        s_rem420 = set(load_workbench_split_ids("test_remaining420"))
        s_all600 = set(load_workbench_split_ids("test_all600"))
        self.assertEqual(len(s_rem420), 420)
        self.assertEqual(len(s_all600), 600)
        self.assertEqual(len(s_rem420 & (s_train | s_dev | s_test180)), 0)
        self.assertEqual(len((s_train | s_dev) & s_all600), 0)
        self.assertEqual(s_test180 | s_rem420, s_all600)
        self.assertEqual(DEFAULT_SPLITS_PATH.read_bytes(), splits_bytes_before)

        train_list = load_workbench_split_ids("train")
        sub_25 = subsample_wb_train_ids(train_list, 0.25)
        sub_50 = subsample_wb_train_ids(train_list, 0.50)
        sub_100 = subsample_wb_train_ids(train_list, 1.0)
        self.assertEqual(len(sub_25), 15)
        self.assertEqual(len(sub_50), 30)
        self.assertEqual(len(sub_100), 60)
        self.assertTrue(set(sub_25).issubset(set(sub_50)))
        self.assertTrue(set(sub_50).issubset(set(sub_100)))

        # Auto-detection of v2_clean from path or manifest, while v1 `artifacts_workbench` stays v1 (`False`)
        self.assertFalse(resolve_wb_v2_clean(DEFAULT_ARTIFACTS_DIR))
        self.assertTrue(resolve_wb_v2_clean(ROOT_DIR / "artifacts_workbench_v2"))
        with tempfile.TemporaryDirectory(dir=_resolve_test_tmpdir()) as tmp_v2:
            v2_dir = Path(tmp_v2) / "custom_clean_arts"
            v2_dir.mkdir(parents=True, exist_ok=True)
            (v2_dir / "manifest.json").write_text(json.dumps({"schema_version": "v2_clean"}), encoding="utf-8")
            self.assertTrue(resolve_wb_v2_clean(v2_dir))

        sample_q = "Delete my last email from Nadia and check Sofia's CRM leads"
        cfg_v1_hs = build_wb_method_config("hybridskill", sample_q, artifacts_dir=DEFAULT_ARTIFACTS_DIR)
        self.assertNotIn("v2_clean", cfg_v1_hs["method_flags"])

        cfg_prim = build_wb_method_config("hs_primitives_only", sample_q, v2_clean=True)
        self.assertEqual(cfg_prim["selected_names"], [])
        self.assertEqual(cfg_prim["extra_user_context"], "")
        self.assertFalse(cfg_prim["method_flags"]["completion_guard"])
        self.assertTrue(cfg_prim["method_flags"]["v2_clean"])

        for routed_ctrl in ("awm_routed", "wikiskill_routed", "trove_routed", "asi_routed"):
            c_rc = build_wb_method_config(routed_ctrl, sample_q, artifacts_dir=DEFAULT_ARTIFACTS_DIR)
            self.assertLessEqual(len(c_rc["selected_names"]), 3)
            self.assertEqual(c_rc["method_flags"]["routing_mode"], "app_gated_top3")
            with self.assertRaises(ValueError):
                build_wb_method_config(routed_ctrl, sample_q, artifacts_dir=DEFAULT_ARTIFACTS_DIR, override_guard=True)

        v2_mock_items = [{
            "name": "skill_clean_v2_crm",
            "apps": ["customer_relationship_manager"],
            "signature": "skill_clean_v2_crm(apis, status: str | None = None)",
            "docstring": "Apps: customer_relationship_manager\nClean CRM lookup.",
            "code": clean_v2_skill.strip(),
            "soft_notes": ["Pruned schema-validated CRM note."],
            "unpruned_soft_notes": ["Unpruned raw contrastive CRM note."],
            "schema_version": "v2_clean",
        }]
        cfg_pruned = build_wb_method_config("hybridskill", sample_q, preloaded_items=v2_mock_items)
        cfg_unpruned = build_wb_method_config("hs_unpruned_soft_notes", sample_q, preloaded_items=v2_mock_items)
        self.assertTrue(cfg_pruned["method_flags"]["v2_clean"])
        self.assertIn("Pruned schema-validated CRM note.", cfg_pruned["extra_user_context"])
        self.assertIn("Unpruned raw contrastive CRM note.", cfg_unpruned["extra_user_context"])
        self.assertEqual(cfg_pruned["prelude_sha256"], cfg_unpruned["prelude_sha256"])
        self.assertEqual(
            hashlib.sha256(DEFAULT_SPLITS_PATH.read_bytes()).hexdigest(),
            hashlib.sha256(splits_bytes_before).hexdigest(),
        )

    @unittest.skipUnless(os.environ.get("RUN_LIVE_LLM_TESTS") == "1", "Live LLM smoke test disabled in offline suite")
    def test_09_optional_live_llm_smoke(self) -> None:
        from hybridskill.client import LLMClient, LLMConfig
        client = LLMClient(LLMConfig(model="gpt-6-luna", base_url="https://api.openai.com/v1"))
        resp = client.chat([{"role": "user", "content": "Reply with ```python\nprint(1)\n```"}], max_tokens=32)
        self.assertTrue(bool(resp.text))


if __name__ == "__main__":
    unittest.main(verbosity=2)
