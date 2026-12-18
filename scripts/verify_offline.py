#!/usr/bin/env python3
"""Offline verification suite for HyCoM core mechanisms, safety sandbox, splits, and memory banks.

Runs cleanly with zero paid LLM API calls and without requiring external benchmark checkouts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from hybridskill.baselines import build_method_config
from hybridskill.client import LLMClient, LLMConfig
from hybridskill.concurrency import acquire_global_cpu_slot
from hybridskill.fuzzer import fuzz_validate_skill
from hybridskill.router import infer_instruction_apps, select_top_k_skills
from hybridskill.skill_runtime import RUNTIME_PRELUDE_CODE
from hybridskill.subprocess_sandbox import SubprocessREPLSandbox


class TestHyCoMOfflineSuite(unittest.TestCase):
    def test_memory_bank_schema_and_36_operators(self) -> None:
        total_ops = 0
        for bench in ("appworld", "workbench", "bfcl"):
            bank_path = ROOT_DIR / "memory_banks" / "gpt6_luna" / bench / "hybridskill_skills.json"
            self.assertTrue(bank_path.exists(), f"Missing encoded operator bank: {bank_path}")
            data = json.loads(bank_path.read_text(encoding="utf-8"))
            skills = data if isinstance(data, list) else data.get("skills", [])
            self.assertEqual(len(skills), 12, f"Expected 12 symbolic operators in {bench}, got {len(skills)}")
            total_ops += len(skills)
            for item in skills:
                self.assertIn("name", item)
                self.assertIn("code", item)
                if bench == "appworld":
                    res = fuzz_validate_skill(item["code"], item["name"])
                    self.assertTrue(res["passed"], f"Encoded operator {item['name']} failed verification: {res}")
        self.assertEqual(total_ops, 36)

    def test_context_adaptive_addressing_and_unseen_isolation(self) -> None:
        aw_dir = ROOT_DIR / "memory_banks" / "gpt6_luna" / "appworld"
        skills = json.loads((aw_dir / "hybridskill_skills.json").read_text(encoding="utf-8"))
        items = skills if isinstance(skills, list) else skills.get("skills", [])
        inferred = infer_instruction_apps("Find my most liked song in Spotify playlists")
        self.assertIn("spotify", inferred)
        selected = select_top_k_skills("Find my most liked song in Spotify playlists", items, k=3)
        self.assertLessEqual(len(selected), 3)
        self.assertGreaterEqual(len(selected), 1)
        self.assertTrue(any("spotify" in (s.get("apps") or [s.get("app", "")]) for s in selected))

        # Two-tier subspace filter injects zero operators on unseen domains
        unseen_query = "Check flight reservations inside an unseen airlines portal"
        self.assertEqual(infer_instruction_apps(unseen_query), [])
        cfg = build_method_config("hybridskill", unseen_query, artifacts_dir=str(aw_dir))
        self.assertEqual(cfg["selected_names"], [])

    def test_fuzzer_rejects_truncation_and_unsafe_code(self) -> None:
        bad_trunc = """
def op_bad_page0(apis, query="test"):
    \"\"\"Only fetches page 0.\"\"\"
    tok = hs_get_token(apis, "spotify")
    return apis.spotify.search_songs(query=query, page_index=0, access_token=tok)
"""
        r1 = fuzz_validate_skill(bad_trunc, "op_bad_page0")
        self.assertFalse(r1["passed"])

        bad_import = """
def op_unsafe(apis):
    \"\"\"Attempts forbidden import.\"\"\"
    import os
    return os.getcwd()
"""
        r2 = fuzz_validate_skill(bad_import, "op_unsafe")
        self.assertFalse(r2["passed"])

    def test_subprocess_sandbox_isolation_and_buffering(self) -> None:
        cache_dir = ROOT_DIR / "cache" / ".verify_tmp"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HYBRIDSKILL_TEST_TMPDIR"] = str(cache_dir)
        sbx = SubprocessREPLSandbox(
            apis_spec={"dynamic_all": True},
            tool_dispatcher=lambda *a, **k: ([], ""),
            auto_print_last_expr=False,
        )
        try:
            out_init = sbx.execute(RUNTIME_PRELUDE_CODE, record_as_prelude=True)
            self.assertNotIn("Traceback", out_init)
            out_iso = sbx.execute("import os\nprint('BAD')")
            self.assertNotIn("BAD", out_iso)
            out_refl = sbx.execute("print(object.__subclasses__())")
            self.assertIn("PermissionError", out_refl)
            out_buf = sbx.execute(
                "cp = hs_yield('tie_candidates', [{'id': 1}, {'id': 2}], 'Disambiguate target')\n"
                "resumed = hs_resume(cp['checkpoint_id'])\n"
                "print('BUF_LEN:', len(resumed['candidates']))"
            )
            self.assertIn("[HYBRID_YIELD] checkpoint_id=cp_1", out_buf)
            self.assertIn("BUF_LEN: 2", out_buf)
        finally:
            sbx.close()

    def test_client_config_validation_and_temperature_zero(self) -> None:
        with self.assertRaises(ValueError):
            LLMClient(LLMConfig(model="gpt-6-luna", base_url="https://api.openai.com/v1", temperature=0.7))
        with self.assertRaises(ValueError):
            LLMClient(LLMConfig(model="gpt-6-luna", base_url="http://example.com/v1", temperature=0.0))

    def test_disjoint_split_manifests(self) -> None:
        for cfg in ("bfcl_splits.json", "workbench_splits.json"):
            p = ROOT_DIR / "configs" / cfg
            d = json.loads(p.read_text(encoding="utf-8"))
            s = d["splits"]
            tr = set(s["train"])
            dv = set(s["dev_pilot"])
            te = set(s["test_full"])
            self.assertTrue(len(tr) > 0 and len(dv) > 0 and len(te) > 0)
            self.assertEqual(tr & dv, set())
            self.assertEqual(tr & te, set())
            self.assertEqual(dv & te, set())

    def test_cpu_concurrency_guard_reentrant(self) -> None:
        lock_dir = ROOT_DIR / "cache" / ".verify_tmp" / "cpu_slots"
        lock_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HYBRIDSKILL_LOCK_DIR"] = str(lock_dir)
        with acquire_global_cpu_slot() as s1:
            with acquire_global_cpu_slot() as s2:
                self.assertEqual(s1, s2)
                self.assertIn(s1, (0, 1))


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestHyCoMOfflineSuite)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
