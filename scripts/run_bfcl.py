#!/usr/bin/env python3
"""BFCL v4 Multi-Turn runner: zero-leakage splits, train induction, evaluation, and gate analysis.

Modes:
  - `splits`  : Generate & verify `<repo>/configs/bfcl_splits.json` (`seed=42`).
  - `induce`  : Collect `train` (`45` episodes) `codeact` rollouts (`load_ground_truth=False`)
                and induce `awm`, `wikiskill`, `trove`, `asi`, and `hybridskill` into
                `<repo>/memory_banks/gpt6_luna/bfcl/` with SHA256 `manifest.json`.
  - `eval`    : Run `dev_pilot` (`30` episodes) or `test_full` (`150` episodes) across the
                6 Main-Table methods (`--workers 1` default during Pilot, capped `<= 2`),
                atomically checkpointing `<method>_episodes.jsonl` and writing `summary.json` + `report.md`.
  - `analyze` : Compute 6-method metrics, `base`/`miss_param`/`miss_func` breakdown, exact McNemar p,
                and Holm-Bonferroni adjusted p from an `<output_dir>`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
from math import comb
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import types
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

_INJECTED_TMP_DIR = os.environ.get("HYBRIDSKILL_TEST_TMPDIR", "").strip()
CACHE_TMP_DIR = Path(_INJECTED_TMP_DIR) if _INJECTED_TMP_DIR else (ROOT_DIR / "cache" / ".tmp")
try:
    CACHE_TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TMPDIR", str(CACHE_TMP_DIR))
except OSError:
    pass

if "appworld" not in sys.modules and importlib.util.find_spec("appworld") is None:
    _aw_stub = types.ModuleType("appworld")
    _aw_stub.__path__ = []  # type: ignore[attr-defined]
    _aw_stub.AppWorld = object  # type: ignore[attr-defined]
    _aw_stub.load_task_ids = lambda *_a, **_k: []  # type: ignore[attr-defined]
    _aw_eval_stub = types.ModuleType("appworld.evaluator")
    _aw_eval_stub.evaluate_task = lambda *_a, **_k: None  # type: ignore[attr-defined]
    sys.modules["appworld"] = _aw_stub
    sys.modules["appworld.evaluator"] = _aw_eval_stub

from hybridskill.client import LLMClient, LLMConfig  # noqa: E402
from hybridskill.concurrency import enforce_low_cpu_priority  # noqa: E402
from hybridskill.provenance import (  # noqa: E402
    check_method_run_compatibility,
    compute_run_fingerprint,
    load_strict_episodes_jsonl,
    resolve_git_head_sha,
    sha256_file_if_exists,
    sha256_json_canonical,
    verify_and_prepare_method_run,
    write_method_run_config,
)
from hybridskill.envs.bfcl_env import (  # noqa: E402
    ABLATION_METHODS,
    ALL_BFCL_METHODS,
    BASE_BFCL_SYSTEM_PROMPT,
    BFCL_ALL_CATEGORIES,
    BFCL_ARTIFACT_FILENAMES,
    BFCL_CATEGORIES,
    BFCL_CLASS_TO_APP,
    BFCL_METHOD_LABELS,
    DEFAULT_SPLITS_PATH,
    EXTERNAL_BFCL_BASELINES,
    MAIN_TABLE_METHODS,
    ORTHOGONAL_ABLATION_METHODS,
    V2_CONTROL_METHODS,
    audit_bfcl_same_prompt_round0,
    build_bfcl_method_config,
    compile_bfcl_hybrid_skills,
    evaluate_bfcl_episode,
    generate_bfcl_splits,
    get_bfcl_method_fingerprint_digests,
    induce_bfcl_asi,
    induce_bfcl_awm,
    induce_bfcl_trove,
    induce_bfcl_wikiskill,
    is_bfcl_v2_clean_mode,
    load_bfcl_entry_by_id,
    load_bfcl_method_artifacts,
    load_bfcl_splits,
    resolve_bfcl_split_ids,
    run_bfcl_episode,
    subsample_bfcl_train_results,
)

INDUCIBLE_METHODS: tuple[str, ...] = (
    "awm",
    "wikiskill",
    "trove",
    "asi",
    "hybridskill",
    "hs_no_fuzzer",
    "hs_no_yield",
    "hs_no_write_stage",
    "hs_unpruned_soft_notes",
)


# ---------------------------------------------------------------------------
# Atomic JSONL Checkpointing & Statistical Helpers
# ---------------------------------------------------------------------------

def load_completed_records(
    jsonl_path: Path,
    *,
    expected_run_fingerprint: str | None = None,
) -> dict[str, dict[str, Any]]:
    return load_strict_episodes_jsonl(
        jsonl_path,
        require_Exists=False,
        expected_run_fingerprint=expected_run_fingerprint,
    )


def append_jsonl_atomic(jsonl_path: Path, record: dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def write_artifact_json(path: Path, payload: Any) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, path)
    return {
        "file": path.name,
        "sha256": hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
        "bytes": len(serialized.encode("utf-8")),
        "count": len(payload) if isinstance(payload, list) else 1,
    }


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    n = b + c
    if n == 0 or b == c:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def holm_bonferroni_adjust(pvals: dict[str, float]) -> dict[str, float]:
    if not pvals:
        return {}
    ordered = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(ordered)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(ordered):
        scaled = min(1.0, float(p) * (m - idx))
        running_max = max(running_max, scaled)
        adj[name] = float(f"{running_max:.12g}")
    return adj


def _fmt_pval(val: Any) -> str:
    if val is None:
        return "-"
    p = float(val)
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


# ---------------------------------------------------------------------------
# Worker Functions (`spawn` safe, `nice=15`, `acquire_global_cpu_slot` inside `run_bfcl_episode`)
# ---------------------------------------------------------------------------

def _train_rollout_worker(job: dict[str, Any]) -> dict[str, Any]:
    enforce_low_cpu_priority()
    tid = str(job["task_id"])
    run_fp = str(job.get("run_fingerprint") or "")
    run_id = str(job.get("run_id") or f"bfcl_train_codeact_{run_fp[:12]}")
    client = LLMClient(
        LLMConfig(
            base_url=job["base_url"],
            model=job["model"],
            temperature=0.0,
            reasoning_effort="none",
            cache_dir=job["cache_dir"],
            ledger_path=job["ledger_path"],
            run_id=run_id,
            task_id=tid,
        )
    )
    # Run strictly with load_ground_truth_for_eval=False during agent execution!
    ep = run_bfcl_episode(
        entry_id=tid,
        method_name="train_codeact",
        client=client,
        system_prompt=BASE_BFCL_SYSTEM_PROMPT,
        prelude_code="",
        extra_user_context="",
        max_steps_per_turn=job["max_steps_per_turn"],
        load_ground_truth_for_eval=False,
        run_fingerprint=run_fp,
    )
    rec = ep.to_dict()
    # Grade post-hoc on train solely to populate `success` / `turn_pass_rate` booleans (never storing GT calls!)
    t_entry = load_bfcl_entry_by_id(tid, load_ground_truth=False)
    gt_entry = load_bfcl_entry_by_id(tid, load_ground_truth=True)
    ev = evaluate_bfcl_episode(
        test_entry=t_entry,
        ground_truth_turns=gt_entry["ground_truth"],
        recorded_calls_by_turn=rec["recorded_calls_by_turn"],
        method_name="train_codeact",
    )
    rec["success"] = bool(ev["success"])
    rec["num_turns_passed"] = int(ev["num_turns_passed"])
    rec["turn_pass_rate"] = float(ev["turn_pass_rate"])
    rec["collateral_fail"] = bool(ev["collateral_fail"])
    rec["error_type"] = str(ev["error_type"])
    return rec


def _eval_episode_worker(job: dict[str, Any]) -> dict[str, Any]:
    enforce_low_cpu_priority()
    tid = str(job["task_id"])
    method = str(job["method"])
    run_fp = str(job.get("run_fingerprint") or "")
    run_id = str(job.get("run_id") or f"bfcl_{job.get('split', 'eval')}_{method}_{run_fp[:12]}")
    v2_flag = job.get("v2_clean")
    entry = load_bfcl_entry_by_id(tid, load_ground_truth=False)
    q0 = ""
    if entry.get("question") and entry["question"][0]:
        q0 = str(entry["question"][0][0].get("content") or "")

    eff_v2 = is_bfcl_v2_clean_mode(artifacts_dir=job["artifacts_dir"], v2_clean=v2_flag)
    # In `v2_clean` mode on HybridSkill/routed variants, NEVER pass `entry["involved_classes"]`!
    use_non_oracle = eff_v2 and method not in EXTERNAL_BFCL_BASELINES
    cfg = build_bfcl_method_config(
        method_name=method,
        involved_classes=(None if use_non_oracle else entry["involved_classes"]),
        first_turn_query=q0,
        artifacts_dir=job["artifacts_dir"],
        override_guard=job.get("override_guard"),
        override_write_stage=job.get("override_write_stage"),
        override_prompt_mode=job.get("override_prompt_mode"),
        v2_clean=eff_v2,
    )
    exp_prompt_sha = job.get("expected_system_prompt_sha256")
    exp_prelude_tpl_sha = job.get("expected_prelude_template_sha256")
    exp_flags = job.get("expected_method_flags")
    if exp_prompt_sha and cfg["system_prompt_sha256"] != exp_prompt_sha:
        raise RuntimeError(f"Worker system_prompt_sha256 mismatch on `{method}` / `{tid}`.")
    if exp_prelude_tpl_sha and cfg["base_prelude_template_sha256"] != exp_prelude_tpl_sha:
        raise RuntimeError(f"Worker base_prelude_template_sha256 mismatch on `{method}` / `{tid}`.")
    if exp_flags is not None and cfg["method_flags"] != exp_flags:
        raise RuntimeError(f"Worker method_flags mismatch on `{method}` / `{tid}`.")

    client = LLMClient(
        LLMConfig(
            base_url=job["base_url"],
            model=job["model"],
            temperature=0.0,
            reasoning_effort="none",
            cache_dir=job["cache_dir"],
            ledger_path=job["ledger_path"],
            run_id=run_id,
            task_id=tid,
        )
    )
    ta_cfg = cfg.get("turn_adaptive_config")
    # When `ta_cfg` is active, pass `base_prelude_template` (base runtime only) so `run_bfcl_episode`
    # mounts Turn-0..M-1 skills incrementally from `(u_{t,j}, live env.active_apps)`!
    ep_prelude = (
        build_bfcl_method_config(
            "hs_soft_only" if method == "hs_soft_only" else method,
            involved_classes=None,
            first_turn_query="",
            artifacts_dir=job["artifacts_dir"],
            preloaded_items=[],
            override_guard=job.get("override_guard"),
            override_write_stage=job.get("override_write_stage"),
            override_prompt_mode=job.get("override_prompt_mode"),
            v2_clean=eff_v2,
        )["prelude_code"]
        if ta_cfg
        else cfg["prelude_code"]
    )
    ep = run_bfcl_episode(
        entry_id=tid,
        method_name=method,
        client=client,
        system_prompt=cfg["system_prompt"],
        prelude_code=ep_prelude,
        extra_user_context=cfg["extra_user_context"],
        max_steps_per_turn=job["max_steps_per_turn"],
        routed_skills=cfg["selected_names"],
        load_ground_truth_for_eval=True,
        run_fingerprint=run_fp,
        turn_adaptive_config=ta_cfg,
    )
    return ep.to_dict()


# ---------------------------------------------------------------------------
# Analysis & Markdown Table Generator
# ---------------------------------------------------------------------------

def _compute_paired_table_stats(
    ref_map: dict[str, dict[str, Any]],
    by_method: dict[str, dict[str, dict[str, Any]]],
    compare_methods: tuple[str, ...],
    ref_name: str = "hybridskill",
) -> dict[str, Any]:
    paired_stats: dict[str, Any] = {}
    raw_p: dict[str, float] = {}
    for other in compare_methods:
        if other == ref_name or other not in by_method:
            continue
        o_map = by_method[other]
        shared_ids = sorted(set(ref_map.keys()) & set(o_map.keys()))
        if len(shared_ids) != len(ref_map) or len(shared_ids) != len(o_map):
            raise ValueError(
                f"Mismatched task IDs when pairing `{ref_name}` ({len(ref_map)}) vs `{other}` ({len(o_map)})."
            )
        ref_only = sum(1 for k in shared_ids if ref_map[k].get("success") and not o_map[k].get("success"))
        o_only = sum(1 for k in shared_ids if o_map[k].get("success") and not ref_map[k].get("success"))
        both_win = sum(1 for k in shared_ids if ref_map[k].get("success") and o_map[k].get("success"))
        both_fail = sum(1 for k in shared_ids if (not ref_map[k].get("success")) and (not o_map[k].get("success")))
        p_ex = exact_mcnemar_pvalue(ref_only, o_only)
        raw_p[other] = p_ex
        paired_stats[other] = {
            "n_shared": len(shared_ids),
            "hs_only_wins": ref_only,
            "baseline_only_wins": o_only,
            "both_win": both_win,
            "both_fail": both_fail,
            "four_cell": f"{both_win}/{ref_only}/{o_only}/{both_fail}",
            "exact_mcnemar_p": float(f"{p_ex:.12g}"),
        }
    holm_p = holm_bonferroni_adjust(raw_p)
    for other, hp in holm_p.items():
        paired_stats[other]["holm_bonferroni_p"] = hp
    return paired_stats


def _summarize_method_records(m: str, recs_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    eps = [recs_map[k] for k in sorted(recs_map.keys())]
    n = len(eps)
    wins = sum(1 for e in eps if e.get("success"))
    turn_pass_mean = 100.0 * sum(float(e.get("turn_pass_rate", 0.0)) for e in eps) / max(1, n)
    total_turns = sum(int(e.get("num_turns", 0)) for e in eps)
    total_turns_passed = sum(int(e.get("num_turns_passed", 0)) for e in eps)
    turn_pass_micro = (
        round(100.0 * total_turns_passed / total_turns, 2) if total_turns > 0 else round(turn_pass_mean, 2)
    )
    collat_eps = sum(1 for e in eps if e.get("collateral_fail"))
    collat_pct = 100.0 * collat_eps / max(1, n)
    skill_eps = sum(1 for e in eps if int(e.get("skill_calls", 0)) > 0)
    strict_skill_eps = sum(1 for e in eps if int(e.get("strict_skill_calls", 0)) > 0)
    skill_ep_pct = 100.0 * skill_eps / max(1, n)
    strict_skill_ep_pct = 100.0 * strict_skill_eps / max(1, n)
    total_yields = sum(int(e.get("yield_count", 0)) for e in eps)
    total_skill_yields = sum(int(e.get("skill_yield_count", 0)) for e in eps)
    total_guard_intercepts = sum(int(e.get("guard_intercept_count", 0)) for e in eps)
    total_yields_resolved = sum(int(e.get("yield_resolved", 0)) for e in eps)
    heuristic_continuations = sum(
        int(e.get("heuristic_post_yield_continuations", e.get("yield_resolved", 0))) for e in eps
    )
    explicit_resumes = sum(
        int(
            e.get(
                "explicit_checkpoint_resumes",
                sum(1 for st in (e.get("trajectory") or []) if "hs_resume(" in str(st.get("code") or "")),
            )
        )
        for e in eps
    )
    yield_eps = sum(1 for e in eps if int(e.get("yield_count", 0)) > 0)
    post_yield_ep_wins = sum(1 for e in eps if int(e.get("yield_count", 0)) > 0 and e.get("success"))
    post_yield_ep_win_pct = round(100.0 * post_yield_ep_wins / yield_eps, 2) if yield_eps > 0 else None
    yield_ep_pct = 100.0 * yield_eps / max(1, n)
    yield_recovery_pct = (
        round(100.0 * total_yields_resolved / total_yields, 2) if total_yields > 0 else None
    )
    avg_steps = sum(int(e.get("turns_used", 0)) for e in eps) / max(1, n)
    avg_prompt = sum(int(e.get("prompt_tokens", 0)) for e in eps) / max(1, n)
    avg_comp = sum(int(e.get("completion_tokens", 0)) for e in eps) / max(1, n)
    avg_total_tok = avg_prompt + avg_comp
    tot_tok = sum(int(e.get("prompt_tokens", 0)) + int(e.get("completion_tokens", 0)) for e in eps)

    cat_breakdown: dict[str, Any] = {}
    for cat in BFCL_ALL_CATEGORIES:
        c_eps = [e for e in eps if e.get("category") == cat]
        if c_eps:
            cw = sum(1 for e in c_eps if e.get("success"))
            c_t_tot = sum(int(e.get("num_turns", 0)) for e in c_eps)
            c_t_pass = sum(int(e.get("num_turns_passed", 0)) for e in c_eps)
            c_macro = 100.0 * sum(float(e.get("turn_pass_rate", 0.0)) for e in c_eps) / len(c_eps)
            cat_breakdown[cat] = {
                "n": len(c_eps),
                "wins": cw,
                "episode_acc_pct": round(100.0 * cw / len(c_eps), 2),
                "turn_pass_pct": round(c_macro, 2),
                "turn_pass_micro_pct": round(100.0 * c_t_pass / c_t_tot, 2) if c_t_tot > 0 else round(c_macro, 2),
                "total_turns_passed": c_t_pass,
                "total_turns": c_t_tot,
                "collateral_pct": round(
                    100.0 * sum(1 for e in c_eps if e.get("collateral_fail")) / len(c_eps), 2
                ),
            }

    return {
        "label": BFCL_METHOD_LABELS.get(m, m),
        "n_episodes": n,
        "wins": wins,
        "episode_acc_pct": round(100.0 * wins / max(1, n), 2),
        "turn_pass_pct": round(turn_pass_mean, 2),
        "turn_pass_micro_pct": turn_pass_micro,
        "total_turns_passed": total_turns_passed,
        "total_turns": total_turns,
        "collateral_episodes": collat_eps,
        "collateral_pct": round(collat_pct, 2),
        "skill_call_episodes": skill_eps,
        "skill_call_rate_pct": round(skill_ep_pct, 2),
        "strict_skill_call_rate_pct": round(strict_skill_ep_pct, 2),
        "yield_episodes": yield_eps,
        "post_yield_episode_wins": post_yield_ep_wins,
        "post_yield_episode_win_pct": post_yield_ep_win_pct,
        "explicit_checkpoint_resumes": explicit_resumes,
        "heuristic_post_yield_continuations": heuristic_continuations,
        "yield_rate_pct": round(yield_ep_pct, 2),
        "total_yields": total_yields,
        "skill_yield_count": total_skill_yields,
        "guard_intercept_count": total_guard_intercepts,
        "yield_recovery_pct": yield_recovery_pct,
        "avg_steps": round(avg_steps, 2),
        "avg_prompt_tokens": round(avg_prompt, 1),
        "avg_completion_tokens": round(avg_comp, 1),
        "avg_total_tokens": round(avg_total_tok, 1),
        "total_tokens": tot_tok,
        "tokens_per_win": round(tot_tok / wins, 1) if wins > 0 else None,
        "by_category": cat_breakdown,
    }


def analyze_bfcl_directory(
    output_dir: Path,
    reference_dir: Path | None = None,
) -> tuple[dict[str, Any], str]:
    by_method: dict[str, dict[str, dict[str, Any]]] = {}
    for m in ALL_BFCL_METHODS:
        fp = output_dir / f"{m}_episodes.jsonl"
        if fp.exists():
            recs = load_completed_records(fp)
            if recs:
                by_method[m] = recs

    ref_by_method: dict[str, dict[str, dict[str, Any]]] = {}
    if reference_dir is not None and reference_dir.exists() and reference_dir.resolve() != output_dir.resolve():
        for ref_m in ("codeact", "hybridskill"):
            if ref_m not in by_method:
                ref_fp = reference_dir / f"{ref_m}_episodes.jsonl"
                if ref_fp.exists():
                    ref_recs = load_completed_records(ref_fp)
                    if ref_recs:
                        ref_by_method[ref_m] = ref_recs

    combined_map = {**ref_by_method, **by_method}
    metrics: dict[str, Any] = {
        m: _summarize_method_records(m, recs_map)
        for m, recs_map in combined_map.items()
    }

    codeact_avg_tok = metrics["codeact"]["avg_total_tokens"] if "codeact" in metrics else None
    if codeact_avg_tok and codeact_avg_tok > 0:
        for mdata in metrics.values():
            mdata["token_delta_vs_codeact_pct"] = round(
                100.0 * (mdata["avg_total_tokens"] - codeact_avg_tok) / codeact_avg_tok, 2
            )

    paired_stats: dict[str, Any] = {}
    ablation_paired_stats: dict[str, Any] = {}
    orth_paired_vs_hs: dict[str, Any] = {}
    orth_paired_vs_codeact: dict[str, Any] = {}
    all_ctrl_methods = ORTHOGONAL_ABLATION_METHODS + V2_CONTROL_METHODS
    if "hybridskill" in combined_map:
        hs_map = combined_map["hybridskill"]
        paired_stats = _compute_paired_table_stats(hs_map, combined_map, MAIN_TABLE_METHODS, "hybridskill")
        ablation_paired_stats = _compute_paired_table_stats(hs_map, combined_map, ABLATION_METHODS, "hybridskill")
        orth_paired_vs_hs = _compute_paired_table_stats(hs_map, combined_map, all_ctrl_methods, "hybridskill")
    if "codeact" in combined_map:
        ca_map = combined_map["codeact"]
        orth_paired_vs_codeact = _compute_paired_table_stats(
            ca_map,
            combined_map,
            ("hybridskill",) + all_ctrl_methods,
            "codeact",
        )

    main_present = [m for m in MAIN_TABLE_METHODS if m in by_method]
    ablations_present = [m for m in ABLATION_METHODS if m in by_method]
    orth_present = [m for m in all_ctrl_methods if m in by_method]

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "BFCL_v4_multi_turn",
        "output_dir": str(output_dir),
        "reference_dir": str(reference_dir) if reference_dir is not None else None,
        "main_table_methods": main_present,
        "ablation_table_methods": ablations_present,
        "orthogonal_ablation_methods": orth_present,
        "methods_present": list(by_method.keys()),
        "reference_methods_loaded": list(ref_by_method.keys()),
        "metrics": metrics,
        "paired_vs_hybridskill": paired_stats,
        "ablation_paired_vs_hybridskill": ablation_paired_stats,
        "orthogonal_paired_vs_hybridskill": orth_paired_vs_hs,
        "orthogonal_paired_vs_codeact": orth_paired_vs_codeact,
    }

    md_lines = [f"# BFCL v4 Multi-Turn Evaluation Summary (`{output_dir.name}`)"]

    if main_present:
        md_lines.extend([
            "",
            "## Table 1: Main 6-Method Comparison (External Baselines and `HybridSkill`)",
            "",
            "| Method | Ep. Acc (%) | Turn Macro (%) | Turn Micro (%) | Collateral (%) | `skills.*` (%) | Yield (%) | Avg Steps | Avg Tokens | Base (%) | MissParam (%) | MissFunc (%) | 4-Cell (`11/10/01/00`) | Exact $p$ | Holm $p$ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        ])
        for m in MAIN_TABLE_METHODS:
            if m not in metrics:
                continue
            md = metrics[m]
            bc = md["by_category"]
            b_s = f"{bc['base']['episode_acc_pct']:.2f}" if "base" in bc else "-"
            mp_s = f"{bc['miss_param']['episode_acc_pct']:.2f}" if "miss_param" in bc else "-"
            mf_s = f"{bc['miss_func']['episode_acc_pct']:.2f}" if "miss_func" in bc else "-"
            ps = paired_stats.get(m, {})
            fc = ps.get("four_cell", "-")
            ep_p = _fmt_pval(ps.get("exact_mcnemar_p"))
            hm_p = _fmt_pval(ps.get("holm_bonferroni_p"))
            md_lines.append(
                f"| `{m}` | {md['episode_acc_pct']:.2f} ({md['wins']}/{md['n_episodes']}) | "
                f"{md['turn_pass_pct']:.2f} | {md['turn_pass_micro_pct']:.2f} | {md['collateral_pct']:.2f} | "
                f"{md['strict_skill_call_rate_pct']:.1f} | {md['yield_rate_pct']:.1f} | "
                f"{md['avg_steps']:.2f} | {md['avg_total_tokens']:.0f} | "
                f"{b_s} | {mp_s} | {mf_s} | {fc} | {ep_p} | {hm_p} |"
            )

    if ablations_present:
        md_lines.extend([
            "",
            "## Table 2: Single-Component Ablation Study (Internal Variants Only)",
            "",
            "| Variant | Ep. Acc (%) | Turn Macro (%) | Turn Micro (%) | Collateral (%) | `skills.*` (%) | Yield (%) | Avg Steps | Avg Tokens | Base (%) | MissParam (%) | MissFunc (%) | 4-Cell (`11/10/01/00`) | Exact $p$ | Holm $p$ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        ])
        ablation_rows = (["hybridskill"] if "hybridskill" in metrics else []) + ablations_present
        for m in ablation_rows:
            md = metrics[m]
            bc = md["by_category"]
            b_s = f"{bc['base']['episode_acc_pct']:.2f}" if "base" in bc else "-"
            mp_s = f"{bc['miss_param']['episode_acc_pct']:.2f}" if "miss_param" in bc else "-"
            mf_s = f"{bc['miss_func']['episode_acc_pct']:.2f}" if "miss_func" in bc else "-"
            ps = ablation_paired_stats.get(m, {})
            fc = ps.get("four_cell", "-")
            ep_p = _fmt_pval(ps.get("exact_mcnemar_p"))
            hm_p = _fmt_pval(ps.get("holm_bonferroni_p"))
            label = f"**{md['label']}**" if m == "hybridskill" else f"{md['label']} (`{m}`)"
            md_lines.append(
                f"| {label} | {md['episode_acc_pct']:.2f} ({md['wins']}/{md['n_episodes']}) | "
                f"{md['turn_pass_pct']:.2f} | {md['turn_pass_micro_pct']:.2f} | {md['collateral_pct']:.2f} | "
                f"{md['strict_skill_call_rate_pct']:.1f} | {md['yield_rate_pct']:.1f} | "
                f"{md['avg_steps']:.2f} | {md['avg_total_tokens']:.0f} | "
                f"{b_s} | {mp_s} | {mf_s} | {fc} | {ep_p} | {hm_p} |"
            )

    if orth_present:
        md_lines.extend([
            "",
            "## Table 3: Orthogonal Single-Factor & Guard-Isolation Controls",
            "",
            "| Variant | Ep. Acc (%) | Turn Macro (%) | Turn Micro (%) | Collateral (%) | `skills.*` (%) | Yield (%) | Avg Steps | Avg Tokens | Base (%) | MissParam (%) | MissFunc (%) | Against HS (`11/10/01/00`) | HS Exact $p$ | Against CA (`11/10/01/00`) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
        ])
        orth_rows = (
            (["codeact"] if "codeact" in metrics else [])
            + (["hybridskill"] if "hybridskill" in metrics else [])
            + orth_present
        )
        for m in orth_rows:
            md = metrics[m]
            bc = md["by_category"]
            b_s = f"{bc['base']['episode_acc_pct']:.2f}" if "base" in bc else "-"
            mp_s = f"{bc['miss_param']['episode_acc_pct']:.2f}" if "miss_param" in bc else "-"
            mf_s = f"{bc['miss_func']['episode_acc_pct']:.2f}" if "miss_func" in bc else "-"
            ps_hs = orth_paired_vs_hs.get(m, paired_stats.get(m, {}))
            ps_ca = orth_paired_vs_codeact.get(m, {})
            fc_hs = ps_hs.get("four_cell", "-")
            ep_hs = _fmt_pval(ps_hs.get("exact_mcnemar_p"))
            # Note: in `orth_paired_vs_codeact`, ref is `codeact` (`11/ca_only/m_only/00`); flip `10<->01` so cell order is `(m & ca) / m_only / ca_only / 00`
            if ps_ca:
                fc_ca = f"{ps_ca['both_win']}/{ps_ca['baseline_only_wins']}/{ps_ca['hs_only_wins']}/{ps_ca['both_fail']}"
            else:
                fc_ca = "-"
            label = f"**{md['label']}**" if m in ("codeact", "hybridskill") else f"{md['label']} (`{m}`)"
            md_lines.append(
                f"| {label} | {md['episode_acc_pct']:.2f} ({md['wins']}/{md['n_episodes']}) | "
                f"{md['turn_pass_pct']:.2f} | {md['turn_pass_micro_pct']:.2f} | {md['collateral_pct']:.2f} | "
                f"{md['strict_skill_call_rate_pct']:.1f} | {md['yield_rate_pct']:.1f} | "
                f"{md['avg_steps']:.2f} | {md['avg_total_tokens']:.0f} | "
                f"{b_s} | {mp_s} | {mf_s} | {fc_hs} | {ep_hs} | {fc_ca} |"
            )

    report_md = "\n".join(md_lines) + "\n"

    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "report.md").write_text(report_md, encoding="utf-8")
    return summary, report_md


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="BFCL v4 Multi-Turn Auto-Research Runner")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["splits", "induce", "audit-round0", "eval", "analyze"],
    )
    parser.add_argument(
        "--split",
        type=str,
        default="dev_pilot",
        choices=["train", "dev_pilot", "test_full", "multi_turn_long_context", "test_long_context"],
    )
    parser.add_argument(
        "--methods",
        type=str,
        default=",".join(MAIN_TABLE_METHODS),
        help="Comma-separated methods (`induce` filters to inducible subset).",
    )
    parser.add_argument("--workers", type=int, default=1, help="Spawned worker processes (capped <= 2).")
    parser.add_argument("--max-steps-per-turn", type=int, default=6)
    parser.add_argument("--max-skills", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0, help="Optional max episodes (0 = full split).")
    parser.add_argument("--task-ids-file", type=str, default="", help="Optional JSON/text file of task IDs (or key `bfcl`).")
    parser.add_argument("--splits-path", type=str, default=str(DEFAULT_SPLITS_PATH))
    parser.add_argument("--artifacts-dir", type=str, default=str(ROOT_DIR / "artifacts_bfcl"))
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument(
        "--reference-dir",
        type=str,
        default="",
        help="Optional read-only canonical split dir for pairing (`codeact`/`hybridskill`).",
    )
    parser.add_argument(
        "--rollouts-path",
        type=str,
        default=str(ROOT_DIR / "outputs_bfcl" / "train_rollouts.jsonl"),
    )
    parser.add_argument("--skip-rollouts", action="store_true")
    parser.add_argument("--base-url", type=str, default="https://api.openai.com/v1")
    parser.add_argument("--model", type=str, default="gpt-6-luna")
    parser.add_argument("--cache-dir", type=str, default=str(ROOT_DIR / "cache" / "http_cache"))
    parser.add_argument("--ledger-path", type=str, default=str(ROOT_DIR / "outputs_bfcl" / "http_ledger.jsonl"))
    parser.add_argument(
        "--override-guard",
        type=str,
        choices=["true", "false", ""],
        default="",
        help="Optional orthogonal override for runtime completion guard.",
    )
    parser.add_argument(
        "--override-write-stage",
        type=str,
        choices=["true", "false", ""],
        default="",
        help="Optional orthogonal override for hs_stage_write staging.",
    )
    parser.add_argument(
        "--override-prompt-mode",
        type=str,
        default="",
        help="Optional orthogonal override for prompt mode (`base`, `guard_only`, `full`, `pure_noguard`, etc.).",
    )
    parser.add_argument(
        "--allow-legacy-resume",
        action="store_true",
        help="Allow resuming legacy directories recorded prior to per-row run_fingerprint.",
    )
    parser.add_argument(
        "--v2-clean",
        action="store_true",
        help="Activate HybridSkill v2 clean mechanism mode (also auto-enabled on `*v2*` artifacts_dir or schema_version='v2_clean').",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=1.0,
        help="Scenario-stratified nested fraction of train rollouts used during `--mode induce` (e.g. 0.25, 0.50, 1.0).",
    )
    parser.add_argument(
        "--inducer-model",
        type=str,
        default="",
        help="Optional authorized backbone override strictly for offline skill induction (`--mode induce`).",
    )
    parser.add_argument(
        "--inducer-base-url",
        type=str,
        default="",
        help="Optional authorized base_url override strictly for offline skill induction (`--mode induce`).",
    )
    args = parser.parse_args()

    enforce_low_cpu_priority()
    eff_inducer_model = (args.inducer_model or "").strip() or args.model
    eff_inducer_base_url = (args.inducer_base_url or "").strip() or args.base_url
    if args.mode in ("induce", "eval", "audit-round0"):
        from hybridskill.client import _classify_backbone
        _classify_backbone(args.model, args.base_url)
        if args.mode == "induce":
            _classify_backbone(eff_inducer_model, eff_inducer_base_url)

    if args.mode == "splits":
        payload = generate_bfcl_splits(seed=42, output_path=args.splits_path)
        print(
            f"[run_bfcl] Generated zero-leakage splits at {args.splits_path}: "
            f"{json.dumps(payload['counts'])} | audit={json.dumps(payload['zero_leakage_audit'])}",
            flush=True,
        )
        return

    if args.mode == "analyze":
        out_dir = Path(args.output_dir or (ROOT_DIR / "outputs_bfcl" / args.split))
        ref_dir = Path(args.reference_dir) if args.reference_dir else (ROOT_DIR / "outputs_bfcl" / args.split)
        _, report_md = analyze_bfcl_directory(out_dir, reference_dir=ref_dir)
        print(report_md, flush=True)
        return

    splits_data = load_bfcl_splits(args.splits_path)
    artifacts_dir = Path(args.artifacts_dir)
    eff_v2_clean = is_bfcl_v2_clean_mode(
        artifacts_dir=artifacts_dir,
        v2_clean=(True if args.v2_clean else None),
    )
    n_procs = max(1, min(int(args.workers), 2))
    git_sha = resolve_git_head_sha(ROOT_DIR)

    if args.mode == "audit-round0":
        rollouts_path = Path(args.rollouts_path)
        train_ids = list(splits_data["splits"]["train"])
        train_digests = get_bfcl_method_fingerprint_digests("codeact", artifacts_dir=artifacts_dir)
        train_fp = compute_run_fingerprint({
            "benchmark": "BFCL_v4_multi_turn",
            "split": "train",
            "task_ids_sha256": sha256_json_canonical(train_ids),
            "model": args.model,
            "base_url": args.base_url,
            "temperature": 0.0,
            "reasoning_config": "none",
            "method": "train_codeact",
            "method_flags": train_digests["method_flags"],
            "max_steps": int(args.max_steps_per_turn),
            "max_completion_tokens": 1200,
            "artifacts_dir_manifest_sha256": "",
            "method_artifact_sha256": "",
            "system_prompt_sha256": train_digests["system_prompt_sha256"],
            "prelude_sha256": train_digests["base_prelude_template_sha256"],
        })
        existing = load_strict_episodes_jsonl(
            rollouts_path,
            require_Exists=True,
            expected_run_fingerprint=(None if args.allow_legacy_resume else train_fp),
            forbid_foreign_fingerprint=train_fp,
        )
        train_results = [existing[tid] for tid in train_ids if tid in existing]
        if len(train_results) != len(train_ids):
            raise RuntimeError(f"Expected {len(train_ids)} train rollouts, found {len(train_results)}.")
        full_skills = load_bfcl_method_artifacts("hybridskill", artifacts_dir)
        client = LLMClient(
            LLMConfig(
                base_url=args.base_url,
                model=args.model,
                temperature=0.0,
                reasoning_effort="none",
                cache_dir=args.cache_dir,
                ledger_path=args.ledger_path,
                run_id=f"bfcl_audit_round0_{git_sha[:8]}",
                task_id="audit_round0",
            )
        )
        r0_skills, audit_rep = audit_bfcl_same_prompt_round0(
            train_results=train_results,
            client=client,
            full_skills=full_skills,
            max_skills=args.max_skills,
        )
        r0_meta = write_artifact_json(artifacts_dir / "hs_same_prompt_round0.json", r0_skills)
        audit_rep["artifact_meta"] = r0_meta
        write_artifact_json(artifacts_dir / "hs_same_prompt_round0_audit.json", audit_rep)
        print(json.dumps(audit_rep, ensure_ascii=False, indent=2), flush=True)
        return

    if args.mode == "induce":
        t0 = time.perf_counter()
        req_methods = [
            m.strip() for m in args.methods.split(",")
            if m.strip() and m.strip() != "codeact"
        ]
        for m in req_methods:
            if m not in INDUCIBLE_METHODS:
                raise ValueError(f"Unknown inducible BFCL method `{m}`. Valid: {INDUCIBLE_METHODS}")

        rollouts_path = Path(args.rollouts_path)
        train_ids: list[str] = list(splits_data["splits"]["train"])
        if args.limit > 0:
            train_ids = train_ids[: args.limit]

        train_digests = get_bfcl_method_fingerprint_digests("codeact", artifacts_dir=artifacts_dir)
        train_fp_spec = {
            "benchmark": "BFCL_v4_multi_turn",
            "split": "train",
            "task_ids_sha256": sha256_json_canonical(train_ids),
            "model": args.model,
            "base_url": args.base_url,
            "temperature": 0.0,
            "reasoning_config": "none",
            "method": "train_codeact",
            "method_flags": train_digests["method_flags"],
            "max_steps": int(args.max_steps_per_turn),
            "max_completion_tokens": 1200,
            "artifacts_dir_manifest_sha256": "",
            "method_artifact_sha256": "",
            "system_prompt_sha256": train_digests["system_prompt_sha256"],
            "prelude_sha256": train_digests["base_prelude_template_sha256"],
        }
        train_cfg_filename = f"{rollouts_path.stem}_run_config.json"
        train_run_fp, existing = check_method_run_compatibility(
            output_dir=rollouts_path.parent,
            method_name="train_codeact",
            episodes_path=rollouts_path,
            fingerprint_spec=train_fp_spec,
            allow_legacy_unfingerprinted_resume=bool(args.allow_legacy_resume),
            config_filename=train_cfg_filename,
        )

        artifacts_dir.mkdir(parents=True, exist_ok=True)
        if not args.skip_rollouts:
            write_method_run_config(
                output_dir=rollouts_path.parent,
                method_name="train_codeact",
                run_fp=train_run_fp,
                fingerprint_spec=train_fp_spec,
                full_config_metadata={
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "git_head_sha": git_sha,
                    "split": "train",
                    "num_episodes": len(train_ids),
                    "model": args.model,
                    "base_url": args.base_url,
                },
                config_filename=train_cfg_filename,
            )
            pending = [tid for tid in train_ids if tid not in existing]
            print(
                f"[run_bfcl:induce] Train set: {len(train_ids)} episodes "
                f"({len(existing)} cached, {len(pending)} pending) | workers={n_procs} | fp={train_run_fp[:12]}",
                flush=True,
            )
            if pending:
                train_run_id = f"bfcl_train_codeact_{train_run_fp[:12]}"
                jobs = [
                    {
                        "task_id": tid,
                        "max_steps_per_turn": args.max_steps_per_turn,
                        "base_url": args.base_url,
                        "model": args.model,
                        "cache_dir": args.cache_dir,
                        "ledger_path": args.ledger_path,
                        "run_fingerprint": train_run_fp,
                        "run_id": train_run_id,
                    }
                    for tid in pending
                ]
                ctx = mp.get_context("spawn")
                with ctx.Pool(processes=min(n_procs, len(jobs))) as pool:
                    for idx, rec in enumerate(pool.imap_unordered(_train_rollout_worker, jobs), start=1):
                        append_jsonl_atomic(rollouts_path, rec)
                        existing[rec["task_id"]] = rec
                        print(
                            f"  [train {idx}/{len(jobs)}] id={rec['task_id']:<26} "
                            f"ok={int(rec['success'])} turn_pass={rec['turn_pass_rate']:.2f} "
                            f"steps={rec['turns_used']} wall={rec['wall_s']:.1f}s",
                            flush=True,
                        )

        all_train_results = [existing[tid] for tid in train_ids if tid in existing]
        if len(all_train_results) != len(train_ids):
            raise RuntimeError(
                f"Incomplete train rollouts in {rollouts_path}: expected {len(train_ids)}, found {len(all_train_results)}."
            )

        train_results = subsample_bfcl_train_results(
            all_train_results,
            train_fraction=float(args.train_fraction),
            seed=42,
        )
        n_succ = sum(1 for r in train_results if r.get("success"))
        print(
            f"[run_bfcl:induce] Train rollouts ready: {n_succ}/{len(train_results)} "
            f"(fraction={args.train_fraction:.2f} of {len(all_train_results)}, "
            f"{100.0 * n_succ / len(train_results):.1f}% episode pass) | v2_clean={eff_v2_clean} | inducer={eff_inducer_model}",
            flush=True,
        )

        client = LLMClient(
            LLMConfig(
                base_url=eff_inducer_base_url,
                model=eff_inducer_model,
                temperature=0.0,
                reasoning_effort="none",
                cache_dir=args.cache_dir,
                ledger_path=args.ledger_path,
                run_id=f"bfcl_induce_{git_sha[:8]}",
                task_id="induce_train",
            )
        )

        manifest_path = artifacts_dir / "manifest.json"
        manifest_files: dict[str, Any] = {}
        if manifest_path.exists():
            try:
                manifest_files.update(
                    json.loads(manifest_path.read_text(encoding="utf-8")).get("artifacts", {})
                )
            except Exception:
                pass

        for m in req_methods:
            mt0 = time.perf_counter()
            if m == "awm":
                wfs = induce_bfcl_awm(train_results, client, max_workflows=max(args.max_skills + 4, 16))
                manifest_files["awm"] = write_artifact_json(artifacts_dir / "awm_workflows.json", wfs)
            elif m == "wikiskill":
                wiki, cards = induce_bfcl_wikiskill(train_results, client, max_cards=max(args.max_skills + 2, 14))
                manifest_files["wikiskill_wiki"] = write_artifact_json(artifacts_dir / "wikiskill_wiki.json", wiki)
                manifest_files["wikiskill"] = write_artifact_json(artifacts_dir / "wikiskill_cards.json", cards)
            elif m == "trove":
                sks = induce_bfcl_trove(train_results, client, max_skills=args.max_skills)
                manifest_files["trove"] = write_artifact_json(artifacts_dir / "trove_skills.json", sks)
            elif m == "asi":
                sks = induce_bfcl_asi(train_results, client, max_skills=args.max_skills)
                manifest_files["asi"] = write_artifact_json(artifacts_dir / "asi_skills.json", sks)
            elif m in ("hybridskill", "hs_no_fuzzer", "hs_no_yield", "hs_no_write_stage", "hs_unpruned_soft_notes"):
                if m == "hs_no_write_stage" and (artifacts_dir / "hybridskill_skills.json").exists():
                    sks = json.loads((artifacts_dir / "hybridskill_skills.json").read_text(encoding="utf-8"))
                else:
                    sks = compile_bfcl_hybrid_skills(
                        train_results,
                        client,
                        max_skills=args.max_skills,
                        preset=m,
                        v2_clean=eff_v2_clean,
                    )
                out_fname = f"{m}_skills.json"
                manifest_files[m] = write_artifact_json(artifacts_dir / out_fname, sks)
                if m == "hybridskill":
                    manifest_files["hs_unrouted_all"] = dict(
                        manifest_files["hybridskill"],
                        note="Uses hybridskill_skills.json unrouted",
                    )
            print(f"  [induced] {m:<18}: {manifest_files.get(m)} ({time.perf_counter() - mt0:.1f}s)", flush=True)

        manifest = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "benchmark": "BFCL_v4_multi_turn",
            "schema_version": "v2_clean" if eff_v2_clean else "v1",
            "model": args.model,
            "inducer_model": eff_inducer_model,
            "inducer_base_url": eff_inducer_base_url,
            "train_fraction": float(args.train_fraction),
            "train_split_only": True,
            "load_ground_truth_during_execution": False,
            "num_train_rollouts_pool": len(all_train_results),
            "num_train_rollouts": len(train_results),
            "num_train_success": n_succ,
            "train_task_ids": [r["task_id"] for r in train_results],
            "elapsed_perf_s": round(time.perf_counter() - t0, 2),
            "artifacts": manifest_files,
        }
        write_artifact_json(manifest_path, manifest)
        print(f"[run_bfcl:induce] Saved manifest to {manifest_path}", flush=True)
        return

    # `--mode eval`
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in ALL_BFCL_METHODS:
            raise ValueError(f"Unknown method `{m}`. Valid: {ALL_BFCL_METHODS}")
        if m not in ("codeact", "raw_plus_guard", "hs_primitives_only"):
            load_bfcl_method_artifacts(m, artifacts_dir)

    out_dir = Path(args.output_dir or (ROOT_DIR / "outputs_bfcl" / args.split))

    task_ids = resolve_bfcl_split_ids(splits_data, args.split)
    if args.task_ids_file:
        raw_t = Path(args.task_ids_file).read_text(encoding="utf-8")
        obj_t = json.loads(raw_t) if args.task_ids_file.endswith(".json") else [x.strip() for x in raw_t.splitlines() if x.strip()]
        req_ids = list(obj_t["bfcl"] if isinstance(obj_t, dict) else obj_t)
        valid_set = set(task_ids)
        missing = [t for t in req_ids if t not in valid_set]
        if missing:
            raise ValueError(f"`--task-ids-file` contains IDs outside split `{args.split}`: {missing[:5]}")
        task_ids = req_ids
    elif args.limit > 0:
        task_ids = task_ids[: args.limit]

    ov_guard = None if not args.override_guard else (args.override_guard == "true")
    ov_write_stage = None if not args.override_write_stage else (args.override_write_stage == "true")
    ov_prompt_mode = args.override_prompt_mode.strip() or None

    task_ids_sha = sha256_json_canonical(task_ids)
    manifest_sha = sha256_file_if_exists(artifacts_dir / "manifest.json")

    run_cfg_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_head_sha": git_sha,
        "split": args.split,
        "methods": methods,
        "num_episodes": len(task_ids),
        "task_ids": task_ids,
        "task_ids_sha256": task_ids_sha,
        "workers": n_procs,
        "max_steps_per_turn": args.max_steps_per_turn,
        "model": args.model,
        "base_url": args.base_url,
        "artifacts_dir": str(artifacts_dir),
    }

    # Phase 1: Dry-run compatibility & override validation across ALL requested methods
    # BEFORE creating `out_dir` or writing any `run_config_<method>.json` to disk!
    verified_method_plans: list[tuple[str, str, dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]] = []
    for m in methods:
        ep_file = out_dir / f"{m}_episodes.jsonl"
        digests = get_bfcl_method_fingerprint_digests(
            method_name=m,
            artifacts_dir=artifacts_dir,
            override_guard=ov_guard,
            override_write_stage=ov_write_stage,
            override_prompt_mode=ov_prompt_mode,
            v2_clean=eff_v2_clean,
        )
        fp_spec = {
            "benchmark": "BFCL_v4_multi_turn",
            "split": args.split,
            "task_ids_sha256": task_ids_sha,
            "model": args.model,
            "base_url": args.base_url,
            "temperature": 0.0,
            "reasoning_config": "none",
            "method": m,
            "method_flags": digests["method_flags"],
            "max_steps": int(args.max_steps_per_turn),
            "max_completion_tokens": 1200,
            "artifacts_dir_manifest_sha256": manifest_sha,
            "method_artifact_sha256": digests["method_artifact_sha256"],
            "system_prompt_sha256": digests["system_prompt_sha256"],
            "prelude_sha256": digests["base_prelude_template_sha256"],
        }
        run_fp, done_records = check_method_run_compatibility(
            output_dir=out_dir,
            method_name=m,
            episodes_path=ep_file,
            fingerprint_spec=fp_spec,
            allow_legacy_unfingerprinted_resume=bool(args.allow_legacy_resume),
        )
        verified_method_plans.append((m, run_fp, fp_spec, digests, done_records))

    # Phase 2: All methods passed validation; atomically persist run configs and build pending jobs
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[dict[str, Any]] = []
    for m, run_fp, fp_spec, digests, done_records in verified_method_plans:
        write_method_run_config(
            output_dir=out_dir,
            method_name=m,
            run_fp=run_fp,
            fingerprint_spec=fp_spec,
            full_config_metadata=run_cfg_payload,
        )
        done_ids = set(done_records.keys())
        pending_ids = [tid for tid in task_ids if tid not in done_ids]
        method_run_id = f"bfcl_{args.split}_{m}_{run_fp[:12]}"
        print(
            f"[run_bfcl:eval] method={m:<12} split={args.split:<10} "
            f"done={len(done_ids)}/{len(task_ids)} pending={len(pending_ids)} fp={run_fp[:12]}",
            flush=True,
        )
        for tid in pending_ids:
            jobs.append({
                "method": m,
                "split": args.split,
                "task_id": tid,
                "max_steps_per_turn": args.max_steps_per_turn,
                "artifacts_dir": str(artifacts_dir),
                "base_url": args.base_url,
                "model": args.model,
                "cache_dir": args.cache_dir,
                "ledger_path": args.ledger_path,
                "run_fingerprint": run_fp,
                "run_id": method_run_id,
                "override_guard": ov_guard,
                "override_write_stage": ov_write_stage,
                "override_prompt_mode": ov_prompt_mode,
                "v2_clean": eff_v2_clean,
                "expected_system_prompt_sha256": digests["system_prompt_sha256"],
                "expected_prelude_template_sha256": digests["base_prelude_template_sha256"],
                "expected_method_flags": digests["method_flags"],
            })

    (out_dir / "run_config.json").write_text(
        json.dumps(run_cfg_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if jobs:
        t0 = time.perf_counter()
        ctx = mp.get_context("spawn")
        print(
            f"[run_bfcl:eval] Launching {len(jobs)} jobs across {min(n_procs, len(jobs))} worker(s)...",
            flush=True,
        )
        with ctx.Pool(processes=min(n_procs, len(jobs))) as pool:
            for idx, res in enumerate(pool.imap_unordered(_eval_episode_worker, jobs), start=1):
                m = res["method"]
                append_jsonl_atomic(out_dir / f"{m}_episodes.jsonl", res)
                elapsed = time.perf_counter() - t0
                print(
                    f"  [{idx}/{len(jobs)} | {elapsed:6.1f}s] {m:<12} id={res['task_id']:<26} "
                    f"ok={int(res['success'])} tpass={res['turn_pass_rate']:.2f} "
                    f"collat={int(res['collateral_fail'])} skills={res['skill_calls']} "
                    f"yields={res['yield_count']} steps={res['turns_used']} wall={res['wall_s']:.1f}s",
                    flush=True,
                )

    ref_dir = Path(args.reference_dir) if args.reference_dir else (ROOT_DIR / "outputs_bfcl" / args.split)
    _, report_md = analyze_bfcl_directory(out_dir, reference_dir=ref_dir)
    print("\n" + report_md, flush=True)


if __name__ == "__main__":
    main()
