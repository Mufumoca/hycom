#!/usr/bin/env python3
"""End-to-end WorkBench (COLM 2024 / Revisited 2026) induction, evaluation, and analysis CLI.

Strictly enforces:
- Official OpenAI API (`https://api.openai.com/v1`, `model="gpt-6-luna"`) via `LLMClient`
- Global 2-slot CPU throttling (`acquire_global_cpu_slot()`, `os.nice(15)`, `--workers <= 2`)
- Zero-leakage stratified splits (`configs/workbench_splits.json`, seed=42: train=60, dev_pilot=30, test_full=180)
- Faithful support for all 6 Main-Table methods (`codeact`, `awm`, `wikiskill`, `trove`, `asi`, `hybridskill`)
  and 4 Component Ablations (`hs_no_fuzzer`, `hs_no_yield`, `hs_no_write_stage`, `hs_unrouted_all`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import inspect
import json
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

if "hybridskill" not in sys.modules and importlib.util.find_spec("appworld") is None:
    _pkg = types.ModuleType("hybridskill")
    _pkg.__path__ = [str(ROOT_DIR / "hybridskill")]
    _pkg.__package__ = "hybridskill"
    sys.modules["hybridskill"] = _pkg

from hybridskill.client import LLMClient, LLMConfig  # noqa: E402
from hybridskill.concurrency import enforce_low_cpu_priority  # noqa: E402
from hybridskill.provenance import (  # noqa: E402
    check_method_run_compatibility,
    compute_run_fingerprint,
    load_strict_episodes_jsonl,
    resolve_git_head_sha,
    sha256_file_if_exists,
    sha256_json_canonical,
    sha256_text,
    verify_and_prepare_method_run,
    write_method_run_config,
)
from hybridskill.envs.workbench_env import (  # noqa: E402
    BASE_WORKBENCH_SYSTEM_PROMPT,
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_SPLITS_PATH,
    WB_ABLATION_METHODS,
    WB_ALL_METHODS,
    WB_ARTIFACT_FILENAMES,
    WB_MAIN_METHODS,
    WB_NO_ARTIFACT_METHODS,
    WB_ORTHOGONAL_METHODS,
    WB_V2_CONTROL_METHODS,
    build_wb_method_config,
    compile_wb_hybrid_skills,
    compute_wb_episode_unintended_mutations,
    ensure_workbench_splits,
    induce_wb_asi,
    induce_wb_awm,
    induce_wb_trove,
    induce_wb_wikiskill,
    load_wb_method_artifacts,
    load_workbench_split_ids,
    load_workbench_task,
    resolve_wb_v2_clean,
    run_workbench_episode,
    subsample_wb_train_ids,
)
from scripts.analyze_results import (  # noqa: E402
    METHOD_LABELS,
    compute_paired_mcnemar,
    holm_bonferroni_adjust,
)

WB_METHOD_LABELS: dict[str, str] = {
    **METHOD_LABELS,
    "hs_pure_noguard": "HybridSkill w/o Completion Guard (`hs_pure_noguard`)",
    "raw_plus_guard": "CodeAct + Completion Guard Only (`raw_plus_guard`)",
    "hs_soft_only": "w/o Compiled Hard Macros (`hs_soft_only`)",
    "hs_hard_only_nosoft": "w/o Contrastive Soft Notes (`hs_hard_only_nosoft`)",
    "hs_unrouted_fixed_notes": "w/o App-Matched Routing, Fixed $G_{\\max}=5$ (`hs_unrouted_fixed_notes`)",
    "hs_primitives_only": "Runtime Primitives Only (`hs_primitives_only`)",
    "hs_unpruned_soft_notes": "w/o Support-Gated Soft-Note Pruning (`hs_unpruned_soft_notes`)",
    "awm_routed": "AWM + Domain Filter $\\mathcal{C}(q_t), K \\le 3$ (`awm_routed`)",
    "wikiskill_routed": "WikiSkill + Domain Filter $\\mathcal{C}(q_t), K \\le 3$ (`wikiskill_routed`)",
    "trove_routed": "TroVE + Domain Filter $\\mathcal{C}(q_t), K \\le 3$ (`trove_routed`)",
    "asi_routed": "ASI + Domain Filter $\\mathcal{C}(q_t), K \\le 3$ (`asi_routed`)",
}

INDUCIBLE_WB_TARGETS: tuple[str, ...] = (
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


def _assert_official_openai_url(base_url: str, model: str = "gpt-6-luna") -> None:
    from hybridskill.client import _classify_backbone
    _classify_backbone(model, base_url)


def _load_jsonl_by_task(jsonl_path: Path, *, strict: bool = False) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not jsonl_path.exists():
        return out
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError as exc:
                if strict:
                    raise ValueError(f"Corrupt JSON line {line_no} in `{jsonl_path}`: {exc}") from exc
                continue
            tid = rec.get("task_id")
            if not isinstance(tid, str) or not tid:
                if strict:
                    raise ValueError(f"Missing `task_id` at line {line_no} in `{jsonl_path}`.")
                continue
            if strict and tid in out:
                raise ValueError(f"Duplicate `task_id={tid}` at line {line_no} in `{jsonl_path}`.")
            out[tid] = rec
    return out


def _append_jsonl_atomic(jsonl_path: Path, record: dict[str, Any]) -> None:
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


def _write_json_atomic(path: Path, payload: Any) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, path)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return {
        "file": path.name,
        "sha256": digest,
        "bytes": len(serialized.encode("utf-8")),
        "count": len(payload) if isinstance(payload, list) else 1,
    }


def _build_llm_client(job: dict[str, Any], *, task_id: str = "", run_id: str = "") -> LLMClient:
    cfg_kwargs: dict[str, Any] = {
        "base_url": job["base_url"],
        "model": job["model"],
        "temperature": 0.0,
        "reasoning_effort": "none",
        "cache_dir": job["cache_dir"],
        "ledger_path": job["ledger_path"],
    }
    supported = set(inspect.signature(LLMConfig).parameters.keys())
    if "task_id" in supported and task_id:
        cfg_kwargs["task_id"] = task_id
    if "run_id" in supported and run_id:
        cfg_kwargs["run_id"] = run_id
    return LLMClient(LLMConfig(**cfg_kwargs))


def _train_rollout_worker(job: dict[str, Any]) -> dict[str, Any]:
    enforce_low_cpu_priority()
    train_fp = str(job.get("run_fingerprint") or "")
    client = _build_llm_client(job, task_id=str(job["task_id"]), run_id=(train_fp[:16] or "wb_train"))
    ep = run_workbench_episode(
        task_id=job["task_id"],
        method_name="train_codeact",
        client=client,
        system_prompt=BASE_WORKBENCH_SYSTEM_PROMPT,
        prelude_code="",
        extra_user_context="",
        max_turns=job["max_turns"],
        max_format_retries=2,
    )
    rec = ep.to_dict()
    if train_fp:
        rec["run_fingerprint"] = train_fp
    return rec


def _eval_episode_worker(job: dict[str, Any]) -> dict[str, Any]:
    enforce_low_cpu_priority()
    task_id = job["task_id"]
    method_name = job["method"]
    run_fp = str(job.get("run_fingerprint") or "")
    task_meta = load_workbench_task(task_id, load_ground_truth=False)
    turn0_cfg = build_wb_method_config(
        method_name=method_name,
        instruction=task_meta["instruction"],
        artifacts_dir=job["artifacts_dir"],
        override_guard=job.get("override_guard"),
        override_write_stage=job.get("override_write_stage"),
        override_prompt_mode=job.get("override_prompt_mode"),
        v2_clean=job.get("v2_clean"),
    )
    client = _build_llm_client(job, task_id=task_id, run_id=run_fp[:16])
    ep = run_workbench_episode(
        task_id=task_id,
        method_name=method_name,
        client=client,
        system_prompt=turn0_cfg["system_prompt"],
        prelude_code=turn0_cfg["prelude_code"],
        extra_user_context=turn0_cfg["extra_user_context"],
        max_turns=job["max_turns"],
        max_format_retries=2,
    )
    rec = ep.to_dict()
    rec["csv_domain"] = task_meta["csv_domain"]
    rec["template_id"] = task_meta["template_id"]
    rec["routed_skills"] = turn0_cfg.get("selected_names", [])
    rec["method_flags"] = turn0_cfg.get("method_flags", {})
    rec["system_prompt_sha256"] = turn0_cfg.get("system_prompt_sha256", "")
    rec["prelude_sha256"] = turn0_cfg.get("prelude_sha256", "")
    if run_fp:
        rec["run_fingerprint"] = run_fp
    return rec


def summarize_wb_method(
    method_name: str,
    episodes_by_task: dict[str, dict[str, Any]],
    codeact_avg_tokens: float | None = None,
) -> dict[str, Any]:
    eps = list(episodes_by_task.values())
    n = len(eps)
    if n == 0:
        return {"method": method_name, "num_tasks": 0}

    n_succ = sum(1 for e in eps if e.get("success"))
    tgc_pct = 100.0 * n_succ / n

    # Template Goal Completion (100% iff all evaluated tasks sharing `template_id` pass)
    by_tmpl: dict[str, list[bool]] = defaultdict(list)
    by_dom: dict[str, list[bool]] = defaultdict(list)
    for e in eps:
        tid = str(e.get("task_id") or "")
        dom = str(e.get("csv_domain") or "_".join(tid.split("_")[:-1]))
        tmpl = str(e.get("template_id") or tid)
        by_tmpl[tmpl].append(bool(e.get("success")))
        by_dom[dom].append(bool(e.get("success")))

    n_tmpl = len(by_tmpl)
    n_tmpl_pass = sum(1 for v in by_tmpl.values() if v and all(v))
    tmpl_gc_pct = 100.0 * n_tmpl_pass / max(n_tmpl, 1)

    collateral_cnt = sum(1 for e in eps if e.get("collateral_fail"))
    unintended_counts = [compute_wb_episode_unintended_mutations(e) for e in eps]
    true_corruption_cnt = sum(1 for c in unintended_counts if c > 0)
    partial_only_collateral_cnt = max(0, collateral_cnt - true_corruption_cnt)
    total_unintended_rows = sum(unintended_counts)
    silent_cnt = sum(1 for e in eps if e.get("silent_misexec_flag"))

    avg_turns = sum(float(e.get("turns_used", 0)) for e in eps) / n
    sum_tot_tok = sum(
        float(e.get("prompt_tokens", 0)) + float(e.get("completion_tokens", 0))
        for e in eps
    )
    avg_p_tok = sum(float(e.get("prompt_tokens", 0)) for e in eps) / n
    avg_c_tok = sum(float(e.get("completion_tokens", 0)) for e in eps) / n
    avg_tot_tok = sum_tot_tok / n
    tokens_per_win = (sum_tot_tok / n_succ) if n_succ > 0 else None
    tok_save_pct = (
        100.0 * (codeact_avg_tokens - avg_tot_tok) / codeact_avg_tokens
        if (codeact_avg_tokens and codeact_avg_tokens > 0)
        else 0.0
    )

    skill_ep_cnt = sum(1 for e in eps if int(e.get("skill_calls", 0)) > 0)
    total_skill_calls = sum(int(e.get("skill_calls", 0)) for e in eps)
    yield_ep_cnt = sum(1 for e in eps if int(e.get("yield_count", 0)) > 0)
    total_yields = sum(int(e.get("yield_count", 0)) for e in eps)
    total_skill_yields = sum(int(e.get("skill_yield_count", 0)) for e in eps)
    skill_yield_ep_cnt = sum(1 for e in eps if int(e.get("skill_yield_count", 0)) > 0)
    total_guard_intercepts = sum(int(e.get("guard_intercept_count", 0)) for e in eps)
    guard_intercept_ep_cnt = sum(1 for e in eps if int(e.get("guard_intercept_count", 0)) > 0)
    total_yield_res = sum(int(e.get("yield_resolved", 0)) for e in eps)
    yield_ep_succ = sum(1 for e in eps if int(e.get("yield_count", 0)) > 0 and e.get("success"))

    per_domain_tgc = {
        d: {
            "count": len(vals),
            "passed": sum(1 for v in vals if v),
            "tgc_pct": round(100.0 * sum(1 for v in vals if v) / len(vals), 2),
        }
        for d, vals in sorted(by_dom.items())
    }

    return {
        "method": method_name,
        "label": WB_METHOD_LABELS.get(method_name, method_name),
        "num_tasks": n,
        "num_passed_tasks": n_succ,
        "tgc_pct": round(tgc_pct, 2),
        "num_templates": n_tmpl,
        "num_passed_templates": n_tmpl_pass,
        "template_gc_pct": round(tmpl_gc_pct, 2),
        "collateral_count": collateral_cnt,
        "collateral_pct": round(100.0 * collateral_cnt / n, 2),
        "true_corruption_count": true_corruption_cnt,
        "true_corruption_pct": round(100.0 * true_corruption_cnt / n, 2),
        "partial_only_collateral_count": partial_only_collateral_cnt,
        "total_unintended_row_mutations": total_unintended_rows,
        "silent_err_pct": round(100.0 * silent_cnt / n, 2),
        "avg_turns": round(avg_turns, 2),
        "avg_prompt_tokens": round(avg_p_tok, 1),
        "avg_completion_tokens": round(avg_c_tok, 1),
        "avg_total_tokens": round(avg_tot_tok, 1),
        "tokens_per_win": round(tokens_per_win, 1) if tokens_per_win is not None else None,
        "token_savings_vs_codeact_pct": round(tok_save_pct, 2),
        "skill_call_count": skill_ep_cnt,
        "skill_call_episode_rate_pct": round(100.0 * skill_ep_cnt / n, 2),
        "avg_skill_calls": round(total_skill_calls / n, 2),
        "total_yields": total_yields,
        "yield_episode_count": yield_ep_cnt,
        "yield_episode_rate_pct": round(100.0 * yield_ep_cnt / n, 2),
        "total_skill_yields": total_skill_yields,
        "skill_yield_episode_count": skill_yield_ep_cnt,
        "total_guard_intercepts": total_guard_intercepts,
        "guard_intercept_episode_count": guard_intercept_ep_cnt,
        "yield_recovery_pct": round(100.0 * total_yield_res / total_yields, 2) if total_yields > 0 else None,
        "yield_episode_success_pct": round(100.0 * yield_ep_succ / yield_ep_cnt, 2) if yield_ep_cnt > 0 else None,
        "avg_wall_s": round(sum(float(e.get("wall_s", 0.0)) for e in eps) / n, 2),
        "per_domain": per_domain_tgc,
    }


def _fmt_p(p_val: float | None) -> str:
    if p_val is None:
        return "—"
    if p_val < 0.0001:
        return f"{p_val:.2e}"
    return f"{p_val:.4f}"


def analyze_wb_directory(
    input_dir: Path,
    reference_method: str = "hybridskill",
    baseline_dir: Path | None = None,
) -> tuple[dict[str, Any], str]:
    episodes_map: dict[str, dict[str, dict[str, Any]]] = {}
    for p in sorted(input_dir.glob("*_episodes.jsonl")):
        m_name = p.name[: -len("_episodes.jsonl")]
        loaded = load_strict_episodes_jsonl(p, require_Exists=True)
        if loaded:
            episodes_map[m_name] = dict(sorted(loaded.items()))

    if not episodes_map:
        raise FileNotFoundError(f"No `*_episodes.jsonl` files found in `{input_dir}`.")

    # Optional read-only reference lookup from sibling `dev_pilot` / `test_full` directory when same task IDs
    ext_refs: dict[str, dict[str, dict[str, Any]]] = {}
    sample_ids = set(next(iter(episodes_map.values())).keys())
    candidate_dirs = [baseline_dir] if baseline_dir is not None else [
        input_dir.parent / "dev_pilot",
        input_dir.parent / "test_full",
    ]
    for cdir in candidate_dirs:
        if cdir is None or not cdir.exists() or cdir.resolve() == input_dir.resolve():
            continue
        for ref_name in ("codeact", "hybridskill"):
            rp = cdir / f"{ref_name}_episodes.jsonl"
            if rp.exists() and ref_name not in episodes_map and ref_name not in ext_refs:
                ref_loaded = load_strict_episodes_jsonl(rp, require_Exists=True)
                if set(ref_loaded.keys()) == sample_ids:
                    ext_refs[ref_name] = dict(sorted(ref_loaded.items()))

    codeact_src = episodes_map.get("codeact") or ext_refs.get("codeact")
    codeact_tok: float | None = None
    if codeact_src:
        ca = list(codeact_src.values())
        if ca:
            codeact_tok = sum(
                float(e.get("prompt_tokens", 0)) + float(e.get("completion_tokens", 0))
                for e in ca
            ) / len(ca)

    ordered: list[str] = []
    for m in (
        list(WB_MAIN_METHODS)
        + list(WB_ABLATION_METHODS)
        + list(WB_ORTHOGONAL_METHODS)
        + list(WB_V2_CONTROL_METHODS)
        + sorted(episodes_map.keys())
    ):
        if m in episodes_map and m not in ordered:
            ordered.append(m)

    metrics = {
        m: summarize_wb_method(m, episodes_map[m], codeact_avg_tokens=codeact_tok)
        for m in ordered
    }
    external_reference_metrics = {
        m: summarize_wb_method(m, ext_refs[m], codeact_avg_tokens=codeact_tok)
        for m in sorted(ext_refs.keys())
    }

    paired_main: dict[str, Any] = {}
    paired_abl: dict[str, Any] = {}
    paired_orth_vs_hs: dict[str, Any] = {}
    paired_orth_vs_codeact: dict[str, Any] = {}

    hs_eps = episodes_map.get(reference_method) or ext_refs.get(reference_method)
    ca_eps = episodes_map.get("codeact") or ext_refs.get("codeact")

    if hs_eps is not None:
        raw_main_p: dict[str, float] = {}
        for m in WB_MAIN_METHODS:
            if m != reference_method and m in episodes_map:
                if set(hs_eps.keys()) != set(episodes_map[m].keys()):
                    raise ValueError(f"Task ID mismatch between `{reference_method}` and `{m}`.")
                comp = compute_paired_mcnemar(hs_eps, episodes_map[m])
                paired_main[m] = comp
                raw_main_p[m] = comp["p_exact"]
        for m, padj in holm_bonferroni_adjust(raw_main_p).items():
            paired_main[m]["p_holm"] = padj

        raw_abl_p: dict[str, float] = {}
        for m in WB_ABLATION_METHODS:
            if m in episodes_map:
                if set(hs_eps.keys()) != set(episodes_map[m].keys()):
                    raise ValueError(f"Task ID mismatch between `{reference_method}` and `{m}`.")
                comp = compute_paired_mcnemar(hs_eps, episodes_map[m])
                paired_abl[m] = comp
                raw_abl_p[m] = comp["p_exact"]
        for m, padj in holm_bonferroni_adjust(raw_abl_p).items():
            paired_abl[m]["p_holm"] = padj

        raw_orth_hs_p: dict[str, float] = {}
        for m in WB_ORTHOGONAL_METHODS:
            if m in episodes_map:
                if set(hs_eps.keys()) != set(episodes_map[m].keys()):
                    raise ValueError(f"Task ID mismatch between `{reference_method}` and `{m}`.")
                comp = compute_paired_mcnemar(hs_eps, episodes_map[m])
                paired_orth_vs_hs[m] = comp
                raw_orth_hs_p[m] = comp["p_exact"]
        for m, padj in holm_bonferroni_adjust(raw_orth_hs_p).items():
            paired_orth_vs_hs[m]["p_holm"] = padj

    if ca_eps is not None:
        raw_orth_ca_p: dict[str, float] = {}
        for m in WB_ORTHOGONAL_METHODS:
            if m in episodes_map:
                if set(ca_eps.keys()) != set(episodes_map[m].keys()):
                    raise ValueError(f"Task ID mismatch between `codeact` and `{m}`.")
                comp = compute_paired_mcnemar(episodes_map[m], ca_eps)
                paired_orth_vs_codeact[m] = comp
                raw_orth_ca_p[m] = comp["p_exact"]
        for m, padj in holm_bonferroni_adjust(raw_orth_ca_p).items():
            paired_orth_vs_codeact[m]["p_holm"] = padj

    summary = {
        "benchmark": "WorkBench (COLM 2024)",
        "input_dir": str(input_dir),
        "reference_method": reference_method,
        "main_table_methods": [m for m in WB_MAIN_METHODS if m in metrics],
        "ablation_table_methods": [m for m in WB_ABLATION_METHODS if m in metrics],
        "orthogonal_table_methods": [m for m in WB_ORTHOGONAL_METHODS if m in metrics],
        "metrics": metrics,
        "external_reference_metrics": external_reference_metrics,
        "mcnemar_vs_main_baselines": paired_main,
        "mcnemar_vs_ablations": paired_abl,
        "mcnemar_orthogonal_vs_hybridskill": paired_orth_vs_hs,
        "mcnemar_orthogonal_vs_codeact": paired_orth_vs_codeact,
    }

    md = [
        "# WorkBench (COLM 2024) Evaluation Report — `HybridSkill`",
        "",
    ]
    present_main = [m for m in WB_MAIN_METHODS if m in metrics]
    if present_main:
        md.extend([
            "## Table 1: Main Benchmark Comparison (External Baselines and `HybridSkill`)",
            "",
            "| Method | N | TGC (%) | Tmpl GC (%) | Collateral (%) | True Corrupt (%) | Avg Turns | Avg Tokens | Tok Save (%) | Skill Call (%) | McNemar $p$ | Holm $p$ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for m in present_main:
            st = metrics[m]
            mc = paired_main.get(m, {})
            p_raw = _fmt_p(mc.get("p_exact")) if m != reference_method else "—"
            p_holm = _fmt_p(mc.get("p_holm")) if m != reference_method else "—"
            md.append(
                f"| {st['label']} | {st['num_tasks']} | {st['tgc_pct']:.2f} | {st['template_gc_pct']:.2f} | "
                f"{st['collateral_pct']:.2f} | {st['true_corruption_pct']:.2f} | {st['avg_turns']:.2f} | "
                f"{st['avg_total_tokens']:.0f} | {st['token_savings_vs_codeact_pct']:+.1f} | "
                f"{st['skill_call_episode_rate_pct']:.1f} | {p_raw} | {p_holm} |"
            )

    present_abl = [m for m in WB_ABLATION_METHODS if m in metrics]
    if present_abl:
        md.extend([
            "",
            "## Table 2: Component Ablation Study (Legacy Variants)",
            "",
            "| Variant | N | TGC (%) | Collateral (%) | True Corrupt (%) | Avg Turns | Avg Tokens | Yields | McNemar $p$ | Holm $p$ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        if reference_method in metrics:
            sr = metrics[reference_method]
            md.append(
                f"| {sr['label']} | {sr['num_tasks']} | {sr['tgc_pct']:.2f} | {sr['collateral_pct']:.2f} | "
                f"{sr['true_corruption_pct']:.2f} | {sr['avg_turns']:.2f} | {sr['avg_total_tokens']:.0f} | "
                f"{sr['total_yields']} | — | — |"
            )
        for m in present_abl:
            st = metrics[m]
            mc = paired_abl.get(m, {})
            md.append(
                f"| {st['label']} | {st['num_tasks']} | {st['tgc_pct']:.2f} | {st['collateral_pct']:.2f} | "
                f"{st['true_corruption_pct']:.2f} | {st['avg_turns']:.2f} | {st['avg_total_tokens']:.0f} | "
                f"{st['total_yields']} | {_fmt_p(mc.get('p_exact'))} | {_fmt_p(mc.get('p_holm'))} |"
            )

    present_orth = [m for m in list(WB_ORTHOGONAL_METHODS) + list(WB_V2_CONTROL_METHODS) if m in metrics]
    if present_orth:
        if hs_eps is not None:
            for m in WB_V2_CONTROL_METHODS:
                if m in episodes_map and set(hs_eps.keys()) == set(episodes_map[m].keys()):
                    paired_orth_vs_hs[m] = compute_paired_mcnemar(hs_eps, episodes_map[m])
        if ca_eps is not None:
            for m in WB_V2_CONTROL_METHODS:
                if m in episodes_map and set(ca_eps.keys()) == set(episodes_map[m].keys()):
                    paired_orth_vs_codeact[m] = compute_paired_mcnemar(episodes_map[m], ca_eps)
        md.extend([
            "",
            "## Orthogonal Single-Factor & Guard-Isolation Controls",
            "",
            "| Variant | N | TGC (%) | Tmpl GC (%) | Collateral (%) | True Corrupt (cnt / %) | Avg Turns | Avg Tokens | Skill Call (%) | Against HS (n11/n10/n01/n00, $p$) | Against CodeAct (n11/n10/n01/n00, $p$) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ])
        for ref_key in ("codeact", "hybridskill"):
            ref_st = metrics.get(ref_key) or external_reference_metrics.get(ref_key)
            if ref_st:
                md.append(
                    f"| [Ref] {ref_st['label']} | {ref_st['num_tasks']} | {ref_st['tgc_pct']:.2f} | {ref_st['template_gc_pct']:.2f} | "
                    f"{ref_st['collateral_pct']:.2f} | {ref_st['true_corruption_count']}/{ref_st['num_tasks']} ({ref_st['true_corruption_pct']:.2f}%) | "
                    f"{ref_st['avg_turns']:.2f} | {ref_st['avg_total_tokens']:.0f} | {ref_st['skill_call_episode_rate_pct']:.1f} | — | — |"
                )
        for m in present_orth:
            st = metrics[m]
            mc_hs = paired_orth_vs_hs.get(m)
            mc_ca = paired_orth_vs_codeact.get(m)
            hs_cell = (
                f"{mc_hs['n11']}/{mc_hs['n10_ref_wins']}/{mc_hs['n01_other_wins']}/{mc_hs['n00']} ({_fmt_p(mc_hs['p_exact'])})"
                if mc_hs else "—"
            )
            ca_cell = (
                f"{mc_ca['n11']}/{mc_ca['n10_ref_wins']}/{mc_ca['n01_other_wins']}/{mc_ca['n00']} ({_fmt_p(mc_ca['p_exact'])})"
                if mc_ca else "—"
            )
            md.append(
                f"| {st['label']} | {st['num_tasks']} | {st['tgc_pct']:.2f} | {st['template_gc_pct']:.2f} | "
                f"{st['collateral_pct']:.2f} | {st['true_corruption_count']}/{st['num_tasks']} ({st['true_corruption_pct']:.2f}%) | "
                f"{st['avg_turns']:.2f} | {st['avg_total_tokens']:.0f} | {st['skill_call_episode_rate_pct']:.1f} | "
                f"{hs_cell} | {ca_cell} |"
            )

    md.extend([
        "",
        "## Per-Domain TGC (%) Breakdown",
        "",
        "| Method | analytics | calendar | crm | email | project_mgmt | multi_domain |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for m in ordered:
        pd_m = metrics[m].get("per_domain") or {}
        def _g(k: str) -> str:
            return f"{pd_m[k]['tgc_pct']:.1f}" if k in pd_m else "—"
        md.append(
            f"| {metrics[m]['label']} | {_g('analytics')} | {_g('calendar')} | "
            f"{_g('customer_relationship_manager')} | {_g('email')} | "
            f"{_g('project_management')} | {_g('multi_domain')} |"
        )

    return summary, "\n".join(md) + "\n"


def cmd_splits(args: argparse.Namespace) -> None:
    data = ensure_workbench_splits(args.splits_path)
    print(json.dumps({
        "splits_path": str(args.splits_path),
        "seed": data["seed"],
        "counts": data["counts"],
        "splits_sha256": data["splits_sha256"],
        "per_csv_counts": data["per_csv_counts"],
    }, indent=2))


def cmd_induce(args: argparse.Namespace) -> None:
    _assert_official_openai_url(args.base_url, args.model)
    inducer_model = str(getattr(args, "inducer_model", "") or "").strip() or args.model
    inducer_base_url = str(getattr(args, "inducer_base_url", "") or "").strip() or args.base_url
    _assert_official_openai_url(inducer_base_url, inducer_model)

    enforce_low_cpu_priority()
    t0 = time.perf_counter()
    ensure_workbench_splits(args.splits_path)
    train_ids = load_workbench_split_ids("train", args.splits_path)
    if args.num_train > 0 and args.num_train < len(train_ids):
        train_ids = train_ids[: args.num_train]
    train_fraction = float(getattr(args, "train_fraction", 1.0))
    full_train_ids = list(train_ids)
    train_ids = subsample_wb_train_ids(full_train_ids, train_fraction)

    rollouts_path = Path(args.rollouts_path)
    artifacts_dir = Path(args.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    eff_v2 = resolve_wb_v2_clean(artifacts_dir, True if getattr(args, "v2_clean", False) else None)

    requested = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in requested:
        if m not in INDUCIBLE_WB_TARGETS:
            raise ValueError(f"Unknown inducible target `{m}`. Valid: {INDUCIBLE_WB_TARGETS}")

    allow_legacy_resume = bool(getattr(args, "allow_legacy_resume", False))
    train_fp_spec = {
        "benchmark": "WorkBench",
        "split": "train",
        "task_ids_sha256": sha256_json_canonical(list(train_ids)),
        "model": args.model,
        "base_url": args.base_url.rstrip("/"),
        "temperature": 0.0,
        "reasoning_config": "none",
        "method": "train_codeact",
        "method_flags": {"completion_guard": False, "write_stage": False, "prompt_mode": "base"},
        "max_steps": int(args.max_turns),
        "max_completion_tokens": int(LLMConfig().max_completion_tokens),
        "system_prompt_sha256": sha256_text(BASE_WORKBENCH_SYSTEM_PROMPT),
        "prelude_sha256": sha256_text(""),
    }
    train_cfg_name = f"{rollouts_path.stem}_config.json"

    if args.skip_rollouts:
        full_fp_spec = dict(train_fp_spec, task_ids_sha256=sha256_json_canonical(list(full_train_ids)))
        full_train_run_fp = compute_run_fingerprint(full_fp_spec)
        existing = load_strict_episodes_jsonl(
            rollouts_path,
            require_Exists=True,
            expected_task_ids=(train_ids if train_fraction >= 1.0 else None),
            forbid_foreign_fingerprint=full_train_run_fp,
        )
        missing_sub = [tid for tid in train_ids if tid not in existing]
        if missing_sub:
            raise ValueError(f"`{rollouts_path}` is missing {len(missing_sub)} requested train tasks: {missing_sub[:5]}")
    else:
        train_run_fp, existing = check_method_run_compatibility(
            output_dir=rollouts_path.parent,
            method_name="train_codeact",
            episodes_path=rollouts_path,
            fingerprint_spec=train_fp_spec,
            allow_legacy_unfingerprinted_resume=allow_legacy_resume,
            config_filename=train_cfg_name,
        )
        write_method_run_config(
            output_dir=rollouts_path.parent,
            method_name="train_codeact",
            run_fp=train_run_fp,
            fingerprint_spec=train_fp_spec,
            full_config_metadata={
                "benchmark": "WorkBench",
                "split": "train",
                "num_tasks": len(train_ids),
                "task_ids": train_ids,
                "max_turns": int(args.max_turns),
                "model": args.model,
                "base_url": args.base_url.rstrip("/"),
                "git_head_sha": resolve_git_head_sha(ROOT_DIR),
            },
            config_filename=train_cfg_name,
        )
        pending = [tid for tid in train_ids if tid not in existing]
        n_procs = max(1, min(int(args.workers), 2, max(len(pending), 1)))
        print(
            f"[wb:induce] Train split: {len(train_ids)} tasks (fp={train_run_fp[:12]}, {len(existing)} cached, {len(pending)} pending) | workers={n_procs}",
            flush=True,
        )
        if pending:
            jobs = [
                {
                    "task_id": tid,
                    "max_turns": args.max_turns,
                    "base_url": args.base_url,
                    "model": args.model,
                    "cache_dir": args.cache_dir,
                    "ledger_path": args.ledger_path,
                    "run_fingerprint": train_run_fp,
                }
                for tid in pending
            ]
            if n_procs == 1:
                for idx, job in enumerate(jobs, start=1):
                    res = _train_rollout_worker(job)
                    _append_jsonl_atomic(rollouts_path, res)
                    existing[res["task_id"]] = res
                    print(
                        f"  [train {idx}/{len(jobs)}] task={res['task_id']} ok={int(res['success'])} "
                        f"collat={int(res['collateral_fail'])} turns={res['turns_used']} wall={res['wall_s']:.1f}s",
                        flush=True,
                    )
            else:
                ctx = mp.get_context("spawn")
                with ctx.Pool(processes=n_procs) as pool:
                    for idx, res in enumerate(pool.imap_unordered(_train_rollout_worker, jobs), start=1):
                        _append_jsonl_atomic(rollouts_path, res)
                        existing[res["task_id"]] = res
                        print(
                            f"  [train {idx}/{len(jobs)}] task={res['task_id']} ok={int(res['success'])} "
                            f"collat={int(res['collateral_fail'])} turns={res['turns_used']} wall={res['wall_s']:.1f}s",
                            flush=True,
                        )

    train_results = [existing[tid] for tid in train_ids if tid in existing]
    if not train_results:
        raise RuntimeError(f"No train rollouts found in `{rollouts_path}`.")

    n_succ = sum(1 for r in train_results if r.get("success"))
    print(
        f"[wb:induce] Inducing {requested} from {len(train_results)} train rollouts "
        f"(train TGC: {n_succ}/{len(train_results)} = {100.0 * n_succ / len(train_results):.1f}%)...",
        flush=True,
    )

    client = LLMClient(
        LLMConfig(
            base_url=inducer_base_url,
            model=inducer_model,
            temperature=0.0,
            reasoning_effort="none",
            cache_dir=args.cache_dir,
            ledger_path=args.ledger_path,
            run_id=f"wb_induce_{artifacts_dir.name}"[:32],
        )
    )

    manifest_path = artifacts_dir / "manifest.json"
    manifest_files: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest_files.update(json.loads(manifest_path.read_text(encoding="utf-8")).get("artifacts", {}))
        except Exception:
            pass

    for method in requested:
        mt0 = time.perf_counter()
        if method == "awm":
            wfs = induce_wb_awm(train_results, client, max_workflows=max(args.max_skills + 4, 14))
            manifest_files["awm"] = _write_json_atomic(artifacts_dir / "awm_workflows.json", wfs)
        elif method == "wikiskill":
            wiki, cards = induce_wb_wikiskill(train_results, client, max_cards=max(args.max_skills + 2, 12))
            manifest_files["wikiskill_wiki"] = _write_json_atomic(artifacts_dir / "wikiskill_wiki.json", wiki)
            manifest_files["wikiskill"] = _write_json_atomic(artifacts_dir / "wikiskill_cards.json", cards)
        elif method == "trove":
            sk = induce_wb_trove(train_results, client, max_skills=args.max_skills)
            manifest_files["trove"] = _write_json_atomic(artifacts_dir / "trove_skills.json", sk)
        elif method == "asi":
            sk = induce_wb_asi(train_results, client, max_skills=args.max_skills)
            manifest_files["asi"] = _write_json_atomic(artifacts_dir / "asi_skills.json", sk)
        elif method in ("hybridskill", "hs_no_fuzzer", "hs_no_yield", "hs_no_write_stage", "hs_unpruned_soft_notes"):
            if method == "hs_no_write_stage" and (artifacts_dir / "hybridskill_skills.json").exists():
                sk = json.loads((artifacts_dir / "hybridskill_skills.json").read_text(encoding="utf-8"))
            else:
                sk = compile_wb_hybrid_skills(
                    train_results,
                    client,
                    max_skills=args.max_skills,
                    preset=method,
                    v2_clean=eff_v2,
                )
            meta = _write_json_atomic(artifacts_dir / f"{method}_skills.json", sk)
            manifest_files[method] = meta
            if method == "hybridskill":
                manifest_files["hs_unrouted_all"] = dict(meta, note="Uses hybridskill_skills.json unrouted")
        print(f"  [induced] {method}: {manifest_files.get(method)} ({time.perf_counter() - mt0:.1f}s)", flush=True)

    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "WorkBench (COLM 2024)",
        "schema_version": "v2_clean" if eff_v2 else "v1",
        "model": args.model,
        "inducer_model": inducer_model,
        "inducer_base_url": inducer_base_url.rstrip("/"),
        "train_split_only": True,
        "train_fraction": train_fraction,
        "num_train_rollouts": len(train_results),
        "num_train_success": n_succ,
        "train_task_ids": [r.get("task_id") for r in train_results],
        "elapsed_perf_s": round(time.perf_counter() - t0, 2),
        "artifacts": manifest_files,
    }
    _write_json_atomic(manifest_path, manifest)
    print(f"[wb:induce] Saved manifest to `{manifest_path}` in {manifest['elapsed_perf_s']:.1f}s.", flush=True)


def _parse_optional_bool(val: str | None) -> bool | None:
    if val is None or str(val).strip() == "":
        return None
    low = str(val).strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Expected boolean string ('true'/'false'), got `{val}`.")


def cmd_eval(args: argparse.Namespace) -> None:
    _assert_official_openai_url(args.base_url, args.model)
    enforce_low_cpu_priority()
    ensure_workbench_splits(args.splits_path)

    override_guard = _parse_optional_bool(getattr(args, "override_guard", None))
    override_write_stage = _parse_optional_bool(getattr(args, "override_write_stage", None))
    override_prompt_mode = str(getattr(args, "override_prompt_mode", "") or "").strip() or None
    allow_legacy_resume = bool(getattr(args, "allow_legacy_resume", False))
    eff_v2 = resolve_wb_v2_clean(args.artifacts_dir, True if getattr(args, "v2_clean", False) else None)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in WB_ALL_METHODS:
            raise ValueError(f"Unknown method `{m}`. Valid: {WB_ALL_METHODS}")
        if m not in WB_NO_ARTIFACT_METHODS:
            load_wb_method_artifacts(m, args.artifacts_dir)

    task_ids = load_workbench_split_ids(args.split, args.splits_path)
    if getattr(args, "task_ids_file", ""):
        raw_t = Path(args.task_ids_file).read_text(encoding="utf-8")
        obj_t = json.loads(raw_t) if args.task_ids_file.endswith(".json") else [x.strip() for x in raw_t.splitlines() if x.strip()]
        req_ids = list(obj_t["workbench"] if isinstance(obj_t, dict) else obj_t)
        valid_set = set(task_ids)
        missing = [t for t in req_ids if t not in valid_set]
        if missing:
            raise ValueError(f"`--task-ids-file` contains IDs outside split `{args.split}`: {missing[:5]}")
        task_ids = req_ids
    elif args.limit and args.limit > 0:
        task_ids = task_ids[: args.limit]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    task_ids_sha = sha256_json_canonical(list(task_ids))
    manifest_sha = sha256_file_if_exists(Path(args.artifacts_dir) / "manifest.json")
    git_sha = resolve_git_head_sha(ROOT_DIR)
    max_comp_tokens = int(LLMConfig().max_completion_tokens)

    # Phase 1: Dry-run compatibility check across ALL requested methods BEFORE writing any config file!
    prepared_methods: list[tuple[str, str, dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]] = []
    method_fingerprints: dict[str, str] = {}
    for m in methods:
        ep_file = out_dir / f"{m}_episodes.jsonl"
        preloaded = load_wb_method_artifacts(m, args.artifacts_dir) if m not in WB_NO_ARTIFACT_METHODS else []
        prompt_shas: list[str] = []
        prelude_shas: list[str] = []
        sample_flags: dict[str, Any] = {}
        for tid in task_ids:
            t_meta = load_workbench_task(tid, load_ground_truth=False)
            c_tid = build_wb_method_config(
                m,
                t_meta["instruction"],
                artifacts_dir=args.artifacts_dir,
                preloaded_items=preloaded,
                override_guard=override_guard,
                override_write_stage=override_write_stage,
                override_prompt_mode=override_prompt_mode,
                v2_clean=eff_v2,
            )
            prompt_shas.append(c_tid["system_prompt_sha256"])
            prelude_shas.append(c_tid["prelude_sha256"])
            if not sample_flags:
                sample_flags = dict(c_tid.get("method_flags") or {})

        art_sha = (
            sha256_file_if_exists(Path(args.artifacts_dir) / WB_ARTIFACT_FILENAMES[m])
            if m in WB_ARTIFACT_FILENAMES
            else ""
        )
        fp_spec = {
            "benchmark": "WorkBench",
            "split": args.split,
            "task_ids_sha256": task_ids_sha,
            "model": args.model,
            "base_url": args.base_url.rstrip("/"),
            "temperature": 0.0,
            "reasoning_config": "none",
            "method": m,
            "method_flags": sample_flags,
            "max_steps": int(args.max_turns),
            "max_completion_tokens": max_comp_tokens,
            "artifacts_dir_manifest_sha256": manifest_sha,
            "method_artifact_sha256": art_sha,
            "system_prompt_sha256": sha256_json_canonical(prompt_shas),
            "prelude_sha256": sha256_json_canonical(prelude_shas),
        }
        full_meta = {
            "benchmark": "WorkBench",
            "split": args.split,
            "num_tasks": len(task_ids),
            "task_ids": task_ids,
            "workers": min(int(args.workers), 2),
            "max_turns": int(args.max_turns),
            "model": args.model,
            "base_url": args.base_url.rstrip("/"),
            "artifacts_dir": str(args.artifacts_dir),
            "git_head_sha": git_sha,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        run_fp, completed = check_method_run_compatibility(
            output_dir=out_dir,
            method_name=m,
            episodes_path=ep_file,
            fingerprint_spec=fp_spec,
            allow_legacy_unfingerprinted_resume=allow_legacy_resume,
        )
        prepared_methods.append((m, run_fp, completed, fp_spec, full_meta))
        method_fingerprints[m] = run_fp

    # Phase 2: All methods passed compatibility checks; atomically persist per-method configs & build jobs
    jobs: list[dict[str, Any]] = []
    for m, run_fp, completed, fp_spec, full_meta in prepared_methods:
        write_method_run_config(
            output_dir=out_dir,
            method_name=m,
            run_fp=run_fp,
            fingerprint_spec=fp_spec,
            full_config_metadata=full_meta,
        )
        done = set(completed.keys())
        pending = [tid for tid in task_ids if tid not in done]
        print(
            f"[wb:eval] method={m:<18} split={args.split} fp={run_fp[:12]} done={len(done)}/{len(task_ids)} pending={len(pending)}",
            flush=True,
        )
        for tid in pending:
            jobs.append({
                "method": m,
                "task_id": tid,
                "max_turns": args.max_turns,
                "artifacts_dir": str(args.artifacts_dir),
                "base_url": args.base_url,
                "model": args.model,
                "cache_dir": args.cache_dir,
                "ledger_path": args.ledger_path,
                "run_fingerprint": run_fp,
                "override_guard": override_guard,
                "override_write_stage": override_write_stage,
                "override_prompt_mode": override_prompt_mode,
                "v2_clean": eff_v2,
            })

    merged_methods: list[str] = []
    merged_fps: dict[str, str] = {}
    cfg_path = out_dir / "run_config.json"
    if cfg_path.exists():
        try:
            prev_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            for pm in prev_cfg.get("methods") or []:
                if isinstance(pm, str) and pm not in merged_methods:
                    merged_methods.append(pm)
            if isinstance(prev_cfg.get("method_fingerprints"), dict):
                merged_fps.update(prev_cfg["method_fingerprints"])
        except Exception:
            pass
    for m in methods:
        if m not in merged_methods:
            merged_methods.append(m)
    merged_fps.update(method_fingerprints)
    _write_json_atomic(
        cfg_path,
        {
            "benchmark": "WorkBench",
            "split": args.split,
            "methods": merged_methods,
            "method_fingerprints": merged_fps,
            "num_tasks": len(task_ids),
            "task_ids": task_ids,
            "workers": min(int(args.workers), 2),
            "max_turns": args.max_turns,
            "model": args.model,
            "artifacts_dir": str(args.artifacts_dir),
            "git_head_sha": git_sha,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )

    if jobs:
        t0 = time.perf_counter()
        n_procs = max(1, min(int(args.workers), 2, len(jobs)))
        print(f"[wb:eval] Running {len(jobs)} episodes across {n_procs} CPU-throttled worker(s)...", flush=True)
        if n_procs == 1:
            for idx, job in enumerate(jobs, start=1):
                res = _eval_episode_worker(job)
                _append_jsonl_atomic(out_dir / f"{res['method']}_episodes.jsonl", res)
                print(
                    f"  [{idx}/{len(jobs)} | {time.perf_counter() - t0:6.1f}s] {res['method']:<16} "
                    f"task={res['task_id']:<34} ok={int(res['success'])} collat={int(res['collateral_fail'])} "
                    f"turns={res['turns_used']} skills={res['skill_calls']} yields={res['yield_count']}",
                    flush=True,
                )
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=n_procs) as pool:
                for idx, res in enumerate(pool.imap_unordered(_eval_episode_worker, jobs), start=1):
                    _append_jsonl_atomic(out_dir / f"{res['method']}_episodes.jsonl", res)
                    print(
                        f"  [{idx}/{len(jobs)} | {time.perf_counter() - t0:6.1f}s] {res['method']:<16} "
                        f"task={res['task_id']:<34} ok={int(res['success'])} collat={int(res['collateral_fail'])} "
                        f"turns={res['turns_used']} skills={res['skill_calls']} yields={res['yield_count']}",
                        flush=True,
                    )

    summary, report_md = analyze_wb_directory(out_dir)
    _write_json_atomic(out_dir / "summary.json", summary)
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")
    print("\n" + report_md, flush=True)


def cmd_analyze(args: argparse.Namespace) -> None:
    in_dir = Path(args.input_dir)
    summary, report_md = analyze_wb_directory(in_dir)
    _write_json_atomic(in_dir / "summary.json", summary)
    (in_dir / "report.md").write_text(report_md, encoding="utf-8")
    print(report_md, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="WorkBench benchmark runner for HybridSkill & baselines.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sp = sub.add_parser("splits", help="Generate/verify deterministic zero-leakage WorkBench splits.")
    p_sp.add_argument("--splits-path", type=str, default=str(DEFAULT_SPLITS_PATH))
    p_sp.set_defaults(func=cmd_splits)

    p_ind = sub.add_parser("induce", help="Run train CodeAct rollouts and induce all skill/workflow libraries.")
    p_ind.add_argument("--splits-path", type=str, default=str(DEFAULT_SPLITS_PATH))
    p_ind.add_argument("--num-train", type=int, default=60)
    p_ind.add_argument("--workers", type=int, default=1)
    p_ind.add_argument("--max-turns", type=int, default=12)
    p_ind.add_argument("--max-skills", type=int, default=12)
    p_ind.add_argument("--methods", type=str, default=",".join(INDUCIBLE_WB_TARGETS))
    p_ind.add_argument("--rollouts-path", type=str, default=str(ROOT_DIR / "outputs_workbench" / "train_rollouts.jsonl"))
    p_ind.add_argument("--artifacts-dir", type=str, default=str(DEFAULT_ARTIFACTS_DIR))
    p_ind.add_argument("--base-url", type=str, default="https://api.openai.com/v1")
    p_ind.add_argument("--model", type=str, default="gpt-6-luna")
    p_ind.add_argument("--cache-dir", type=str, default=str(ROOT_DIR / "cache" / "http_cache"))
    p_ind.add_argument("--ledger-path", type=str, default=str(ROOT_DIR / "outputs_workbench" / "http_ledger.jsonl"))
    p_ind.add_argument("--skip-rollouts", action="store_true")
    p_ind.add_argument("--allow-legacy-resume", action="store_true")
    p_ind.add_argument("--v2-clean", action="store_true", help="Enable domain-agnostic Clean V2 induction & fuzzer.")
    p_ind.add_argument("--train-fraction", type=float, default=1.0, help="Stratified fraction of train split (e.g. 0.25, 0.50, 1.0).")
    p_ind.add_argument("--inducer-model", type=str, default="", help="Optional backbone model for offline skill/workflow induction.")
    p_ind.add_argument("--inducer-base-url", type=str, default="", help="Optional base URL for --inducer-model.")
    p_ind.set_defaults(func=cmd_induce)

    p_ev = sub.add_parser("eval", help="Evaluate methods on dev_pilot, test_full, test_remaining420, or test_all600.")
    p_ev.add_argument(
        "--split",
        type=str,
        required=True,
        choices=["dev_pilot", "test_full", "test_remaining420", "test_all600", "train"],
    )
    p_ev.add_argument("--splits-path", type=str, default=str(DEFAULT_SPLITS_PATH))
    p_ev.add_argument("--methods", type=str, default=",".join(WB_MAIN_METHODS))
    p_ev.add_argument("--limit", type=int, default=0)
    p_ev.add_argument("--task-ids-file", type=str, default="")
    p_ev.add_argument("--workers", type=int, default=1)
    p_ev.add_argument("--max-turns", type=int, default=12)
    p_ev.add_argument("--output-dir", type=str, required=True)
    p_ev.add_argument("--artifacts-dir", type=str, default=str(DEFAULT_ARTIFACTS_DIR))
    p_ev.add_argument("--base-url", type=str, default="https://api.openai.com/v1")
    p_ev.add_argument("--model", type=str, default="gpt-6-luna")
    p_ev.add_argument("--cache-dir", type=str, default=str(ROOT_DIR / "cache" / "http_cache"))
    p_ev.add_argument("--ledger-path", type=str, default=str(ROOT_DIR / "outputs_workbench" / "http_ledger.jsonl"))
    p_ev.add_argument("--override-guard", type=str, default="")
    p_ev.add_argument("--override-write-stage", type=str, default="")
    p_ev.add_argument("--override-prompt-mode", type=str, default="")
    p_ev.add_argument("--allow-legacy-resume", action="store_true")
    p_ev.add_argument("--v2-clean", action="store_true", help="Enable domain-agnostic Clean V2 runtime & prompt mode.")
    p_ev.add_argument("--train-fraction", type=float, default=1.0, help="Optional provenance metadata tag for train fraction.")
    p_ev.add_argument("--inducer-model", type=str, default="", help="Optional provenance metadata tag for inducer model.")
    p_ev.add_argument("--inducer-base-url", type=str, default="", help="Optional provenance metadata tag for inducer base URL.")
    p_ev.set_defaults(func=cmd_eval)

    p_an = sub.add_parser("analyze", help="Recompute summary.json and report.md for an evaluation directory.")
    p_an.add_argument("--input-dir", type=str, required=True)
    p_an.set_defaults(func=cmd_analyze)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
