#!/usr/bin/env python3
"""Analyze AppWorld `<method>_episodes.jsonl` logs and generate `summary.json` & `report.md`.

Metrics computed (100% pure Python stdlib `math`):
- Task Goal Completion (`TGC %`)
- Scenario Goal Completion (`SGC %`), separating complete 3-variant AppWorld scenarios
  from partial-scenario subsets
- Collateral Damage Rate (`Collateral %`) & Silent Mis-Execution Rate (`SilentErr %`)
- Avg Turns, Avg Total Tokens, Token Savings % relative to `codeact`
- Skill Call Rate & Yield Recovery Telemetry
- Exact Two-Sided Paired McNemar p-value (`math.comb` + `math.ldexp`) + Holm-Bonferroni correction
- Strictly separates Table 1 (Main External Baselines compared with HybridSkill) from Table 2 (Ablations ONLY)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from hybridskill.baselines import (  # noqa: E402
    ABLATION_METHODS,
    MAIN_TABLE_METHODS,
    ORTHOGONAL_CONTROL_METHODS,
)
from hybridskill.provenance import load_strict_episodes_jsonl  # noqa: E402

ALL_ABLATION_AND_CONTROL_METHODS: tuple[str, ...] = ABLATION_METHODS + ORTHOGONAL_CONTROL_METHODS

METHOD_LABELS: dict[str, str] = {
    "codeact": "CodeAct (ICML'24)",
    "awm": "AWM (ICML'25)",
    "wikiskill": "WikiSkill (Google'26)",
    "trove": "TroVE (ICML'24)",
    "asi": "ASI (CMU'25)",
    "hybridskill": "**HybridSkill (Ours)**",
    "hs_no_fuzzer": "w/o Boundary Fuzzer",
    "hs_no_yield": "w/o `hs_yield` Split",
    "hs_no_write_stage": "w/o Staged Write Confirmation",
    "hs_unrouted_all": "w/o Top-k Skill Router",
    "hs_pure_noguard": "HybridSkill w/o Completion Control",
    "raw_plus_guard": "Raw REPL + Completion Control",
    "hs_soft_only": "w/o Compiled Hard Macros",
    "hs_hard_only_nosoft": "w/o Contrastive Soft Notes",
    "hs_unrouted_fixed_notes": "w/o App-Matched Routing (Fixed Note Cap)",
}


def exact_mcnemar_pvalue(n10: int, n01: int) -> float:
    """Exact two-sided paired McNemar binomial p-value on discordant counts `(n10, n01)`."""
    if n10 < 0 or n01 < 0:
        raise ValueError("Discordant counts must be non-negative.")
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail_comb_sum = sum(math.comb(n, j) for j in range(k + 1))
    p_two_sided = 2.0 * math.ldexp(tail_comb_sum, -n)
    return min(1.0, p_two_sided)


def holm_bonferroni_adjust(raw_pvalues: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni multiple-hypothesis p-value adjustment."""
    if not raw_pvalues:
        return {}
    ordered = sorted(raw_pvalues.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (key, p_raw) in enumerate(ordered):
        scaled = (m - idx) * float(p_raw)
        running_max = max(running_max, scaled)
        adjusted[key] = min(1.0, running_max)
    return adjusted


def compute_paired_mcnemar(
    ref_episodes: dict[str, dict[str, Any]],
    other_episodes: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute paired contingency table `(n11, n10, n01, n00)` and exact McNemar p-value."""
    ref_keys = set(ref_episodes.keys())
    other_keys = set(other_episodes.keys())
    if ref_keys != other_keys:
        missing_in_other = sorted(ref_keys - other_keys)[:5]
        missing_in_ref = sorted(other_keys - ref_keys)[:5]
        raise ValueError(
            f"Mismatched task sets in paired comparison: len(ref)={len(ref_keys)} compared with "
            f"len(other)={len(other_keys)} (ref_only={missing_in_other}, other_only={missing_in_ref})."
        )
    shared_ids = sorted(ref_keys)
    n11 = n10 = n01 = n00 = 0
    for tid in shared_ids:
        a = bool(ref_episodes[tid].get("success"))
        b = bool(other_episodes[tid].get("success"))
        if a and b:
            n11 += 1
        elif a and not b:
            n10 += 1
        elif not a and b:
            n01 += 1
        else:
            n00 += 1

    p_val = exact_mcnemar_pvalue(n10, n01)
    n_shared = len(shared_ids)
    delta_tgc_pp = (100.0 * (n10 - n01) / n_shared) if n_shared > 0 else 0.0
    return {
        "n_shared": n_shared,
        "n11": n11,
        "n10_ref_wins": n10,
        "n01_other_wins": n01,
        "n00": n00,
        "delta_tgc_pp": round(delta_tgc_pp, 2),
        "p_exact": p_val,
    }


def compute_scenario_goal_completion_breakdown(
    episodes: list[dict[str, Any]],
    *,
    full_scenario_size: int = 3,
) -> dict[str, Any]:
    """Separate full-scenario SGC (`len == full_scenario_size`) from partial-scenario SGC."""
    if not episodes:
        return {
            "full_sgc_pct": None,
            "num_full_scenarios": 0,
            "num_passed_full_scenarios": 0,
            "partial_sgc_pct": None,
            "num_partial_scenarios": 0,
            "num_passed_partial_scenarios": 0,
            "all_grouped_sgc_pct": 0.0,
            "num_all_scenarios": 0,
            "num_passed_all_scenarios": 0,
        }

    by_scen: dict[str, list[bool]] = defaultdict(list)
    for ep in episodes:
        scen_id = str(ep.get("task_id", "")).split("_")[0]
        by_scen[scen_id].append(bool(ep.get("success")))

    full_groups = [v for v in by_scen.values() if len(v) >= full_scenario_size]
    partial_groups = [v for v in by_scen.values() if 0 < len(v) < full_scenario_size]

    n_full = len(full_groups)
    n_full_pass = sum(1 for v in full_groups if all(v))
    full_pct = (100.0 * n_full_pass / n_full) if n_full > 0 else None

    n_part = len(partial_groups)
    n_part_pass = sum(1 for v in partial_groups if all(v))
    part_pct = (100.0 * n_part_pass / n_part) if n_part > 0 else None

    n_all = len(by_scen)
    n_all_pass = sum(1 for v in by_scen.values() if v and all(v))
    all_pct = 100.0 * n_all_pass / max(n_all, 1)

    return {
        "full_sgc_pct": full_pct,
        "num_full_scenarios": n_full,
        "num_passed_full_scenarios": n_full_pass,
        "partial_sgc_pct": part_pct,
        "num_partial_scenarios": n_part,
        "num_passed_partial_scenarios": n_part_pass,
        "all_grouped_sgc_pct": all_pct,
        "num_all_scenarios": n_all,
        "num_passed_all_scenarios": n_all_pass,
    }


def compute_scenario_goal_completion(
    episodes: list[dict[str, Any]],
    *,
    full_scenario_size: int = 3,
) -> tuple[float, int, int]:
    """Compute SGC % over complete scenarios when present (else grouped scenarios)."""
    bd = compute_scenario_goal_completion_breakdown(
        episodes,
        full_scenario_size=full_scenario_size,
    )
    if bd["num_full_scenarios"] > 0:
        return (
            float(bd["full_sgc_pct"] or 0.0),
            int(bd["num_passed_full_scenarios"]),
            int(bd["num_full_scenarios"]),
        )
    return (
        float(bd["all_grouped_sgc_pct"]),
        int(bd["num_passed_all_scenarios"]),
        int(bd["num_all_scenarios"]),
    )


def load_episodes_file(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    loaded = load_strict_episodes_jsonl(jsonl_path, require_Exists=True)
    return dict(sorted(loaded.items()))


def summarize_method_episodes(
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
    scen_bd = compute_scenario_goal_completion_breakdown(eps, full_scenario_size=3)
    if scen_bd["num_full_scenarios"] > 0:
        sgc_pct = float(scen_bd["full_sgc_pct"] or 0.0)
        n_scen_pass = int(scen_bd["num_passed_full_scenarios"])
        n_scen_total = int(scen_bd["num_full_scenarios"])
    else:
        sgc_pct = float(scen_bd["all_grouped_sgc_pct"])
        n_scen_pass = int(scen_bd["num_passed_all_scenarios"])
        n_scen_total = int(scen_bd["num_all_scenarios"])

    collateral_cnt = sum(1 for e in eps if e.get("collateral_fail"))
    silent_cnt = sum(1 for e in eps if e.get("silent_misexec_flag"))

    avg_turns = sum(float(e.get("turns_used", 0)) for e in eps) / n
    avg_prompt_tok = sum(float(e.get("prompt_tokens", 0)) for e in eps) / n
    avg_comp_tok = sum(float(e.get("completion_tokens", 0)) for e in eps) / n
    avg_total_tok = avg_prompt_tok + avg_comp_tok

    if codeact_avg_tokens and codeact_avg_tokens > 0:
        tok_savings_pct = 100.0 * (codeact_avg_tokens - avg_total_tok) / codeact_avg_tokens
    else:
        tok_savings_pct = 0.0

    skill_ep_cnt = sum(1 for e in eps if int(e.get("skill_calls", 0)) > 0)
    total_skill_calls = sum(int(e.get("skill_calls", 0)) for e in eps)
    yield_ep_cnt = sum(1 for e in eps if int(e.get("yield_count", 0)) > 0)
    total_yields = sum(int(e.get("yield_count", 0)) for e in eps)
    total_yield_resolved = sum(int(e.get("yield_resolved", 0)) for e in eps)
    yield_ep_succ = sum(1 for e in eps if int(e.get("yield_count", 0)) > 0 and e.get("success"))

    yield_recovery_pct = (
        100.0 * total_yield_resolved / total_yields if total_yields > 0 else None
    )
    yield_ep_success_pct = (
        100.0 * yield_ep_succ / yield_ep_cnt if yield_ep_cnt > 0 else None
    )

    test_ratios = [
        float(e.get("num_passed", 0)) / max(float(e.get("num_tests", 1)), 1.0)
        for e in eps
    ]
    unit_test_pass_pct = 100.0 * sum(test_ratios) / n

    by_diff: dict[str, dict[str, Any]] = {}
    diff_groups: dict[int, list[bool]] = defaultdict(list)
    for e in eps:
        d = int(e.get("difficulty", 0) or 0)
        if d > 0:
            diff_groups[d].append(bool(e.get("success")))
    for d, vals in sorted(diff_groups.items()):
        by_diff[f"d{d}"] = {
            "count": len(vals),
            "tgc_pct": round(100.0 * sum(1 for v in vals if v) / len(vals), 2),
        }

    return {
        "method": method_name,
        "label": METHOD_LABELS.get(method_name, method_name),
        "num_tasks": n,
        "num_passed_tasks": n_succ,
        "tgc_pct": round(tgc_pct, 2),
        "num_scenarios": n_scen_total,
        "num_passed_scenarios": n_scen_pass,
        "sgc_pct": round(sgc_pct, 2),
        "full_sgc_pct": (
            round(float(scen_bd["full_sgc_pct"]), 2)
            if scen_bd["full_sgc_pct"] is not None
            else None
        ),
        "num_full_scenarios": int(scen_bd["num_full_scenarios"]),
        "num_passed_full_scenarios": int(scen_bd["num_passed_full_scenarios"]),
        "partial_sgc_pct": (
            round(float(scen_bd["partial_sgc_pct"]), 2)
            if scen_bd["partial_sgc_pct"] is not None
            else None
        ),
        "num_partial_scenarios": int(scen_bd["num_partial_scenarios"]),
        "num_passed_partial_scenarios": int(scen_bd["num_passed_partial_scenarios"]),
        "all_grouped_sgc_pct": round(float(scen_bd["all_grouped_sgc_pct"]), 2),
        "unit_test_pass_pct": round(unit_test_pass_pct, 2),
        "collateral_pct": round(100.0 * collateral_cnt / n, 2),
        "silent_err_pct": round(100.0 * silent_cnt / n, 2),
        "avg_turns": round(avg_turns, 2),
        "avg_prompt_tokens": round(avg_prompt_tok, 1),
        "avg_completion_tokens": round(avg_comp_tok, 1),
        "avg_total_tokens": round(avg_total_tok, 1),
        "token_savings_vs_codeact_pct": round(tok_savings_pct, 2),
        "skill_call_episode_rate_pct": round(100.0 * skill_ep_cnt / n, 2),
        "avg_skill_calls": round(total_skill_calls / n, 2),
        "total_yields": total_yields,
        "yield_episode_rate_pct": round(100.0 * yield_ep_cnt / n, 2),
        "yield_recovery_pct": round(yield_recovery_pct, 2) if yield_recovery_pct is not None else None,
        "yield_episode_success_pct": round(yield_ep_success_pct, 2) if yield_ep_success_pct is not None else None,
        "avg_wall_s": round(sum(float(e.get("wall_s", 0.0)) for e in eps) / n, 2),
        "by_difficulty": by_diff,
    }


def _fmt_p(p_val: float | None) -> str:
    if p_val is None:
        return "—"
    if p_val < 0.0001:
        return f"{p_val:.2e}"
    return f"{p_val:.4f}"


def _fmt_sgc_cell(st: dict[str, Any]) -> str:
    if st.get("full_sgc_pct") is not None:
        return f"{st['full_sgc_pct']:.2f}"
    return "—"


def analyze_directory(input_dir: Path, reference_method: str = "hybridskill") -> tuple[dict[str, Any], str]:
    episodes_map: dict[str, dict[str, dict[str, Any]]] = {}
    for p in sorted(input_dir.glob("*_episodes.jsonl")):
        m_name = p.name[: -len("_episodes.jsonl")]
        loaded = load_episodes_file(p)
        if loaded:
            episodes_map[m_name] = loaded

    if not episodes_map:
        raise FileNotFoundError(f"No `*_episodes.jsonl` files with valid episodes found in `{input_dir}`.")

    codeact_avg_tok: float | None = None
    if "codeact" in episodes_map:
        ca_eps = list(episodes_map["codeact"].values())
        if ca_eps:
            codeact_avg_tok = sum(
                float(e.get("prompt_tokens", 0)) + float(e.get("completion_tokens", 0))
                for e in ca_eps
            ) / len(ca_eps)

    ordered_keys: list[str] = []
    for m in list(MAIN_TABLE_METHODS) + list(ALL_ABLATION_AND_CONTROL_METHODS) + sorted(episodes_map.keys()):
        if m in episodes_map and m not in ordered_keys:
            ordered_keys.append(m)

    metrics_by_method: dict[str, dict[str, Any]] = {
        m: summarize_method_episodes(m, episodes_map[m], codeact_avg_tokens=codeact_avg_tok)
        for m in ordered_keys
    }

    paired_main: dict[str, dict[str, Any]] = {}
    paired_ablation: dict[str, dict[str, Any]] = {}

    if reference_method in episodes_map:
        ref_eps = episodes_map[reference_method]
        raw_main_p: dict[str, float] = {}
        for m in MAIN_TABLE_METHODS:
            if m != reference_method and m in episodes_map:
                comp = compute_paired_mcnemar(ref_eps, episodes_map[m])
                paired_main[m] = comp
                raw_main_p[m] = comp["p_exact"]
        adj_main_p = holm_bonferroni_adjust(raw_main_p)
        for m, p_adj in adj_main_p.items():
            paired_main[m]["p_holm"] = p_adj

        raw_abl_p: dict[str, float] = {}
        for m in ALL_ABLATION_AND_CONTROL_METHODS:
            if m != reference_method and m in episodes_map:
                comp = compute_paired_mcnemar(ref_eps, episodes_map[m])
                paired_ablation[m] = comp
                raw_abl_p[m] = comp["p_exact"]
        adj_abl_p = holm_bonferroni_adjust(raw_abl_p)
        for m, p_adj in adj_abl_p.items():
            paired_ablation[m]["p_holm"] = p_adj

    summary = {
        "input_dir": str(input_dir),
        "reference_method": reference_method,
        "main_table_methods": [m for m in MAIN_TABLE_METHODS if m in metrics_by_method],
        "ablation_table_methods": [m for m in ALL_ABLATION_AND_CONTROL_METHODS if m in metrics_by_method],
        "metrics": metrics_by_method,
        "mcnemar_vs_main_baselines": paired_main,
        "mcnemar_vs_ablations": paired_ablation,
    }

    md_lines: list[str] = [
        "# AppWorld Evaluation Report — `HybridSkill`",
        "",
        "## Table 1: Main Benchmark Comparison (`HybridSkill` Compared with External Published Baselines)",
        "",
        "| Method | N | TGC (%) | Full SGC (%) | Collateral (%) | Avg Turns | Avg Tokens | Tok Save (%) | Skill Call (%) | McNemar $p$ | Holm $p$ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for m in MAIN_TABLE_METHODS:
        if m not in metrics_by_method:
            continue
        st = metrics_by_method[m]
        mc = paired_main.get(m, {})
        p_raw = _fmt_p(mc.get("p_exact")) if m != reference_method else "—"
        p_holm = _fmt_p(mc.get("p_holm")) if m != reference_method else "—"
        md_lines.append(
            f"| {st['label']} | {st['num_tasks']} | {st['tgc_pct']:.2f} | {_fmt_sgc_cell(st)} | "
            f"{st['collateral_pct']:.2f} | {st['avg_turns']:.2f} | "
            f"{st['avg_total_tokens']:.0f} | {st['token_savings_vs_codeact_pct']:+.1f} | "
            f"{st['skill_call_episode_rate_pct']:.1f} | {p_raw} | {p_holm} |"
        )

    any_partial = any(st.get("num_partial_scenarios", 0) > 0 for st in metrics_by_method.values())
    if any_partial:
        sample_st = next(iter(metrics_by_method.values()))
        md_lines.append(
            f"\n*Note: Full SGC is computed strictly over complete 3-task AppWorld scenarios "
            f"(`{sample_st['num_full_scenarios']}` full scenarios, `{sample_st['num_partial_scenarios']}` "
            f"partial-scenario slices excluded from Full SGC and reported separately in `summary.json`).*"
        )

    present_ablations = [m for m in ALL_ABLATION_AND_CONTROL_METHODS if m in metrics_by_method]
    if present_ablations:
        md_lines.extend([
            "",
            "## Table 2: Stage-4 Component Ablation Study (Internal Variants Only)",
            "",
            "| Variant | N | TGC (%) | Full SGC (%) | Collateral (%) | Avg Turns | Avg Tokens | Yields | Yield Recov (%) | McNemar $p$ | Holm $p$ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        if reference_method in metrics_by_method:
            st_ref = metrics_by_method[reference_method]
            yr_ref = f"{st_ref['yield_recovery_pct']:.1f}" if st_ref["yield_recovery_pct"] is not None else "—"
            md_lines.append(
                f"| {st_ref['label']} | {st_ref['num_tasks']} | {st_ref['tgc_pct']:.2f} | {_fmt_sgc_cell(st_ref)} | "
                f"{st_ref['collateral_pct']:.2f} | {st_ref['avg_turns']:.2f} | "
                f"{st_ref['avg_total_tokens']:.0f} | {st_ref['total_yields']} | {yr_ref} | — | — |"
            )
        for m in present_ablations:
            st = metrics_by_method[m]
            mc = paired_ablation.get(m, {})
            yr = f"{st['yield_recovery_pct']:.1f}" if st["yield_recovery_pct"] is not None else "—"
            md_lines.append(
                f"| {st['label']} | {st['num_tasks']} | {st['tgc_pct']:.2f} | {_fmt_sgc_cell(st)} | "
                f"{st['collateral_pct']:.2f} | {st['avg_turns']:.2f} | "
                f"{st['avg_total_tokens']:.0f} | {st['total_yields']} | {yr} | "
                f"{_fmt_p(mc.get('p_exact'))} | {_fmt_p(mc.get('p_holm'))} |"
            )

    if paired_main:
        md_lines.extend([
            "",
            f"## Table 3: Paired Discordance Breakdown (`{reference_method}` Relative to External Baselines)",
            "",
            "| Baseline | Shared N | Both Pass ($n_{11}$) | Ours Wins ($n_{10}$) | Baseline Wins ($n_{01}$) | Both Fail ($n_{00}$) | $\\Delta$ TGC (pp) | Exact $p$ | Holm $p$ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for m, mc in paired_main.items():
            md_lines.append(
                f"| {METHOD_LABELS.get(m, m)} | {mc['n_shared']} | {mc['n11']} | "
                f"**{mc['n10_ref_wins']}** | {mc['n01_other_wins']} | {mc['n00']} | "
                f"{mc['delta_tgc_pp']:+.2f} | {_fmt_p(mc['p_exact'])} | {_fmt_p(mc.get('p_holm'))} |"
            )

    md_lines.extend([
        "",
        "## Skill Usage & Soft/Hard Yield Telemetry",
        "",
        "| Method | Avg Skill Calls | Skill Episode Rate (%) | Total `[HYBRID_YIELD]` | Yield Recovery (%) | Yield Episode Success (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for m in ordered_keys:
        st = metrics_by_method[m]
        yr = f"{st['yield_recovery_pct']:.1f}" if st["yield_recovery_pct"] is not None else "—"
        yes = f"{st['yield_episode_success_pct']:.1f}" if st["yield_episode_success_pct"] is not None else "—"
        md_lines.append(
            f"| {st['label']} | {st['avg_skill_calls']:.2f} | {st['skill_call_episode_rate_pct']:.1f} | "
            f"{st['total_yields']} | {yr} | {yes} |"
        )

    report_md = "\n".join(md_lines) + "\n"
    return summary, report_md


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze AppWorld benchmark JSONL outputs.")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory containing `<method>_episodes.jsonl`.")
    parser.add_argument("--output-dir", type=str, default="", help="Defaults to `--input-dir`.")
    parser.add_argument("--reference", type=str, default="hybridskill", help="Reference method for paired McNemar.")
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir) if args.output_dir else in_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary, report_md = analyze_directory(in_dir, reference_method=args.reference)
    summary_path = out_dir / "summary.json"
    report_path = out_dir / "report.md"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(report_md, encoding="utf-8")
    print(report_md)
    print(f"[analyze_results] Wrote `{summary_path}` and `{report_path}`.")


if __name__ == "__main__":
    main()
