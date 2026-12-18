#!/usr/bin/env python3
"""Parallel AppWorld benchmark runner with two-phase `run_fingerprint` verification,
atomic JSONL checkpointing, and strict resume validation.

Strictly uses `multiprocessing.get_context("spawn").Pool` (NEVER ThreadPoolExecutor!)
and `time.perf_counter()` (AppWorld mocks `time.time()` with `freezegun`!).
Note: `run_appworld_episode` (`hybridskill/env_runner.py`) acquires `acquire_global_cpu_slot()`
directly around each `AppWorld` context, so `_episode_worker` does not double-wrap it.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("APPWORLD_ROOT", os.path.expanduser("~/appworld-data"))

from appworld import load_task_ids  # noqa: E402
from appworld.task import Task  # noqa: E402

from hybridskill.baselines import (  # noqa: E402
    ARTIFACT_FILENAMES,
    SUPPORTED_METHODS,
    build_method_config,
    load_method_artifacts,
    resolve_v2_clean_mode,
)
from hybridskill.concurrency import enforce_low_cpu_priority  # noqa: E402
from hybridskill.provenance import (  # noqa: E402
    check_method_run_compatibility,
    load_strict_episodes_jsonl,
    resolve_git_head_sha,
    sha256_file_if_exists,
    sha256_json_canonical,
    write_method_run_config,
)


def _parse_optional_bool(val: str | None) -> bool | None:
    if val is None or not str(val).strip():
        return None
    low = str(val).strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean true/false, got `{val}`.")


def load_completed_task_ids(
    episodes_jsonl: Path,
    *,
    expected_run_fingerprint: str | None = None,
    forbid_foreign_fingerprint: str | None = None,
) -> set[str]:
    """Strictly validate `<method>_episodes.jsonl` and return completed `task_id`s."""
    records = load_strict_episodes_jsonl(
        episodes_jsonl,
        require_Exists=False,
        expected_run_fingerprint=expected_run_fingerprint,
        forbid_foreign_fingerprint=forbid_foreign_fingerprint,
    )
    return set(records.keys())


def append_episode_atomic(episodes_jsonl: Path, record: dict[str, Any]) -> None:
    """Atomically append one serialized `TaskEpisodeResult` JSON line using `fcntl.flock`."""
    episodes_jsonl.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, ensure_ascii=False) + "\n"
    with episodes_jsonl.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _select_benchmark_tasks(split: str, limit: int | None) -> list[str]:
    all_ids = list(load_task_ids(split))
    if limit is None or limit <= 0 or limit >= len(all_ids):
        return all_ids
    return all_ids[:limit]


def _resolve_reasoning_config(model: str) -> dict[str, Any]:
    low = (model or "").lower()
    if "deepseek" in low:
        return {"thinking": {"type": "disabled"}}
    return {"reasoning_effort": "none"}


def _episode_worker(job: dict[str, Any]) -> dict[str, Any]:
    enforce_low_cpu_priority()
    os.environ.setdefault("APPWORLD_ROOT", os.path.expanduser("~/appworld-data"))
    from hybridskill.client import LLMClient, LLMConfig
    from hybridskill.env_runner import run_appworld_episode

    task_id = job["task_id"]
    method_name = job["method"]
    run_fp = str(job["run_fingerprint"])
    task_spec = Task.load(task_id=task_id, load_ground_truth=False)
    turn0_cfg = build_method_config(
        method_name=method_name,
        instruction=task_spec.instruction,
        artifacts_dir=job["artifacts_dir"],
        override_guard=job.get("override_guard"),
        override_write_stage=job.get("override_write_stage"),
        override_prompt_mode=job.get("override_prompt_mode"),
        v2_clean=job.get("v2_clean"),
    )

    client = LLMClient(
        LLMConfig(
            base_url=job["base_url"],
            model=job["model"],
            cache_dir=job["cache_dir"],
            ledger_path=job["ledger_path"],
            max_calls=int(job.get("max_calls", 60000)),
            run_id=run_fp[:16],
            task_id=task_id,
        )
    )
    # `run_appworld_episode` acquires `acquire_global_cpu_slot()` internally around `AppWorld`.
    ep = run_appworld_episode(
        task_id=task_id,
        method_name=method_name,
        client=client,
        system_prompt=turn0_cfg["system_prompt"],
        prelude_code=turn0_cfg["prelude_code"],
        extra_user_context=turn0_cfg["extra_user_context"],
        max_turns=job["max_turns"],
        experiment_tag=job["experiment_tag"],
    )
    res_dict = ep.to_dict()
    res_dict["routed_skills"] = turn0_cfg.get("selected_names", [])
    res_dict["method_flags"] = turn0_cfg.get("method_flags", {})
    res_dict["system_prompt_sha256"] = turn0_cfg.get("system_prompt_sha256", "")
    res_dict["prelude_sha256"] = turn0_cfg.get("prelude_sha256", "")
    res_dict["run_fingerprint"] = run_fp
    res_dict["git_head"] = str(job.get("git_head") or "")
    return res_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AppWorld evaluation across baselines & HybridSkill.")
    parser.add_argument(
        "--split",
        type=str,
        required=True,
        choices=["dev", "test_normal", "test_challenge", "train"],
        help="AppWorld evaluation split.",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="codeact,awm,wikiskill,trove,asi,hybridskill",
        help="Comma-separated methods to evaluate.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Max tasks to run (0 = full split).")
    parser.add_argument("--task-ids-file", type=str, default="", help="Optional JSON/text file of task IDs (or key `appworld`).")
    parser.add_argument("--workers", type=int, default=2, help="Number of spawned worker processes (capped <=2).")
    parser.add_argument("--max-turns", type=int, default=15, help="Max REPL turns per task.")
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory for `<method>_episodes.jsonl` outputs.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=str(ROOT_DIR / "artifacts"),
        help="Directory containing induced skill/workflow artifacts.",
    )
    parser.add_argument("--base-url", type=str, default="https://api.openai.com/v1")
    parser.add_argument("--model", type=str, default="gpt-6-luna")
    parser.add_argument("--cache-dir", type=str, default=str(ROOT_DIR / "cache" / "http_cache"))
    parser.add_argument("--ledger-path", type=str, default=str(ROOT_DIR / "outputs" / "http_ledger.jsonl"))
    parser.add_argument("--max-calls", type=int, default=60000, help="Max live HTTP calls guardrail.")
    parser.add_argument("--experiment-tag", type=str, default="hs_bench")
    parser.add_argument("--override-guard", type=_parse_optional_bool, default=None)
    parser.add_argument("--override-write-stage", type=_parse_optional_bool, default=None)
    parser.add_argument("--override-prompt-mode", type=str, default=None)
    parser.add_argument("--v2-clean", action="store_true", help="Enable Clean V2 runtime prelude and domain-agnostic mechanism prompt.")
    parser.add_argument("--allow-legacy-resume", action="store_true", help="Allow resuming legacy unfingerprinted directories.")
    args = parser.parse_args()

    enforce_low_cpu_priority()

    v2_clean_arg: bool | None = True if args.v2_clean else None
    eff_v2_clean = resolve_v2_clean_mode(args.artifacts_dir, v2_clean_arg)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    preloaded_by_method: dict[str, list[dict[str, Any]]] = {}
    for m in methods:
        if m not in SUPPORTED_METHODS:
            raise ValueError(f"Unknown method `{m}`. Valid methods: {SUPPORTED_METHODS}")
        if m not in ("codeact", "raw_plus_guard", "hs_primitives_only"):
            preloaded_by_method[m] = load_method_artifacts(m, args.artifacts_dir)
        else:
            preloaded_by_method[m] = []

    output_dir = Path(args.output_dir)

    task_ids = _select_benchmark_tasks(args.split, args.limit if args.limit > 0 else None)
    if args.task_ids_file:
        raw_t = Path(args.task_ids_file).read_text(encoding="utf-8")
        obj_t = json.loads(raw_t) if args.task_ids_file.endswith(".json") else [x.strip() for x in raw_t.splitlines() if x.strip()]
        req_ids = list(obj_t["appworld"] if isinstance(obj_t, dict) else obj_t)
        valid_set = set(_select_benchmark_tasks(args.split, None))
        missing = [t for t in req_ids if t not in valid_set]
        if missing:
            raise ValueError(f"`--task-ids-file` contains IDs outside split `{args.split}`: {missing[:5]}")
        task_ids = req_ids

    task_instructions = {
        tid: str(Task.load(task_id=tid, load_ground_truth=False).instruction)
        for tid in task_ids
    }
    git_head = resolve_git_head_sha(ROOT_DIR)
    task_ids_sha = sha256_json_canonical(task_ids)
    manifest_sha = sha256_file_if_exists(Path(args.artifacts_dir) / "manifest.json")
    reasoning_cfg = _resolve_reasoning_config(args.model)

    # Phase 1: Dry-run `check_method_run_compatibility` across ALL requested methods
    # BEFORE writing any `run_config_<method>.json` or `run_config.json`!
    validated_plans: list[dict[str, Any]] = []
    for m in methods:
        ep_file = output_dir / f"{m}_episodes.jsonl"
        items_m = preloaded_by_method[m]
        per_task_cfgs = [
            build_method_config(
                method_name=m,
                instruction=task_instructions[tid],
                artifacts_dir=args.artifacts_dir,
                preloaded_items=items_m,
                override_guard=args.override_guard,
                override_write_stage=args.override_write_stage,
                override_prompt_mode=args.override_prompt_mode,
                v2_clean=v2_clean_arg,
            )
            for tid in task_ids
        ]
        ref_flags = dict(per_task_cfgs[0]["method_flags"]) if per_task_cfgs else {}
        ref_flags.pop("include_soft_notes", None)
        sys_sha = sha256_json_canonical([c["system_prompt_sha256"] for c in per_task_cfgs])
        prel_sha = sha256_json_canonical([c["prelude_sha256"] for c in per_task_cfgs])
        artifact_rel = ARTIFACT_FILENAMES.get(m, "")
        method_art_sha = (
            sha256_file_if_exists(Path(args.artifacts_dir) / artifact_rel)
            if artifact_rel
            else ""
        )

        fp_spec = {
            "benchmark": "appworld",
            "split": args.split,
            "task_ids_sha256": task_ids_sha,
            "model": args.model,
            "base_url": args.base_url.rstrip("/"),
            "temperature": 0.0,
            "reasoning_config": reasoning_cfg,
            "method": m,
            "method_flags": ref_flags,
            "max_steps": int(args.max_turns),
            "max_completion_tokens": 1200,
            "artifacts_dir_manifest_sha256": manifest_sha,
            "method_artifact_sha256": method_art_sha,
            "system_prompt_sha256": sys_sha,
            "prelude_sha256": prel_sha,
        }
        per_meta: dict[str, Any] = {
            "git_head": git_head,
            "split": args.split,
            "method": m,
            "num_tasks": len(task_ids),
            "task_ids": task_ids,
            "workers": args.workers,
            "max_turns": args.max_turns,
            "model": args.model,
            "base_url": args.base_url.rstrip("/"),
            "artifacts_dir": args.artifacts_dir,
        }
        if eff_v2_clean:
            per_meta["v2_clean"] = True
        run_fp, completed_map = check_method_run_compatibility(
            output_dir=output_dir,
            method_name=m,
            episodes_path=ep_file,
            fingerprint_spec=fp_spec,
            allow_legacy_unfingerprinted_resume=bool(args.allow_legacy_resume),
        )
        # Also validate `train_rollouts.jsonl` if resuming a train-split directory containing it
        if args.split == "train" and m == "codeact":
            train_rollouts_file = output_dir / "train_rollouts.jsonl"
            if train_rollouts_file.exists():
                extra_train = load_strict_episodes_jsonl(
                    train_rollouts_file,
                    require_Exists=False,
                    expected_run_fingerprint=(None if args.allow_legacy_resume else run_fp),
                    forbid_foreign_fingerprint=run_fp,
                )
                for tid_k, row_v in extra_train.items():
                    completed_map.setdefault(tid_k, row_v)

        validated_plans.append({
            "method": m,
            "ep_file": ep_file,
            "run_fp": run_fp,
            "fp_spec": fp_spec,
            "per_meta": per_meta,
            "completed_map": completed_map,
        })

    # Phase 2: All methods passed compatibility checks — persist configs atomically
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[dict[str, Any]] = []
    method_fingerprints: dict[str, str] = {}

    for plan in validated_plans:
        m = plan["method"]
        run_fp = plan["run_fp"]
        completed_map = plan["completed_map"]
        write_method_run_config(
            output_dir=output_dir,
            method_name=m,
            run_fp=run_fp,
            fingerprint_spec=plan["fp_spec"],
            full_config_metadata=plan["per_meta"],
        )
        method_fingerprints[m] = run_fp
        pending = [tid for tid in task_ids if tid not in completed_map]
        print(
            f"[run_benchmark] method={m:<18} split={args.split} fp={run_fp[:12]} "
            f"done={len(completed_map)}/{len(task_ids)} pending={len(pending)}",
            flush=True,
        )
        for tid in pending:
            jobs.append({
                "method": m,
                "task_id": tid,
                "max_turns": args.max_turns,
                "artifacts_dir": args.artifacts_dir,
                "base_url": args.base_url,
                "model": args.model,
                "cache_dir": args.cache_dir,
                "ledger_path": args.ledger_path,
                "max_calls": args.max_calls,
                "experiment_tag": f"{args.experiment_tag}_{args.split}",
                "override_guard": args.override_guard,
                "override_write_stage": args.override_write_stage,
                "override_prompt_mode": args.override_prompt_mode,
                "v2_clean": v2_clean_arg,
                "run_fingerprint": run_fp,
                "git_head": git_head,
            })

    merged_methods: list[str] = []
    merged_fps: dict[str, str] = {}
    rc_path = output_dir / "run_config.json"
    if rc_path.exists():
        try:
            prev_rc = json.loads(rc_path.read_text(encoding="utf-8"))
            merged_methods.extend(m for m in (prev_rc.get("methods") or []) if m not in merged_methods)
            merged_fps.update(prev_rc.get("method_fingerprints") or {})
        except Exception:
            pass
    for m in methods:
        if m not in merged_methods:
            merged_methods.append(m)
        merged_fps[m] = method_fingerprints[m]

    run_meta = {
        "git_head": git_head,
        "split": args.split,
        "methods": merged_methods,
        "method_fingerprints": merged_fps,
        "num_tasks": len(task_ids),
        "task_ids": task_ids,
        "workers": args.workers,
        "max_turns": args.max_turns,
        "model": args.model,
        "artifacts_dir": args.artifacts_dir,
    }
    tmp_rc = rc_path.with_suffix(".json.tmp")
    tmp_rc.write_text(json.dumps(run_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_rc, rc_path)

    if not jobs:
        print("[run_benchmark] All requested (method, task_id) episodes already completed!", flush=True)
        return

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    n_procs = max(1, min(args.workers, 2, len(jobs)))
    print(
        f"[run_benchmark] Launching {len(jobs)} episode jobs across {n_procs} low-priority (nice=15) workers...",
        flush=True,
    )

    done_counts: dict[str, int] = {m: 0 for m in methods}
    pass_counts: dict[str, int] = {m: 0 for m in methods}

    with ctx.Pool(processes=n_procs) as pool:
        for idx, res in enumerate(pool.imap_unordered(_episode_worker, jobs), start=1):
            m = res["method"]
            ep_file = output_dir / f"{m}_episodes.jsonl"
            append_episode_atomic(ep_file, res)
            done_counts[m] = done_counts.get(m, 0) + 1
            if res.get("success"):
                pass_counts[m] = pass_counts.get(m, 0) + 1
            elapsed = time.perf_counter() - t0
            print(
                f"  [{idx}/{len(jobs)} | {elapsed:6.1f}s] {m:<16} task={res['task_id']} "
                f"ok={int(bool(res.get('success')))} turns={res.get('turns_used')} "
                f"skills={res.get('skill_calls', 0)} yields={res.get('yield_count', 0)} "
                f"wall={res.get('wall_s', 0.0):.1f}s",
                flush=True,
            )

    total_s = time.perf_counter() - t0
    print(f"[run_benchmark] Finished {len(jobs)} episodes in {total_s:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
