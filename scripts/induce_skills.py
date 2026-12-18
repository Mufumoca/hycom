#!/usr/bin/env python3
"""Offline skill & workflow induction on stratified AppWorld `train` tasks ONLY.

Steps:
1. Deterministically selects a stratified `train` subset (e.g., `--num-train 30` across all 30
   distinct `train` scenario prefixes ordered for maximum multi-app diversity).
2. Runs `codeact` rollouts in parallel via `multiprocessing.get_context("spawn").Pool`,
   atomically checkpointing every completed episode to `<repo>/outputs/train_rollouts.jsonl`
   with clean resume support.
3. Induces and saves inspectable JSON artifacts for `awm`, `wikiskill` (Layer-2 Wiki + Layer-3 SKILL.md),
   `trove`, `asi`, `hybridskill`, and the Stage-4 ablations (`hs_no_fuzzer`, `hs_no_yield`,
   `hs_no_write_stage`) into `<repo>/memory_banks/gpt6_luna/appworld/` with a SHA256 `manifest.json`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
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

try:
    from appworld import load_task_ids  # noqa: E402
    from appworld.task import Task  # noqa: E402
except ImportError:  # pragma: no cover
    load_task_ids = None
    Task = None

from hybridskill.baselines import (  # noqa: E402
    BASE_APPWORLD_SYSTEM_PROMPT,
    induce_asi,
    induce_awm,
    induce_hybridskill,
    induce_trove,
    induce_wikiskill,
    resolve_v2_clean_mode,
)
from hybridskill.router import infer_instruction_apps  # noqa: E402

INDUCIBLE_TARGETS: tuple[str, ...] = (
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


def select_stratified_train_tasks(num_train: int = 30) -> list[str]:
    """Select `num_train` tasks from AppWorld `train` covering diverse scenarios & apps."""
    train_ids = load_task_ids("train")
    if num_train >= len(train_ids):
        return list(train_ids)

    by_scenario: dict[str, list[str]] = defaultdict(list)
    for tid in train_ids:
        by_scenario[tid.split("_")[0]].append(tid)

    # Group scenarios by primary/multi-app signature inferred purely from instruction text
    app_buckets: dict[str, list[str]] = defaultdict(list)
    for scen_id, tids in by_scenario.items():
        t0 = Task.load(task_id=tids[0], load_ground_truth=False)
        inferred = infer_instruction_apps(t0.instruction)
        if len(inferred) >= 2:
            bucket = "multi_" + "_".join(sorted(inferred[:2]))
        elif len(inferred) == 1:
            bucket = inferred[0]
        else:
            bucket = "other"
        app_buckets[bucket].append(scen_id)

    # Round-robin across app buckets (rarest/multi-app buckets first so minority apps are never starved)
    ordered_buckets = sorted(app_buckets.items(), key=lambda kv: (len(kv[1]), kv[0]))
    ordered_scenarios: list[str] = []
    max_len = max(len(v) for _, v in ordered_buckets)
    for idx in range(max_len):
        for _, scen_list in ordered_buckets:
            if idx < len(scen_list):
                ordered_scenarios.append(scen_list[idx])

    selected: list[str] = []
    # Pass 1: _1 task from each distinct scenario; Pass 2: _2; Pass 3: _3
    for variant_idx in range(3):
        for scen_id in ordered_scenarios:
            tids = by_scenario[scen_id]
            if variant_idx < len(tids):
                selected.append(tids[variant_idx])
                if len(selected) >= num_train:
                    return selected
    return selected[:num_train]


def subsample_stratified_train_ids(
    target_train_ids: list[str],
    train_fraction: float = 1.0,
) -> list[str]:
    """Deterministically subsample `target_train_ids` preserving scenario diversity (`S(0.25) ⊂ S(0.50) ⊂ S(1.0)`)."""
    frac = float(train_fraction)
    if frac <= 0.0 or frac > 1.0:
        raise ValueError(f"`train_fraction` must satisfy 0.0 < train_fraction <= 1.0 (got {train_fraction}).")
    if frac >= 1.0 or not target_train_ids:
        return list(target_train_ids)

    target_k = max(1, int(round(len(target_train_ids) * frac)))
    by_scen: dict[str, list[str]] = defaultdict(list)
    scen_order: list[str] = []
    for tid in target_train_ids:
        scen = str(tid).split("_")[0]
        if scen not in by_scen:
            scen_order.append(scen)
        by_scen[scen].append(tid)

    nested: list[str] = []
    max_variants = max((len(v) for v in by_scen.values()), default=0)
    for var_idx in range(max_variants):
        for scen in scen_order:
            if var_idx < len(by_scen[scen]):
                nested.append(by_scen[scen][var_idx])
                if len(nested) >= target_k:
                    return nested
    return nested[:target_k]


def subsample_stratified_train_results(
    train_results: list[dict[str, Any]],
    train_fraction: float = 1.0,
) -> list[dict[str, Any]]:
    """Deterministically subsample train rollout dicts (`0.25`, `0.50`, `1.0`) with nested scenario coverage."""
    if not train_results or float(train_fraction) >= 1.0:
        if float(train_fraction) <= 0.0 or float(train_fraction) > 1.0:
            raise ValueError(f"`train_fraction` must be in (0.0, 1.0], got {train_fraction}.")
        return list(train_results)
    ordered_ids = [str(r.get("task_id") or f"idx_{i}") for i, r in enumerate(train_results)]
    by_id = {str(r.get("task_id") or f"idx_{i}"): r for i, r in enumerate(train_results)}
    sub_ids = subsample_stratified_train_ids(ordered_ids, train_fraction=train_fraction)
    return [by_id[tid] for tid in sub_ids if tid in by_id]


def _load_existing_rollouts(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if not jsonl_path.exists():
        return completed
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            tid = rec.get("task_id")
            if isinstance(tid, str) and tid:
                completed[tid] = rec
    return completed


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


def _rollout_worker(job: dict[str, Any]) -> dict[str, Any]:
    try:
        os.nice(15)
    except OSError:
        pass
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("APPWORLD_ROOT", os.path.expanduser("~/appworld-data"))
    from hybridskill.client import LLMClient, LLMConfig
    from hybridskill.env_runner import run_appworld_episode

    cfg = LLMConfig(
        base_url=job["base_url"],
        model=job["model"],
        cache_dir=job["cache_dir"],
        ledger_path=job["ledger_path"],
    )
    client = LLMClient(cfg)
    ep = run_appworld_episode(
        task_id=job["task_id"],
        method_name="train_codeact",
        client=client,
        system_prompt=BASE_APPWORLD_SYSTEM_PROMPT,
        prelude_code="",
        extra_user_context="",
        max_turns=job["max_turns"],
        experiment_tag=job["experiment_tag"],
    )
    return ep.to_dict()


def _write_artifact_json(path: Path, payload: Any) -> dict[str, Any]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run stratified train rollouts and induce skill libraries.")
    parser.add_argument("--num-train", type=int, default=30, help="Number of stratified AppWorld train tasks.")
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=1.0,
        help="Deterministic scenario-stratified fraction of train tasks used for induction (e.g., 0.25, 0.50, 1.0).",
    )
    parser.add_argument("--workers", type=int, default=6, help="Spawn worker processes for train rollouts.")
    parser.add_argument("--max-turns", type=int, default=15, help="Max REPL turns per train rollout.")
    parser.add_argument("--max-skills", type=int, default=12, help="Max induced skills per method.")
    parser.add_argument(
        "--methods",
        type=str,
        default=",".join(INDUCIBLE_TARGETS),
        help="Comma-separated inducible targets to generate.",
    )
    parser.add_argument(
        "--rollouts-path",
        type=str,
        default=str(ROOT_DIR / "outputs" / "train_rollouts.jsonl"),
        help="Path to checkpointed train rollout JSONL.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=str(ROOT_DIR / "artifacts"),
        help="Output directory for induced JSON skill/workflow libraries.",
    )
    parser.add_argument("--base-url", type=str, default="https://api.openai.com/v1")
    parser.add_argument("--model", type=str, default="gpt-6-luna")
    parser.add_argument("--inducer-base-url", type=str, default="", help="Optional base URL override for offline skill induction.")
    parser.add_argument("--inducer-model", type=str, default="", help="Optional model override for offline skill induction.")
    parser.add_argument("--cache-dir", type=str, default=str(ROOT_DIR / "cache" / "http_cache"))
    parser.add_argument("--ledger-path", type=str, default=str(ROOT_DIR / "outputs" / "http_ledger.jsonl"))
    parser.add_argument("--experiment-tag", type=str, default="hs_train")
    parser.add_argument("--v2-clean", action="store_true", help="Enable Clean V2 zero-prior synthesis, multi-page fuzzing, and support-thresholded soft notes.")
    parser.add_argument("--skip-rollouts", action="store_true", help="Use existing rollouts JSONL without running missing tasks.")
    args = parser.parse_args()

    if args.train_fraction <= 0.0 or args.train_fraction > 1.0:
        raise ValueError(f"`--train-fraction` must be in (0.0, 1.0], got {args.train_fraction}.")

    t_start = time.perf_counter()
    rollouts_path = Path(args.rollouts_path)
    artifacts_dir = Path(args.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    eff_v2_clean = resolve_v2_clean_mode(artifacts_dir, True if args.v2_clean else None)

    requested_methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in requested_methods:
        if m not in INDUCIBLE_TARGETS:
            raise ValueError(f"Unknown inducible target `{m}`. Valid: {INDUCIBLE_TARGETS}")

    full_train_ids = select_stratified_train_tasks(args.num_train)
    target_train_ids = subsample_stratified_train_ids(full_train_ids, train_fraction=args.train_fraction)
    existing = _load_existing_rollouts(rollouts_path)

    if not args.skip_rollouts:
        pending_ids = [tid for tid in target_train_ids if tid not in existing]
        print(
            f"[induce_skills] Stratified train set: {len(target_train_ids)} tasks "
            f"(fraction={args.train_fraction:.2f} of {len(full_train_ids)}, {len(existing)} cached on disk, {len(pending_ids)} pending) | workers={args.workers}",
            flush=True,
        )
        if pending_ids:
            jobs = [
                {
                    "task_id": tid,
                    "max_turns": args.max_turns,
                    "base_url": args.base_url,
                    "model": args.model,
                    "cache_dir": args.cache_dir,
                    "ledger_path": args.ledger_path,
                    "experiment_tag": args.experiment_tag,
                }
                for tid in pending_ids
            ]
            ctx = mp.get_context("spawn")
            n_procs = max(1, min(args.workers, 2, len(jobs)))
            with ctx.Pool(processes=n_procs) as pool:
                for done_idx, res_dict in enumerate(pool.imap_unordered(_rollout_worker, jobs), start=1):
                    _append_jsonl_atomic(rollouts_path, res_dict)
                    existing[res_dict["task_id"]] = res_dict
                    print(
                        f"  [train {done_idx}/{len(jobs)}] task={res_dict['task_id']} "
                        f"success={res_dict['success']} turns={res_dict['turns_used']} "
                        f"wall={res_dict['wall_s']:.1f}s",
                        flush=True,
                    )

    official_train_ids = set(load_task_ids("train"))
    non_train_ids = sorted(tid for tid in existing if tid not in official_train_ids)
    if non_train_ids:
        raise ValueError(
            f"Rollouts file `{rollouts_path}` contains non-train task_ids: {non_train_ids[:5]}"
        )
    train_results = [existing[tid] for tid in target_train_ids if tid in existing]
    if not train_results:
        raise ValueError(
            f"Matched 0 of {len(target_train_ids)} target train_ids in `{rollouts_path}`."
        )

    inducer_model = args.inducer_model.strip() or args.model
    inducer_base_url = args.inducer_base_url.strip() or args.base_url

    n_succ = sum(1 for r in train_results if r.get("success"))
    print(
        f"[induce_skills] Inducing `{requested_methods}` (v2_clean={eff_v2_clean}, inducer={inducer_model}) "
        f"from {len(train_results)} train trajectories "
        f"(train TGC: {n_succ}/{len(train_results)} = {100.0 * n_succ / len(train_results):.1f}%)...",
        flush=True,
    )

    from hybridskill.client import LLMClient, LLMConfig

    client = LLMClient(
        LLMConfig(
            base_url=inducer_base_url,
            model=inducer_model,
            cache_dir=args.cache_dir,
            ledger_path=args.ledger_path,
        )
    )

    manifest_files: dict[str, Any] = {}
    manifest_path = artifacts_dir / "manifest.json"
    if manifest_path.exists():
        try:
            old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_files.update(old_manifest.get("artifacts", {}))
        except Exception:
            pass

    for method in requested_methods:
        m_t0 = time.perf_counter()
        if method == "awm":
            wfs = induce_awm(train_results, client, max_workflows=max(args.max_skills + 4, 14))
            meta = _write_artifact_json(artifacts_dir / "awm_workflows.json", wfs)
            manifest_files["awm"] = meta
        elif method == "wikiskill":
            wiki, cards = induce_wikiskill(train_results, client, max_cards=max(args.max_skills + 2, 12))
            meta_wiki = _write_artifact_json(artifacts_dir / "wikiskill_wiki.json", wiki)
            meta_cards = _write_artifact_json(artifacts_dir / "wikiskill_cards.json", cards)
            manifest_files["wikiskill_wiki"] = meta_wiki
            manifest_files["wikiskill"] = meta_cards
        elif method == "trove":
            skills = induce_trove(train_results, client, max_skills=args.max_skills)
            meta = _write_artifact_json(artifacts_dir / "trove_skills.json", skills)
            manifest_files["trove"] = meta
        elif method == "asi":
            skills = induce_asi(train_results, client, max_skills=args.max_skills)
            meta = _write_artifact_json(artifacts_dir / "asi_skills.json", skills)
            manifest_files["asi"] = meta
        elif method in ("hybridskill", "hs_no_fuzzer", "hs_no_yield", "hs_no_write_stage", "hs_unpruned_soft_notes"):
            hs_base_file = artifacts_dir / "hybridskill_skills.json"
            if method == "hs_no_write_stage" and hs_base_file.exists():
                skills = json.loads(hs_base_file.read_text(encoding="utf-8"))
            elif method == "hs_unpruned_soft_notes" and eff_v2_clean and hs_base_file.exists():
                from hybridskill.compiler import _induce_app_soft_notes_v2
                from hybridskill.fuzzer import load_appworld_api_schemas

                base_skills = json.loads(hs_base_file.read_text(encoding="utf-8"))
                schemas_aw = load_appworld_api_schemas()
                dyn_apps_aw = (
                    tuple(sorted(k for k in schemas_aw.keys() if k not in ("api_docs", "supervisor")))
                    if schemas_aw
                    else None
                )
                unpruned_by_app = _induce_app_soft_notes_v2(
                    train_results,
                    schemas_aw,
                    client,
                    prune_soft_notes=False,
                    domain_apps=dyn_apps_aw,
                )
                skills = []
                for sk_orig in base_skills:
                    sk_copy = dict(sk_orig)
                    merged_u: list[str] = []
                    for a in sk_copy.get("apps") or []:
                        for note_u in unpruned_by_app.get(a, []):
                            if note_u not in merged_u:
                                merged_u.append(note_u)
                    sk_copy["soft_notes"] = merged_u[:6]
                    skills.append(sk_copy)
            else:
                skills = induce_hybridskill(
                    train_results,
                    client,
                    max_skills=args.max_skills,
                    preset=method,
                    v2_clean=eff_v2_clean,
                )
            out_name = f"{method}_skills.json"
            meta = _write_artifact_json(artifacts_dir / out_name, skills)
            manifest_files[method] = meta
            if method == "hybridskill":
                manifest_files["hs_unrouted_all"] = dict(meta, note="Uses hybridskill_skills.json unrouted")
        m_dt = time.perf_counter() - m_t0
        print(f"  [induced] {method}: {manifest_files.get(method)} ({m_dt:.1f}s)", flush=True)

    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "inducer_model": inducer_model,
        "train_split_only": True,
        "train_fraction": float(args.train_fraction),
        "num_train_pool": len(full_train_ids),
        "num_train_rollouts": len(train_results),
        "num_train_success": n_succ,
        "train_task_ids": [r.get("task_id") for r in train_results],
        "elapsed_perf_s": round(time.perf_counter() - t_start, 2),
        "artifacts": manifest_files,
    }
    if eff_v2_clean:
        manifest["schema_version"] = "v2_clean"
    _write_artifact_json(manifest_path, manifest)
    print(f"[induce_skills] Saved SHA256 manifest to {manifest_path} in {manifest['elapsed_perf_s']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
