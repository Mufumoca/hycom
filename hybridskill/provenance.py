"""Immutable run-configuration fingerprinting and strict episode JSONL provenance utilities.

Prevents accidental cross-configuration resume mixing and validates episode JSONL
integrity (no malformed JSON lines, no duplicate task IDs, optional task-set and
run-fingerprint matching) across all benchmark runners and analysis scripts.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Iterable


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def sha256_json_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def sha256_file_if_exists(path: str | Path | None) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_git_head_sha(repo_root: str | Path | None = None) -> str:
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parent.parent
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        ).strip()
        return out
    except Exception:
        return "unknown"


def compute_run_fingerprint(spec: dict[str, Any]) -> str:
    """Compute a deterministic SHA256 fingerprint over immutable run-defining parameters."""
    canonical_keys = (
        "benchmark",
        "split",
        "task_ids_sha256",
        "model",
        "base_url",
        "temperature",
        "reasoning_config",
        "method",
        "method_flags",
        "max_steps",
        "max_completion_tokens",
        "artifacts_dir_manifest_sha256",
        "method_artifact_sha256",
        "system_prompt_sha256",
        "prelude_sha256",
    )
    filtered = {k: spec.get(k) for k in canonical_keys if k in spec}
    return sha256_json_canonical(filtered)


def check_method_run_compatibility(
    *,
    output_dir: str | Path,
    method_name: str,
    episodes_path: str | Path,
    fingerprint_spec: dict[str, Any],
    allow_legacy_unfingerprinted_resume: bool = False,
    config_filename: str | None = None,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Dry-run compatibility check WITHOUT writing files to disk.

    Call this for ALL requested methods before writing any config file so a later
    method failure leaves zero partial config writes in `output_dir`.
    Even when `allow_legacy_unfingerprinted_resume=True`, any existing config or
    episode row that carries a non-empty `run_fingerprint` different from `run_fp`
    is strictly rejected.
    """
    out_dir = Path(output_dir)
    run_fp = compute_run_fingerprint(fingerprint_spec)
    cfg_name = config_filename or f"run_config_{method_name}.json"
    method_cfg_path = out_dir / cfg_name

    if method_cfg_path.exists():
        existing_cfg = json.loads(method_cfg_path.read_text(encoding="utf-8"))
        prev_fp = str(existing_cfg.get("run_fingerprint") or "")
        if prev_fp and prev_fp != run_fp:
            raise RuntimeError(
                f"Incompatible resume in `{out_dir}` for `{method_name}`: "
                f"existing run_fingerprint `{prev_fp[:16]}` != requested `{run_fp[:16]}`. "
                f"Use a fresh `--output-dir` to avoid mixing configurations."
            )
        if not prev_fp and not allow_legacy_unfingerprinted_resume:
            raise RuntimeError(
                f"Existing `{method_cfg_path}` lacks `run_fingerprint`; refusing to overwrite or mix "
                f"new configuration `{run_fp[:16]}` into legacy directory `{out_dir}`."
            )

    completed = load_strict_episodes_jsonl(
        episodes_path,
        require_Exists=False,
        expected_run_fingerprint=(None if allow_legacy_unfingerprinted_resume else run_fp),
        forbid_foreign_fingerprint=run_fp,
    )
    return run_fp, completed


def write_method_run_config(
    *,
    output_dir: str | Path,
    method_name: str,
    run_fp: str,
    fingerprint_spec: dict[str, Any],
    full_config_metadata: dict[str, Any] | None = None,
    config_filename: str | None = None,
) -> Path:
    """Atomically persist `run_config_<method>.json` after compatibility checks pass."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_name = config_filename or f"run_config_{method_name}.json"
    method_cfg_path = out_dir / cfg_name
    merged_record = {
        **(full_config_metadata or {}),
        "method": method_name,
        "run_fingerprint": run_fp,
        "fingerprint_spec": fingerprint_spec,
    }
    tmp_path = method_cfg_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(merged_record, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, method_cfg_path)
    return method_cfg_path


def verify_and_prepare_method_run(
    *,
    output_dir: str | Path,
    method_name: str,
    episodes_path: str | Path,
    fingerprint_spec: dict[str, Any],
    full_config_metadata: dict[str, Any] | None = None,
    allow_legacy_unfingerprinted_resume: bool = False,
    config_filename: str | None = None,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Validate configuration compatibility BEFORE writing `run_config_<method>.json`."""
    run_fp, completed = check_method_run_compatibility(
        output_dir=output_dir,
        method_name=method_name,
        episodes_path=episodes_path,
        fingerprint_spec=fingerprint_spec,
        allow_legacy_unfingerprinted_resume=allow_legacy_unfingerprinted_resume,
        config_filename=config_filename,
    )
    write_method_run_config(
        output_dir=output_dir,
        method_name=method_name,
        run_fp=run_fp,
        fingerprint_spec=fingerprint_spec,
        full_config_metadata=full_config_metadata,
        config_filename=config_filename,
    )
    return run_fp, completed


def load_strict_episodes_jsonl(
    path: str | Path,
    *,
    require_Exists: bool = True,
    expected_task_ids: Iterable[str] | None = None,
    expected_run_fingerprint: str | None = None,
    forbid_foreign_fingerprint: str | None = None,
    reject_error_rows: bool = False,
) -> dict[str, dict[str, Any]]:
    """Strictly load a `*_episodes.jsonl` file keyed by `task_id`.

    Never silently skips malformed JSON lines or overwrites duplicate `task_id`s.
    - When `expected_run_fingerprint` is set, EVERY row must carry that exact `run_fingerprint`.
    - When `forbid_foreign_fingerprint` is set (used under `--allow-legacy-resume`), rows lacking
      `run_fingerprint` are permitted, but any row carrying a non-empty foreign `run_fingerprint`
      is strictly rejected!
    """
    p = Path(path)
    if not p.exists():
        if require_Exists:
            raise FileNotFoundError(f"Episode JSONL file not found: `{p}`")
        return {}

    records: dict[str, dict[str, Any]] = {}
    with p.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in `{p}` at line {lineno}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Non-object JSON row in `{p}` at line {lineno}.")
            tid = str(obj.get("task_id") or "").strip()
            if not tid:
                raise ValueError(f"Missing `task_id` in `{p}` at line {lineno}.")
            if tid in records:
                raise ValueError(f"Duplicate `task_id` `{tid}` in `{p}` at line {lineno}.")
            if "success" not in obj or not isinstance(obj["success"], bool):
                raise ValueError(
                    f"Invalid or missing boolean `success` for `{tid}` in `{p}` at line {lineno}."
                )
            if reject_error_rows and obj.get("error"):
                raise ValueError(
                    f"Error row detected for `{tid}` in `{p}` at line {lineno}: {obj.get('error')}"
                )
            row_fp = str(obj.get("run_fingerprint") or "")
            if expected_run_fingerprint is not None and row_fp != expected_run_fingerprint:
                raise RuntimeError(
                    f"Episode `{tid}` in `{p}` line {lineno} has run_fingerprint `{row_fp[:16]}` "
                    f"!= expected `{expected_run_fingerprint[:16]}`. Use a fresh output directory."
                )
            if forbid_foreign_fingerprint is not None and row_fp and row_fp != forbid_foreign_fingerprint:
                raise RuntimeError(
                    f"Episode `{tid}` in `{p}` line {lineno} has foreign run_fingerprint `{row_fp[:16]}` "
                    f"!= `{forbid_foreign_fingerprint[:16]}` even under legacy resume mode."
                )
            records[tid] = obj

    if expected_task_ids is not None:
        exp_set = {str(x).strip() for x in expected_task_ids if str(x).strip()}
        got_set = set(records.keys())
        if got_set != exp_set:
            missing = sorted(exp_set - got_set)[:5]
            extra = sorted(got_set - exp_set)[:5]
            raise ValueError(
                f"Task ID mismatch in `{p}`: expected {len(exp_set)}, got {len(got_set)} "
                f"(missing sample={missing}, extra sample={extra})."
            )
    return records
