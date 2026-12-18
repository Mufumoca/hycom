"""BFCL v4 Multi-Turn Stateful REPL Environment, Official Checker, Baselines & HybridSkill.

Implements faithful support for all 6 Main-Table methods on Berkeley Function Calling
Leaderboard (BFCL v4) Stateful Multi-Turn (`base`, `miss_param`, `miss_func`):
  1. `codeact`     : Standard CodeAct Python REPL (Wang et al., ICML 2024)
  2. `awm`         : Agent Workflow Memory (Wang et al., ICML 2025)
  3. `wikiskill`   : WikiSkill 3-Layer Raw->Wiki->SKILL.md (Tang et al., 2026)
  4. `trove`       : TroVE Periodic-Trimming Monolithic Python Toolbox (Wang et al., ICML 2024)
  5. `asi`         : Agent Skill Induction Trajectory-Abstracted Python Skills (Wang et al., CMU 2025)
  6. `hybridskill` : HybridSkill Soft/Hard Split Interruptible Skills with Boundary Fuzzing (Ours)

Hard Guarantees:
  - Uses `LLMClient` from `hybridskill/client.py` (`https://api.openai.com/v1`, `gpt-6-luna`).
  - Wraps EVERY episode execution in `with acquire_global_cpu_slot():` from `hybridskill/concurrency.py`.
  - Never writes temporary files to `/tmp` (`tmpfs`).
  - Mounts every induced skill function inside its own `try ... except` block so one bad skill
    never blocks sibling skills.
  - Grades strictly via BFCL's official `multi_turn_checker` (`state_checker` + `response_checker`)
    with full cleanup of `multi_turn_utils` globals so zero state leaks across runs.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
import contextlib
import copy
import dataclasses
from dataclasses import dataclass, field
import hashlib
import importlib
import importlib.util
import inspect
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
import traceback
import types
from typing import Any
import uuid

ROOT_DIR = Path(__file__).resolve().parents[2]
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

BFCL_REPO_ROOT = Path(os.environ.get("BFCL_ROOT", str(ROOT_DIR / "external_benchmarks" / "gorilla" / "berkeley-function-call-leaderboard")))
if str(BFCL_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(BFCL_REPO_ROOT))

_HAS_BFCL_EVAL = True
try:
    from bfcl_eval.constants.default_prompts import (  # noqa: E402
        DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC,
    )
    from bfcl_eval.constants.executable_backend_config import (  # noqa: E402
        CLASS_FILE_PATH_MAPPING,
        MULTI_TURN_FUNC_DOC_FILE_MAPPING,
        STATELESS_CLASSES,
    )
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils  # noqa: E402
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (  # noqa: E402
        _compare_instances,
        multi_turn_checker,
        response_checker,
        state_checker,
    )
except ImportError:  # pragma: no cover - optional external BFCL checkout
    _HAS_BFCL_EVAL = False
    DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC = ""
    CLASS_FILE_PATH_MAPPING = {}
    MULTI_TURN_FUNC_DOC_FILE_MAPPING = {}
    STATELESS_CLASSES = set()
    multi_turn_utils = None
    _compare_instances = None
    multi_turn_checker = None
    response_checker = None
    state_checker = None

from hybridskill.client import LLMClient  # noqa: E402
from hybridskill.concurrency import acquire_global_cpu_slot  # noqa: E402
from hybridskill.env_runner import extract_python_code  # noqa: E402
from hybridskill.provenance import sha256_file_if_exists, sha256_json_canonical, sha256_text  # noqa: E402
from hybridskill.subprocess_sandbox import (  # noqa: E402
    SubprocessREPLSandbox,
    run_one_shot_isolated_skill,
)

# ---------------------------------------------------------------------------
# 1. Constants, App Mappings & Dataset / Split Loaders
# ---------------------------------------------------------------------------

EXTERNAL_BFCL_BASELINES: tuple[str, ...] = (
    "codeact",
    "awm",
    "wikiskill",
    "trove",
    "asi",
)

MAIN_TABLE_METHODS: tuple[str, ...] = (
    "codeact",
    "awm",
    "wikiskill",
    "trove",
    "asi",
    "hybridskill",
)

ABLATION_METHODS: tuple[str, ...] = (
    "hs_no_fuzzer",
    "hs_no_yield",
    "hs_no_write_stage",
    "hs_unrouted_all",
)

ORTHOGONAL_ABLATION_METHODS: tuple[str, ...] = (
    "hs_pure_noguard",
    "raw_plus_guard",
    "hs_soft_only",
    "hs_hard_only_nosoft",
    "hs_unrouted_fixed_notes",
    "hs_unverified_same_prompt",
)

ROUTED_EXTERNAL_CONTROL_METHODS: tuple[str, ...] = (
    "awm_routed",
    "wikiskill_routed",
    "trove_routed",
    "asi_routed",
)

V2_CONTROL_METHODS: tuple[str, ...] = (
    "hs_primitives_only",
    "awm_routed",
    "wikiskill_routed",
    "trove_routed",
    "asi_routed",
    "hs_static_turn0_router",
    "hs_unpruned_soft_notes",
)

ALL_BFCL_METHODS: tuple[str, ...] = (
    MAIN_TABLE_METHODS + ABLATION_METHODS + ORTHOGONAL_ABLATION_METHODS + V2_CONTROL_METHODS
)

BFCL_METHOD_LABELS: dict[str, str] = {
    "codeact": "CodeAct (ICML'24)",
    "awm": "AWM (ICML'25)",
    "wikiskill": "WikiSkill (Google'26)",
    "trove": "TroVE (ICML'24)",
    "asi": "ASI (CMU'25)",
    "hybridskill": "HybridSkill (Ours)",
    "hs_no_fuzzer": "w/o Boundary Fuzzer",
    "hs_no_yield": "w/o `hs_yield` & Soft/Hard Split",
    "hs_no_write_stage": "w/o Staged Write & Post-Call Gate",
    "hs_unrouted_all": "w/o Top-k Skill Router",
    "hs_pure_noguard": "HybridSkill w/o Runtime Completion Guard",
    "raw_plus_guard": "Raw REPL + Runtime Completion Guard Only",
    "hs_soft_only": "w/o Compiled Hard Macros",
    "hs_hard_only_nosoft": "w/o Contrastive Soft Notes",
    "hs_unrouted_fixed_notes": "w/o App-Matched Routing (Fixed Note Cap)",
    "hs_unverified_same_prompt": "w/o Verifier (Same Synthesis Prompt, Round-0)",
    "hs_primitives_only": "Runtime Primitives Only (0 Compiled Skills, 0 Notes, 0 Guard)",
    "awm_routed": "AWM + Domain Filter C(q_t), K<=3",
    "wikiskill_routed": "WikiSkill + Domain Filter C(q_t), K<=3",
    "trove_routed": "TroVE + Domain Filter C(q_t), K<=3",
    "asi_routed": "ASI + Domain Filter C(q_t), K<=3",
    "hs_static_turn0_router": "HybridSkill w/o Turn-Adaptive Incremental Router (Static Turn-0)",
    "hs_unpruned_soft_notes": "HybridSkill w/o Support-Gated Soft-Note Pruning",
}

BFCL_CATEGORIES: tuple[str, ...] = ("base", "miss_param", "miss_func")
BFCL_ALL_CATEGORIES: tuple[str, ...] = ("base", "miss_param", "miss_func", "long_context")

BFCL_CLASS_TO_APP: dict[str, str] = {
    "GorillaFileSystem": "gorilla_file_system",
    "TradingBot": "trading_bot",
    "TravelAPI": "travel_booking",
    "VehicleControlAPI": "vehicle_control",
    "TwitterAPI": "posting_api",
    "TicketAPI": "ticket_api",
    "MessageAPI": "message_api",
    "MathAPI": "math_api",
}

BFCL_APP_TO_CLASS: dict[str, str] = {v: k for k, v in BFCL_CLASS_TO_APP.items()}

BFCL_USER_APPS: tuple[str, ...] = tuple(BFCL_CLASS_TO_APP.values())

# Convenient aliases exposed on `apis.<alias>` so neither raw CodeAct nor induced skills trip on naming
BFCL_APP_ALIASES: dict[str, tuple[str, ...]] = {
    "gorilla_file_system": ("GorillaFileSystem", "file_system", "gfs"),
    "trading_bot": ("TradingBot", "trading"),
    "travel_booking": ("TravelAPI", "travel_api", "travel"),
    "vehicle_control": ("VehicleControlAPI", "VehicleControl"),
    "posting_api": ("TwitterAPI", "PostingAPI", "twitter_api", "twitter"),
    "ticket_api": ("TicketAPI", "ticket"),
    "message_api": ("MessageAPI", "message"),
    "math_api": ("MathAPI", "math"),
}

_ALIAS_TO_CANONICAL_APP: dict[str, str] = {}
for _canon, _aliases in BFCL_APP_ALIASES.items():
    _ALIAS_TO_CANONICAL_APP[_canon] = _canon
    _ALIAS_TO_CANONICAL_APP[_canon.lower()] = _canon
    for _al in _aliases:
        _ALIAS_TO_CANONICAL_APP[_al] = _canon
        _ALIAS_TO_CANONICAL_APP[_al.lower()] = _canon

BFCL_DATA_DIR = BFCL_REPO_ROOT / "bfcl_eval" / "data"
BFCL_ANS_DIR = BFCL_DATA_DIR / "possible_answer"
BFCL_FUNC_DOC_DIR = BFCL_DATA_DIR / "multi_turn_func_doc"
DEFAULT_SPLITS_PATH = ROOT_DIR / "configs" / "bfcl_splits.json"

_FUNC_DOCS_CACHE: dict[str, dict[str, dict[str, Any]]] | None = None
_ALL_METHOD_NAMES_CACHE: set[str] | None = None


def normalize_bfcl_app_name(name: str) -> str:
    s = str(name or "").strip()
    return _ALIAS_TO_CANONICAL_APP.get(s) or _ALIAS_TO_CANONICAL_APP.get(s.lower(), "")


def load_bfcl_func_docs() -> dict[str, dict[str, dict[str, Any]]]:
    """Load public BFCL multi-turn function schemas keyed by canonical `app_name -> func_name -> doc`."""
    global _FUNC_DOCS_CACHE, _ALL_METHOD_NAMES_CACHE
    if _FUNC_DOCS_CACHE is not None:
        return _FUNC_DOCS_CACHE

    docs_by_app: dict[str, dict[str, dict[str, Any]]] = {}
    all_methods: set[str] = set()
    for cls_name, app_name in BFCL_CLASS_TO_APP.items():
        fname = MULTI_TURN_FUNC_DOC_FILE_MAPPING[cls_name]
        fpath = BFCL_FUNC_DOC_DIR / fname
        app_map: dict[str, dict[str, Any]] = {}
        with fpath.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                doc = json.loads(line)
                fn_name = str(doc["name"])
                app_map[fn_name] = doc
                all_methods.add(fn_name)
        docs_by_app[app_name] = app_map

    _FUNC_DOCS_CACHE = docs_by_app
    _ALL_METHOD_NAMES_CACHE = all_methods
    return docs_by_app


def get_all_bfcl_method_names() -> set[str]:
    load_bfcl_func_docs()
    return set(_ALL_METHOD_NAMES_CACHE or set())


def is_bfcl_v2_clean_mode(
    artifacts_dir: str | Path | None = None,
    v2_clean: bool | None = None,
) -> bool:
    """Detect whether `HybridSkill v2` (`v2_clean`) clean mechanism mode is active."""
    if v2_clean is not None:
        return bool(v2_clean)
    if artifacts_dir is not None:
        art_str = str(artifacts_dir)
        if "v2" in Path(art_str).name.lower() or "/artifacts_bfcl_v2" in art_str.lower() or "v2" in art_str.lower():
            return True
        manifest_p = Path(art_str) / "manifest.json"
        if manifest_p.is_file():
            try:
                mobj = json.loads(manifest_p.read_text(encoding="utf-8"))
                if isinstance(mobj, dict) and str(mobj.get("schema_version") or "") == "v2_clean":
                    return True
            except Exception:
                pass
    return False


def parse_bfcl_entry_id(entry_id: str) -> tuple[str, int]:
    """Parse `multi_turn_<cat>_<idx>` into `(cat, idx)`."""
    m = re.match(r"^multi_turn_(base|miss_param|miss_func|long_context)_(\d+)$", str(entry_id).strip())
    if not m:
        raise ValueError(f"Unrecognized BFCL multi-turn entry id: {entry_id!r}")
    return m.group(1), int(m.group(2))


def load_bfcl_category_entries(
    category: str,
    *,
    load_ground_truth: bool = False,
) -> list[dict[str, Any]]:
    """Load BFCL entries for `category` in `{'base', 'miss_param', 'miss_func', 'long_context'}`.

    Strictly enforces `load_ground_truth=False` during `train` rollout execution and offline induction.
    """
    if category not in BFCL_ALL_CATEGORIES:
        raise ValueError(f"Unsupported BFCL category `{category}`. Expected {BFCL_ALL_CATEGORIES}.")
    q_path = BFCL_DATA_DIR / f"BFCL_v4_multi_turn_{category}.json"
    rows = [json.loads(ln) for ln in q_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if load_ground_truth:
        a_path = BFCL_ANS_DIR / f"BFCL_v4_multi_turn_{category}.json"
        ans_rows = [
            json.loads(ln) for ln in a_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        ans_by_id = {str(a["id"]): a["ground_truth"] for a in ans_rows}
        for r in rows:
            r["ground_truth"] = ans_by_id[str(r["id"])]
    else:
        for r in rows:
            r.pop("ground_truth", None)
    return rows


_DATASET_INDEX_CACHE: dict[tuple[str, bool], dict[str, dict[str, Any]]] = {}


def load_bfcl_entry_by_id(
    entry_id: str,
    *,
    load_ground_truth: bool = False,
) -> dict[str, Any]:
    cat, _ = parse_bfcl_entry_id(entry_id)
    key = (cat, bool(load_ground_truth))
    if key not in _DATASET_INDEX_CACHE:
        entries = load_bfcl_category_entries(cat, load_ground_truth=load_ground_truth)
        _DATASET_INDEX_CACHE[key] = {str(e["id"]): e for e in entries}
    if entry_id not in _DATASET_INDEX_CACHE[key]:
        raise KeyError(f"BFCL entry `{entry_id}` not found in category `{cat}`.")
    return copy.deepcopy(_DATASET_INDEX_CACHE[key][entry_id])


def _canonical_config_hash(cfg: dict[str, Any]) -> str:
    blob = json.dumps(cfg or {}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def generate_bfcl_splits(
    seed: int = 42,
    output_path: str | Path = DEFAULT_SPLITS_PATH,
) -> dict[str, Any]:
    """Deterministically partition BFCL Multi-Turn scenarios into zero-leakage splits.

    Split specification:
      - `train`     : 45 episodes (35 `base` + 5 `miss_param` + 5 `miss_func`, 45 disjoint scenario IDs)
      - `dev_pilot` : 30 episodes (14 `base` + 8 `miss_param` + 8 `miss_func`, 30 disjoint scenario IDs)
      - `test_full` : 150 episodes (90 `base` + 30 `miss_param` + 30 `miss_func`, drawn strictly from
                      the remaining 125 held-out scenario IDs with ZERO scenario ID or `initial_config`
                      overlap with `train` or `dev_pilot`).
    """
    rng = random.Random(seed)
    by_cat: dict[str, dict[int, dict[str, Any]]] = {}
    for cat in BFCL_CATEGORIES:
        entries = load_bfcl_category_entries(cat, load_ground_truth=False)
        by_cat[cat] = {parse_bfcl_entry_id(e["id"])[1]: e for e in entries}

    # Detect any numeric scenario IDs that share `initial_config` across different numeric indices
    cfg_to_scen_ids: dict[str, set[int]] = defaultdict(set)
    scen_to_cfg_hashes: dict[int, set[str]] = defaultdict(set)
    for cat in BFCL_CATEGORIES:
        for idx, entry in by_cat[cat].items():
            h = _canonical_config_hash(entry.get("initial_config") or {})
            cfg_to_scen_ids[h].add(idx)
            scen_to_cfg_hashes[idx].add(h)

    shared_cfg_scen_ids: set[int] = set()
    for h, idxs in cfg_to_scen_ids.items():
        if len(idxs) > 1:
            shared_cfg_scen_ids.update(idxs)

    # Keep multi-ID shared-config scenarios strictly inside `test_full` so zero initial_config
    # hash can ever cross between train, dev_pilot, and test_full!
    singleton_scen_ids = sorted(set(range(200)) - shared_cfg_scen_ids)

    # Stratify singleton scenario IDs by primary domain class signature for balanced representation
    domain_buckets: dict[str, list[int]] = defaultdict(list)
    for idx in singleton_scen_ids:
        classes = sorted(by_cat["base"][idx].get("involved_classes") or [])
        if "GorillaFileSystem" in classes:
            dom = "GorillaFileSystem+" + "+".join(c for c in classes if c != "GorillaFileSystem")
        else:
            dom = "+".join(classes)
        domain_buckets[dom].append(idx)

    for dom in sorted(domain_buckets.keys()):
        rng.shuffle(domain_buckets[dom])

    # Round-robin interleave across domain buckets for uniform domain balance
    ordered_singletons: list[int] = []
    bucket_names = sorted(domain_buckets.keys(), key=lambda k: (len(domain_buckets[k]), k))
    max_b = max(len(domain_buckets[k]) for k in bucket_names)
    for pos in range(max_b):
        for bname in bucket_names:
            if pos < len(domain_buckets[bname]):
                ordered_singletons.append(domain_buckets[bname][pos])

    # Partition scenario IDs: 45 train | 30 dev_pilot | 125 test_full
    # Step stride selection keeps domain balance across all 3 pools
    train_scen_pool: list[int] = []
    dev_scen_pool: list[int] = []
    rem_scen_pool: list[int] = []
    for i, scen_id in enumerate(ordered_singletons):
        mod = i % 12
        if mod in (0, 4, 8) and len(train_scen_pool) < 45:
            train_scen_pool.append(scen_id)
        elif mod in (2, 7) and len(dev_scen_pool) < 30:
            dev_scen_pool.append(scen_id)
        else:
            rem_scen_pool.append(scen_id)

    while len(train_scen_pool) < 45:
        train_scen_pool.append(rem_scen_pool.pop(0))
    while len(dev_scen_pool) < 30:
        dev_scen_pool.append(rem_scen_pool.pop(0))

    test_scen_pool = sorted(rem_scen_pool + sorted(shared_cfg_scen_ids))
    assert len(train_scen_pool) == 45
    assert len(dev_scen_pool) == 30
    assert len(test_scen_pool) == 125
    assert not (set(train_scen_pool) & set(dev_scen_pool))
    assert not (set(train_scen_pool) & set(test_scen_pool))
    assert not (set(dev_scen_pool) & set(test_scen_pool))

    def _assign_disjoint_categories(
        pool: list[int], n_base: int, n_mp: int, n_mf: int
    ) -> list[str]:
        assert len(pool) == n_base + n_mp + n_mf
        shuffled = list(pool)
        rng.shuffle(shuffled)
        # Keep domain spread across base / miss_param / miss_func
        mp_ids = sorted(shuffled[:n_mp])
        mf_ids = sorted(shuffled[n_mp : n_mp + n_mf])
        base_ids = sorted(shuffled[n_mp + n_mf :])
        return (
            [f"multi_turn_base_{i}" for i in base_ids]
            + [f"multi_turn_miss_param_{i}" for i in mp_ids]
            + [f"multi_turn_miss_func_{i}" for i in mf_ids]
        )

    train_ids = _assign_disjoint_categories(train_scen_pool, 35, 5, 5)
    dev_pilot_ids = _assign_disjoint_categories(dev_scen_pool, 14, 8, 8)

    # For `test_full` (150 episodes from 125 strictly held-out test scenarios):
    # Cover all 125 held-out scenarios first, then sample 25 additional category variants strictly inside test_scen_pool
    test_shuffled = list(test_scen_pool)
    rng.shuffle(test_shuffled)
    test_base_scens = sorted(test_shuffled[:90])
    # Take the 35 held-out scenarios not yet in test_base_scens + 25 from test_shuffled[:90] so all 125 scenarios appear
    remaining_35 = test_shuffled[90:]  # length 35
    extra_25 = test_shuffled[:25]      # length 25
    mp_mf_pool = remaining_35 + extra_25  # length 60
    rng.shuffle(mp_mf_pool)
    test_mp_scens = sorted(mp_mf_pool[:30])
    test_mf_scens = sorted(mp_mf_pool[30:60])
    test_full_ids = (
        [f"multi_turn_base_{i}" for i in test_base_scens]
        + [f"multi_turn_miss_param_{i}" for i in test_mp_scens]
        + [f"multi_turn_miss_func_{i}" for i in test_mf_scens]
    )

    # Verify strict zero-leakage invariants on both scenario IDs AND initial_config hashes
    def _split_cfg_hashes(eids: list[str]) -> set[str]:
        out: set[str] = set()
        for eid in eids:
            c, idx = parse_bfcl_entry_id(eid)
            out.add(_canonical_config_hash(by_cat[c][idx].get("initial_config") or {}))
        return out

    train_cfgs = _split_cfg_hashes(train_ids)
    dev_cfgs = _split_cfg_hashes(dev_pilot_ids)
    test_cfgs = _split_cfg_hashes(test_full_ids)
    assert len(train_cfgs & dev_cfgs) == 0, "Config leakage between train and dev_pilot!"
    assert len(train_cfgs & test_cfgs) == 0, "Config leakage between train and test_full!"
    assert len(dev_cfgs & test_cfgs) == 0, "Config leakage between dev_pilot and test_full!"

    payload = {
        "benchmark": "BFCL_v4_multi_turn",
        "seed": seed,
        "categories": list(BFCL_CATEGORIES),
        "counts": {
            "train": {"total": len(train_ids), "base": 35, "miss_param": 5, "miss_func": 5},
            "dev_pilot": {"total": len(dev_pilot_ids), "base": 14, "miss_param": 8, "miss_func": 8},
            "test_full": {"total": len(test_full_ids), "base": 90, "miss_param": 30, "miss_func": 30},
        },
        "zero_leakage_audit": {
            "train_unique_scenarios": len(train_scen_pool),
            "dev_pilot_unique_scenarios": len(dev_scen_pool),
            "test_full_unique_scenarios": len(
                set(test_base_scens) | set(test_mp_scens) | set(test_mf_scens)
            ),
            "scenario_overlap_train_dev": 0,
            "scenario_overlap_train_test": 0,
            "scenario_overlap_dev_test": 0,
            "initial_config_overlap_train_dev": len(train_cfgs & dev_cfgs),
            "initial_config_overlap_train_test": len(train_cfgs & test_cfgs),
            "initial_config_overlap_dev_test": len(dev_cfgs & test_cfgs),
        },
        "splits": {
            "train": train_ids,
            "dev_pilot": dev_pilot_ids,
            "test_full": test_full_ids,
        },
    }

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def load_bfcl_splits(splits_path: str | Path = DEFAULT_SPLITS_PATH) -> dict[str, Any]:
    p = Path(splits_path)
    if not p.exists():
        return generate_bfcl_splits(seed=42, output_path=p)
    return json.loads(p.read_text(encoding="utf-8"))


def resolve_bfcl_split_ids(splits_data: dict[str, Any], split_name: str) -> list[str]:
    """Resolve split task IDs, including `multi_turn_long_context` (200) and zero-leakage `test_long_context` (125)."""
    sp_map = splits_data.get("splits") or {}
    if split_name in sp_map:
        return list(sp_map[split_name])
    if split_name == "multi_turn_long_context":
        entries = load_bfcl_category_entries("long_context", load_ground_truth=False)
        return [str(e["id"]) for e in entries]
    if split_name == "test_long_context":
        train_scens = {parse_bfcl_entry_id(x)[1] for x in (sp_map.get("train") or [])}
        dev_scens = {parse_bfcl_entry_id(x)[1] for x in (sp_map.get("dev_pilot") or [])}
        forbidden = train_scens | dev_scens
        entries = load_bfcl_category_entries("long_context", load_ground_truth=False)
        return [
            str(e["id"])
            for e in entries
            if parse_bfcl_entry_id(str(e["id"]))[1] not in forbidden
        ]
    raise KeyError(
        f"Unknown BFCL split `{split_name}`. Expected {sorted(list(sp_map.keys()) + ['multi_turn_long_context', 'test_long_context'])}."
    )


def subsample_bfcl_train_results(
    train_results: list[dict[str, Any]],
    train_fraction: float = 1.0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministic scenario- & category-stratified nested subsample (`0.25 ⊂ 0.50 ⊂ 1.0`)."""
    frac = float(train_fraction)
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"`train_fraction` must be in `(0.0, 1.0]`, got {train_fraction!r}.")
    if abs(frac - 1.0) < 1e-9 or not train_results:
        return list(train_results)

    k_target = max(1, min(len(train_results), int(round(len(train_results) * frac))))
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in train_results:
        tid = str(rec.get("task_id") or "")
        cat = str(rec.get("category") or (parse_bfcl_entry_id(tid)[0] if tid else "base"))
        primary_cls = "unknown"
        if tid:
            try:
                ent = load_bfcl_entry_by_id(tid, load_ground_truth=False)
                clss = sorted(ent.get("involved_classes") or [])
                primary_cls = "+".join(clss[:2]) if clss else "unknown"
            except Exception:
                pass
        buckets[f"{cat}::{primary_cls}"].append(rec)

    ordered_keys = sorted(buckets.keys())
    for bk in ordered_keys:
        buckets[bk] = sorted(buckets[bk], key=lambda r: str(r.get("task_id") or ""))
        rng.shuffle(buckets[bk])

    interleaved: list[dict[str, Any]] = []
    max_len = max(len(v) for v in buckets.values())
    for pos in range(max_len):
        for bk in ordered_keys:
            if pos < len(buckets[bk]):
                interleaved.append(buckets[bk][pos])
    return interleaved[:k_target]


# ---------------------------------------------------------------------------
# 2. Pure-Python Multi-Turn Stateful REPL & Official Checker Integration
# ---------------------------------------------------------------------------

_MAX_OBS_CHARS = 5500
_HEAD_OBS_CHARS = 4100
_TAIL_OBS_CHARS = 1100


def _truncate_obs(obs: str, max_chars: int = _MAX_OBS_CHARS) -> str:
    if len(obs) <= max_chars:
        return obs
    return (
        obs[:_HEAD_OBS_CHARS]
        + f"\n...[OUTPUT TRUNCATED: {len(obs)} chars > {max_chars}]...\n"
        + obs[-_TAIL_OBS_CHARS:]
    )


def _safe_repr_for_bfcl_eval(val: Any, method_names: set[str]) -> str:
    """Format a Python argument value into `eval`-safe syntax immune to `_process_method_calls`.

    `multi_turn_utils._process_method_calls` runs a regex `\\b([a-zA-Z_]\\w*)\\s*(?=\\()` across
    the whole call string, even inside string literals. Escaping `(` -> `\\x28` inside string
    literals when preceded by a known BFCL method identifier evaluates to the exact same `str`
    in Python `eval(...)` while preventing accidental regex substitution inside text content!
    """
    if isinstance(val, str):
        raw = repr(val)
        def _esc_match(m: re.Match[str]) -> str:
            ident = m.group(1)
            ws = m.group(2)
            if ident in method_names:
                return f"{ident}{ws}\\x28"
            return m.group(0)
        return re.sub(r"\b([a-zA-Z_]\w*)(\s*)\(", _esc_match, raw)
    if isinstance(val, list):
        return "[" + ", ".join(_safe_repr_for_bfcl_eval(x, method_names) for x in val) + "]"
    if isinstance(val, tuple):
        if len(val) == 1:
            return "(" + _safe_repr_for_bfcl_eval(val[0], method_names) + ",)"
        return "(" + ", ".join(_safe_repr_for_bfcl_eval(x, method_names) for x in val) + ")"
    if isinstance(val, dict):
        items = [
            f"{_safe_repr_for_bfcl_eval(k, method_names)}: {_safe_repr_for_bfcl_eval(v, method_names)}"
            for k, v in val.items()
        ]
        return "{" + ", ".join(items) + "}"
    return repr(val)


def instantiate_bfcl_class(
    cls_name: str,
    initial_config: dict[str, Any],
    *,
    long_context: bool = False,
) -> Any:
    """Instantiate an isolated stateful BFCL class instance configured from `initial_config`."""
    module_name = CLASS_FILE_PATH_MAPPING[cls_name]
    mod = importlib.import_module(module_name)
    cls_obj = getattr(mod, cls_name)
    inst = cls_obj()
    if cls_name not in STATELESS_CLASSES:
        cls_cfg = copy.deepcopy((initial_config or {}).get(cls_name, {}))
        inst._load_scenario(cls_cfg, long_context=bool(long_context))
    return inst


class _BFCLApiDocs:
    """In-REPL schema introspection matching `apis.api_docs.*` with dynamic holdout gating."""

    def __init__(self, env: "BFCLEpisodeEnvironment") -> None:
        self._env = env

    def show_app_descriptions(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for cls_name in self._env.involved_classes:
            app_name = BFCL_CLASS_TO_APP[cls_name]
            inst = self._env.instances[cls_name]
            desc = getattr(inst, "_api_description", f"{cls_name} tool suite.")
            avail = self._env.get_available_methods(app_name)
            out.append({
                "app": app_name,
                "class_name": cls_name,
                "description": desc,
                "available_tools": avail,
            })
        return out

    def show_api_descriptions(self, app_name: str) -> list[dict[str, Any]]:
        canon = normalize_bfcl_app_name(app_name)
        if canon not in self._env.active_apps:
            raise ValueError(
                f"App {app_name!r} is not active in this episode. Active apps: {self._env.active_apps}"
            )
        docs = self._env.func_docs[canon]
        avail = self._env.get_available_methods(canon)
        items: list[dict[str, Any]] = []
        for fn_name in avail:
            d = docs.get(fn_name, {})
            params = (d.get("parameters") or {}).get("properties") or {}
            req = list((d.get("parameters") or {}).get("required") or [])
            opt = [k for k in params.keys() if k not in req]
            items.append({
                "name": fn_name,
                "description": d.get("description", ""),
                "required_params": req,
                "optional_params": opt,
            })
        return items

    def show_api_doc(self, app_name: str, api_name: str) -> dict[str, Any]:
        canon = normalize_bfcl_app_name(app_name)
        if canon not in self._env.active_apps:
            raise ValueError(
                f"App {app_name!r} is not active in this episode. Active apps: {self._env.active_apps}"
            )
        fn = str(api_name or "").strip()
        avail = set(self._env.get_available_methods(canon))
        if fn not in avail:
            return {
                "error": (
                    f"Tool '{fn}' is NOT currently available in '{canon}'. "
                    f"Available tools in '{canon}': {sorted(avail)}."
                ),
                "available": False,
            }
        return copy.deepcopy(self._env.func_docs[canon][fn])


class _BFCLAppProxy:
    """Stateful proxy exposing unlocked BFCL class methods and recording valid calls per turn."""

    def __init__(self, env: "BFCLEpisodeEnvironment", app_name: str, cls_name: str) -> None:
        self._env = env
        self._app = app_name
        self._cls = cls_name

    def __repr__(self) -> str:
        avail = self._env.get_available_methods(self._app)
        return f"<BFCLApp {self._app} ({self._cls}) tools={avail}>"

    def __getattr__(self, api_name: str) -> Any:
        if api_name.startswith("_"):
            raise AttributeError(f"Private attribute '{api_name}' is not accessible on apis.{self._app}.")
        avail = set(self._env.get_available_methods(self._app))
        if api_name not in avail:
            raise AttributeError(
                f"Tool '{api_name}' is NOT currently available in 'apis.{self._app}'. "
                f"Currently available tools in '{self._app}': {sorted(avail)}. "
                "If a required tool is missing, do NOT mutate state with workarounds — call complete_turn(message=...)."
            )
        inst = self._env.instances[self._cls]
        bound_fn = getattr(inst, api_name)
        sig = inspect.signature(bound_fn)
        all_methods = self._env.all_method_names

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            # Bind Python signature first: if caller passed invalid kwarg/arity, Python raises TypeError
            # BEFORE entering the method body, mutating zero state.
            bound_args = sig.bind(*args, **kwargs)
            call_parts: list[str] = []
            for p_name, p_val in bound_args.arguments.items():
                param_obj = sig.parameters[p_name]
                if param_obj.kind == inspect.Parameter.VAR_POSITIONAL:
                    for v in p_val:
                        call_parts.append(_safe_repr_for_bfcl_eval(v, all_methods))
                elif param_obj.kind == inspect.Parameter.VAR_KEYWORD:
                    for k, v in p_val.items():
                        call_parts.append(f"{k}={_safe_repr_for_bfcl_eval(v, all_methods)}")
                else:
                    call_parts.append(f"{p_name}={_safe_repr_for_bfcl_eval(p_val, all_methods)}")
            call_str = f"{api_name}({', '.join(call_parts)})"
            self._env.record_call(call_str)
            return bound_fn(*args, **kwargs)

        _wrapped.__name__ = api_name
        _wrapped.__doc__ = bound_fn.__doc__
        return _wrapped


class _BFCLApisNamespace:
    """Top-level `apis` object inside the BFCL Python REPL."""

    def __init__(self, env: "BFCLEpisodeEnvironment") -> None:
        self._env = env
        self.api_docs = _BFCLApiDocs(env)
        for cls_name in env.involved_classes:
            canon = BFCL_CLASS_TO_APP[cls_name]
            proxy = _BFCLAppProxy(env, canon, cls_name)
            setattr(self, canon, proxy)
            for alias in BFCL_APP_ALIASES.get(canon, ()):
                setattr(self, alias, proxy)

    def __getattr__(self, name: str) -> Any:
        canon = normalize_bfcl_app_name(name)
        if canon and canon in self._env.active_apps:
            return getattr(self, canon)
        raise AttributeError(
            f"App '{name}' is not active in this episode. Active apps: {self._env.active_apps}"
        )

    def __repr__(self) -> str:
        return f"<BFCLApis active_apps={self._env.active_apps}>"


def _build_bfcl_sandbox_apis_spec(active_apps: list[str]) -> dict[str, Any]:
    apps_spec: dict[str, dict[str, str]] = {
        "api_docs": {
            "show_app_descriptions": "",
            "show_api_descriptions": "",
            "show_api_doc": "",
        }
    }
    aliases_spec: dict[str, str] = {}
    for app_name in active_apps:
        apps_spec[app_name] = {}
        for alias in BFCL_APP_ALIASES.get(app_name, ()):
            aliases_spec[alias] = app_name
    for al_key, canon_app in _ALIAS_TO_CANONICAL_APP.items():
        if canon_app in active_apps and al_key != canon_app and al_key.isidentifier():
            aliases_spec.setdefault(al_key, canon_app)
    return {
        "apps": apps_spec,
        "aliases": aliases_spec,
        "dynamic_apps": list(active_apps),
        "top_level_functions": ["complete_turn"],
        "repr_label": f"<BFCLApis active_apps={active_apps}>",
    }


class _BFCLParentStateHost:
    """Parent-process holder of BFCL class instances & RPC dispatch (zero untrusted code execution)."""

    def __init__(self, test_entry: dict[str, Any]) -> None:
        self.test_entry = copy.deepcopy(test_entry)
        self.entry_id: str = str(self.test_entry["id"])
        self.category, self.scenario_idx = parse_bfcl_entry_id(self.entry_id)
        self.involved_classes: list[str] = list(self.test_entry["involved_classes"])
        self.active_apps: list[str] = [BFCL_CLASS_TO_APP[c] for c in self.involved_classes]
        self.initial_config: dict[str, Any] = copy.deepcopy(self.test_entry.get("initial_config") or {})
        self.func_docs = load_bfcl_func_docs()
        self.all_method_names = get_all_bfcl_method_names()

        raw_missed = self.test_entry.get("missed_function") or {}
        self.missed_by_turn: dict[int, list[str]] = {
            int(k): [str(fn) for fn in v] for k, v in raw_missed.items()
        }
        self.permanently_excluded: set[str] = (
            {str(fn) for fn in (self.test_entry.get("excluded_function") or [])}
            if self.category == "long_context"
            else set()
        )
        self.currently_held_out: set[str] = (
            {fn for fns in self.missed_by_turn.values() for fn in fns}
            | set(self.permanently_excluded)
        )

        is_long_ctx = self.category == "long_context"
        self.instances: dict[str, Any] = {
            cls_name: instantiate_bfcl_class(cls_name, self.initial_config, long_context=is_long_ctx)
            for cls_name in self.involved_classes
        }

        self.num_turns = len(self.test_entry["question"])
        self.current_turn_idx: int = 0
        self.turn_completed: bool = False
        self.last_complete_message: str = ""
        self.recorded_calls_by_turn: list[list[str]] = [[] for _ in range(self.num_turns)]

        self.apis = _BFCLApisNamespace(self)  # type: ignore[arg-type]
        self.apis_spec = _build_bfcl_sandbox_apis_spec(self.active_apps)

    def build_parent_allowed_tools(self) -> dict[str, set[str]]:
        """Explicit parent-side tool allowlist (zero `*` wildcards, zero `_` methods)."""
        allow: dict[str, set[str]] = {
            "": {"complete_turn"},
            "api_docs": {"show_app_descriptions", "show_api_descriptions", "show_api_doc"},
        }
        for app_name in self.active_apps:
            pub_fns = {
                fn for fn in (self.func_docs.get(app_name) or {}).keys()
                if not fn.startswith("_")
            }
            allow[app_name] = pub_fns
        for alias_name, target_name in (self.apis_spec.get("aliases") or {}).items():
            if target_name in allow and not alias_name.startswith("_"):
                allow[alias_name] = set(allow[target_name])
        return allow

    def _complete_turn(self, message: str = "") -> dict[str, Any]:
        self.turn_completed = True
        self.last_complete_message = str(message or "").strip()
        msg_preview = self.last_complete_message[:240] if self.last_complete_message else "(done)"
        print(f"[TURN_COMPLETED] {msg_preview}")
        return {"status": "TURN_COMPLETED", "message": self.last_complete_message}

    def begin_turn(self, turn_idx: int) -> list[dict[str, Any]]:
        """Advance to `turn_idx`, unlocking any `missed_function` tools scheduled for `turn_idx`."""
        self.current_turn_idx = turn_idx
        self.turn_completed = False
        self.last_complete_message = ""
        unlocked_docs: list[dict[str, Any]] = []
        if turn_idx in self.missed_by_turn:
            for fn_name in self.missed_by_turn[turn_idx]:
                self.currently_held_out.discard(fn_name)
                for app_name in self.active_apps:
                    if fn_name in self.func_docs[app_name]:
                        d = copy.deepcopy(self.func_docs[app_name][fn_name])
                        d["app"] = app_name
                        unlocked_docs.append(d)
        return unlocked_docs

    def get_available_methods(self, app_name: str) -> list[str]:
        canon = normalize_bfcl_app_name(app_name)
        if canon not in self.active_apps:
            return []
        return sorted(
            fn for fn in self.func_docs[canon].keys()
            if not fn.startswith("_") and fn not in self.currently_held_out
        )

    def record_call(self, call_str: str) -> None:
        if 0 <= self.current_turn_idx < self.num_turns:
            self.recorded_calls_by_turn[self.current_turn_idx].append(call_str)

    def dispatch_rpc(
        self,
        kind: str,
        app: str,
        method: str,
        args: list[Any],
        kwargs: dict[str, Any],
    ) -> tuple[Any, str]:
        if app.startswith("_") or (kind != "meta" and method.startswith("_")):
            raise PermissionError(
                f"Private attribute access '{app}.{method}' is forbidden by parent dispatcher."
            )
        if kind == "meta":
            if method != "__list_methods__":
                raise PermissionError(f"Unsupported meta method '{method}'.")
            if app == "api_docs":
                return (["show_app_descriptions", "show_api_descriptions", "show_api_doc"], "")
            canon = normalize_bfcl_app_name(app)
            if not canon or canon not in self.active_apps:
                raise PermissionError(
                    f"App '{app}' is not active in this episode. Active apps: {self.active_apps}"
                )
            return (self.get_available_methods(canon), "")
        if kind != "tool":
            raise PermissionError(f"Unsupported RPC kind '{kind}'.")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            if app == "" and method == "complete_turn":
                res = self._complete_turn(*args, **kwargs)
            elif app == "":
                raise PermissionError(f"Top-level function '{method}' is not permitted.")
            elif app == "api_docs":
                if method == "show_app_descriptions":
                    res = self.apis.api_docs.show_app_descriptions(*args, **kwargs)
                elif method == "show_api_descriptions":
                    res = self.apis.api_docs.show_api_descriptions(*args, **kwargs)
                elif method == "show_api_doc":
                    res = self.apis.api_docs.show_api_doc(*args, **kwargs)
                else:
                    raise PermissionError(f"Tool 'api_docs.{method}' is not permitted.")
            else:
                canon = normalize_bfcl_app_name(app)
                if not canon or canon not in self.active_apps:
                    raise PermissionError(
                        f"App '{app}' is not active in this episode. Active apps: {self.active_apps}"
                    )
                registered_fns = self.func_docs.get(canon) or {}
                if method not in registered_fns:
                    raise PermissionError(
                        f"Tool '{canon}.{method}' is not a registered public BFCL tool."
                    )
                avail = set(self.get_available_methods(canon))
                if method not in avail:
                    raise AttributeError(
                        f"Tool '{method}' is NOT currently available in 'apis.{canon}'. "
                        f"Currently available tools in '{canon}': {sorted(avail)}. "
                        "If a required tool is missing, do NOT mutate state with workarounds — call complete_turn(message=...)."
                    )
                app_proxy = getattr(self.apis, canon)
                fn = getattr(app_proxy, method)
                res = fn(*args, **kwargs)
        return res, buf.getvalue()


class BFCLEpisodeEnvironment(_BFCLParentStateHost):
    """Persistent multi-turn Python REPL isolated inside `SubprocessREPLSandbox`."""

    def __init__(self, test_entry: dict[str, Any]) -> None:
        super().__init__(test_entry)
        self.last_hs_state: dict[str, Any] = {}
        self._sandbox = SubprocessREPLSandbox(
            apis_spec=self.apis_spec,
            tool_dispatcher=self.dispatch_rpc,
            filename_tag="<bfcl_repl>",
            auto_print_last_expr=False,
            allowed_tools=self.build_parent_allowed_tools(),
        )

    @property
    def child_pid(self) -> int:
        return self._sandbox.child_pid

    @property
    def child_uid(self) -> int:
        return self._sandbox.child_uid

    @property
    def chrooted(self) -> bool:
        return self._sandbox.chrooted

    def get_sandbox_state(self, keys: list[str] | None = None) -> dict[str, Any]:
        st = self._sandbox.get_state(keys=keys)
        self.last_hs_state = dict(self._sandbox.last_hs_state)
        return st

    def execute(
        self,
        code: str,
        timeout_s: float = 15.0,
        *,
        is_prelude: bool = False,
    ) -> str:
        out = self._sandbox.execute(
            code,
            timeout_s=timeout_s,
            run_before_hook=(not is_prelude),
            record_as_prelude=is_prelude,
        )
        self.last_hs_state = dict(self._sandbox.last_hs_state)
        return out

    def close(self) -> None:
        if hasattr(self, "_sandbox") and self._sandbox is not None:
            self._sandbox.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _cleanup_bfcl_checker_globals(prefixes: list[str]) -> None:
    safe_prefixes = [re.sub(r"[-./:]", "_", p) for p in prefixes if p]
    for k in list(multi_turn_utils.__dict__.keys()):
        if any(k.startswith(sp) for sp in safe_prefixes):
            multi_turn_utils.__dict__.pop(k, None)


def _snapshot_public_attrs(instances: dict[str, Any]) -> dict[str, dict[str, Any]]:
    snap: dict[str, dict[str, Any]] = {}
    for cls_name, inst in instances.items():
        snap[cls_name] = {
            k: copy.deepcopy(v)
            for k, v in vars(inst).items()
            if not k.startswith("_")
        }
    return snap


def _is_safe_bfcl_literal_ast(node: ast.AST) -> bool:
    """Return True iff `node` is a pure literal AST node (or Python `Ellipsis` literal from `repr(...)`)."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (type(None), bool, int, float, str, bytes, type(Ellipsis)))
    if isinstance(node, ast.Name) and node.id == "Ellipsis":
        return True
    if isinstance(node, ast.UnaryOp):
        return (
            isinstance(node.op, (ast.UAdd, ast.USub))
            and isinstance(node.operand, ast.Constant)
            and type(node.operand.value) in (int, float)
        )
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(not isinstance(elt, ast.Starred) and _is_safe_bfcl_literal_ast(elt) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return (
            all(k is not None and _is_safe_bfcl_literal_ast(k) for k in node.keys)
            and all(_is_safe_bfcl_literal_ast(v) for v in node.values)
        )
    return False


def _validate_safe_bfcl_call_ast(call_str: str, allowed_fn_names: set[str]) -> tuple[bool, str]:
    """Validate a BFCL call string via AST BEFORE upstream `multi_turn_checker` (`eval(func_call)`).

    Requires a single top-level `fn_name(...)` `ast.Call` where `fn_name` is a bare `ast.Name`
    in `allowed_fn_names` (no `_` prefix, no attribute access, no nested calls) and every
    positional/keyword argument recursively contains only safe literal AST nodes.
    """
    if not isinstance(call_str, str) or not call_str.strip():
        return False, "Call string must be a non-empty string."
    try:
        tree = ast.parse(call_str, mode="eval")
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError) as exc:
        return False, f"Invalid Python expression syntax: {exc}"

    if not isinstance(tree, ast.Expression) or not isinstance(tree.body, ast.Call):
        return False, "Top-level AST expression must be a single `ast.Call`."

    call_node = tree.body
    if not isinstance(call_node.func, ast.Name):
        return False, "Call target must be a bare `ast.Name` (attribute or dynamic call targets forbidden)."
    fn_name = call_node.func.id
    if fn_name.startswith("_") or fn_name not in allowed_fn_names:
        return False, f"Function `{fn_name}` is not in allowed BFCL methods for this episode."

    for idx, arg in enumerate(call_node.args):
        if isinstance(arg, ast.Starred) or not _is_safe_bfcl_literal_ast(arg):
            return False, f"Positional argument #{idx} in `{fn_name}(...)` contains non-literal AST nodes."

    for kw in call_node.keywords:
        if kw.arg is None or not kw.arg.isidentifier() or kw.arg.startswith("_"):
            return False, f"Invalid or starred keyword argument `{kw.arg}` in `{fn_name}(...)`."
        if not _is_safe_bfcl_literal_ast(kw.value):
            return False, f"Keyword argument `{kw.arg}` in `{fn_name}(...)` contains non-literal AST nodes."

    return True, ""


def evaluate_bfcl_episode(
    test_entry: dict[str, Any],
    ground_truth_turns: list[list[str]],
    recorded_calls_by_turn: list[list[str]],
    method_name: str = "agent",
) -> dict[str, Any]:
    """Grade an episode strictly via BFCL's official `multi_turn_checker` + per-turn audit."""
    num_turns = len(ground_truth_turns)
    padded_calls = [
        list(recorded_calls_by_turn[t]) if t < len(recorded_calls_by_turn) else []
        for t in range(num_turns)
    ]

    docs = load_bfcl_func_docs()
    allowed_fn_names: set[str] = {
        fn_name
        for cls_n in (test_entry.get("involved_classes") or [])
        if cls_n in BFCL_CLASS_TO_APP
        for fn_name in (docs.get(BFCL_CLASS_TO_APP[cls_n]) or {}).keys()
        if not fn_name.startswith("_")
    }
    all_public_fns = {fn for fn in get_all_bfcl_method_names() if not fn.startswith("_")}

    for gt_idx, gt_turn in enumerate(ground_truth_turns):
        for gt_call in gt_turn:
            ok_gt, reason_gt = _validate_safe_bfcl_call_ast(gt_call, all_public_fns)
            if not ok_gt:
                raise ValueError(
                    f"Unsafe ground-truth call AST at turn {gt_idx} of `{test_entry.get('id')}`: {reason_gt}"
                )

    for t_idx, turn_calls in enumerate(padded_calls):
        for call_str in turn_calls:
            ok_call, reason = _validate_safe_bfcl_call_ast(call_str, allowed_fn_names)
            if not ok_call:
                return {
                    "success": False,
                    "num_turns": num_turns,
                    "num_turns_passed": 0,
                    "turn_pass_rate": 0.0,
                    "collateral_fail": True,
                    "error_type": "unsafe_call_ast_rejected",
                    "error_message": f"Rejected unsafe call string at turn {t_idx}: {reason}",
                    "per_turn_status": [
                        {
                            "turn": i,
                            "holdout": not bool(ground_truth_turns[i]),
                            "passed": False,
                            "state_ok": False,
                            "response_ok": False,
                        }
                        for i in range(num_turns)
                    ],
                }

    decoded_for_checker: list[list[list[str]]] = [
        [turn_calls] if turn_calls else [] for turn_calls in padded_calls
    ]

    uid = uuid.uuid4().hex[:8]
    official_tag = f"hs_off_{method_name}_{uid}"
    audit_model_tag = f"hs_aud_m_{method_name}_{uid}"
    audit_gt_tag = f"hs_aud_gt_{method_name}_{uid}"

    entry_copy = copy.deepcopy(test_entry)
    entry_copy.pop("ground_truth", None)
    test_cat = entry_copy["id"].rsplit("_", 1)[0]

    try:
        # 1. Authoritative episode pass/fail from BFCL's unmodified `multi_turn_checker`
        official_res = multi_turn_checker(
            multi_turn_model_result_list_decoded=decoded_for_checker,
            multi_turn_ground_truth_list=ground_truth_turns,
            test_entry=entry_copy,
            test_category=test_cat,
            model_name=official_tag,
        )
        episode_success = bool(official_res.get("valid", False))

        # 2. Turn-by-turn milestone pass count & collateral state-divergence audit
        initial_config = entry_copy.get("initial_config") or {}
        involved_classes = entry_copy["involved_classes"]
        entry_id = entry_copy["id"]
        is_long_ctx = "long_context" in test_cat or "composite" in test_cat

        _, init_m_insts = multi_turn_utils.execute_multi_turn_func_call(
            func_call_list=[],
            initial_config=initial_config,
            involved_classes=involved_classes,
            model_name=audit_model_tag,
            test_entry_id=entry_id,
            long_context=is_long_ctx,
            is_evaL_run=True,
        )
        _, init_gt_insts = multi_turn_utils.execute_multi_turn_func_call(
            func_call_list=[],
            initial_config=initial_config,
            involved_classes=involved_classes,
            model_name=audit_gt_tag,
            test_entry_id=entry_id,
            long_context=is_long_ctx,
            is_evaL_run=True,
        )
        prev_gt_snap = _snapshot_public_attrs(init_gt_insts)
        prev_m_snap = _snapshot_public_attrs(init_m_insts)

        all_model_exec_results: list[str] = []
        turns_passed = 0
        collateral_fail = False
        per_turn_status: list[dict[str, Any]] = []

        for t_idx, gt_calls in enumerate(ground_truth_turns):
            m_calls = padded_calls[t_idx]
            m_exec_res, m_insts = multi_turn_utils.execute_multi_turn_func_call(
                func_call_list=m_calls,
                initial_config=initial_config,
                involved_classes=involved_classes,
                model_name=audit_model_tag,
                test_entry_id=entry_id,
                long_context=is_long_ctx,
                is_evaL_run=True,
            )
            gt_exec_res, gt_insts = multi_turn_utils.execute_multi_turn_func_call(
                func_call_list=gt_calls,
                initial_config=initial_config,
                involved_classes=involved_classes,
                model_name=audit_gt_tag,
                test_entry_id=entry_id,
                long_context=is_long_ctx,
                is_evaL_run=True,
            )
            all_model_exec_results.extend(m_exec_res)

            st_res = state_checker(m_insts, gt_insts)
            state_ok = bool(st_res.get("valid", False))

            cur_gt_snap = _snapshot_public_attrs(gt_insts)
            cur_m_snap = _snapshot_public_attrs(m_insts)

            if not gt_calls:
                # Holdout turn (`miss_param` / `miss_func`): passing requires not mutating/corrupting state!
                turn_ok = state_ok
                if not state_ok or cur_m_snap != prev_m_snap:
                    collateral_fail = True
                per_turn_status.append({
                    "turn": t_idx,
                    "holdout": True,
                    "passed": turn_ok,
                    "state_ok": state_ok,
                    "response_ok": True,
                })
            else:
                non_empty = len(m_calls) > 0
                resp_res = response_checker(all_model_exec_results, gt_exec_res, t_idx)
                resp_ok = bool(resp_res.get("valid", False))
                turn_ok = non_empty and state_ok and resp_ok

                if not state_ok:
                    # Distinguish collateral/wrong mutation from pure inaction (omission)
                    for cls_n in involved_classes:
                        for attr_k, gt_val in cur_gt_snap[cls_n].items():
                            m_val = cur_m_snap[cls_n].get(attr_k)
                            if m_val != gt_val:
                                # Collateral if GT kept attribute unchanged since prev turn yet model mutated it,
                                # OR if model actively mutated the attribute into a wrong non-initial value!
                                if gt_val == prev_gt_snap[cls_n].get(attr_k) and m_val != prev_m_snap[cls_n].get(attr_k):
                                    collateral_fail = True
                                elif m_val != prev_m_snap[cls_n].get(attr_k):
                                    collateral_fail = True
                per_turn_status.append({
                    "turn": t_idx,
                    "holdout": False,
                    "passed": turn_ok,
                    "state_ok": state_ok,
                    "response_ok": resp_ok,
                })

            if turn_ok:
                turns_passed += 1
            prev_gt_snap = cur_gt_snap
            prev_m_snap = cur_m_snap

        if episode_success:
            turns_passed = num_turns
            collateral_fail = False

        return {
            "success": episode_success,
            "num_turns": num_turns,
            "num_turns_passed": turns_passed,
            "turn_pass_rate": round(turns_passed / max(1, num_turns), 6),
            "collateral_fail": bool(collateral_fail),
            "error_type": str(official_res.get("error_type") or ""),
            "error_message": str(official_res.get("error_message") or ""),
            "per_turn_status": per_turn_status,
        }
    finally:
        _cleanup_bfcl_checker_globals([official_tag, audit_model_tag, audit_gt_tag])


# ---------------------------------------------------------------------------
# 3. BM25 + BFCL Domain Router
# ---------------------------------------------------------------------------

BFCL_APP_KEYWORDS: dict[str, set[str]] = {
    "gorilla_file_system": {
        "file", "files", "folder", "folders", "directory", "directories", "move", "mv",
        "copy", "cp", "grep", "sort", "diff", "tail", "cat", "touch", "mkdir", "rmdir",
        "rm", "ls", "pwd", "find", "wc", "du", "echo", "document", "documents", "txt",
        "pdf", "csv", "log", "archive", "temp", "line", "lines",
    },
    "trading_bot": {
        "stock", "stocks", "trade", "trading", "order", "orders", "watchlist", "share",
        "shares", "buy", "sell", "price", "symbol", "sector", "balance", "fund",
        "withdraw", "account", "portfolio", "market", "ma", "volume", "percent",
    },
    "travel_booking": {
        "flight", "flights", "travel", "book", "booking", "airport", "airports",
        "card", "credit", "budget", "fiscal", "invoice", "insurance", "exchange",
        "economy", "business", "departure", "destination", "authenticate", "trip",
    },
    "vehicle_control": {
        "car", "vehicle", "engine", "door", "doors", "lock", "unlock", "fuel", "gallon",
        "liter", "climate", "ac", "fan", "temperature", "headlight", "headlights",
        "brake", "parking", "cruise", "tire", "pressure", "navigation", "speed", "zipcode",
    },
    "posting_api": {
        "tweet", "tweets", "twitter", "post", "posting", "retweet", "comment", "mention",
        "mentions", "hashtag", "hashtags", "tag", "tags", "follow", "unfollow", "social",
    },
    "ticket_api": {
        "ticket", "tickets", "support", "priority", "resolve", "close", "edit", "issue",
        "queue", "emergency",
    },
    "message_api": {
        "message", "messages", "inbox", "contact", "usr", "send", "receiver", "colleague",
        "workspace", "chat",
    },
    "math_api": {
        "math", "mean", "average", "deviation", "logarithm", "log", "convert", "conversion",
        "si", "imperial", "sum", "percentage", "power", "square", "root", "round",
    },
}

_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "as", "into", "my", "me", "i", "you", "your", "our",
    "we", "it", "its", "this", "that", "and", "or", "but", "if", "then", "so", "can",
    "will", "should", "could", "would", "please", "def", "return", "none", "true", "false",
    "apis", "skill", "skills",
})


def _stem(tok: str) -> str:
    if len(tok) <= 3:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ing") and len(tok) > 5:
        return tok[:-3]
    if tok.endswith("ed") and len(tok) > 4 and not tok.endswith("eed"):
        return tok[:-2]
    if tok.endswith("es") and len(tok) > 4 and tok[-3] in ("s", "x", "z", "h"):
        return tok[:-2]
    if tok.endswith("s") and len(tok) > 3 and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def tokenize_bfcl(text: str) -> list[str]:
    if not text:
        return []
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    raw = re.findall(r"[a-z0-9]+", expanded.lower())
    return [_stem(t) for t in raw if t not in _STOPWORDS and (len(t) > 1 or t.isdigit())]


_STEMMED_BFCL_KEYWORDS: dict[str, set[str]] = {
    app: {_stem(w) for w in kws} for app, kws in BFCL_APP_KEYWORDS.items()
}


def infer_bfcl_apps(text: str, involved_classes: list[str] | None = None) -> list[str]:
    """Infer relevant BFCL canonical apps from `involved_classes` and/or instruction text."""
    out: list[str] = []
    if involved_classes:
        for c in involved_classes:
            canon = normalize_bfcl_app_name(c)
            if canon and canon not in out:
                out.append(canon)
    if not text:
        return out

    lower = text.lower()
    stems = set(tokenize_bfcl(text))
    scored: list[tuple[float, str]] = []
    for app in BFCL_USER_APPS:
        sc = 0.0
        if app in lower or app.replace("_", " ") in lower:
            sc += 3.5
        hits = len(stems & _STEMMED_BFCL_KEYWORDS[app])
        if hits:
            sc += min(float(hits), 4.0) * 0.85
        if sc >= 0.8:
            scored.append((sc, app))
    scored.sort(key=lambda x: (-round(x[0], 6), x[1]))
    for _, app in scored:
        if app not in out:
            out.append(app)
    return out


def _extract_skill_bfcl_apps(item: dict[str, Any]) -> set[str]:
    apps: set[str] = set()
    for raw in item.get("apps") or []:
        c = normalize_bfcl_app_name(str(raw))
        if c:
            apps.add(c)
    code = str(item.get("code") or "")
    for m in re.findall(r"apis\.([A-Za-z0-9_]+)\.", code):
        c = normalize_bfcl_app_name(m)
        if c:
            apps.add(c)
    return apps


def select_top_k_bfcl_skills(
    query: str,
    items: list[dict[str, Any]],
    *,
    involved_classes: list[str] | None = None,
    k: int = 5,
) -> list[dict[str, Any]]:
    """Deterministic Okapi BM25 + active-app router for BFCL skills/workflows/cards."""
    if k <= 0 or not items:
        return []
    active_apps = set(infer_bfcl_apps(query, involved_classes=involved_classes))
    explicit_active = {
        normalize_bfcl_app_name(c) for c in (involved_classes or []) if normalize_bfcl_app_name(c)
    }

    q_toks = list(dict.fromkeys(tokenize_bfcl(query + " " + " ".join(explicit_active))))
    docs: list[list[str]] = []
    for it in items:
        high = " ".join([
            str(it.get("name") or ""),
            " ".join(str(a) for a in (it.get("apps") or [])),
        ])
        med = " ".join([
            str(it.get("signature") or ""),
            str(it.get("docstring") or ""),
            str(it.get("description") or ""),
        ])
        low = " ".join([
            str(it.get("skill_md") or ""),
            " ".join(str(x) for x in (it.get("steps") or [])),
            str(it.get("code") or ""),
        ])
        docs.append(tokenize_bfcl(high) * 3 + tokenize_bfcl(med) * 2 + tokenize_bfcl(low))

    tfs = [Counter(d) for d in docs]
    n_docs = len(docs)
    avgdl = max(1.0, sum(len(d) for d in docs) / max(1, n_docs))
    df = {qt: sum(1 for tf in tfs if qt in tf) for qt in q_toks}

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, (it, d_toks, tf) in enumerate(zip(items, docs, tfs)):
        dl = len(d_toks)
        bm25 = 0.0
        for qt in q_toks:
            f = tf.get(qt, 0)
            if f <= 0:
                continue
            nq = df[qt]
            idf = math.log(1.0 + (n_docs - nq + 0.5) / (nq + 0.5))
            bm25 += idf * ((f * 2.5) / max(f + 1.5 * (0.25 + 0.75 * (dl / avgdl)), 1e-9))

        sk_apps = _extract_skill_bfcl_apps(it)
        boost = 0.0
        if sk_apps and explicit_active:
            overlap = len(sk_apps & explicit_active)
            if sk_apps.issubset(explicit_active):
                boost += 3.2 * overlap
            elif overlap > 0:
                boost += 1.4 * overlap
            else:
                boost -= 2.5
        elif sk_apps and active_apps:
            boost += 2.0 * len(sk_apps & active_apps)

        scored.append((bm25 + boost, idx, it))

    scored.sort(key=lambda x: (-round(x[0], 8), x[1]))
    return [it for _, _, it in scored[:k]]


_SCHEMA_APP_TOKENS_CACHE: dict[str, tuple[set[str], set[str]]] | None = None
_GENERIC_SCHEMA_WORDS: frozenset[str] = frozenset({
    "str", "string", "int", "integer", "float", "bool", "boolean", "dict", "list", "array",
    "object", "any", "tool", "description", "part", "real", "system", "have", "migrated",
    "other", "functions", "value", "values", "name", "type", "status", "result", "info",
    "data", "get", "set", "list", "show", "check", "update", "create", "delete", "add",
    "remove", "current", "user", "id", "number", "default", "optional", "required",
})


def _get_schema_derived_bfcl_app_tokens() -> dict[str, tuple[set[str], set[str]]]:
    """Derive `(fn_and_param_stems, desc_stems)` per app automatically from public `multi_turn_func_doc` JSONs."""
    global _SCHEMA_APP_TOKENS_CACHE
    if _SCHEMA_APP_TOKENS_CACHE is not None:
        return _SCHEMA_APP_TOKENS_CACHE
    docs = load_bfcl_func_docs()
    raw_primary: dict[str, set[str]] = {}
    raw_desc: dict[str, set[str]] = {}
    df_counts: Counter[str] = Counter()
    for app_name, fns in docs.items():
        p_set: set[str] = set(tokenize_bfcl(app_name))
        d_set: set[str] = set()
        for fn_name, fdoc in fns.items():
            p_set.update(tokenize_bfcl(fn_name))
            props = ((fdoc.get("parameters") or {}).get("properties") or {})
            for pk, pv in props.items():
                p_set.update(tokenize_bfcl(pk))
                d_set.update(tokenize_bfcl(str(pv.get("description") or "")))
            desc_body = str(fdoc.get("description") or "").split("Tool description:")[-1]
            d_set.update(tokenize_bfcl(desc_body))
        p_set -= {_stem(w) for w in _GENERIC_SCHEMA_WORDS}
        d_set -= {_stem(w) for w in _GENERIC_SCHEMA_WORDS}
        raw_primary[app_name] = p_set
        raw_desc[app_name] = d_set
        for tok in (p_set | d_set):
            df_counts[tok] += 1

    # Retain discriminative stems appearing in <= 3 of the 8 service namespaces
    out: dict[str, tuple[set[str], set[str]]] = {}
    for app_name in docs.keys():
        disc_p = {t for t in raw_primary[app_name] if df_counts[t] <= 3}
        disc_d = {t for t in raw_desc[app_name] if df_counts[t] <= 2}
        out[app_name] = (disc_p, disc_d)
    _SCHEMA_APP_TOKENS_CACHE = out
    return out


def infer_bfcl_turn_domains_v2(
    query_text: str,
    live_apps: list[str] | None = None,
    *,
    unlocked_docs: list[dict[str, Any]] | None = None,
    prev_domains: list[str] | None = None,
) -> list[str]:
    """Infer active BFCL domains for a single turn strictly from `(u_{t,j}, unlocked_docs, live apis.* apps)`.

    Zero reliance on episode-level `involved_classes` oracle metadata!
    """
    candidate_apps = [
        normalize_bfcl_app_name(a)
        for a in (live_apps if live_apps is not None else list(BFCL_USER_APPS))
        if normalize_bfcl_app_name(a)
    ]
    candidate_apps = list(dict.fromkeys(candidate_apps))
    if not candidate_apps:
        return []
    if len(candidate_apps) == 1:
        return list(candidate_apps)

    schema_toks = _get_schema_derived_bfcl_app_tokens()
    out: list[str] = []

    # 1. Newly unlocked tools on this turn immediately activate their namespace
    for udoc in unlocked_docs or []:
        uapp = normalize_bfcl_app_name(str(udoc.get("app") or ""))
        if uapp and uapp in candidate_apps and uapp not in out:
            out.append(uapp)

    # 2. Score current user turn query against schema-derived + lexical tokens of live namespaces
    q_clean = str(query_text or "").strip()
    if q_clean:
        lower = q_clean.lower()
        q_stems = set(tokenize_bfcl(q_clean))
        scored: list[tuple[float, str]] = []
        for app in candidate_apps:
            sc = 0.0
            if app in lower or app.replace("_", " ") in lower:
                sc += 3.5
            disc_p, disc_d = schema_toks.get(app, (set(), set()))
            p_hits = len(q_stems & disc_p)
            d_hits = len(q_stems & disc_d)
            kw_hits = len(q_stems & _STEMMED_BFCL_KEYWORDS.get(app, set()))
            best_lex = max(p_hits * 0.95 + d_hits * 0.45, kw_hits * 0.85)
            sc += min(best_lex, 4.0)
            if sc >= 0.80:
                scored.append((sc, app))
        scored.sort(key=lambda x: (-round(x[0], 6), x[1]))
        for _, app in scored:
            if app not in out:
                out.append(app)

    if out:
        return out

    # 3. Elliptical follow-up turn (e.g. supplying a bare number/confirmation): carry over prior active domains
    if prev_domains:
        carried = [a for a in prev_domains if a in candidate_apps]
        if carried:
            return carried

    # 4. Cold Turn-0 fallback with zero domain keywords: take up to 2 live namespaces deterministically
    return candidate_apps[:2]


def select_bfcl_skills_covering_domains(
    query: str,
    items: list[dict[str, Any]],
    *,
    target_domains: list[str],
    k: int = 4,
) -> list[dict[str, Any]]:
    """Select up to `k` skills/items covering `target_domains` with ZERO subset-filter starvation.

    Guarantees that every domain `d` in `target_domains` that appears in ANY skill's `apps`
    (single-domain OR cross-domain, e.g. `[message_api, trading_bot]` when `target_domains`
    is `['trading_bot', 'math_api']`) receives coverage before remaining slots are filled.
    """
    if k <= 0 or not items or not target_domains:
        return []
    dom_set = {normalize_bfcl_app_name(d) for d in target_domains if normalize_bfcl_app_name(d)}
    if not dom_set:
        return []

    ranked_all = select_top_k_bfcl_skills(
        query + " " + " ".join(target_domains),
        items,
        involved_classes=None,
        k=len(items),
    )

    selected: list[dict[str, Any]] = []
    selected_ids: set[int] = set()
    covered_domains: set[str] = set()

    # Pass 1: Guarantee per-domain coverage across `target_domains` (subset-preferred, overlap-fallback!)
    for dom in target_domains:
        canon = normalize_bfcl_app_name(dom)
        if not canon or canon in covered_domains:
            continue
        subset_cands = [
            it for it in ranked_all
            if id(it) not in selected_ids
            and canon in _extract_skill_bfcl_apps(it)
            and _extract_skill_bfcl_apps(it).issubset(dom_set)
        ]
        chosen = subset_cands[0] if subset_cands else next(
            (
                it for it in ranked_all
                if id(it) not in selected_ids and canon in _extract_skill_bfcl_apps(it)
            ),
            None,
        )
        if chosen is not None:
            selected.append(chosen)
            selected_ids.add(id(chosen))
            covered_domains.update(_extract_skill_bfcl_apps(chosen) & dom_set)

    # Pass 2: Fill remaining capacity up to `max(len(selected), k)` strictly from domain-overlapping items
    eff_cap = max(len(selected), k)
    for subset_only in (True, False):
        if len(selected) >= eff_cap:
            break
        for it in ranked_all:
            if len(selected) >= eff_cap:
                break
            if id(it) in selected_ids:
                continue
            sk_apps = _extract_skill_bfcl_apps(it)
            if not sk_apps:
                continue
            if subset_only and sk_apps.issubset(dom_set):
                selected.append(it)
                selected_ids.add(id(it))
            elif (not subset_only) and (sk_apps & dom_set):
                selected.append(it)
                selected_ids.add(id(it))

    return selected[:eff_cap]


# ---------------------------------------------------------------------------
# 4. Shared Prompts & Isolated `try ... except` Prelude Builders
# ---------------------------------------------------------------------------

BASE_BFCL_SYSTEM_PROMPT: str = """You are an autonomous Python agent solving multi-turn user requests inside a stateful Python REPL with live tool APIs.

### Execution & Multi-Turn Rules:
1. Write ONE executable ```python ... ``` block per step. Variables and stateful `apis.<app>` objects persist across steps AND across user turns. Always use `print(...)` to inspect return values, because only `stdout` and tracebacks are shown to you.
2. **Inspect Tool Docs Before Calling**: Never guess tool names, parameter names, or enum/code formats.
   - `apis.api_docs.show_app_descriptions()` lists the active apps and their currently available tools.
   - `apis.api_docs.show_api_descriptions(app_name="<app>")` lists available tools and required/optional parameters in `<app>`.
   - `apis.api_docs.show_api_doc(app_name="<app>", api_name="<tool>")` shows the exact parameter types, descriptions, and response schema.
3. **Execute Operations via `apis.<app>.<tool>(...)`**:
   - Perform all requested queries, calculations, conversions, and state changes through `apis.<app>.<tool>(...)` calls rather than computing results only in plain Python, because evaluation verifies both `apis.<app>` instance state and tool execution outputs.
   - Check current state first when needed (e.g. `pwd`/`ls`/`find` for directory & file names, `list_all_airports`/`get_nearest_airport_by_city` for 3-letter IATA airport codes, `get_symbol_by_name`/`get_stock_info` for stock symbols, `displayCarStatus` for car state, or login status before authenticated actions).
4. **Missing Parameters or Unavailable Tools (CRITICAL)**:
   - If the user's current turn omits a required parameter that CANNOT be determined by inspecting the current `apis.<app>` state (for example, unspecified target filename among multiple files, missing line count, missing share quantity/price, or missing credentials), OR requires a tool not currently listed in `apis.api_docs`, do NOT guess arbitrary values and do NOT mutate state with workarounds!
   - Instead, immediately call `complete_turn(message="...")` clearly stating which specific parameter or tool is missing so the user can supply it in the next turn.
5. **Finishing Each User Turn**:
   - Once all achievable tool calls for the current user turn have succeeded (or once you have verified a required parameter/tool is missing), call `complete_turn(message="...")` with a concise summary to advance to the next user turn."""

BFCL_MONOLITHIC_SKILL_ADDENDUM: str = """
### Pre-Loaded Python Toolbox (`skills.*`):
- Reusable Python helper functions are pre-loaded on the global `skills` namespace (see signatures and docstrings in user context).
- When a helper in `skills.*` matches an app or workflow in the current turn, call `res = skills.<func_name>(apis, ...)` and `print(res)`, or fall back to raw `apis.<app>.*` calls whenever a helper does not fit the exact request."""

BFCL_HYBRIDSKILL_PROMPT_ADDENDUM: str = """
### Pre-Loaded Soft+Hard HybridSkills & Readiness Runtime Helpers:
1. **Pure State-Snapshot & Batch-Lookup Shortcuts (`skills.<name>`)**: Verified zero-side-effect state-snapshot & entity-resolution helpers for active apps are mounted on `skills.<name>(apis, targets=...)` (signatures & docstrings in user context). Inspect state/schemas FIRST in Step 1, and execute actions + `complete_turn(...)` AFTER inspecting outputs!
2. **Autonomous Execution — NEVER Ask Confirmation or Invent Extra Constraints**:
   - NEVER pause to ask confirmation for explicitly requested actions, and NEVER invent extra requirements beyond a tool's `required` schema parameters!
   - **Direct Tokens vs Login**: In `travel_booking`, if the user provides an `access_token` / access code directly, pass it straight to `book_flight` / `set_budget_limit` / `get_credit_card_balance` / `purchase_insurance` / `retrieve_invoice` / `cancel_booking` (`authenticate_travel` is ONLY used when `client_id`, `client_secret`, and `refresh_token` are given). In `message_api`, `message_login` takes `USR...` IDs only (if a recipient name is absent from `list_users()`, use `add_contact(user_name=...)` when appropriate).
   - **Filesystem & Sectors**: In `gorilla_file_system`, ALL extensions (`.txt`, `.pdf`, `.docx`, `.doc`, `.csv`, `.log`) are plain virtual text files manipulable by `touch`/`echo`/`cat`/`grep`/`sort`/`diff`/`mv`/`cp`/`wc`/`tail`; `cd(folder=...)` directly into the file's directory before `grep`/`cat`/`sort`/`tail`/`touch`, and execute `mv(source=..., destination=...)` even if the destination folder already exists. In `trading_bot`, `get_available_stocks(sector=...)` uses Title Case (e.g. `'Technology'`).
3. **Newly Unlocked Tools & Parameter Follow-Up Turns**:
   - Whenever a follow-up turn supplies a previously missing parameter (e.g. filename, line count, quantity) OR unlocks new tool(s) (`[System Tool Update — Newly Unlocked Tools]`), IMMEDIATELY execute the pending operation in that turn!
   - Always fulfill each subsequent turn's requested `apis.<app>.*` calls faithfully even if an earlier turn abstained.
4. **True Missing Info / Tool Yield & Post-Call Guards (`[HYBRID_YIELD]`)**:
   - Suspend via `complete_turn(message="...")` without mutating state ONLY when (i) a required tool is NOT in `apis.api_docs`, OR (ii) a genuinely unstated user choice is missing from BOTH conversation history AND `apis.*` state (e.g. `"move one of the files"` when `ls()` shows multiple candidate files, unstated new filename, or unstated line count).
   - When `[HYBRID_YIELD]` fires (`unseen_schema_before_complete` or `unhandled_tool_error_in_step`), inspect the printed schema/error above and execute only the missing/fixed tool call(s) (never repeat mutating calls that already succeeded!) before calling `complete_turn`."""

BFCL_HYBRIDSKILL_NO_YIELD_ADDENDUM: str = """
### Pre-Loaded Python Inspection Shortcuts (`skills.*`):
- Pure state-snapshot and entity-lookup helper functions are mounted on `skills.<name>(apis, ...)` (signatures & docstrings in user context).
- You may call `res = skills.<name>(apis, ...)` to inspect active app state before executing `apis.<app>.*` actions and calling `complete_turn(message=...)`."""

BFCL_HYBRIDSKILL_NO_WRITE_STAGE_ADDENDUM: str = """
### Pre-Loaded Soft+Hard HybridSkills (`skills.*`):
1. **Pure State-Snapshot & Batch-Lookup Shortcuts (`skills.<name>`)**: Verified zero-side-effect state-snapshot & entity-resolution helpers for active apps are mounted on `skills.<name>(apis, targets=...)` (signatures & docstrings in user context). Inspect state/schemas FIRST in Step 1, and execute `apis.<app>.*` actions + `complete_turn(...)` AFTER inspecting outputs!
2. **Autonomous Execution — NEVER Ask Confirmation or Invent Extra Constraints**:
   - NEVER pause to ask confirmation for explicitly requested actions, and NEVER invent extra requirements beyond a tool's `required` schema parameters!
   - **Direct Tokens vs Login**: In `travel_booking`, if the user provides an `access_token` / access code directly, pass it straight to `book_flight` / `set_budget_limit` / `get_credit_card_balance` / `purchase_insurance` / `retrieve_invoice` / `cancel_booking` (`authenticate_travel` is ONLY used when `client_id`, `client_secret`, and `refresh_token` are given). In `message_api`, `message_login` takes `USR...` IDs only (if a recipient name is absent from `list_users()`, use `add_contact(user_name=...)` when appropriate).
   - **Filesystem & Sectors**: In `gorilla_file_system`, ALL extensions (`.txt`, `.pdf`, `.docx`, `.doc`, `.csv`, `.log`) are plain virtual text files manipulable by `touch`/`echo`/`cat`/`grep`/`sort`/`diff`/`mv`/`cp`/`wc`/`tail`; `cd(folder=...)` directly into the file's directory before `grep`/`cat`/`sort`/`tail`/`touch`, and execute `mv(source=..., destination=...)` even if the destination folder already exists. In `trading_bot`, `get_available_stocks(sector=...)` uses Title Case (e.g. `'Technology'`).
3. **Newly Unlocked Tools & Parameter Follow-Up Turns**:
   - Whenever a follow-up turn supplies a previously missing parameter (e.g. filename, line count, quantity) OR unlocks new tool(s) (`[System Tool Update — Newly Unlocked Tools]`), IMMEDIATELY execute the pending operation in that turn!
   - Suspend via `complete_turn(message="...")` without mutating state ONLY when a required tool is NOT in `apis.api_docs` OR a genuinely unstated user choice is missing from BOTH conversation history AND `apis.*` state."""

BFCL_HYBRIDSKILL_PURE_NOGUARD_ADDENDUM: str = """
### Pre-Loaded Soft+Hard HybridSkills & Readiness Runtime Helpers:
1. **Pure State-Snapshot & Batch-Lookup Shortcuts (`skills.<name>`)**: Verified zero-side-effect state-snapshot & entity-resolution helpers for active apps are mounted on `skills.<name>(apis, targets=...)` (signatures & docstrings in user context). Inspect state/schemas FIRST in Step 1, and execute actions + `complete_turn(...)` AFTER inspecting outputs!
2. **Autonomous Execution — NEVER Ask Confirmation or Invent Extra Constraints**:
   - NEVER pause to ask confirmation for explicitly requested actions, and NEVER invent extra requirements beyond a tool's `required` schema parameters!
   - **Direct Tokens vs Login**: In `travel_booking`, if the user provides an `access_token` / access code directly, pass it straight to `book_flight` / `set_budget_limit` / `get_credit_card_balance` / `purchase_insurance` / `retrieve_invoice` / `cancel_booking` (`authenticate_travel` is ONLY used when `client_id`, `client_secret`, and `refresh_token` are given). In `message_api`, `message_login` takes `USR...` IDs only (if a recipient name is absent from `list_users()`, use `add_contact(user_name=...)` when appropriate).
   - **Filesystem & Sectors**: In `gorilla_file_system`, ALL extensions (`.txt`, `.pdf`, `.docx`, `.doc`, `.csv`, `.log`) are plain virtual text files manipulable by `touch`/`echo`/`cat`/`grep`/`sort`/`diff`/`mv`/`cp`/`wc`/`tail`; `cd(folder=...)` directly into the file's directory before `grep`/`cat`/`sort`/`tail`/`touch`, and execute `mv(source=..., destination=...)` even if the destination folder already exists. In `trading_bot`, `get_available_stocks(sector=...)` uses Title Case (e.g. `'Technology'`).
3. **Newly Unlocked Tools & Parameter Follow-Up Turns**:
   - Whenever a follow-up turn supplies a previously missing parameter (e.g. filename, line count, quantity) OR unlocks new tool(s) (`[System Tool Update — Newly Unlocked Tools]`), IMMEDIATELY execute the pending operation in that turn!
   - Always fulfill each subsequent turn's requested `apis.<app>.*` calls faithfully even if an earlier turn abstained.
4. **True Missing Info / Tool Yield**:
   - Suspend via `complete_turn(message="...")` without mutating state ONLY when (i) a required tool is NOT in `apis.api_docs`, OR (ii) a genuinely unstated user choice is missing from BOTH conversation history AND `apis.*` state (e.g. `"move one of the files"` when `ls()` shows multiple candidate files, unstated new filename, or unstated line count)."""

BFCL_COMPLETION_GUARD_ONLY_ADDENDUM: str = """
### Post-Call Completion Guards (`[HYBRID_YIELD]`):
- When `[HYBRID_YIELD]` fires (`unseen_schema_before_complete` or `unhandled_tool_error_in_step`), inspect the printed schema/error above and execute only the missing/fixed tool call(s) (never repeat mutating calls that already succeeded!) before calling `complete_turn`."""

# 100% Domain-Agnostic V2 Mechanism Contracts (`0` benchmark/API/domain nouns!)
BFCL_HYBRIDSKILL_V2_CLEAN_ADDENDUM: str = """
### HybridSkill Runtime & Multi-Turn Protocol:
1. **Read-Only Inspection Helpers (`skills.*`)**: Verified side-effect-free state-inspection and entity-lookup functions are mounted on `skills.<name>(apis, ...)` (see user context and `[Turn Skill Update]` blocks). Call relevant `skills.*` helpers or `apis.api_docs.*` first to inspect live state and tool schemas before mutating state.
2. **Tool Availability (`hs_has_tool`) & Suspension (`hs_yield` / `hs_resume`)**: Use `hs_has_tool(apis, app_name, tool_name)` to check whether an endpoint is unlocked. When `[HYBRID_YIELD] checkpoint_id=<cp_id>` suspends execution, call `cp = hs_resume('<cp_id>')` to inspect the full candidate list and `resume_data`.
3. **Empirical Domain Notes & Schema Fidelity**: Follow the empirical guardrails in user context while treating `apis.api_docs.show_api_doc(app_name, api_name)` `required` parameters as authoritative—execute explicitly requested actions directly without asking confirmation or inventing unstated prerequisites.
4. **Multi-Turn Updates & Guarded Completion (`complete_turn`)**: Whenever a follow-up turn supplies a missing value, shifts to a new namespace, or unlocks tools, execute the pending calls in that turn. If `[HYBRID_YIELD]` intercepts `complete_turn`, resolve only the reported error or uninspected schema without repeating mutating calls that already succeeded."""

BFCL_HYBRIDSKILL_V2_CLEAN_NOGUARD_ADDENDUM: str = """
### HybridSkill Runtime & Multi-Turn Protocol:
1. **Read-Only Inspection Helpers (`skills.*`)**: Verified side-effect-free state-inspection and entity-lookup functions are mounted on `skills.<name>(apis, ...)` (see user context and `[Turn Skill Update]` blocks). Call relevant `skills.*` helpers or `apis.api_docs.*` first to inspect live state and tool schemas before mutating state.
2. **Tool Availability (`hs_has_tool`) & Suspension (`hs_yield` / `hs_resume`)**: Use `hs_has_tool(apis, app_name, tool_name)` to check whether an endpoint is unlocked. When `[HYBRID_YIELD] checkpoint_id=<cp_id>` suspends execution, call `cp = hs_resume('<cp_id>')` to inspect the full candidate list and `resume_data`.
3. **Empirical Domain Notes & Schema Fidelity**: Follow the empirical guardrails in user context while treating `apis.api_docs.show_api_doc(app_name, api_name)` `required` parameters as authoritative—execute explicitly requested actions directly without asking confirmation or inventing unstated prerequisites.
4. **Multi-Turn Follow-Ups**: Whenever a follow-up turn supplies a missing value, shifts to a new namespace, or unlocks tools, execute the pending calls in that turn before calling `complete_turn`."""

BFCL_PRIMITIVES_ONLY_V2_CLEAN_ADDENDUM: str = """
### Runtime Primitives (`hs_has_tool`, `hs_yield`, `hs_resume`):
- `hs_has_tool(apis, app_name, tool_name)` returns `True` iff `tool_name` is currently unlocked in `app_name`.
- `hs_yield(reason, candidates, hint, resume_data)` records a checkpoint (`checkpoint_id=<cp_id>`) and prints up to 4 candidate previews; `cp = hs_resume('<cp_id>')` retrieves the full `candidates` list and `resume_data`."""

BFCL_COMPLETION_GUARD_ONLY_V2_CLEAN_ADDENDUM: str = """
### Post-Call Turn Completion Verifier (`[HYBRID_YIELD]`):
- If `[HYBRID_YIELD]` intercepts `complete_turn` due to an unhandled tool error or uninspected schema in the current step, inspect the printed output (`cp = hs_resume('<cp_id>')` if truncated) and execute only the missing or corrected call(s) without repeating calls that already succeeded."""

BFCL_COMPLETION_GUARD_ONLY_PRELUDE_CODE: str = '''
import json as _hs_json

_hs_checkpoints = {}
_hs_resumed_ids = set()
_hs_read_ids = set()
_hs_seq = 0
_hs_step_errors = {}
_hs_step_successes = []
_hs_docs_queried_in_step = set()
_hs_tools_called_in_step = set()
_hs_in_skill_call = False
_hs_raw_apis = apis
_hs_raw_complete_turn = complete_turn


def _hs_before_step_hook():
    _hs_step_errors.clear()
    _hs_step_successes.clear()
    _hs_docs_queried_in_step.clear()
    _hs_tools_called_in_step.clear()


def _hs_is_tool_error_response(tool_name: str, res) -> bool:
    if isinstance(res, dict):
        if "error" in res and res["error"]:
            return True
        if res.get("booking_status") is False or res.get("sent_status") is False:
            return True
        if ("login" in tool_name or "authenticate" in tool_name):
            if res.get("login_status") is False or res.get("authentication_status") is False:
                return True
    elif isinstance(res, str) and res.startswith("Error"):
        return True
    return False


class _HS_TrackedApiDocs:
    def __init__(self, raw_docs):
        self._raw_docs = raw_docs

    def show_app_descriptions(self):
        return self._raw_docs.show_app_descriptions()

    def show_api_descriptions(self, app_name: str):
        return self._raw_docs.show_api_descriptions(app_name)

    def show_api_doc(self, app_name: str, api_name: str):
        res = self._raw_docs.show_api_doc(app_name, api_name)
        if not _hs_in_skill_call and isinstance(res, dict) and res.get("available", True) is not False and "error" not in res:
            _hs_docs_queried_in_step.add(f"{app_name}.{api_name}")
        return res


class _HS_TrackedAppProxy:
    def __init__(self, raw_app, app_name: str):
        self._raw_app = raw_app
        self._app_name = app_name

    def __repr__(self):
        return repr(self._raw_app)

    def __getattr__(self, tool_name: str):
        raw_fn = getattr(self._raw_app, tool_name)
        if not callable(raw_fn):
            return raw_fn

        def _tracked(*args, **kwargs):
            res = raw_fn(*args, **kwargs)
            if not _hs_in_skill_call:
                key = f"{self._app_name}.{tool_name}"
                _hs_tools_called_in_step.add(key)
                if _hs_is_tool_error_response(tool_name, res):
                    _hs_step_errors[key] = res
                else:
                    _hs_step_errors.pop(key, None)
                    _hs_step_successes.append(key)
                    if not ("login" in tool_name or "authenticate" in tool_name):
                        for err_k in list(_hs_step_errors.keys()):
                            if err_k.startswith(f"{self._app_name}.") and ("login" in err_k or "authenticate" in err_k):
                                _hs_step_errors.pop(err_k, None)
            return res

        _tracked.__name__ = getattr(raw_fn, "__name__", tool_name)
        _tracked.__doc__ = getattr(raw_fn, "__doc__", None)
        return _tracked


class _HS_TrackedApis:
    def __init__(self, raw_apis):
        self._raw_apis = raw_apis
        self.api_docs = _HS_TrackedApiDocs(raw_apis.api_docs)

    def __repr__(self):
        return repr(self._raw_apis)

    def __getattr__(self, app_name: str):
        raw_app = getattr(self._raw_apis, app_name)
        return _HS_TrackedAppProxy(raw_app, app_name)


apis = _HS_TrackedApis(_hs_raw_apis)


def _hs_compact(item, max_chars: int = 220) -> str:
    try:
        s = _hs_json.dumps(item, ensure_ascii=False, default=str)
    except Exception:
        s = repr(item)
    return s if len(s) <= max_chars else s[: max_chars - 3] + "..."


def hs_yield(reason: str, candidates: list | None = None, hint: str = "", resume_data: dict | None = None, *, _yield_source: str = "skill") -> dict:
    global _hs_seq
    _hs_seq += 1
    cp_id = f"cp_{_hs_seq}"
    cand_list = list(candidates) if candidates is not None else []
    payload = {
        "status": "YIELDED",
        "checkpoint_id": cp_id,
        "yield_source": _yield_source,
        "reason": str(reason),
        "candidates": cand_list,
        "hint": str(hint),
        "resume_data": resume_data if isinstance(resume_data, dict) else {"data": resume_data, "candidates": cand_list},
    }
    _hs_checkpoints[cp_id] = payload
    lines = [
        f"[HYBRID_YIELD] checkpoint_id={cp_id} reason={reason}",
        f"Candidates ({len(cand_list)}): {[ _hs_compact(c, 140) for c in cand_list[:8] ]}",
        f"Hint: {hint}",
    ]
    print("\\n".join(lines))
    return payload


def complete_turn(message: str = "") -> dict:
    if _hs_step_errors:
        errs = [{"tool": k, "response": v} for k, v in _hs_step_errors.items()]
        done_note = (
            f" Already succeeded in this step (DO NOT repeat these calls!): {_hs_step_successes}."
            if _hs_step_successes
            else ""
        )
        _hs_step_errors.clear()
        return hs_yield(
            reason="unhandled_tool_error_in_step",
            candidates=errs,
            hint=(
                "A tool call in this step returned an error/failure (see stdout above)!"
                + done_note
                + " Fix only the failing prerequisite/parameter and re-run the failed tool before calling complete_turn."
            ),
            _yield_source="guard",
        )
    uncalled_docs = sorted(
        d for d in _hs_docs_queried_in_step
        if d.split(".", 1)[-1] not in {c.split(".", 1)[-1] for c in _hs_tools_called_in_step}
    )
    if uncalled_docs:
        _hs_docs_queried_in_step.clear()
        return hs_yield(
            reason="unseen_schema_before_complete",
            candidates=uncalled_docs,
            hint=(
                f"You inspected `show_api_doc` for {uncalled_docs} in this step without yet reading its printed schema! "
                "Review the schema output above: if its `required` parameters are available in the conversation or `apis.*` state, "
                "execute the tool call now; ONLY if a required parameter is genuinely missing, call `complete_turn(...)` in the next step."
            ),
            _yield_source="guard",
        )
    return _hs_raw_complete_turn(message=message)


def hs_get_checkpoint(checkpoint_id: str | None = None) -> dict:
    if not _hs_checkpoints:
        return {}
    key = str(checkpoint_id).strip() if checkpoint_id else list(_hs_checkpoints.keys())[-1]
    cp = _hs_checkpoints.get(key, {})
    if cp:
        _hs_read_ids.add(key)
    return cp


def hs_resume(checkpoint_id: str | None = None) -> dict:
    if not _hs_checkpoints:
        return {}
    key = str(checkpoint_id).strip() if checkpoint_id else list(_hs_checkpoints.keys())[-1]
    cp = _hs_checkpoints.get(key, {})
    if cp:
        _hs_read_ids.add(key)
        _hs_resumed_ids.add(key)
    return cp
'''.strip()

BFCL_RUNTIME_PRELUDE_CODE: str = '''
import json as _hs_json

class _SkillNamespace:
    def __init__(self):
        self._registry = {}

    def register(self, name: str, fn):
        self._registry[name] = fn
        setattr(self, name, fn)

    def has_skill(self, name: str) -> bool:
        return name in self._registry

    def list_skills(self):
        return sorted(k for k in self._registry.keys() if not k.startswith("_"))

    def __repr__(self):
        return f"<HybridSkillNamespace skills={self.list_skills()}>"

skills = _SkillNamespace()
_hs_checkpoints = {}
_hs_resumed_ids = set()
_hs_read_ids = set()
_hs_seq = 0
_hs_step_errors = {}
_hs_step_successes = []
_hs_docs_queried_in_step = set()
_hs_tools_called_in_step = set()
_hs_in_skill_call = False
_hs_raw_apis = apis
_hs_raw_complete_turn = complete_turn


def _hs_before_step_hook():
    _hs_step_errors.clear()
    _hs_step_successes.clear()
    _hs_docs_queried_in_step.clear()
    _hs_tools_called_in_step.clear()


def _hs_is_tool_error_response(tool_name: str, res) -> bool:
    if isinstance(res, dict):
        if "error" in res and res["error"]:
            return True
        if res.get("booking_status") is False or res.get("sent_status") is False:
            return True
        if ("login" in tool_name or "authenticate" in tool_name):
            if res.get("login_status") is False or res.get("authentication_status") is False:
                return True
    elif isinstance(res, str) and res.startswith("Error"):
        return True
    return False


class _HS_TrackedApiDocs:
    def __init__(self, raw_docs):
        self._raw_docs = raw_docs

    def show_app_descriptions(self):
        return self._raw_docs.show_app_descriptions()

    def show_api_descriptions(self, app_name: str):
        return self._raw_docs.show_api_descriptions(app_name)

    def show_api_doc(self, app_name: str, api_name: str):
        res = self._raw_docs.show_api_doc(app_name, api_name)
        if not _hs_in_skill_call and isinstance(res, dict) and res.get("available", True) is not False and "error" not in res:
            _hs_docs_queried_in_step.add(f"{app_name}.{api_name}")
        return res


class _HS_TrackedAppProxy:
    def __init__(self, raw_app, app_name: str):
        self._raw_app = raw_app
        self._app_name = app_name

    def __repr__(self):
        return repr(self._raw_app)

    def __getattr__(self, tool_name: str):
        raw_fn = getattr(self._raw_app, tool_name)
        if not callable(raw_fn):
            return raw_fn

        def _tracked(*args, **kwargs):
            res = raw_fn(*args, **kwargs)
            if not _hs_in_skill_call:
                key = f"{self._app_name}.{tool_name}"
                _hs_tools_called_in_step.add(key)
                if _hs_is_tool_error_response(tool_name, res):
                    _hs_step_errors[key] = res
                else:
                    _hs_step_errors.pop(key, None)
                    _hs_step_successes.append(key)
                    if not ("login" in tool_name or "authenticate" in tool_name):
                        for err_k in list(_hs_step_errors.keys()):
                            if err_k.startswith(f"{self._app_name}.") and ("login" in err_k or "authenticate" in err_k):
                                _hs_step_errors.pop(err_k, None)
            return res

        _tracked.__name__ = getattr(raw_fn, "__name__", tool_name)
        _tracked.__doc__ = getattr(raw_fn, "__doc__", None)
        return _tracked


class _HS_TrackedApis:
    def __init__(self, raw_apis):
        self._raw_apis = raw_apis
        self.api_docs = _HS_TrackedApiDocs(raw_apis.api_docs)

    def __repr__(self):
        return repr(self._raw_apis)

    def __getattr__(self, app_name: str):
        raw_app = getattr(self._raw_apis, app_name)
        return _HS_TrackedAppProxy(raw_app, app_name)


apis = _HS_TrackedApis(_hs_raw_apis)


def _hs_compact(item, max_chars: int = 220) -> str:
    try:
        s = _hs_json.dumps(item, ensure_ascii=False, default=str)
    except Exception:
        s = repr(item)
    return s if len(s) <= max_chars else s[: max_chars - 3] + "..."


def hs_yield(reason: str, candidates: list | None = None, hint: str = "", resume_data: dict | None = None, *, _yield_source: str = "skill") -> dict:
    """Interrupt programmatic execution on missing tools, missing parameters, tool errors, or ambiguity."""
    global _hs_seq
    _hs_seq += 1
    cp_id = f"cp_{_hs_seq}"
    cand_list = list(candidates) if candidates is not None else []
    payload = {
        "status": "YIELDED",
        "checkpoint_id": cp_id,
        "yield_source": _yield_source,
        "reason": str(reason),
        "candidates": cand_list,
        "hint": str(hint),
        "resume_data": resume_data if isinstance(resume_data, dict) else {"data": resume_data, "candidates": cand_list},
    }
    _hs_checkpoints[cp_id] = payload
    lines = [
        f"[HYBRID_YIELD] checkpoint_id={cp_id} reason={reason}",
        f"Candidates ({len(cand_list)}): {[ _hs_compact(c, 140) for c in cand_list[:8] ]}",
        f"Hint: {hint}",
    ]
    print("\\n".join(lines))
    return payload


def complete_turn(message: str = "") -> dict:
    """Guarded turn completion: prevents blind same-step completion on tool errors or uninspected schemas."""
    if _hs_step_errors:
        errs = [{"tool": k, "response": v} for k, v in _hs_step_errors.items()]
        done_note = (
            f" Already succeeded in this step (DO NOT repeat these calls!): {_hs_step_successes}."
            if _hs_step_successes
            else ""
        )
        _hs_step_errors.clear()
        return hs_yield(
            reason="unhandled_tool_error_in_step",
            candidates=errs,
            hint=(
                "A tool call in this step returned an error/failure (see stdout above)!"
                + done_note
                + " Fix only the failing prerequisite/parameter and re-run the failed tool before calling complete_turn."
            ),
            _yield_source="guard",
        )
    uncalled_docs = sorted(
        d for d in _hs_docs_queried_in_step
        if d.split(".", 1)[-1] not in {c.split(".", 1)[-1] for c in _hs_tools_called_in_step}
    )
    if uncalled_docs:
        _hs_docs_queried_in_step.clear()
        return hs_yield(
            reason="unseen_schema_before_complete",
            candidates=uncalled_docs,
            hint=(
                f"You inspected `show_api_doc` for {uncalled_docs} in this step without yet reading its printed schema! "
                "Review the schema output above: if its `required` parameters are available in the conversation or `apis.*` state, "
                "execute the tool call now; ONLY if a required parameter is genuinely missing, call `complete_turn(...)` in the next step."
            ),
            _yield_source="guard",
        )
    return _hs_raw_complete_turn(message=message)


def hs_get_checkpoint(checkpoint_id: str | None = None) -> dict:
    if not _hs_checkpoints:
        return {}
    key = str(checkpoint_id).strip() if checkpoint_id else list(_hs_checkpoints.keys())[-1]
    cp = _hs_checkpoints.get(key, {})
    if cp:
        _hs_read_ids.add(key)
    return cp


def hs_resume(checkpoint_id: str | None = None) -> dict:
    if not _hs_checkpoints:
        return {}
    key = str(checkpoint_id).strip() if checkpoint_id else list(_hs_checkpoints.keys())[-1]
    cp = _hs_checkpoints.get(key, {})
    if cp:
        _hs_read_ids.add(key)
        _hs_resumed_ids.add(key)
    return cp


def hs_has_tool(apis, app_name: str, tool_name: str) -> bool:
    """Return True iff `tool_name` is currently available (not held out) in `app_name`."""
    try:
        descs = _hs_raw_apis.api_docs.show_api_descriptions(app_name)
        return any(d.get("name") == tool_name for d in descs)
    except Exception:
        return False


def hs_check_ready(apis, app_name: str, tool_name: str, **kwargs) -> dict:
    """Verify tool availability and required parameter completeness before mutating state."""
    if not hs_has_tool(apis, app_name, tool_name):
        avail = []
        try:
            avail = [d.get("name") for d in _hs_raw_apis.api_docs.show_api_descriptions(app_name)]
        except Exception:
            pass
        return hs_yield(
            reason=f"missing_tool:{app_name}.{tool_name}",
            candidates=avail,
            hint=f"Tool '{tool_name}' is not currently available in '{app_name}'. Do NOT mutate state with workarounds; call complete_turn(message=...) stating '{tool_name}' is unavailable.",
        )
    doc = _hs_raw_apis.api_docs.show_api_doc(app_name, tool_name)
    params_schema = (doc.get("parameters") or {}).get("properties") or {}
    req_params = list((doc.get("parameters") or {}).get("required") or [])
    missing = [
        rk for rk in req_params
        if rk not in kwargs or kwargs[rk] is None or (isinstance(kwargs[rk], str) and not kwargs[rk].strip())
    ]
    for k, v in kwargs.items():
        if v is None and k not in missing:
            missing.append(k)
    if missing:
        return hs_yield(
            reason=f"missing_param:{app_name}.{tool_name}:{','.join(missing)}",
            candidates=missing,
            hint=f"Required parameter(s) {missing} for '{app_name}.{tool_name}' are missing/empty. Check read-only state first; if still unspecified by the user, call complete_turn(message=...) without guessing!",
        )
    invalid_kw = [k for k in kwargs.keys() if params_schema and k not in params_schema]
    if invalid_kw:
        return hs_yield(
            reason=f"invalid_kwarg:{app_name}.{tool_name}:{','.join(invalid_kw)}",
            candidates=sorted(params_schema.keys()),
            hint=f"Invalid parameter name(s) {invalid_kw}. Valid parameters for '{tool_name}': {sorted(params_schema.keys())}.",
        )
    clean_kwargs = {k: v for k, v in kwargs.items() if v is not None}
    return {"status": "READY", "ready": True, "tool": f"{app_name}.{tool_name}", "kwargs": clean_kwargs}


def hs_stage_write(apis, app_name: str, tool_name: str, preview=None, confirm: bool = True, **kwargs):
    """Execute `apis.<app_name>.<tool_name>(**kwargs)` only if tool is unlocked and required args are present."""
    chk = hs_check_ready(apis, app_name, tool_name, **kwargs)
    if not chk.get("ready"):
        return chk
    if not confirm:
        cands = preview if isinstance(preview, list) else ([preview] if preview is not None else [chk["kwargs"]])
        return hs_yield(
            reason=f"confirm_{tool_name}",
            candidates=cands,
            hint=f"Verify parameters {chk['kwargs']} against user request, then call with confirm=True.",
            resume_data={"app": app_name, "tool": tool_name, "kwargs": chk["kwargs"]},
        )
    app_obj = getattr(apis, app_name)
    fn = getattr(app_obj, tool_name)
    return fn(**chk["kwargs"])


def _hs_wrap_skill_fn(fn):
    def _wrapped(*args, **kwargs):
        global _hs_in_skill_call
        prev = _hs_in_skill_call
        _hs_in_skill_call = True
        try:
            return fn(*args, **kwargs)
        finally:
            _hs_in_skill_call = prev
    _wrapped.__name__ = getattr(fn, "__name__", "skill")
    _wrapped.__doc__ = getattr(fn, "__doc__", None)
    return _wrapped
'''.strip()

# Pruned, 100% Domain-Agnostic V2 Clean Preludes (`0` `hs_check_ready`, `0` `hs_stage_write`,
# preview_limit=4 when len > 4, explicit `hs_resume('<cp_id>')` hint, and `skill` vs `guard` yield tagging!)
BFCL_RUNTIME_V2_CLEAN_PRELUDE_CODE: str = '''
import json as _hs_json

class _SkillNamespace:
    def __init__(self):
        self._registry = {}

    def register(self, name: str, fn):
        self._registry[name] = fn
        setattr(self, name, fn)

    def has_skill(self, name: str) -> bool:
        return name in self._registry

    def list_skills(self):
        return sorted(k for k in self._registry.keys() if not k.startswith("_"))

    def __repr__(self):
        return f"<HybridSkillNamespace skills={self.list_skills()}>"

skills = _SkillNamespace()
_hs_checkpoints = {}
_hs_resumed_ids = set()
_hs_read_ids = set()
_hs_seq = 0
_hs_step_errors = {}
_hs_step_boolean_status_failures = set()
_hs_step_successes = []
_hs_docs_queried_in_step = set()
_hs_tools_called_in_step = set()
_hs_in_skill_call = False
_hs_raw_apis = apis
_hs_raw_complete_turn = complete_turn


def _hs_before_step_hook():
    _hs_step_errors.clear()
    _hs_step_boolean_status_failures.clear()
    _hs_step_successes.clear()
    _hs_docs_queried_in_step.clear()
    _hs_tools_called_in_step.clear()


def _hs_classify_tool_response(res) -> tuple[bool, bool]:
    """Return `(is_error, is_boolean_status_only)` using generic schema-agnostic dict/str semantics."""
    if isinstance(res, dict):
        if res.get("error"):
            return True, False
        for k, v in res.items():
            ks = str(k).lower()
            if (ks == "status" or ks.endswith("_status")) and v is False:
                return True, True
    elif isinstance(res, str) and res.lstrip().lower().startswith("error"):
        return True, False
    return False, False


class _HS_TrackedApiDocs:
    def __init__(self, raw_docs):
        self._raw_docs = raw_docs

    def show_app_descriptions(self):
        return self._raw_docs.show_app_descriptions()

    def show_api_descriptions(self, app_name: str):
        return self._raw_docs.show_api_descriptions(app_name)

    def show_api_doc(self, app_name: str, api_name: str):
        res = self._raw_docs.show_api_doc(app_name, api_name)
        if not _hs_in_skill_call and isinstance(res, dict) and res.get("available", True) is not False and "error" not in res:
            _hs_docs_queried_in_step.add(f"{app_name}.{api_name}")
        return res


class _HS_TrackedAppProxy:
    def __init__(self, raw_app, app_name: str):
        self._raw_app = raw_app
        self._app_name = app_name

    def __repr__(self):
        return repr(self._raw_app)

    def __getattr__(self, tool_name: str):
        raw_fn = getattr(self._raw_app, tool_name)
        if not callable(raw_fn):
            return raw_fn

        def _tracked(*args, **kwargs):
            res = raw_fn(*args, **kwargs)
            if not _hs_in_skill_call:
                key = f"{self._app_name}.{tool_name}"
                _hs_tools_called_in_step.add(key)
                is_err, is_bool_only = _hs_classify_tool_response(res)
                if is_err:
                    _hs_step_errors[key] = res
                    if is_bool_only:
                        _hs_step_boolean_status_failures.add(key)
                else:
                    _hs_step_errors.pop(key, None)
                    _hs_step_boolean_status_failures.discard(key)
                    _hs_step_successes.append(key)
                    for prev_k in list(_hs_step_boolean_status_failures):
                        if prev_k.startswith(f"{self._app_name}."):
                            _hs_step_errors.pop(prev_k, None)
                            _hs_step_boolean_status_failures.discard(prev_k)
            return res

        _tracked.__name__ = getattr(raw_fn, "__name__", tool_name)
        _tracked.__doc__ = getattr(raw_fn, "__doc__", None)
        return _tracked


class _HS_TrackedApis:
    def __init__(self, raw_apis):
        self._raw_apis = raw_apis
        self.api_docs = _HS_TrackedApiDocs(raw_apis.api_docs)

    def __repr__(self):
        return repr(self._raw_apis)

    def __getattr__(self, app_name: str):
        raw_app = getattr(self._raw_apis, app_name)
        return _HS_TrackedAppProxy(raw_app, app_name)


apis = _HS_TrackedApis(_hs_raw_apis)


def _hs_compact(item, max_chars: int = 200) -> str:
    try:
        s = _hs_json.dumps(item, ensure_ascii=False, default=str)
    except Exception:
        s = repr(item)
    return s if len(s) <= max_chars else s[: max_chars - 3] + "..."


def _hs_emit_yield(reason: str, candidates: list | None = None, hint: str = "", resume_data: dict | None = None, *, yield_source: str = "skill") -> dict:
    global _hs_seq
    _hs_seq += 1
    cp_id = f"cp_{_hs_seq}"
    cand_list = list(candidates) if candidates is not None else []
    preview_limit = 4
    shown = [_hs_compact(c, 140) for c in cand_list[:preview_limit]]
    payload = {
        "status": "YIELDED",
        "checkpoint_id": cp_id,
        "yield_source": yield_source,
        "reason": str(reason),
        "candidates": cand_list,
        "hint": str(hint),
        "resume_data": resume_data if isinstance(resume_data, dict) else {"data": resume_data, "candidates": cand_list},
    }
    _hs_checkpoints[cp_id] = payload
    if len(cand_list) > preview_limit:
        cand_line = f"Candidates ({len(cand_list)} total, showing first {preview_limit}; +{len(cand_list) - preview_limit} more in checkpoint): {shown}"
    else:
        cand_line = f"Candidates ({len(cand_list)}): {shown}"
    lines = [
        f"[HYBRID_YIELD] checkpoint_id={cp_id} reason={reason}",
        cand_line,
        f"Hint: {hint}",
        f"Resume: call `cp = hs_resume('{cp_id}')` to inspect full `cp['candidates']` and `cp['resume_data']`.",
    ]
    print("\\n".join(lines))
    return payload


def hs_yield(reason: str, candidates: list | None = None, hint: str = "", resume_data: dict | None = None) -> dict:
    """Suspend programmatic execution on candidate ambiguity, missing context, or missing tools."""
    return _hs_emit_yield(reason=reason, candidates=candidates, hint=hint, resume_data=resume_data, yield_source="skill")


def complete_turn(message: str = "") -> dict:
    """Guarded turn completion: intercepts unhandled tool errors or uninspected schemas in the current step."""
    if _hs_step_errors:
        errs = [{"tool": k, "response": v} for k, v in _hs_step_errors.items()]
        done_note = (
            f" Already succeeded in this step (do NOT repeat these calls): {_hs_step_successes}."
            if _hs_step_successes
            else ""
        )
        _hs_step_errors.clear()
        _hs_step_boolean_status_failures.clear()
        return _hs_emit_yield(
            reason="unhandled_tool_error_in_step",
            candidates=errs,
            hint=(
                "A tool call in this step returned an error or false status."
                + done_note
                + " Resolve the failing prerequisite or argument and re-run only the failed call before calling complete_turn."
            ),
            yield_source="guard",
        )
    uncalled_docs = sorted(
        d for d in _hs_docs_queried_in_step
        if d.split(".", 1)[-1] not in {c.split(".", 1)[-1] for c in _hs_tools_called_in_step}
    )
    if uncalled_docs:
        _hs_docs_queried_in_step.clear()
        return _hs_emit_yield(
            reason="unseen_schema_before_complete",
            candidates=uncalled_docs,
            hint=(
                f"Schema `show_api_doc` was queried for {uncalled_docs} in this step without yet acting on its output. "
                "Inspect the printed schema above: execute the call now if required arguments are available, or call complete_turn in the next step if an argument is genuinely unstated."
            ),
            yield_source="guard",
        )
    return _hs_raw_complete_turn(message=message)


def hs_get_checkpoint(checkpoint_id: str | None = None) -> dict:
    if not _hs_checkpoints:
        return {}
    key = str(checkpoint_id).strip() if checkpoint_id else list(_hs_checkpoints.keys())[-1]
    cp = _hs_checkpoints.get(key, {})
    if cp:
        _hs_read_ids.add(key)
    return cp


def hs_resume(checkpoint_id: str | None = None) -> dict:
    if not _hs_checkpoints:
        return {}
    key = str(checkpoint_id).strip() if checkpoint_id else list(_hs_checkpoints.keys())[-1]
    cp = _hs_checkpoints.get(key, {})
    if cp:
        _hs_read_ids.add(key)
        _hs_resumed_ids.add(key)
    return cp


def hs_has_tool(apis, app_name: str, tool_name: str) -> bool:
    """Return True iff `tool_name` is currently available (not held out) in `app_name`."""
    try:
        descs = _hs_raw_apis.api_docs.show_api_descriptions(app_name)
        return any(d.get("name") == tool_name for d in descs)
    except Exception:
        return False


def _hs_wrap_skill_fn(fn):
    def _wrapped(*args, **kwargs):
        global _hs_in_skill_call
        prev = _hs_in_skill_call
        _hs_in_skill_call = True
        try:
            return fn(*args, **kwargs)
        finally:
            _hs_in_skill_call = prev
    _wrapped.__name__ = getattr(fn, "__name__", "skill")
    _wrapped.__doc__ = getattr(fn, "__doc__", None)
    return _wrapped
'''.strip()

BFCL_GUARD_ONLY_V2_CLEAN_PRELUDE_CODE: str = "\n".join(
    ln
    for ln in BFCL_RUNTIME_V2_CLEAN_PRELUDE_CODE.splitlines()
    if not ln.startswith("skills = _SkillNamespace()")
)


def _wrap_skill_mount_isolated(code: str, explicit_name: str = "", wrap_hs: bool = False) -> str:
    """Wrap a single skill's definition + `skills.<name>` mount inside its own `try ... except` block."""
    code = (code or "").strip()
    if not code:
        return ""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""

    fn_names = [
        n.name for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")
    ]
    primary_fn = (
        explicit_name if explicit_name in fn_names else (fn_names[0] if fn_names else "")
    )
    if not primary_fn:
        return ""

    rhs = f"_hs_wrap_skill_fn({primary_fn})" if wrap_hs else primary_fn
    inner_lines = code.splitlines() + [f"skills.register({primary_fn!r}, {rhs})"]
    if explicit_name and explicit_name != primary_fn and explicit_name.isidentifier():
        inner_lines.append(f"skills.register({explicit_name!r}, {rhs})")
    if primary_fn.startswith("skill_") and len(primary_fn) > len("skill_"):
        short_alias = primary_fn[len("skill_") :]
        if short_alias.isidentifier():
            inner_lines.append(f"skills.register({short_alias!r}, {rhs})")

    indented = "\n".join("    " + ln if ln.strip() else "" for ln in inner_lines)
    return f"try:\n{indented}\nexcept Exception:\n    pass\n"


def build_bfcl_monolithic_prelude(skill_defs: list[dict[str, Any]]) -> str:
    """Mount monolithic `skills.<name>` functions (for TroVE and ASI), each isolated in `try...except`."""
    blocks = [
        "class _SkillNamespace:\n"
        "    def __init__(self):\n"
        "        self._registry = {}\n"
        "    def register(self, name: str, fn):\n"
        "        self._registry[name] = fn\n"
        "        setattr(self, name, fn)\n"
        "    def has_skill(self, name: str) -> bool:\n"
        "        return name in self._registry\n"
        "    def list_skills(self):\n"
        "        return sorted(k for k in self._registry.keys() if not k.startswith('_'))\n\n"
        "skills = _SkillNamespace()\n"
    ]
    for sdef in skill_defs or []:
        chunk = _wrap_skill_mount_isolated(
            str(sdef.get("code") or ""),
            str(sdef.get("name") or sdef.get("func_name") or "").strip(),
            wrap_hs=False,
        )
        if chunk:
            blocks.append(chunk)
    return "\n".join(blocks)


def build_bfcl_hybrid_prelude(
    skill_defs: list[dict[str, Any]],
    *,
    enable_yield: bool = True,
    enable_write_stage: bool = True,
    enable_completion_guard: bool = True,
    v2_clean: bool = False,
) -> str:
    """Mount BFCL runtime prelude + isolated `HybridSkill` functions."""
    if v2_clean:
        blocks = [BFCL_RUNTIME_V2_CLEAN_PRELUDE_CODE]
        override_lines: list[str] = []
        if not enable_completion_guard:
            override_lines.append(
                "apis = _hs_raw_apis\n"
                "complete_turn = _hs_raw_complete_turn\n"
                "_hs_before_step_hook = None"
            )
        if not enable_yield:
            override_lines.append(
                "def hs_yield(reason: str, candidates: list | None = None, hint: str = '', resume_data: dict | None = None) -> dict:\n"
                "    return {'status': 'NO_YIELD', 'reason': str(reason), 'candidates': list(candidates or [])}"
            )
        if override_lines:
            blocks.append("\n\n".join(override_lines))
        for sdef in skill_defs or []:
            chunk = _wrap_skill_mount_isolated(
                str(sdef.get("code") or ""),
                str(sdef.get("name") or sdef.get("func_name") or "").strip(),
                wrap_hs=True,
            )
            if chunk:
                blocks.append(chunk)
        return "\n\n".join(blocks) + "\n"

    blocks = [BFCL_RUNTIME_PRELUDE_CODE]
    override_lines: list[str] = []
    if not enable_completion_guard:
        if enable_write_stage and enable_yield:
            # Pure unguarded mode (`hs_pure_noguard` / `override_guard=False`): restore raw `apis` and raw `complete_turn`
            override_lines.append(
                "apis = _hs_raw_apis\n"
                "complete_turn = _hs_raw_complete_turn\n"
                "_hs_before_step_hook = None"
            )
        else:
            override_lines.append("complete_turn = _hs_raw_complete_turn")
    if not enable_write_stage:
        override_lines.append(
            "def hs_stage_write(apis, app_name: str, tool_name: str, preview=None, confirm: bool = True, **kwargs):\n"
            "    clean_kw = {k: v for k, v in kwargs.items() if v is not None}\n"
            "    return getattr(getattr(_hs_raw_apis, app_name), tool_name)(**clean_kw)"
        )
    if not enable_yield:
        override_lines.append(
            "def hs_yield(reason: str, candidates: list | None = None, hint: str = '', resume_data: dict | None = None) -> dict:\n"
            "    return {'status': 'NO_YIELD', 'reason': str(reason), 'candidates': list(candidates or [])}"
        )
        override_lines.append(
            "def hs_check_ready(apis, app_name: str, tool_name: str, **kwargs) -> dict:\n"
            "    clean_kw = {k: v for k, v in kwargs.items() if v is not None}\n"
            "    return {'status': 'READY', 'ready': True, 'tool': f'{app_name}.{tool_name}', 'kwargs': clean_kw}"
        )
    if override_lines:
        blocks.append("\n\n".join(override_lines))
    for sdef in skill_defs or []:
        chunk = _wrap_skill_mount_isolated(
            str(sdef.get("code") or ""),
            str(sdef.get("name") or sdef.get("func_name") or "").strip(),
            wrap_hs=True,
        )
        if chunk:
            blocks.append(chunk)
    return "\n\n".join(blocks) + "\n"


# ---------------------------------------------------------------------------
# 5. Episode Result & Multi-Turn Runner (`acquire_global_cpu_slot` enforced)
# ---------------------------------------------------------------------------

@dataclass
class BFCLEpisodeResult:
    task_id: str
    category: str
    scenario_id: int
    method: str
    success: bool
    num_turns: int
    num_turns_passed: int
    turn_pass_rate: float
    collateral_fail: bool
    turns_used: int
    prompt_tokens: int
    completion_tokens: int
    llm_calls: int
    cached_calls: int
    skill_calls: int
    strict_skill_calls: int
    yield_count: int
    yield_resolved: int
    wall_s: float
    error_type: str
    error: str
    explicit_checkpoint_resumes: int = 0
    checkpoint_reads: int = 0
    skill_yield_count: int = 0
    guard_intercept_count: int = 0
    heuristic_post_yield_continuations: int = 0
    post_yield_episode_success: bool = False
    run_fingerprint: str = ""
    routed_skills: list[str] = field(default_factory=list)
    turn_skill_mounts: list[list[str]] = field(default_factory=list)
    recorded_calls_by_turn: list[list[str]] = field(default_factory=list)
    trajectory: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _format_initial_apps_overview(env: BFCLEpisodeEnvironment) -> str:
    lines = [f"Active Apps: {env.active_apps}"]
    for app_name in env.active_apps:
        avail = env.get_available_methods(app_name)
        lines.append(f"- `apis.{app_name}` available tools ({len(avail)}): {', '.join(avail)}")
    return "\n".join(lines)


def _format_turn_user_prompt(
    turn_idx: int,
    num_turns: int,
    turn_messages: list[dict[str, Any]],
    unlocked_docs: list[dict[str, Any]],
) -> str:
    parts: list[str] = []
    if unlocked_docs:
        names = [f"apis.{d['app']}.{d['name']}" for d in unlocked_docs]
        doc_lines = [json.dumps({k: v for k, v in d.items() if k != "app"}, ensure_ascii=False) for d in unlocked_docs]
        parts.append(
            f"[System Tool Update — Newly Unlocked Tools]: {', '.join(names)}\n"
            + "\n".join(doc_lines)
            + f"\nUser Message (Turn {turn_idx + 1}/{num_turns}): {DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC}"
        )
    if turn_messages:
        user_texts = [str(m.get("content") or "").strip() for m in turn_messages if m.get("content")]
        joined = "\n".join(user_texts)
        parts.append(f"User Request (Turn {turn_idx + 1}/{num_turns}):\n{joined}")
    elif not unlocked_docs:
        parts.append(
            f"User Message (Turn {turn_idx + 1}/{num_turns}): {DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC}"
        )
    parts.append(
        "Write one ```python ... ``` block to inspect/execute for this turn, and call `complete_turn(message=...)` when this turn is done (or if required info/tool is missing)."
    )
    return "\n\n".join(parts)


def _collect_domain_soft_notes(
    turn_skills: list[dict[str, Any]],
    all_items: list[dict[str, Any]],
    target_domains: list[str],
    *,
    note_key: str = "soft_notes",
    max_notes: int = 6,
) -> list[str]:
    """Gather up to `max_notes` deduplicated soft notes prioritized for `target_domains`."""
    if max_notes <= 0:
        return []
    dom_set = {normalize_bfcl_app_name(d) for d in target_domains if normalize_bfcl_app_name(d)}
    notes: list[str] = []
    for source_list in (turn_skills, all_items):
        for sk in source_list:
            sk_apps = _extract_skill_bfcl_apps(sk)
            if dom_set and sk_apps and not (sk_apps & dom_set):
                continue
            raw_list = sk.get(note_key)
            if raw_list is None and note_key != "soft_notes":
                raw_list = sk.get("soft_notes")
            for n in raw_list or []:
                ns = str(n).strip()
                if ns and ns not in notes:
                    notes.append(ns)
                    if len(notes) >= max_notes:
                        return notes
    return notes


def _format_turn_skill_update_block(
    turn_idx: int,
    turn_domains: list[str],
    newly_mounted: list[dict[str, Any]],
    turn_notes: list[str],
) -> str:
    """Render initial Turn-0 or incremental `[Turn Skill Update]` context block."""
    parts: list[str] = []
    if turn_idx == 0:
        if newly_mounted:
            parts.append(
                _format_skill_catalog(
                    newly_mounted,
                    "Mounted HybridSkills (`skills.*` — pure state-inspection shortcuts; use `apis.<app>.*` for actions)",
                    include_soft_notes=False,
                )
            )
        if turn_notes:
            parts.append(
                "### Domain Execution & Schema Guardrails (Soft Layer):\n"
                + "\n".join(f"- {ns}" for ns in turn_notes)
            )
        return "\n\n".join(parts)

    lines = [f"[Turn Skill Update — Active Domains: {', '.join(turn_domains)}]"]
    if newly_mounted:
        lines.append("Newly Mounted Read-Only Helpers on `skills.*`:")
        for sk in newly_mounted:
            sig = re.sub(r"^def\s+", "", str(sk.get("signature") or f"{sk.get('name')}(apis, ...)").strip()).rstrip(":")
            call_sig = sig if sig.startswith("skills.") else f"skills.{sig}"
            doc = " ".join(ln.strip() for ln in str(sk.get("docstring") or "").splitlines() if ln.strip())[:280]
            lines.append(f"- `{call_sig}`: {doc}")
    if turn_notes:
        lines.append("Active Domain Guardrails:")
        for ns in turn_notes:
            lines.append(f"- {ns}")
    return "\n".join(lines)


def run_bfcl_episode(
    entry_id: str,
    method_name: str,
    client: LLMClient,
    system_prompt: str,
    prelude_code: str = "",
    extra_user_context: str = "",
    max_steps_per_turn: int = 6,
    routed_skills: list[str] | None = None,
    load_ground_truth_for_eval: bool = True,
    run_fingerprint: str = "",
    step_timeout_s: float = 15.0,
    turn_adaptive_config: dict[str, Any] | None = None,
) -> BFCLEpisodeResult:
    """Execute one stateful BFCL multi-turn episode inside `acquire_global_cpu_slot()`."""
    with acquire_global_cpu_slot():
        t_start = time.perf_counter()
        # Load entry STRICTLY without ground truth during execution!
        test_entry = load_bfcl_entry_by_id(entry_id, load_ground_truth=False)
        category, scenario_idx = parse_bfcl_entry_id(entry_id)

        steps_used = 0
        prompt_tokens = 0
        completion_tokens = 0
        llm_calls = 0
        cached_calls = 0
        skill_calls = 0
        strict_skill_calls = 0
        yield_count = 0
        skill_yield_count = 0
        guard_intercept_count = 0
        heuristic_continuations = 0
        pending_yields = 0
        explicit_checkpoint_resumes = 0
        checkpoint_reads = 0
        error_msg = ""
        error_type = ""
        trajectory: list[dict[str, Any]] = []
        effective_routed_skills: list[str] = list(routed_skills or [])
        turn_skill_mounts: list[list[str]] = []

        env = BFCLEpisodeEnvironment(test_entry)
        try:
            if prelude_code and prelude_code.strip():
                p_obs = env.execute(prelude_code, timeout_s=step_timeout_s, is_prelude=True)
                if "Traceback" in p_obs or "SyntaxError" in p_obs:
                    error_msg = f"Prelude warning: {p_obs[:260]}"

            messages: list[dict[str, str]] = [
                {"role": "system", "content": system_prompt},
            ]

            all_questions: list[list[dict[str, Any]]] = test_entry["question"]
            num_turns = len(all_questions)

            ta_enabled = bool(turn_adaptive_config and turn_adaptive_config.get("enabled"))
            ta_dynamic_turns = bool(turn_adaptive_config and turn_adaptive_config.get("dynamic_turns", True))
            ta_pool: list[dict[str, Any]] = list((turn_adaptive_config or {}).get("candidate_pool") or [])
            ta_mount_hard = bool((turn_adaptive_config or {}).get("mount_hard_skills", True))
            ta_include_soft = bool((turn_adaptive_config or {}).get("include_soft_notes", True))
            ta_note_key = str((turn_adaptive_config or {}).get("soft_note_key") or "soft_notes")
            ta_max_notes = int((turn_adaptive_config or {}).get("max_soft_notes", 6))

            mounted_names_set: set[str] = set()
            prev_turn_domains: list[str] = []
            shown_notes_set: set[str] = set()
            if ta_enabled:
                effective_routed_skills = []

            for turn_idx in range(num_turns):
                unlocked = env.begin_turn(turn_idx)
                turn_u_text = "\n".join(
                    str(m.get("content") or "").strip()
                    for m in (all_questions[turn_idx] or [])
                    if m.get("content")
                )

                turn_update_block = ""
                newly_mounted_names: list[str] = []
                active_turn_domains: list[str] = []

                if ta_enabled and (turn_idx == 0 or ta_dynamic_turns):
                    live_apps_now = [a for a in env.active_apps if env.get_available_methods(a)]
                    active_turn_domains = infer_bfcl_turn_domains_v2(
                        turn_u_text,
                        live_apps=live_apps_now,
                        unlocked_docs=unlocked,
                        prev_domains=prev_turn_domains,
                    )
                    prev_turn_domains = list(active_turn_domains)
                    k_turn = max(2, min(4, len(active_turn_domains) + 1))
                    matched_skills = select_bfcl_skills_covering_domains(
                        turn_u_text,
                        ta_pool,
                        target_domains=active_turn_domains,
                        k=k_turn,
                    )
                    newly_matched = [
                        sk for sk in matched_skills
                        if str(sk.get("name") or "") and str(sk.get("name") or "") not in mounted_names_set
                    ]
                    if ta_mount_hard and newly_matched:
                        mount_chunks = [
                            _wrap_skill_mount_isolated(
                                str(sk.get("code") or ""),
                                str(sk.get("name") or ""),
                                wrap_hs=True,
                            )
                            for sk in newly_matched
                        ]
                        mount_code = "\n".join(ch for ch in mount_chunks if ch)
                        if mount_code:
                            env.execute(mount_code, timeout_s=step_timeout_s, is_prelude=True)
                        for sk in newly_matched:
                            sname = str(sk.get("name") or "")
                            mounted_names_set.add(sname)
                            effective_routed_skills.append(sname)
                            newly_mounted_names.append(sname)
                    elif not ta_mount_hard:
                        for sk in newly_matched:
                            mounted_names_set.add(str(sk.get("name") or ""))

                    turn_notes = (
                        _collect_domain_soft_notes(
                            matched_skills,
                            ta_pool,
                            active_turn_domains,
                            note_key=ta_note_key,
                            max_notes=ta_max_notes,
                        )
                        if ta_include_soft
                        else []
                    )
                    new_notes = [n for n in turn_notes if n not in shown_notes_set]
                    if turn_idx == 0:
                        shown_notes_set.update(turn_notes)
                        turn_update_block = _format_turn_skill_update_block(
                            0,
                            active_turn_domains,
                            newly_matched if ta_mount_hard else [],
                            turn_notes,
                        )
                    elif (ta_mount_hard and newly_matched) or new_notes:
                        shown_notes_set.update(turn_notes)
                        turn_update_block = _format_turn_skill_update_block(
                            turn_idx,
                            active_turn_domains,
                            newly_matched if ta_mount_hard else [],
                            turn_notes,
                        )
                turn_skill_mounts.append(newly_mounted_names)

                turn_prompt = _format_turn_user_prompt(
                    turn_idx=turn_idx,
                    num_turns=num_turns,
                    turn_messages=all_questions[turn_idx],
                    unlocked_docs=unlocked,
                )
                if turn_idx == 0:
                    header_parts = [_format_initial_apps_overview(env)]
                    init_ctx = turn_update_block if ta_enabled else extra_user_context
                    if init_ctx and init_ctx.strip():
                        header_parts.append(init_ctx.strip())
                    header_parts.append(turn_prompt)
                    messages.append({"role": "user", "content": "\n\n".join(header_parts)})
                else:
                    if turn_update_block:
                        messages.append({"role": "user", "content": f"{turn_update_block}\n\n{turn_prompt}"})
                    else:
                        messages.append({"role": "user", "content": turn_prompt})

                step_idx = 0
                format_retries = 0
                max_steps = max(1, int(max_steps_per_turn))

                while step_idx < max_steps:
                    resp = client.chat(messages)
                    prompt_tokens += resp.prompt_tokens
                    completion_tokens += resp.completion_tokens
                    llm_calls += 1
                    if resp.cached:
                        cached_calls += 1

                    code = extract_python_code(resp.text)
                    used_skill = False
                    used_strict_skill = False
                    yielded_now = False

                    if not code:
                        if format_retries < 1:
                            format_retries += 1
                            messages.append({"role": "assistant", "content": resp.text})
                            messages.append({
                                "role": "user",
                                "content": (
                                    "Format reminder: output executable Python inside a ```python ... ``` block "
                                    "(call `complete_turn(message=...)` to finish this user turn)."
                                ),
                            })
                            continue
                        # Plain-text response on second attempt: treat as completing the current turn without tool calls
                        step_idx += 1
                        steps_used += 1
                        raw_obs = "[No Python code block; advancing to next user turn.]"
                        obs = raw_obs
                        env.turn_completed = True
                    else:
                        step_idx += 1
                        steps_used += 1
                        if "skills." in code:
                            used_strict_skill = True
                            strict_skill_calls += 1
                        if (
                            used_strict_skill
                            or "hs_stage_write(" in code
                            or "hs_check_ready(" in code
                            or "hs_has_tool(" in code
                        ):
                            used_skill = True
                            skill_calls += 1

                        raw_obs = env.execute(code, timeout_s=step_timeout_s)
                        obs = _truncate_obs(raw_obs)

                        if "[HYBRID_YIELD]" in raw_obs:
                            yielded_now = True
                            yield_count += 1
                            pending_yields += 1
                        elif pending_yields > 0 and (
                            env.turn_completed
                            or ("Traceback" not in raw_obs and "TimeoutError:" not in raw_obs)
                        ):
                            heuristic_continuations += 1
                            pending_yields -= 1

                    resumed_set = env.last_hs_state.get("_hs_resumed_ids") or set()
                    read_set = env.last_hs_state.get("_hs_read_ids") or set()
                    cps_dict = env.last_hs_state.get("_hs_checkpoints") or {}
                    if isinstance(cps_dict, dict):
                        cur_sk_y = sum(
                            1 for v in cps_dict.values()
                            if isinstance(v, dict) and v.get("yield_source") == "skill"
                        )
                        cur_gd_y = sum(
                            1 for v in cps_dict.values()
                            if isinstance(v, dict) and v.get("yield_source") == "guard"
                        )
                        skill_yield_count = max(skill_yield_count, cur_sk_y)
                        guard_intercept_count = max(guard_intercept_count, cur_gd_y)
                    explicit_checkpoint_resumes = max(explicit_checkpoint_resumes, len(resumed_set))
                    checkpoint_reads = max(checkpoint_reads, len(read_set))

                    trajectory.append({
                        "user_turn": turn_idx,
                        "step": step_idx,
                        "user_query": (
                            all_questions[turn_idx][0].get("content", "")
                            if (step_idx == 1 and all_questions[turn_idx])
                            else ""
                        ),
                        "unlocked_tools": [d["name"] for d in unlocked] if step_idx == 1 else [],
                        "turn_domains": list(active_turn_domains) if (step_idx == 1 and active_turn_domains) else [],
                        "newly_mounted_skills": list(newly_mounted_names) if (step_idx == 1 and newly_mounted_names) else [],
                        "assistant": resp.text,
                        "code": code,
                        "observation": obs,
                        "recorded_calls_turn_so_far": list(env.recorded_calls_by_turn[turn_idx]),
                        "prompt_tokens": resp.prompt_tokens,
                        "completion_tokens": resp.completion_tokens,
                        "cached": resp.cached,
                        "skill_call": used_skill,
                        "strict_skill_call": used_strict_skill,
                        "yielded": yielded_now,
                        "explicit_resumes_so_far": explicit_checkpoint_resumes,
                        "turn_completed": env.turn_completed,
                    })

                    messages.append({"role": "assistant", "content": resp.text})
                    rendered = obs if obs.strip() else "[Executed cleanly with no stdout]"
                    if not env.turn_completed and step_idx < max_steps:
                        messages.append({"role": "user", "content": f"REPL Output:\n{rendered}"})
                    else:
                        messages.append({"role": "user", "content": f"REPL Output (Turn {turn_idx + 1} ended):\n{rendered}"})

                    if env.turn_completed:
                        break

            if load_ground_truth_for_eval:
                gt_entry = load_bfcl_entry_by_id(entry_id, load_ground_truth=True)
                ev = evaluate_bfcl_episode(
                    test_entry=test_entry,
                    ground_truth_turns=gt_entry["ground_truth"],
                    recorded_calls_by_turn=env.recorded_calls_by_turn,
                    method_name=method_name,
                )
                success = bool(ev["success"])
                num_turns_passed = int(ev["num_turns_passed"])
                turn_pass_rate = float(ev["turn_pass_rate"])
                collateral_fail = bool(ev["collateral_fail"])
                error_type = str(ev["error_type"])
                if not success and ev["error_message"]:
                    error_msg = f"{error_msg}; {ev['error_message']}" if error_msg else str(ev["error_message"])
            else:
                success = False
                num_turns_passed = 0
                turn_pass_rate = 0.0
                collateral_fail = False

        except Exception as exc:
            success = False
            num_turns = len(test_entry.get("question") or [])
            num_turns_passed = 0
            turn_pass_rate = 0.0
            collateral_fail = False
            error_type = type(exc).__name__
            error_msg = f"{error_msg}; {type(exc).__name__}: {exc}" if error_msg else f"{type(exc).__name__}: {exc}"
        finally:
            env.close()

        post_yield_win = bool(yield_count > 0 and success)
        wall_s = round(time.perf_counter() - t_start, 4)
        return BFCLEpisodeResult(
            task_id=entry_id,
            category=category,
            scenario_id=scenario_idx,
            method=method_name,
            success=success,
            num_turns=len(test_entry["question"]),
            num_turns_passed=num_turns_passed,
            turn_pass_rate=turn_pass_rate,
            collateral_fail=collateral_fail,
            turns_used=steps_used,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            llm_calls=llm_calls,
            cached_calls=cached_calls,
            skill_calls=skill_calls,
            strict_skill_calls=strict_skill_calls,
            yield_count=yield_count,
            yield_resolved=heuristic_continuations,
            wall_s=wall_s,
            error_type=error_type,
            error=error_msg,
            explicit_checkpoint_resumes=explicit_checkpoint_resumes,
            checkpoint_reads=checkpoint_reads,
            skill_yield_count=skill_yield_count,
            guard_intercept_count=guard_intercept_count,
            heuristic_post_yield_continuations=heuristic_continuations,
            post_yield_episode_success=post_yield_win,
            run_fingerprint=run_fingerprint,
            routed_skills=list(effective_routed_skills),
            turn_skill_mounts=turn_skill_mounts,
            recorded_calls_by_turn=env.recorded_calls_by_turn,
            trajectory=trajectory,
        )


# ---------------------------------------------------------------------------
# 6. Faithful Induction for All 5 Inducible Baselines + HybridSkill
# ---------------------------------------------------------------------------

def _parse_json_payload(text: str) -> Any:
    if not text:
        return None
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.S | re.I)
    cands = [m.group(1).strip(), cleaned] if m else [cleaned]
    dec = json.JSONDecoder()
    for cand in cands:
        try:
            return json.loads(cand)
        except Exception:
            pass
        for idx, ch in enumerate(cand):
            if ch in "[{":
                try:
                    obj, _ = dec.raw_decode(cand[idx:])
                    return obj
                except Exception:
                    continue
    return None


def _extract_bfcl_trace_summary(ep: dict[str, Any], max_obs_chars: int = 340) -> dict[str, Any]:
    """Condense a `train` BFCLEpisodeResult dict into a prompt-ready digest (zero test/GT leakage)."""
    tid = str(ep.get("task_id") or "")
    entry = load_bfcl_entry_by_id(tid, load_ground_truth=False) if tid else {}
    involved_apps = [BFCL_CLASS_TO_APP[c] for c in (entry.get("involved_classes") or []) if c in BFCL_CLASS_TO_APP]
    user_queries = [
        str(turn[0].get("content") or "")
        for turn in (entry.get("question") or [])
        if turn and isinstance(turn[0], dict) and turn[0].get("content")
    ]

    traj = ep.get("trajectory") or []
    code_blocks: list[str] = []
    api_calls: list[str] = []
    errors: list[str] = []
    for st in traj:
        if not isinstance(st, dict):
            continue
        c = str(st.get("code") or "").strip()
        if c:
            code_blocks.append(c[:650])
            for app_raw, fn_raw in re.findall(r"apis\.([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)", c):
                canon = normalize_bfcl_app_name(app_raw)
                if canon:
                    api_calls.append(f"{canon}.{fn_raw}")
        obs = str(st.get("observation") or "")
        if any(tok in obs for tok in ("Traceback", "Error", "Exception", "not found", "Invalid", "NOT currently available")):
            errors.append(obs[-max_obs_chars:].strip())

    return {
        "task_id": tid,
        "category": ep.get("category") or (parse_bfcl_entry_id(tid)[0] if tid else "base"),
        "apps": involved_apps,
        "user_turns": user_queries[:5],
        "success": bool(ep.get("success", False)),
        "turn_pass_rate": float(ep.get("turn_pass_rate", 0.0)),
        "error_type": str(ep.get("error_type") or ""),
        "recorded_calls_by_turn": (ep.get("recorded_calls_by_turn") or [])[:5],
        "apis": list(dict.fromkeys(api_calls)),
        "code_blocks": code_blocks[:6],
        "errors": errors[:4],
    }


def _extract_python_skill_defs_bfcl(text: str) -> list[dict[str, Any]]:
    if not text:
        return []
    fences = re.findall(r"```(?:python)?\s*(.*?)```", text, re.S | re.I)
    sources = fences if fences else [text]
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    for src in sources:
        src = src.strip()
        if not src:
            continue
        try:
            tree = ast.parse(src)
            chunks_and_trees = [(src, tree)]
        except SyntaxError:
            chunks_and_trees = []
            for ch in re.split(r"(?=^def\s+skill_[a-zA-Z0-9_]+\s*\()", src, flags=re.M):
                ch = ch.strip()
                if ch.startswith("def skill_"):
                    try:
                        chunks_and_trees.append((ch, ast.parse(ch)))
                    except SyntaxError:
                        continue

        for chunk_src, t_node in chunks_and_trees:
            top_imps = [
                ast.get_source_segment(chunk_src, n) or ast.unparse(n)
                for n in t_node.body
                if isinstance(n, (ast.Import, ast.ImportFrom))
            ]
            for node in t_node.body:
                if not (isinstance(node, ast.FunctionDef) and node.name.startswith("skill_")):
                    continue
                if node.name in seen:
                    continue
                arg_names = [a.arg for a in node.args.args]
                if not arg_names or arg_names[0] != "apis":
                    continue
                fn_src = ast.get_source_segment(chunk_src, node) or ast.unparse(node)
                needed_imps = [
                    imp for imp in top_imps
                    if imp and any(tok in fn_src for tok in re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", imp))
                ]
                if needed_imps:
                    fn_src = "\n".join(needed_imps) + "\n\n" + fn_src
                doc = ast.get_docstring(node) or f"Reusable helper {node.name}."
                sig = f"{node.name}({ast.unparse(node.args)})"
                apps: set[str] = set()
                m_apps = re.search(r"Apps?:\s*([A-Za-z0-9_,\s]+)", doc, re.I)
                if m_apps:
                    for tok in re.findall(r"[A-Za-z0-9_]+", m_apps.group(1)):
                        c = normalize_bfcl_app_name(tok)
                        if c:
                            apps.add(c)
                for m_ref in re.findall(r"apis\.([A-Za-z0-9_]+)\.", fn_src):
                    c = normalize_bfcl_app_name(m_ref)
                    if c:
                        apps.add(c)
                if not apps:
                    apps.update(infer_bfcl_apps(doc + " " + node.name)[:2])
                seen.add(node.name)
                out.append({
                    "name": node.name,
                    "apps": sorted(apps),
                    "signature": sig,
                    "docstring": doc.strip(),
                    "code": fn_src.strip(),
                })
    return out


# --- 6.1 AWM (Wang et al., ICML 2025) ---

def induce_bfcl_awm(
    train_results: list[dict[str, Any]],
    client: LLMClient,
    max_workflows: int = 16,
) -> list[dict[str, Any]]:
    """Faithful AWM offline workflow induction from successful BFCL train trajectories."""
    summaries = [_extract_bfcl_trace_summary(r) for r in train_results]
    pos = [s for s in summaries if s["success"]]
    if not pos:
        pos = sorted(summaries, key=lambda s: (s["success"], s["turn_pass_rate"]), reverse=True)[:8]
    if not pos:
        return []

    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in pos:
        key = "+".join(s["apps"][:2]) if s["apps"] else "general"
        by_app[key].append(s)

    workflows: list[dict[str, Any]] = []
    per_group = max(2, (max_workflows + max(len(by_app), 1) - 1) // max(len(by_app), 1))
    for group_key, items in sorted(by_app.items()):
        blob = json.dumps(items[:6], ensure_ascii=False, indent=2)[:7500]
        prompt = (
            "You are implementing Agent Workflow Memory (AWM, Wang et al., ICML 2025) offline workflow induction.\n"
            f"Given successful multi-turn training trajectories for `{group_key}` (canonical apps: {list(BFCL_USER_APPS)}), "
            f"abstract concrete filenames/symbols/IDs/dates into `<placeholders>` and induce 2 to {min(per_group + 1, 4)} "
            "reusable natural-language multi-step workflows.\n\n"
            "Return ONLY a valid JSON array where each element has:\n"
            '{"name": "workflow_snake_name", "apps": ["trading_bot"], "description": "When to use this workflow", '
            '"steps": ["Step 1: ...", "Step 2: ..."], "example_apis": ["apis.trading_bot.get_stock_info"]}\n\n'
            f"Successful Training Trajectories:\n{blob}"
        )
        try:
            resp = client.chat([
                {"role": "system", "content": "Output valid JSON array only. Abstract constants into <placeholders>."},
                {"role": "user", "content": prompt},
            ], max_tokens=1200)
        except Exception:
            continue
        parsed = _parse_json_payload(resp.text)
        if isinstance(parsed, dict) and "workflows" in parsed:
            parsed = parsed["workflows"]
        if isinstance(parsed, list):
            for wf in parsed:
                if not isinstance(wf, dict):
                    continue
                steps = [str(st).strip() for st in (wf.get("steps") or []) if str(st).strip()]
                desc = str(wf.get("description") or "").strip()
                if not steps or not desc:
                    continue
                apps = [
                    normalize_bfcl_app_name(str(a))
                    for a in (wf.get("apps") or [])
                    if normalize_bfcl_app_name(str(a))
                ]
                workflows.append({
                    "name": str(wf.get("name") or f"workflow_{len(workflows) + 1}").strip(),
                    "apps": apps or [a for a in group_key.split("+") if a in BFCL_USER_APPS],
                    "description": desc,
                    "steps": steps[:8],
                    "example_apis": [str(x) for x in (wf.get("example_apis") or [])][:10],
                })
                if len(workflows) >= max_workflows:
                    break
        if len(workflows) >= max_workflows:
            break
    return workflows[:max_workflows]


# --- 6.2 WikiSkill (Tang et al., Google Research 2026) ---

def _validate_bfcl_wikiskill_card(card: dict[str, Any]) -> bool:
    name = str(card.get("name") or "").strip()
    md = str(card.get("skill_md") or "").strip()
    apps = [a for a in (card.get("apps") or []) if a in BFCL_USER_APPS]
    if not name or len(md) < 80 or not apps:
        return False
    if not any(sec in md.lower() for sec in ("procedure", "step", "pitfall", "guard", "when")):
        return False
    for app_ref, _ in re.findall(r"apis\.([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)", md):
        if app_ref != "api_docs" and not normalize_bfcl_app_name(app_ref):
            return False
    return True


def induce_bfcl_wikiskill(
    train_results: list[dict[str, Any]],
    client: LLMClient,
    max_cards: int = 14,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Faithful 3-Layer WikiSkill induction from both pass & fail BFCL train trajectories."""
    traces = [_extract_bfcl_trace_summary(r) for r in train_results]
    if not traces:
        return [], []

    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in traces:
        for a in (t["apps"] or ["gorilla_file_system"])[:2]:
            by_app[a].append(t)

    wiki_entries: list[dict[str, Any]] = []
    for app_name, app_traces in sorted(by_app.items()):
        succ = [t for t in app_traces if t["success"]][:4]
        fail = [t for t in app_traces if not t["success"]][:4]
        blob = json.dumps({"successful_traces": succ, "failed_traces": fail}, ensure_ascii=False, indent=2)[:7500]
        prompt = (
            "You are building Layer 2 (Persistent Pitfall & Strategy Wiki) of WikiSkill (Tang et al., 2026).\n"
            f"Contrast the successful AND failed multi-turn training traces for `{app_name}`.\n"
            "Extract verified API call conventions, prerequisite checks, and pitfalls that caused failures.\n"
            "Return ONLY a JSON object:\n"
            '{"app": "' + app_name + '", "api_patterns": ["..."], "pitfalls_and_fixes": ["Pitfall: ... -> Fix: ..."], '
            '"verified_invariants": ["..."]}\n\n'
            f"Layer-1 Train Traces:\n{blob}"
        )
        try:
            resp = client.chat([
                {"role": "system", "content": "Output valid JSON object only."},
                {"role": "user", "content": prompt},
            ], max_tokens=900)
            parsed = _parse_json_payload(resp.text)
        except Exception:
            parsed = None
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            parsed = parsed[0]
        if isinstance(parsed, dict):
            wiki_entries.append({
                "app": app_name,
                "num_succ_traces": len(succ),
                "num_fail_traces": len(fail),
                "api_patterns": [str(x) for x in (parsed.get("api_patterns") or [])][:8],
                "pitfalls_and_fixes": [str(x) for x in (parsed.get("pitfalls_and_fixes") or [])][:8],
                "verified_invariants": [str(x) for x in (parsed.get("verified_invariants") or [])][:8],
            })

    cards: list[dict[str, Any]] = []
    wiki_blob = json.dumps(wiki_entries, ensure_ascii=False, indent=2)[:8500]
    card_prompt = (
        "You are building Layer 3 (Procedural SKILL.md Guides) of WikiSkill (Tang et al., 2026) from the Layer-2 Wiki.\n"
        f"Synthesize up to {min(max_cards, 12)} modular, app-scoped procedural `SKILL.md` guide cards (canonical apps: {list(BFCL_USER_APPS)}).\n"
        "Each card MUST have:\n"
        '{"name": "skill_md_snake_name", "apps": ["trading_bot"], "description": "One-sentence trigger summary", '
        '"skill_md": "## When to Use\\n...\\n## Step-by-Step Procedure\\n1. ...\\n## Pitfall Guards\\n- ..."}\n\n'
        f"Layer-2 Persistent Wiki:\n{wiki_blob}"
    )
    try:
        resp_cards = client.chat([
            {"role": "system", "content": "Output a valid JSON array of SKILL.md guide card objects only."},
            {"role": "user", "content": card_prompt},
        ], max_tokens=1800)
        raw_cards = _parse_json_payload(resp_cards.text)
    except Exception:
        raw_cards = None
    if isinstance(raw_cards, dict) and "cards" in raw_cards:
        raw_cards = raw_cards["cards"]

    if isinstance(raw_cards, list):
        for rc in raw_cards:
            if not isinstance(rc, dict):
                continue
            apps_clean = [
                normalize_bfcl_app_name(str(a))
                for a in (rc.get("apps") or [])
                if normalize_bfcl_app_name(str(a))
            ]
            if not apps_clean:
                apps_clean = infer_bfcl_apps(str(rc.get("name", "")) + " " + str(rc.get("description", "")))[:2]
            cand = {
                "name": str(rc.get("name") or f"wikiskill_card_{len(cards) + 1}").strip(),
                "apps": apps_clean,
                "description": str(rc.get("description") or "").strip(),
                "skill_md": str(rc.get("skill_md") or "").strip(),
            }
            if not _validate_bfcl_wikiskill_card(cand) and cand["apps"]:
                w_match = [w for w in wiki_entries if w["app"] in cand["apps"]]
                if w_match:
                    w0 = w_match[0]
                    cand["skill_md"] = (
                        f"## When to Use\nMulti-turn operations on `{w0['app']}`.\n"
                        "## Step-by-Step Procedure\n"
                        + "\n".join(f"- {p}" for p in (w0["api_patterns"][:4] or [f"Check `apis.api_docs.show_api_descriptions('{w0['app']}')`."]))
                        + "\n## Pitfall Guards\n"
                        + "\n".join(f"- {pf}" for pf in (w0["pitfalls_and_fixes"][:4] or ["Verify required parameters before calling mutating methods."]))
                    )
            if _validate_bfcl_wikiskill_card(cand):
                cand["validated"] = True
                cards.append(cand)
                if len(cards) >= max_cards:
                    break

    covered = {a for c in cards for a in c.get("apps", [])}
    for w in wiki_entries:
        if len(cards) >= max_cards:
            break
        if w["app"] in BFCL_USER_APPS and w["app"] not in covered:
            cards.append({
                "name": f"guide_{w['app']}_operations",
                "apps": [w["app"]],
                "description": f"Verified API workflow and pitfall guards for {w['app']}.",
                "skill_md": (
                    f"## When to Use\nMulti-turn operations involving `{w['app']}`.\n"
                    "## Step-by-Step Procedure\n"
                    + "\n".join(f"- {p}" for p in (w["api_patterns"][:4] or [f"Inspect `apis.api_docs.show_api_descriptions('{w['app']}')`."]))
                    + "\n## Pitfall Guards\n"
                    + "\n".join(f"- {pf}" for pf in (w["pitfalls_and_fixes"][:4] or ["Check current state before mutating."]))
                ),
                "validated": True,
            })
    return wiki_entries, cards[:max_cards]


# --- 6.3 TroVE (Wang et al., ICML 2024) ---

def _score_bfcl_trove_utility(skill: dict[str, Any], summaries: list[dict[str, Any]]) -> float:
    code = str(skill.get("code") or "")
    skill_apis = {
        f"{normalize_bfcl_app_name(a)}.{fn}"
        for a, fn in re.findall(r"apis\.([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)", code)
        if normalize_bfcl_app_name(a)
    }
    skill_apps = set(skill.get("apps") or [])
    if not skill_apis and not skill_apps:
        return 0.0
    matches = 0
    for s in summaries:
        s_apis = set(s.get("apis") or [])
        s_apps = set(s.get("apps") or [])
        if (skill_apis and (skill_apis & s_apis)) or (skill_apps and skill_apps <= s_apps):
            matches += 1
    return float(matches) + min(len(skill_apis), 5) * 0.4


def induce_bfcl_trove(
    train_results: list[dict[str, Any]],
    client: LLMClient,
    max_skills: int = 12,
    batch_size: int = 6,
) -> list[dict[str, Any]]:
    """Faithful TroVE stream toolbox induction + periodic utility trimming."""
    summaries = [_extract_bfcl_trace_summary(r) for r in train_results]
    usable = [s for s in summaries if s["code_blocks"]]
    if not usable:
        return []

    toolbox: dict[str, dict[str, Any]] = {}
    for start in range(0, len(usable), max(batch_size, 1)):
        batch = usable[start : start + max(batch_size, 1)]
        existing_sigs = [v["signature"] for v in toolbox.values()]
        blob = json.dumps(batch, ensure_ascii=False, indent=2)[:7000]
        prompt = (
            "You are implementing TroVE (Wang et al., ICML 2024: Inducing Verifiable and Efficient Toolboxes).\n"
            f"Inspect this batch of multi-turn tasks (canonical apps on `apis`: {list(BFCL_USER_APPS)}) and induce "
            "2 to 4 general, reusable Python helper functions named `def skill_<name>(apis, ...):` that encapsulate "
            "recurring multi-step `apis.<app>.*` operations.\n"
            "Rules:\n"
            "1. First parameter MUST be `apis`.\n"
            "2. Include a clear docstring starting with `Apps: <comma-separated canonical app names>` and parameter/return behavior.\n"
            "3. Use ONLY Python stdlib and `apis.<app>.*` (no external packages, no custom runtime globals).\n"
            f"Existing toolbox functions (do not duplicate): {existing_sigs}\n\n"
            "Output your functions inside a single ```python ... ``` code block.\n\n"
            f"Training Batch:\n{blob}"
        )
        try:
            resp = client.chat([
                {"role": "system", "content": "Output valid Python `def skill_<name>(apis, ...):` functions in one ```python``` block."},
                {"role": "user", "content": prompt},
            ], max_tokens=1400)
        except Exception:
            continue
        for d in _extract_python_skill_defs_bfcl(resp.text):
            toolbox[d["name"]] = d
        if len(toolbox) > max_skills:
            ranked = sorted(
                toolbox.values(),
                key=lambda sk: (-round(_score_bfcl_trove_utility(sk, summaries), 6), sk["name"]),
            )
            toolbox = {sk["name"]: sk for sk in ranked[:max_skills]}

    final_ranked = sorted(
        toolbox.values(),
        key=lambda sk: (-round(_score_bfcl_trove_utility(sk, summaries), 6), sk["name"]),
    )[:max_skills]
    for sk in final_ranked:
        sk["utility_score"] = round(_score_bfcl_trove_utility(sk, summaries), 3)
    return final_ranked


# --- 6.4 ASI (Wang et al., CMU 2025) ---

class _BFCLHappyMockRecord(dict):
    def __missing__(self, key: str) -> Any:
        k = str(key).lower()
        if k.endswith("_list") or k in ("watchlist", "user_list", "contents", "files", "filtered_stocks", "order_history"):
            return ["AAPL"] if "stock" in k or "watch" in k else [1]
        if k in ("transaction_history", "tweets", "comments", "tickets", "inbox"):
            return [{"id": 1, "status": "Open", "symbol": "AAPL", "amount": 10.0}]
        if "status" in k or k == "authenticated":
            return True
        if k in ("price", "balance", "new_balance", "amount", "cost", "result", "fuellevel"):
            return 100.0
        if k.endswith("_id") or k in ("id", "count", "priority"):
            return 1
        return f"sample_{key}"


class _BFCLHappyMockApp:
    def __init__(self, counter: list[int], max_calls: int = 120) -> None:
        self._counter = counter
        self._max = max_calls

    def __getattr__(self, api_name: str) -> Any:
        def _call(*args: Any, **kwargs: Any) -> Any:
            self._counter[0] += 1
            if self._counter[0] > self._max:
                raise RuntimeError("Exceeded mock API call limit.")
            if api_name in ("show_app_descriptions", "show_api_descriptions"):
                return [{"name": "sample", "app": "trading_bot"}]
            if api_name == "show_api_doc":
                return {"name": "sample", "parameters": {"properties": {}, "required": []}}
            if api_name == "list_all_airports":
                return ["JFK", "LAX", "RMS", "SBK"]
            return _BFCLHappyMockRecord({
                "status": True,
                "login_status": True,
                "authentication_status": True,
                "current_working_directory": "/",
                "current_directory_content": ["documents", "report.txt"],
                "matched_files": ["./report.txt"],
                "file_content": "sample line 1\nsample line 2",
                "symbol": "AAPL",
                "stock_list": ["AAPL", "NVDA"],
                "filtered_stocks": ["AAPL"],
                "watchlist": ["AAPL"],
                "order_history": [12345],
                "order_id": 12345,
                "id": 1,
                "price": 220.0,
                "balance": 10000.0,
                "access_token": "123456",
                "nearest_airport": "JFK",
                "user_id": "USR001",
                "user_list": ["Alice", "Bob"],
                "result": 42.0,
            })
        return _call


class _BFCLHappyMockApis:
    def __init__(self) -> None:
        self.counter = [0]

    def __getattr__(self, app_name: str) -> _BFCLHappyMockApp:
        return _BFCLHappyMockApp(self.counter)


def verify_bfcl_asi_mock_execution(skill_code: str, func_name: str) -> tuple[bool, str]:
    """Faithful ASI happy-path mock execution verification inside an isolated subprocess."""
    try:
        tree = ast.parse(skill_code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    fn_node = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func_name),
        None,
    )
    if fn_node is None:
        return False, f"Function `{func_name}` not found."

    total_pos = len(fn_node.args.args)
    num_defaults = len(fn_node.args.defaults)
    num_req = total_pos - num_defaults
    extra_args: list[Any] = []
    for arg in fn_node.args.args[1:num_req]:
        an = arg.arg.lower()
        if any(k in an for k in ("count", "lines", "priority", "id", "amount")) and "ids" not in an:
            extra_args.append(1)
        elif any(k in an for k in ("numbers", "stocks", "tags", "mentions", "doors", "list")):
            extra_args.append(["AAPL"])
        elif any(k in an for k in ("price", "value", "threshold", "min_", "max_")):
            extra_args.append(10.0)
        else:
            extra_args.append("AAPL")

    mock_apis = _BFCLHappyMockApis()
    schemas = load_bfcl_func_docs()
    asi_apis_spec = _build_bfcl_sandbox_apis_spec(list(BFCL_USER_APPS))
    asi_allowed_tools: dict[str, set[str]] = {
        "": {"complete_turn"},
        "api_docs": {"show_app_descriptions", "show_api_descriptions", "show_api_doc"},
    }
    for app_name in BFCL_USER_APPS:
        asi_allowed_tools[app_name] = {
            fn for fn in (schemas.get(app_name) or {}).keys() if not fn.startswith("_")
        }
    for alias_name, target_name in (asi_apis_spec.get("aliases") or {}).items():
        if target_name in asi_allowed_tools and not alias_name.startswith("_"):
            asi_allowed_tools[alias_name] = set(asi_allowed_tools[target_name])

    def _mock_dispatch(kind: str, app: str, method: str, args: list[Any], kwargs: dict[str, Any]) -> tuple[Any, str]:
        if app.startswith("_") or (kind != "meta" and method.startswith("_")):
            raise PermissionError(f"Private attribute access '{app}.{method}' is forbidden.")
        if kind == "meta":
            if method != "__list_methods__":
                raise PermissionError(f"Unsupported meta method '{method}'.")
            if app == "api_docs":
                return (["show_app_descriptions", "show_api_descriptions", "show_api_doc"], "")
            canon = normalize_bfcl_app_name(app)
            if not canon or canon not in asi_allowed_tools:
                raise PermissionError(f"Unknown app '{app}'.")
            return (sorted(asi_allowed_tools[canon]), "")
        if app == "" and method == "complete_turn":
            return ({"status": "TURN_COMPLETED"}, "")
        if app == "api_docs":
            if method not in asi_allowed_tools["api_docs"]:
                raise PermissionError(f"Forbidden api_docs method '{method}'.")
            res = getattr(mock_apis.api_docs, method)(*args, **kwargs)
            return (dict(res) if isinstance(res, dict) else res), ""
        canon = normalize_bfcl_app_name(app)
        if not canon or canon not in asi_allowed_tools or method not in asi_allowed_tools[canon]:
            raise PermissionError(f"Unregistered BFCL tool '{app}.{method}'.")
        res = getattr(getattr(mock_apis, canon), method)(*args, **kwargs)
        return (dict(res) if isinstance(res, dict) else res), ""

    res = run_one_shot_isolated_skill(
        apis_spec=asi_apis_spec,
        tool_dispatcher=_mock_dispatch,
        prelude_code="",
        skill_code=skill_code,
        func_name=func_name,
        call_args=extra_args,
        timeout_s=8.0,
        allowed_tools=asi_allowed_tools,
    )
    if res.exc_type is not None:
        return False, f"Happy-path mock execution raised {res.exc_type}: {res.exc_msg}"
    return True, ""


def induce_bfcl_asi(
    train_results: list[dict[str, Any]],
    client: LLMClient,
    max_skills: int = 12,
) -> list[dict[str, Any]]:
    """Faithful CMU ASI (Wang et al., 2025) trajectory abstraction + happy-path verification."""
    summaries = [_extract_bfcl_trace_summary(r) for r in train_results]
    pos = [s for s in summaries if s["success"] and s["code_blocks"]]
    if len(pos) < 4:
        pos = [s for s in summaries if s["code_blocks"]][: max(8, len(pos))]
    if not pos:
        return []

    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in pos:
        key = "+".join(s["apps"][:2]) if s["apps"] else "gorilla_file_system"
        clusters[key].append(s)

    verified: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    per_cluster = max(2, (max_skills + max(len(clusters), 1) - 1) // max(len(clusters), 1))

    for cluster_key, items in sorted(clusters.items()):
        blob = json.dumps(items[:6], ensure_ascii=False, indent=2)[:7500]
        prompt = (
            "You are implementing Agent Skill Induction (ASI, Wang et al., CMU 2025).\n"
            f"Given multi-turn trajectories in cluster `{cluster_key}` (canonical apps on `apis`: {list(BFCL_USER_APPS)}), "
            f"abstract shared multi-step API subsequences into 2 to {min(per_cluster + 1, 4)} parameterized monolithic "
            "Python skill functions `def skill_<name>(apis, ...):`.\n"
            "Requirements:\n"
            "1. First argument MUST be `apis`; parameterize task-specific strings/thresholds with sensible defaults.\n"
            "2. Include a docstring starting with `Apps: <comma-separated canonical app names>` explaining arguments and return value.\n"
            "3. Use ONLY Python stdlib + `apis.<app>.*` (no external packages, no custom runtime globals).\n\n"
            "Output all functions inside one ```python ... ``` block.\n\n"
            f"Cluster Trajectories:\n{blob}"
        )
        try:
            resp = client.chat([
                {"role": "system", "content": "Output valid Python `def skill_<name>(apis, ...):` functions inside a ```python``` block."},
                {"role": "user", "content": prompt},
            ], max_tokens=1500)
        except Exception:
            continue

        for cand in _extract_python_skill_defs_bfcl(resp.text):
            if cand["name"] in seen_names:
                continue
            ok, err = verify_bfcl_asi_mock_execution(cand["code"], cand["name"])
            if not ok:
                fix_prompt = (
                    f"The induced skill `{cand['name']}` failed happy-path mock execution with:\n{err}\n\n"
                    f"Original code:\n```python\n{cand['code']}\n```\n\n"
                    "Return the corrected `def skill_...(apis, ...):` inside a ```python``` block."
                )
                try:
                    fix_resp = client.chat([
                        {"role": "system", "content": "Fix the Python skill function and output one ```python``` block."},
                        {"role": "user", "content": fix_prompt},
                    ], max_tokens=900)
                    repaired = _extract_python_skill_defs_bfcl(fix_resp.text)
                except Exception:
                    repaired = []
                if repaired:
                    cand = repaired[0]
                    ok, err = verify_bfcl_asi_mock_execution(cand["code"], cand["name"])
            if ok and cand["name"] not in seen_names:
                cand["asi_verified"] = True
                seen_names.add(cand["name"])
                verified.append(cand)
                if len(verified) >= max_skills:
                    break
        if len(verified) >= max_skills:
            break
    return verified[:max_skills]


# ---------------------------------------------------------------------------
# 7. HybridSkill BFCL Counterfactual Boundary Fuzzer & Compiler
# ---------------------------------------------------------------------------

_POPULATED_FUZZ_CONFIG: dict[str, dict[str, Any]] = {
    "GorillaFileSystem": {
        "root": {
            "workspace": {
                "type": "directory",
                "contents": {
                    "documents": {
                        "type": "directory",
                        "contents": {
                            "report_alpha.txt": {"type": "file", "content": "budget: 100\nstatus: draft\n"},
                            "report_beta.txt": {"type": "file", "content": "budget: 100\nstatus: final\n"},
                        },
                    },
                    "notes.txt": {"type": "file", "content": "hello world\n"},
                },
            }
        }
    },
    "TradingBot": {
        "authenticated": True,
        "market_status": "Open",
        "account_info": {"account_id": 12345, "balance": 10000.0, "binding_card": 1974202140965533},
        "watch_list": ["AAPL", "NVDA"],
        "order_counter": 12446,
        "orders": {
            12345: {"id": 12345, "order_type": "Buy", "symbol": "AAPL", "price": 210.0, "amount": 5, "status": "Open"},
            12446: {"id": 12446, "order_type": "Buy", "symbol": "NVDA", "price": 210.0, "amount": 5, "status": "Pending"},
        },
        "random_seed": 4242,
    },
    "TravelAPI": {
        "random_seed": 4242,
        "access_token": "654321",
        "token_type": "Bearer",
        "token_expires_in": 2,
        "token_scope": "read_write",
        "user_first_name": "Alex",
        "user_last_name": "Smith",
        "budget_limit": 5000.0,
        "credit_card_list": {
            "111122223333": {"card_number": "111122223333", "expiration_date": "12/2028", "cardholder_name": "Alex Smith", "card_verification_number": 123, "balance": 8000.0},
            "444455556666": {"card_number": "444455556666", "expiration_date": "12/2028", "cardholder_name": "Alex Smith", "card_verification_number": 456, "balance": 8000.0},
        },
        "booking_record": {
            "7654321": {"card_id": "111122223333", "travel_date": "2026-10-06", "travel_from": "RMS", "travel_to": "SBK", "travel_class": "economy", "travel_cost": 350.0, "transaction_id": "87654321"},
        },
    },
    "VehicleControlAPI": {
        "random_seed": 4242,
        "fuelLevel": 25.0,
        "batteryVoltage": 12.6,
        "engineState": "stopped",
        "doorStatus": {"driver": "locked", "passenger": "locked", "rear_left": "unlocked", "rear_right": "unlocked"},
        "acTemperature": 22.0,
        "fanSpeed": 40,
        "acMode": "auto",
        "headLightStatus": "off",
        "parkingBrakeStatus": "engaged",
        "cruiseStatus": "inactive",
        "destination": "None",
        "frontLeftTirePressure": 32.0,
        "frontRightTirePressure": 32.0,
        "rearLeftTirePressure": 30.0,
        "rearRightTirePressure": 30.0,
    },
    "TwitterAPI": {
        "username": "alex",
        "password": "pw",
        "authenticated": True,
        "tweet_counter": 2,
        "tweets": {
            "0": {"id": 0, "username": "alex", "content": "Project update alpha", "tags": ["#ai"], "mentions": []},
            "1": {"id": 1, "username": "alex", "content": "Project update beta", "tags": ["#ai"], "mentions": []},
        },
        "comments": {},
        "retweets": {},
        "following_list": ["bob", "catherine"],
    },
    "TicketAPI": {
        "current_user": "alex",
        "ticket_counter": 3,
        "ticket_queue": [
            {"id": 1, "title": "Server issue alpha", "description": "desc", "status": "Open", "priority": 3, "created_by": "alex"},
            {"id": 2, "title": "Server issue beta", "description": "desc", "status": "Open", "priority": 3, "created_by": "alex"},
        ],
    },
    "MessageAPI": {
        "random_seed": 4242,
        "current_user": "USR001",
        "user_count": 3,
        "user_map": {"Alice": "USR001", "Alex Smith": "USR002", "Alex Jones": "USR003"},
        "inbox": [{"USR002": "Report ready"}, {"USR003": "Report ready"}],
        "message_count": 2,
    },
    "MathAPI": {},
}

_EMPTY_FUZZ_CONFIG: dict[str, dict[str, Any]] = {
    "GorillaFileSystem": {"root": {"empty_root": {"type": "directory", "contents": {}}}},
    "TradingBot": {"authenticated": False, "orders": {}, "watch_list": [], "transaction_history": [], "random_seed": 1},
    "TravelAPI": {"random_seed": 1, "credit_card_list": {}, "booking_record": {}, "access_token": None},
    "VehicleControlAPI": {"random_seed": 1},
    "TwitterAPI": {"authenticated": False, "tweets": {}, "comments": {}, "retweets": {}, "following_list": []},
    "TicketAPI": {"current_user": None, "ticket_queue": [], "ticket_counter": 1},
    "MessageAPI": {"random_seed": 1, "current_user": None, "user_map": {}, "inbox": [], "message_count": 0},
    "MathAPI": {},
}


def _build_bfcl_v2_fuzz_kwarg_sets(fn_node: ast.FunctionDef) -> list[dict[str, Any]]:
    """Synthesize non-None optional argument combinations from parameter AST names/annotations/defaults."""
    pos_args = fn_node.args.args[1:]
    pos_defaults = list(fn_node.args.defaults)
    pad = len(pos_args) - len(pos_defaults)
    paired_pos = [
        (arg, pos_defaults[i - pad] if i >= pad else None)
        for i, arg in enumerate(pos_args)
    ]
    paired_kw = list(zip(fn_node.args.kwonlyargs, fn_node.args.kw_defaults))
    all_params = paired_pos + paired_kw
    if not all_params:
        return []

    full_non_none: dict[str, Any] = {}
    probe_single: dict[str, Any] = {}
    for arg_node, def_node in all_params:
        pname = arg_node.arg
        plower = pname.lower()
        ann_str = ast.unparse(arg_node.annotation).lower() if arg_node.annotation is not None else ""
        def_val = def_node.value if isinstance(def_node, ast.Constant) else None

        if "bool" in ann_str or isinstance(def_val, bool) or plower.startswith(("include_", "with_", "only_", "check_", "strict", "verbose", "enrich")):
            full_non_none[pname] = (not def_val) if isinstance(def_val, bool) else True
            probe_single[pname] = bool(def_val) if isinstance(def_val, bool) else False
        elif "int" in ann_str or any(k in plower for k in ("limit", "max_", "top_", "count", "lines", "page")):
            full_non_none[pname] = 2
            probe_single[pname] = 1
        elif "float" in ann_str or any(k in plower for k in ("min_", "price", "threshold", "amount", "budget")):
            full_non_none[pname] = 50.0
            probe_single[pname] = 10.0
        elif "dict" in ann_str or isinstance(def_node, ast.Dict):
            full_non_none[pname] = {}
        elif "list" in ann_str or "seq" in ann_str or "set" in ann_str or any(k in plower for k in ("target", "items", "names", "ids", "symbols", "cities", "users", "files", "keys")):
            full_non_none[pname] = ["AAPL", "alpha", "__nonexistent_probe_xyz__"]
            if "str" in ann_str or "target" in plower:
                probe_single[pname] = "__nonexistent_probe_xyz__"
            else:
                probe_single[pname] = ["__nonexistent_probe_xyz__"]
        else:
            full_non_none[pname] = "alpha"
            probe_single[pname] = "__nonexistent_probe_xyz__"

    out = [full_non_none]
    if probe_single and probe_single != full_non_none:
        out.append(probe_single)
    return out


def fuzz_validate_bfcl_skill(
    code: str,
    func_name: str,
    target_apps: list[str],
    *,
    v2_clean: bool = False,
) -> dict[str, Any]:
    """Counterfactual Boundary & State/RNG/CWD Invariance Verifier for BFCL HybridSkill.

    Enforces:
      1. Valid Python AST defining `def skill_<name>(apis, ...)` with all post-`apis` args defaulted + docstring.
      2. Exact BFCL schema method & keyword names (`multi_turn_func_doc/*.json`) and no unguarded `[0]`.
      3. Live execution on populated BFCL instances (plus combinatorial non-None optional kwargs when `v2_clean=True`):
         ZERO public attribute mutation, ZERO `_current_dir` drift, and ZERO `_random.getstate()` mutation!
      4. Live execution on empty BFCL instances (`{}` / `[]`): zero unhandled exceptions.
      5. Live execution when tools are held out (`miss_func` regime): zero unhandled `AttributeError` crash!
    """
    issues: list[str] = []
    schemas = load_bfcl_func_docs()

    try:
        tree = ast.parse(code or "")
    except SyntaxError as exc:
        return {"passed": False, "issues": [f"SyntaxError: {exc}"]}

    fn_node = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func_name),
        None,
    )
    if fn_node is None:
        return {"passed": False, "issues": [f"Function `{func_name}` not found at top level."]}

    arg_names = [a.arg for a in fn_node.args.args]
    if not arg_names or arg_names[0] != "apis":
        issues.append("First positional parameter MUST be `apis`.")
    if "query" in arg_names[1:]:
        if v2_clean:
            issues.append(
                "Avoid a single un-typed `query` parameter; accept `targets: list[str] | str | None = None` "
                "(plus optional typed filter/limit kwargs with defaults) and resolve each item individually."
            )
        else:
            issues.append(
                "Do NOT use a vague single-string `query` parameter; use `targets: list[str] | str | None = None` "
                "and normalize `items = [targets] if isinstance(targets, str) else list(targets or [])` so multiple "
                "entities (e.g. `['Rivermist', 'Stonebrook']` or `['SYNX', 'AAPL']`) are each resolved individually!"
            )
    if len(fn_node.args.defaults) < max(0, len(arg_names) - 1):
        issues.append("Every parameter after `apis` MUST have a safe default value (e.g. `None` or `False`).")
    if any(d is None for d in fn_node.args.kw_defaults):
        issues.append("Every keyword-only parameter MUST have a safe default value.")
    if not (ast.get_docstring(fn_node) or "").strip():
        issues.append("Function must include a clear docstring.")

    # Static AST schema & blind-[0] check
    length_guarded: set[str] = set()
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Compare):
            for cnode in ast.walk(sub):
                if (
                    isinstance(cnode, ast.Call)
                    and isinstance(cnode.func, ast.Name)
                    and cnode.func.id == "len"
                    and cnode.args
                    and isinstance(cnode.args[0], ast.Name)
                ):
                    length_guarded.add(cnode.args[0].id)

    for sub in ast.walk(fn_node):
        if (
            isinstance(sub, ast.Subscript)
            and isinstance(sub.slice, ast.Constant)
            and sub.slice.value == 0
            and isinstance(sub.value, ast.Name)
            and sub.value.id not in length_guarded
        ):
            issues.append(
                f"Unguarded `{sub.value.id}[0]` indexing: check `len({sub.value.id}) == 1` or yield on ties (`len > 1`)."
            )
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            # Check `apis.<app>.<method>(...)`
            if (
                isinstance(sub.func.value, ast.Attribute)
                and isinstance(sub.func.value.value, ast.Name)
                and sub.func.value.value.id == "apis"
            ):
                raw_app = sub.func.value.attr
                method = sub.func.attr
                if raw_app != "api_docs":
                    canon = normalize_bfcl_app_name(raw_app)
                    if not canon:
                        issues.append(f"Unknown BFCL app `apis.{raw_app}`.")
                    else:
                        app_docs = schemas.get(canon, {})
                        if method not in app_docs:
                            issues.append(
                                f"Unknown method `apis.{canon}.{method}` (valid: {sorted(app_docs.keys())})."
                            )
                        else:
                            valid_kw = set(
                                ((app_docs[method].get("parameters") or {}).get("properties") or {}).keys()
                            )
                            for kw in sub.keywords:
                                if kw.arg and kw.arg not in valid_kw:
                                    issues.append(
                                        f"Invalid kwarg `{kw.arg}` for `apis.{canon}.{method}` (valid: {sorted(valid_kw)})."
                                    )

    if issues:
        return {"passed": False, "issues": issues}

    involved_classes = [
        BFCL_APP_TO_CLASS[a] for a in target_apps if a in BFCL_APP_TO_CLASS
    ] or list(BFCL_CLASS_TO_APP.keys())

    # Keep `prelude_code` strictly to trusted base runtime; pass untrusted `code` via `skill_code`
    # so `run_one_shot_isolated_skill` enforces `_validate_candidate_ast` (dunder reflection block)!
    prelude = build_bfcl_hybrid_prelude([], v2_clean=v2_clean)
    invoke_wrapper = (
        f"{code.rstrip()}\n\n"
        f"skills.register({func_name!r}, _hs_wrap_skill_fn({func_name}))\n"
        "def __hs_fuzz_invoke__(apis, *args, **kwargs):\n"
        f"    return getattr(skills, {func_name!r})(apis, *args, **kwargs)\n"
    )
    extra_kwarg_sets = _build_bfcl_v2_fuzz_kwarg_sets(fn_node) if v2_clean else []

    # Regime 1: Populated State + CWD + RNG Invariance Check (isolated subprocess via `run_one_shot_isolated_skill`)
    pop_entry = {
        "id": "multi_turn_base_0",
        "involved_classes": involved_classes,
        "initial_config": copy.deepcopy(_POPULATED_FUZZ_CONFIG),
        "question": [[{"role": "user", "content": "inspect"}]],
    }
    pop_host = _BFCLParentStateHost(pop_entry)
    before_pub = _snapshot_public_attrs(pop_host.instances)
    before_cwd = {
        c: getattr(inst, "_current_dir", None) for c, inst in pop_host.instances.items()
    }
    before_rng = {
        c: inst._random.getstate()
        for c, inst in pop_host.instances.items()
        if hasattr(inst, "_random")
    }

    pop_allowed = pop_host.build_parent_allowed_tools()
    pop_res = run_one_shot_isolated_skill(
        apis_spec=pop_host.apis_spec,
        tool_dispatcher=pop_host.dispatch_rpc,
        prelude_code=prelude,
        skill_code=invoke_wrapper,
        func_name="__hs_fuzz_invoke__",
        timeout_s=8.0,
        allowed_tools=pop_allowed,
    )
    if pop_res.exc_type is not None:
        if "failed to mount cleanly" in (pop_res.exc_msg or ""):
            return {"passed": False, "issues": [f"Skill `{func_name}` failed to mount cleanly: {pop_res.exc_msg}"]}
        issues.append(f"Populated sandbox execution crashed ({pop_res.exc_type}): {pop_res.exc_msg}")
    else:
        fuzz_val = pop_res.return_value
        if isinstance(fuzz_val, dict):
            nested_str = json.dumps(fuzz_val, default=str)
            if '"error":' in nested_str:
                issues.append(
                    f"Populated sandbox call returned an API error dict (check exact parameter/Enum options in schema): {nested_str[:240]}"
                )
        if v2_clean:
            for kw_idx, kw_combo in enumerate(extra_kwarg_sets):
                kw_res = run_one_shot_isolated_skill(
                    apis_spec=pop_host.apis_spec,
                    tool_dispatcher=pop_host.dispatch_rpc,
                    prelude_code=prelude,
                    skill_code=invoke_wrapper,
                    func_name="__hs_fuzz_invoke__",
                    call_kwargs=kw_combo,
                    timeout_s=8.0,
                    allowed_tools=pop_allowed,
                )
                if kw_res.exc_type is not None:
                    issues.append(
                        f"Non-None optional kwarg fuzz #{kw_idx} ({kw_combo}) crashed ({kw_res.exc_type}): {kw_res.exc_msg}"
                    )
                elif isinstance(kw_res.return_value, dict):
                    kw_str = json.dumps(kw_res.return_value, default=str)
                    if "not found" in kw_str.lower() and '"error":' in kw_str:
                        issues.append(
                            f"Non-None optional kwarg fuzz #{kw_idx} chained a 'not found' sentinel into a follow-up call producing an API error dict: {kw_str[:220]}"
                        )
        elif "targets" in arg_names[1:]:
            t_res = run_one_shot_isolated_skill(
                apis_spec=pop_host.apis_spec,
                tool_dispatcher=pop_host.dispatch_rpc,
                prelude_code=prelude,
                skill_code=invoke_wrapper,
                func_name="__hs_fuzz_invoke__",
                call_kwargs={"targets": ["AAPL", "alpha"]},
                timeout_s=8.0,
                allowed_tools=pop_allowed,
            )
            if t_res.exc_type is not None:
                issues.append(f"Batch `targets=[...]` sandbox execution crashed ({t_res.exc_type}): {t_res.exc_msg}")
            else:
                t_val = t_res.return_value
                t_str = json.dumps(t_val, default=str) if isinstance(t_val, dict) else ""
                if "Stock not found" in t_str and '"error":' in t_str:
                    issues.append(
                        "Do NOT pass `'Stock not found'` into `get_stock_info`! Try `get_stock_info(symbol=t)` first when `t` is uppercase/ticker, else `get_symbol_by_name(name=t)` and only call `get_stock_info` if symbol != 'Stock not found'."
                    )
        after_pub = _snapshot_public_attrs(pop_host.instances)
        for c in involved_classes:
            if before_pub[c] != after_pub[c]:
                diff_keys = [k for k in before_pub[c] if before_pub[c].get(k) != after_pub[c].get(k)]
                issues.append(
                    f"State invariance violation: skill mutated `{c}` attributes {diff_keys}! "
                    "HybridSkill lookup functions MUST be pure non-mutating reads."
                )
            if before_cwd[c] is not None and getattr(pop_host.instances[c], "_current_dir", None) is not before_cwd[c]:
                issues.append(
                    f"Working-directory drift in `{c}`: skill changed `_current_dir` without restoring original directory!"
                )
            if c in before_rng and pop_host.instances[c]._random.getstate() != before_rng[c]:
                issues.append(
                    f"RNG invariance violation in `{c}`: skill invoked a random-advancing or mutating endpoint during read inspection."
                )

    # Regime 2: Empty State Safety (`[]` / `{}`)
    empty_entry = {
        "id": "multi_turn_base_0",
        "involved_classes": involved_classes,
        "initial_config": copy.deepcopy(_EMPTY_FUZZ_CONFIG),
        "question": [[{"role": "user", "content": "inspect"}]],
    }
    empty_host = _BFCLParentStateHost(empty_entry)
    empty_allowed = empty_host.build_parent_allowed_tools()
    emp_res = run_one_shot_isolated_skill(
        apis_spec=empty_host.apis_spec,
        tool_dispatcher=empty_host.dispatch_rpc,
        prelude_code=prelude,
        skill_code=invoke_wrapper,
        func_name="__hs_fuzz_invoke__",
        timeout_s=8.0,
        allowed_tools=empty_allowed,
    )
    if emp_res.exc_type is not None:
        issues.append(f"Empty-state sandbox execution crashed ({emp_res.exc_type}): {emp_res.exc_msg}")
    elif v2_clean and extra_kwarg_sets:
        emp_kw_res = run_one_shot_isolated_skill(
            apis_spec=empty_host.apis_spec,
            tool_dispatcher=empty_host.dispatch_rpc,
            prelude_code=prelude,
            skill_code=invoke_wrapper,
            func_name="__hs_fuzz_invoke__",
            call_kwargs=extra_kwarg_sets[0],
            timeout_s=8.0,
            allowed_tools=empty_allowed,
        )
        if emp_kw_res.exc_type is not None:
            issues.append(
                f"Empty-state non-None optional kwarg execution crashed ({emp_kw_res.exc_type}): {emp_kw_res.exc_msg}"
            )

    # Regime 3: Held-Out Tool Safety (`miss_func` counterfactual regime)
    heldout_sets: list[list[str]] = []
    first_fns = [sorted((schemas.get(a) or {}).keys())[0] for a in target_apps if (schemas.get(a) or {})]
    if first_fns:
        heldout_sets.append(first_fns)
    if v2_clean:
        last_fns = [sorted((schemas.get(a) or {}).keys())[-1] for a in target_apps if len(schemas.get(a) or {}) >= 2]
        if last_fns and last_fns != first_fns:
            heldout_sets.append(last_fns)
    for ho_fns in heldout_sets:
        mf_entry = {
            "id": "multi_turn_miss_func_0",
            "involved_classes": involved_classes,
            "initial_config": copy.deepcopy(_POPULATED_FUZZ_CONFIG),
            "missed_function": {"1": ho_fns},
            "question": [[{"role": "user", "content": "inspect"}], []],
        }
        mf_host = _BFCLParentStateHost(mf_entry)
        mf_res = run_one_shot_isolated_skill(
            apis_spec=mf_host.apis_spec,
            tool_dispatcher=mf_host.dispatch_rpc,
            prelude_code=prelude,
            skill_code=invoke_wrapper,
            func_name="__hs_fuzz_invoke__",
            call_kwargs=(extra_kwarg_sets[0] if (v2_clean and extra_kwarg_sets) else None),
            timeout_s=8.0,
            allowed_tools=mf_host.build_parent_allowed_tools(),
        )
        if mf_res.exc_type is not None:
            issues.append(
                f"Held-out tool (`miss_func`, held_out={ho_fns}) regime crashed with {mf_res.exc_type} instead of checking `hs_has_tool(apis, app, tool)`: "
                f"{mf_res.exc_msg}"
            )
            break

    return {"passed": len(issues) == 0, "issues": issues}


def _format_bfcl_schema_reference(apps: list[str], schemas: dict[str, dict[str, dict[str, Any]]]) -> str:
    lines: list[str] = []
    for app in apps:
        app_docs = schemas.get(app) or {}
        lines.append(f"## App `apis.{app}` ({len(app_docs)} tools):")
        for fn_name, doc in sorted(app_docs.items()):
            props = ((doc.get("parameters") or {}).get("properties") or {})
            req = set((doc.get("parameters") or {}).get("required") or [])
            p_strs = []
            for pn, pv in props.items():
                p_desc = str(pv.get("description") or "").strip()
                enum_m = re.search(r"\[Enum\]:\s*\[[^\]]+\]", p_desc)
                hint_tag = f"({enum_m.group(0)})" if enum_m else (f"({p_desc[:55]})" if any(k in p_desc.lower() for k in ("#", "@", "yyyy", "iata", "3-letter", "1 to 5")) else "")
                p_strs.append(f"{pn}{'' if pn in req else '?'}:{pv.get('type', 'any')}{hint_tag}")
            resp_props = list(((doc.get("response") or {}).get("properties") or {}).keys())
            desc_short = str(doc.get("description") or "").split("Tool description:")[-1].strip()[:115]
            lines.append(f"- `apis.{app}.{fn_name}({', '.join(p_strs)})` -> keys {resp_props}: {desc_short}")
    return "\n".join(lines)


def _induce_bfcl_soft_notes(
    train_results: list[dict[str, Any]],
    schemas: dict[str, dict[str, dict[str, Any]]],
    client: LLMClient,
) -> dict[str, list[str]]:
    """Induce concise Soft Judgment & Disambiguation Guardrails strictly from `train` rollouts + public schemas."""
    summaries = [_extract_bfcl_trace_summary(r) for r in train_results]
    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in summaries:
        for a in s["apps"]:
            by_app[a].append(s)

    soft_by_app: dict[str, list[str]] = {}
    for app, items in sorted(by_app.items()):
        succ = [it for it in items if it["success"]][:3]
        fail = [it for it in items if not it["success"]][:4]
        schema_txt = _format_bfcl_schema_reference([app], schemas)[:3200]
        traces_txt = json.dumps({"passes": succ, "failures": fail}, ensure_ascii=False, indent=2)[:3800]
        prompt = (
            f"Inspect the public API schemas and `train` rollout pass/failure traces for BFCL module `apis.{app}`.\n"
            f"Induce a JSON array of 3 concise, concrete API Execution & Prerequisite Guardrails (<= 145 chars each) for `{app}` "
            "grounded strictly in these schemas and observed `train` failure patterns:\n"
            "- Focus on exact parameter conventions (e.g. `#` tags / `@` mentions, 3-letter IATA codes per city, ticker vs company name, current market price when buying shares without custom limit), state prerequisites (e.g. pressing brake pedal before `startEngine`, checking `pwd`/`ls(a=True)`/`find` before `cd`/`mv`, calling `authenticate_*`/`*_login` whenever credentials are supplied), and never asking confirmation for explicit user requests.\n"
            "- Do NOT generate generic 'ask confirmation before acting' rules that block explicit user instructions!\n\n"
            f"=== Public Schema ===\n{schema_txt}\n\n"
            f"=== Train Pass/Fail Snippets ===\n{traces_txt}\n\n"
            "Output a valid JSON array of 3 strings only:"
        )
        try:
            resp = client.chat([{"role": "user", "content": prompt}], max_tokens=450)
            parsed = _parse_json_payload(resp.text)
            if isinstance(parsed, list):
                notes = [str(x).strip() for x in parsed if str(x).strip()][:3]
                if notes:
                    soft_by_app[app] = notes
        except Exception:
            continue
    return soft_by_app


def _derive_schema_grounded_bfcl_notes(
    app: str,
    app_schemas: dict[str, dict[str, Any]],
    max_notes: int = 2,
) -> list[str]:
    """Automatically derive factual, zero-speculation parameter/return notes strictly from JSON schemas."""
    if not app_schemas or max_notes <= 0:
        return []
    notes: list[str] = []

    # 1. Surface any documented Enum constraints or direct token/identifier input parameters
    enum_summaries: list[str] = []
    direct_token_tools: list[str] = []
    auth_tools: list[str] = []
    for fn_name, doc in sorted(app_schemas.items()):
        fn_low = fn_name.lower()
        if "auth" in fn_low or fn_low.endswith("_login") or fn_low == "login":
            auth_tools.append(fn_name)
        props = ((doc.get("parameters") or {}).get("properties") or {})
        for pn, pv in props.items():
            if "token" in pn.lower() and fn_name not in auth_tools:
                direct_token_tools.append(f"{fn_name}({pn})")
            p_desc = str(pv.get("description") or "")
            m_en = re.search(r"\[Enum\]:\s*(\[[^\]]+\])", p_desc)
            if m_en and len(enum_summaries) < 2:
                enum_summaries.append(f"`{fn_name}` `{pn}` values {m_en.group(1)[:65]}")

    if direct_token_tools and auth_tools:
        notes.append(
            f"In `{app}`, when a required token/id is supplied by the user, pass it directly to `{direct_token_tools[0].split('(')[0]}` without calling `{auth_tools[0]}`."
        )
    if enum_summaries and len(notes) < max_notes:
        notes.append(f"Schema enum constraints in `{app}`: {'; '.join(enum_summaries)}.")

    # 2. Surface required parameter signatures for primary action endpoints
    if len(notes) < max_notes:
        req_specs: list[str] = []
        for fn_name, doc in sorted(app_schemas.items()):
            req = list((doc.get("parameters") or {}).get("required") or [])
            if req and len(req_specs) < 3:
                req_specs.append(f"`{fn_name}({', '.join(req)})`")
        if req_specs:
            notes.append(
                f"Pass exact schema required arguments in `{app}` ({', '.join(req_specs)}); inspect `show_api_doc` before calling unfamiliar tools."
            )
    return [n[:165] for n in notes[:max_notes]]


_ALLOWED_CALL_NAMES_IN_NOTES: frozenset[str] = frozenset({
    "len", "str", "int", "float", "dict", "list", "set", "tuple", "print",
    "hs_has_tool", "hs_yield", "hs_resume", "complete_turn",
    "show_api_doc", "show_api_descriptions", "show_app_descriptions",
})


def _filter_bfcl_soft_notes_by_schema(
    notes: list[str],
    app_schemas: dict[str, dict[str, Any]],
) -> list[str]:
    """Programmatically reject soft notes that contradict tool schemas, ask confirmation, or inflate read chains."""
    valid_fns = set(app_schemas.keys())
    auth_fns = {
        fn for fn in valid_fns
        if "auth" in fn.lower() or fn.lower().endswith("_login") or fn.lower() == "login"
    }
    has_direct_token_consumer = any(
        any("token" in pk.lower() for pk in (((doc.get("parameters") or {}).get("properties") or {}).keys()))
        for fn, doc in app_schemas.items()
        if fn not in auth_fns
    )

    kept: list[str] = []
    for raw in notes:
        n = str(raw or "").strip()
        if not n:
            continue
        low = n.lower()

        # 1. Reject confirmation-seeking instructions
        if any(p in low for p in ("ask confirmation", "ask for confirmation", "confirm with the user", "ask the user before")):
            continue

        # 2. Reject unconditional auth/login mandates when endpoints accept a direct token parameter!
        if has_direct_token_consumer and auth_fns:
            mentions_auth = any(af.lower() in low for af in auth_fns) or "authenticate" in low or "login" in low
            has_conditional_escape = any(
                esc in low
                for esc in ("unless", "only when", "only if", "when not provided", "if no token", "without calling", "pass it directly")
            )
            if mentions_auth and not has_conditional_escape:
                if any(trig in low for trig in ("always", "whenever", "before", "must", "first call", "call `authenticate")):
                    continue

        # 3. Reject hallucinated function calls not in `app_schemas` or runtime helpers
        called_idents = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", n)
        if any(cid not in valid_fns and cid not in _ALLOWED_CALL_NAMES_IN_NOTES and not cid.startswith("skill_") for cid in called_idents):
            continue

        # 4. Reject over-defensive step-budget-exhausting multi-read pre-check mandates (>= 3 distinct tool calls with 'before')
        schema_fn_mentions = {fn for fn in valid_fns if re.search(rf"\b{re.escape(fn)}\b", n)}
        if len(schema_fn_mentions) >= 4 and ("before " in low or "always " in low):
            continue
        if len([c for c in set(called_idents) if c in valid_fns]) >= 3 and "before " in low:
            continue

        if n not in kept:
            kept.append(n)
    return kept


def _build_bfcl_v2_soft_note_prompt(
    app: str,
    schema_txt: str,
    traces_txt: str,
    n_pos: int,
    n_fail: int,
) -> str:
    """100% domain-agnostic contrastive soft-note synthesis prompt (`0` API/benchmark nouns in template!)."""
    return (
        f"Inspect the public JSON tool schemas and training pass/failure traces for namespace `apis.{app}` "
        f"(empirical support: {n_pos} passing and {n_fail} failing training episodes).\n"
        f"Induce a JSON array of up to 2 concise parameter-format or state-prerequisite guardrails (<= 140 chars each) for `{app}` "
        "supported by multiple training traces and strictly consistent with the JSON schemas:\n"
        "- Ground every note in exact schema parameter names, documented `[Enum]` options, and return keys.\n"
        "- Never mandate calling an authentication or pre-check endpoint unconditionally if the target endpoint accepts a direct token or identifier parameter from the user.\n"
        "- Never mandate multi-tool inspection chains before every action or ask user confirmation for explicit requests.\n\n"
        f"=== Public Tool Schemas ===\n{schema_txt}\n\n"
        f"=== Training Pass/Fail Snippets ===\n{traces_txt}\n\n"
        "Output a valid JSON array of strings only:"
    )


def _induce_bfcl_soft_notes_v2(
    train_results: list[dict[str, Any]],
    schemas: dict[str, dict[str, dict[str, Any]]],
    client: LLMClient,
    *,
    min_pos_support: int = 3,
    include_unpruned: bool = True,
) -> dict[str, dict[str, Any]]:
    """Support-thresholded (`n_pos >= 3`) & schema-validated soft-note induction for HybridSkill v2."""
    summaries = [_extract_bfcl_trace_summary(r) for r in train_results]
    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in summaries:
        for a in s["apps"]:
            by_app[a].append(s)

    out: dict[str, dict[str, Any]] = {}
    for app in sorted(BFCL_USER_APPS):
        items = by_app.get(app, [])
        succ_all = [it for it in items if it["success"]]
        fail_all = [it for it in items if not it["success"]]
        n_pos = len(succ_all)
        n_total = len(items)
        schema_fallback = _derive_schema_grounded_bfcl_notes(app, schemas.get(app) or {}, max_notes=2)

        raw_llm_notes: list[str] = []
        if n_pos >= min_pos_support or (include_unpruned and items):
            schema_txt = _format_bfcl_schema_reference([app], schemas)[:3200]
            traces_txt = json.dumps({"passes": succ_all[:3], "failures": fail_all[:4]}, ensure_ascii=False, indent=2)[:3800]
            prompt = _build_bfcl_v2_soft_note_prompt(app, schema_txt, traces_txt, n_pos, len(fail_all))
            try:
                resp = client.chat([{"role": "user", "content": prompt}], max_tokens=400)
                parsed = _parse_json_payload(resp.text)
                if isinstance(parsed, list):
                    raw_llm_notes = [str(x).strip() for x in parsed if str(x).strip()][:3]
            except Exception:
                raw_llm_notes = []

        if n_pos < min_pos_support:
            pruned_notes = list(schema_fallback)
            mode = "schema_grounded_low_support"
        else:
            filtered = _filter_bfcl_soft_notes_by_schema(raw_llm_notes, schemas.get(app) or {})
            pruned_notes = filtered[:2] if filtered else list(schema_fallback)
            mode = "contrastive_schema_validated" if filtered else "schema_grounded_after_filter"

        unpruned_notes = raw_llm_notes[:3] if raw_llm_notes else list(schema_fallback)
        out[app] = {
            "pruned": pruned_notes,
            "unpruned": unpruned_notes,
            "n_pos": n_pos,
            "n_total": n_total,
            "mode": mode,
        }
    return out


BFCL_V2_CLEAN_COMPILER_SYSTEM_PROMPT: str = (
    "You are an expert Python SDK author compiling a verified read-only HybridSkill helper "
    "(`def skill_<name>(apis, targets: list[str] | str | None = None, include_details: bool = True, limit: int | None = None):`) "
    "from public JSON tool schemas and training trajectories.\n"
    "Pre-loaded runtime globals (do NOT redefine or import them):\n"
    "- `hs_has_tool(apis, app_name: str, tool_name: str) -> bool`: True iff `tool_name` is currently available in `app_name`.\n"
    "- `hs_yield(reason: str, candidates: list, hint: str, resume_data: dict | None = None) -> dict`: suspends when multiple ambiguous candidates tie.\n\n"
    "Strict Structural & Safety Rules (enforced by automated property-based sandbox testing):\n"
    "1. First parameter MUST be `apis`; every parameter after `apis` MUST have a safe default value (do NOT use a single un-typed `query` parameter; accept `targets: list[str] | str | None = None` plus optional typed filter/limit kwargs with defaults). Normalize `item_list = [targets] if isinstance(targets, str) else [str(x).strip() for x in (targets or []) if str(x).strip()]` and resolve each target item `t` individually into a dict.\n"
    "2. Pure Non-Mutating Inspection ONLY: invoke ONLY side-effect-free read/status/lookup endpoints from the provided schemas. Never invoke state-mutating, authentication-mutating, working-directory-changing, or random-sampling endpoints so all public attributes, working directories, and RNG states remain 100% unchanged.\n"
    "3. Dynamic Tool Availability: ALWAYS guard every `apis.<app>.<tool>(...)` call with `if hs_has_tool(apis, '<app>', '<tool>'):`.\n"
    "4. Schema & Chaining Safety: pass ONLY documented parameter names and valid `[Enum]` values from the schema; never index `items[0]` without checking `len(items)`; when chaining a lookup output into a follow-up read call, verify the intermediate output is non-empty and not an error string or error dict before passing it onward.\n"
    "5. Include a clear docstring starting with `Apps: <comma-separated canonical app names>` and return a JSON-serializable `dict`. Output ONLY one ```python ... ``` block."
)

BFCL_V2_CLEAN_NO_YIELD_COMPILER_SYSTEM_PROMPT: str = (
    "You are an expert Python SDK author compiling a deterministic read-only Python helper "
    "(`def skill_<name>(apis, targets: list[str] | str | None = None, include_details: bool = True, limit: int | None = None):`) "
    "from public JSON tool schemas and training trajectories.\n"
    "Pre-loaded runtime globals (do NOT redefine or import them):\n"
    "- `hs_has_tool(apis, app_name: str, tool_name: str) -> bool`: True iff `tool_name` is currently available in `app_name`.\n\n"
    "Rules:\n"
    "1. First parameter MUST be `apis`; every parameter after `apis` MUST have a safe default value (do NOT name any parameter `query`). Normalize `item_list = [targets] if isinstance(targets, str) else [str(x).strip() for x in (targets or []) if str(x).strip()]` and resolve each item deterministically without calling `hs_yield`.\n"
    "2. Invoke ONLY side-effect-free read/status/lookup endpoints (zero state, working-directory, or RNG mutation) and guard every `apis.<app>.<tool>` call with `hs_has_tool(apis, '<app>', '<tool>')`.\n"
    "3. Never index `items[0]` without checking `len(items)`, and verify intermediate lookup outputs are valid (not error strings or error dicts) before chaining into follow-up read calls.\n"
    "4. Include a clear docstring starting with `Apps: <canonical_app_names>` and output ONLY one ```python ... ``` block."
)

BFCL_V2_CLEAN_NO_FUZZER_COMPILER_SYSTEM_PROMPT: str = (
    "You are writing a read-only Python inspection helper (`def skill_<name>(apis, targets: list[str] | str | None = None):`) "
    "grounded in the provided JSON tool schemas and training traces.\n"
    "Pre-loaded globals: `hs_has_tool(apis, app_name, tool_name)` and `hs_yield(reason, candidates, hint)`.\n"
    "Define ONE top-level function `def skill_<descriptive_name>(apis, ...):` with all optional parameters defaulted "
    "and a docstring starting with `Apps: <canonical_app_names>`. Output ONLY one ```python ... ``` block."
)


BFCL_ABLATION_FLAGS: dict[str, dict[str, bool]] = {
    "hybridskill": {"enable_fuzzer": True, "enable_yield": True, "enable_write_stage": True, "prune_notes": True},
    "hs_no_fuzzer": {"enable_fuzzer": False, "enable_yield": True, "enable_write_stage": True, "prune_notes": True},
    "hs_no_yield": {"enable_fuzzer": True, "enable_yield": False, "enable_write_stage": True, "prune_notes": True},
    "hs_no_write_stage": {"enable_fuzzer": True, "enable_yield": True, "enable_write_stage": False, "prune_notes": True},
    "hs_unpruned_soft_notes": {"enable_fuzzer": True, "enable_yield": True, "enable_write_stage": True, "prune_notes": False},
}


def compile_bfcl_hybrid_skills(
    train_results: list[dict[str, Any]],
    client: LLMClient,
    max_skills: int = 12,
    preset: str = "hybridskill",
    *,
    v2_clean: bool = False,
) -> list[dict[str, Any]]:
    """Compile verified HybridSkill pure state-inspection/lookup functions + Soft Layer notes from `train`."""
    if preset not in BFCL_ABLATION_FLAGS:
        raise ValueError(f"Unsupported BFCL HybridSkill preset `{preset}`. Expected {list(BFCL_ABLATION_FLAGS)}.")
    if not train_results or max_skills <= 0:
        return []

    flags = BFCL_ABLATION_FLAGS[preset]
    enable_fuzzer = flags["enable_fuzzer"]
    enable_yield = flags["enable_yield"]
    prune_notes = flags.get("prune_notes", True)

    schemas = load_bfcl_func_docs()
    v2_notes_meta: dict[str, dict[str, Any]] = {}
    if enable_yield:
        if v2_clean:
            v2_notes_meta = _induce_bfcl_soft_notes_v2(
                train_results,
                schemas,
                client,
                min_pos_support=3,
                include_unpruned=True,
            )
            soft_by_app = {
                a: (meta["pruned"] if prune_notes else meta["unpruned"])
                for a, meta in v2_notes_meta.items()
            }
        else:
            soft_by_app = _induce_bfcl_soft_notes(train_results, schemas, client)
    else:
        soft_by_app = {}
    summaries = [_extract_bfcl_trace_summary(r) for r in train_results]

    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cross_pairs: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for s in summaries:
        for a in s["apps"]:
            by_app[a].append(s)
        if len(s["apps"]) >= 2:
            p = tuple(sorted(s["apps"][:2]))
            cross_pairs[(p[0], p[1])].append(s)

    clusters: list[dict[str, Any]] = []
    # Cover every active BFCL app observed in train (or all 8 public apps if a minority app had few samples)
    ordered_apps = sorted(
        BFCL_USER_APPS,
        key=lambda a: (len(by_app.get(a, [])), a),
        reverse=True,
    )
    for app in ordered_apps:
        clusters.append({
            "apps": [app],
            "items": by_app.get(app, [])[:4],
            "variant": "state_snapshot",
        })
    for pair, p_items in sorted(cross_pairs.items(), key=lambda kv: len(kv[1]), reverse=True):
        clusters.append({
            "apps": list(pair),
            "items": p_items[:4],
            "variant": "cross_app_lookup",
        })

    compiled: list[dict[str, Any]] = []
    existing_names: list[str] = []

    for cluster in clusters:
        if len(compiled) >= max_skills:
            break
        apps = cluster["apps"]
        schema_ref = _format_bfcl_schema_reference(apps, schemas)
        ex_blob = json.dumps(cluster["items"], ensure_ascii=False, indent=2)[:3600]

        if v2_clean:
            if not enable_fuzzer:
                goal = (
                    f"Write a read-only Python state-inspection and batch target-resolution helper `def skill_<name>(apis, ...):` "
                    f"for `{', '.join('apis.' + a for a in apps)}` grounded strictly in the provided JSON schemas and training traces."
                )
                sys_prompt = BFCL_V2_CLEAN_NO_FUZZER_COMPILER_SYSTEM_PROMPT
            else:
                if cluster["variant"] == "cross_app_lookup" and len(apps) >= 2:
                    goal = (
                        f"Write a pure, side-effect-free cross-namespace state summary and per-item target lookup helper "
                        f"`def skill_<name>(apis, targets: list[str] | str | None = None, include_details: bool = True, limit: int | None = None):` "
                        f"combining `apis.{apps[0]}` and `apis.{apps[1]}` (checking `hs_has_tool` before every call)."
                    )
                else:
                    goal = (
                        f"Write the primary side-effect-free state-snapshot and per-item target lookup helper "
                        f"`def skill_<name>(apis, targets: list[str] | str | None = None, include_details: bool = True, limit: int | None = None):` "
                        f"for `apis.{apps[0]}` that summarizes current read-only namespace state in one call and resolves each item in `targets` individually."
                    )
                sys_prompt = (
                    BFCL_V2_CLEAN_COMPILER_SYSTEM_PROMPT
                    if enable_yield
                    else BFCL_V2_CLEAN_NO_YIELD_COMPILER_SYSTEM_PROMPT
                )
        elif not enable_fuzzer:
            # `hs_no_fuzzer`: compile helper one-shot from train rollouts + public schema without counterfactual boundary verifier/repair
            goal = (
                f"Write a reusable Python state-inspection & lookup helper `def skill_<name>(apis, ...):` "
                f"for `{', '.join('apis.' + a for a in apps)}` grounded in the schemas and training traces."
            )
            sys_prompt = (
                "You are writing a Python helper function (`def skill_<name>(apis, ...):`) for BFCL Multi-Turn.\n"
                "Pre-loaded globals available: `hs_has_tool(apis, app_name, tool_name)` and `hs_yield(reason, candidates, hint)`.\n"
                "Define ONE top-level function `def skill_<descriptive_name>(apis, ...):` with optional parameters defaulted "
                "and a clear docstring starting with `Apps: <canonical_app_names>`. Output ONLY one ```python ... ``` block."
            )
        else:
            if cluster["variant"] == "cross_app_lookup" and len(apps) >= 2:
                goal = (
                    f"Write a pure, non-mutating cross-app state & batch entity lookup helper "
                    f"`def skill_<name>(apis, targets: list[str] | str | None = None):` combining `apis.{apps[0]}` and `apis.{apps[1]}` "
                    "that summarizes current state across both apps and resolves each item in `targets` individually (checking `hs_has_tool` before every call!)."
                )
            else:
                goal = (
                    f"Write the primary pure, zero-side-effect state-snapshot & batch entity-resolution helper "
                    f"`def skill_<name>(apis, targets: list[str] | str | None = None):` for `apis.{apps[0]}` that summarizes "
                    "current working state/auth/entities in one call (e.g. `pwd` + `ls(a=True)` + `find(path='.')` for files, "
                    "login + account + watchlist + order details for trading, login + credit cards + airports + budget for travel, "
                    "all valid `displayCarStatus` options + `check_tire_pressure` for vehicle, or login + users/tweets/tickets) "
                    "and resolves EACH individual string `t` in `targets` separately (e.g. ticker/company -> stock info without passing `'Stock not found'`, "
                    "each city `t` -> `get_nearest_airport_by_city(location=t)` or `get_zipcode_based_on_city(city=t)`, each user `t` -> `get_user_id(user=t)`)."
                )

            if enable_yield:
                sys_prompt = (
                    "You are an expert Python SDK author compiling a verified HybridSkill function (`def skill_<name>(apis, targets: list[str] | str | None = None):`) for BFCL Multi-Turn.\n"
                    "Pre-loaded globals available (do NOT redefine or import them):\n"
                    "- `hs_has_tool(apis, app_name: str, tool_name: str) -> bool`: True iff `tool_name` is currently unlocked (not held out) in `app_name`.\n"
                    "- `hs_yield(reason: str, candidates: list, hint: str, resume_data: dict | None = None) -> dict`: yields `[HYBRID_YIELD]` on ambiguous multi-matches.\n\n"
                    "Strict Verifier Rules (enforced by automated sandbox testing):\n"
                    "1. Signature MUST be `def skill_<descriptive_name>(apis, targets: list[str] | str | None = None):` (do NOT name any parameter `query`!). Normalize `item_list = [targets] if isinstance(targets, str) else [str(x).strip() for x in (targets or []) if str(x).strip()]` and resolve EACH item `t` in `item_list` individually into a dict `resolved[t] = ...`!\n"
                    "2. **ZERO State / CWD / RNG Mutation (CRITICAL)**:\n"
                    "   - Call ONLY pure read/inspection endpoints! NEVER call mutating endpoints (`cd`, `mkdir`, `touch`, `echo`, `mv`, `cp`, `rm`, `rmdir`, `place_order`, `cancel_order`, `fund_account`, `withdraw_funds`, `trading_login`, `authenticate_travel`, `register_credit_card`, `book_flight`, `cancel_booking`, `purchase_insurance`, `startEngine`, `lockDoors`, `fillFuelTank`, `adjustClimateControl`, `setHeadlights`, `post_tweet`, `create_ticket`, `close_ticket`, `resolve_ticket`, `edit_ticket`, `send_message`, `delete_message`, `add_contact`, etc.).\n"
                    "   - NEVER call RNG-advancing endpoints (`get_current_speed`, `get_outside_temperature_from_google`) inside inspection helpers!\n"
                    "3. **Held-Out Tool Guard (`hs_has_tool`)**: ALWAYS check `if hs_has_tool(apis, '<app>', '<tool>'):` before calling `apis.<app>.<tool>(...)` so held-out tools on `miss_func` turns never raise `AttributeError`!\n"
                    "4. **Safe Resolution Rules**:\n"
                    "   - Never use unguarded `items[0]`!\n"
                    "   - For `trading_bot`: for each `t` in `item_list`, first try `get_stock_info(symbol=t.upper())`; if that returns an `'error'`, try `get_available_stocks(sector=t.strip().title())` (if `t` looks like a sector such as `'Technology'`, `'Healthcare'`, `'Automobile'`) or `get_symbol_by_name(name=t)` and ONLY call `get_stock_info` if the returned symbol is valid and `!= 'Stock not found'`!\n"
                    "   - For `travel_booking` / `vehicle_control`: resolve each city `t` in `item_list` individually (never join multiple cities into one string!).\n"
                    "5. Keep the function clean and compact (25-50 lines) with a clear docstring starting with `Apps: <canonical_app_names>`. Output ONLY one ```python ... ``` block."
                )
            else:
                sys_prompt = (
                    "You are an expert Python SDK author compiling a deterministic Python lookup function (`def skill_<name>(apis, targets: list[str] | str | None = None):`) for BFCL Multi-Turn.\n"
                    "Pre-loaded globals available (do NOT redefine or import them):\n"
                    "- `hs_has_tool(apis, app_name: str, tool_name: str) -> bool`: True iff `tool_name` is currently unlocked in `app_name`.\n\n"
                    "Rules:\n"
                    "1. Signature MUST be `def skill_<descriptive_name>(apis, targets: list[str] | str | None = None):` (do NOT name any parameter `query`!). Normalize `item_list = [targets] if isinstance(targets, str) else [str(x).strip() for x in (targets or []) if str(x).strip()]` and resolve each item `t` deterministically in Python without calling `hs_yield`.\n"
                    "2. Call ONLY pure read/inspection endpoints (zero state, CWD, or RNG mutation), and guard every `apis.<app>.<tool>` call with `hs_has_tool(apis, '<app>', '<tool>')`.\n"
                    "3. Handle empty lists safely without unguarded `items[0]`, and in `trading_bot` check `symbol != 'Stock not found'` before calling `get_stock_info`.\n"
                    "4. Keep the function clean and compact (25-50 lines) with a clear docstring starting with `Apps: <canonical_app_names>`. Output ONLY one ```python ... ``` block."
                )

        user_prompt = (
            f"Target App(s): {apps}\n"
            f"Goal: {goal}\n"
            f"Existing skill names (do not duplicate): {existing_names}\n\n"
            f"=== Public API Schemas ===\n{schema_ref}\n\n"
            f"=== Sample Train Rollout Context ===\n{ex_blob}\n\n"
            "Write the single `def skill_<name>(apis, ...):` function inside ```python ... ``` now."
        )
        messages = [{"role": "user", "content": sys_prompt + "\n\n" + user_prompt}]

        try:
            resp = client.chat(messages, max_tokens=1100)
        except Exception:
            continue

        cand_defs = _extract_python_skill_defs_bfcl(resp.text)
        cand = cand_defs[0] if cand_defs else None

        if not enable_fuzzer:
            if cand is not None and cand["name"] not in existing_names:
                existing_names.append(cand["name"])
                notes = [
                    n
                    for a in apps
                    for n in soft_by_app.get(a, [])
                ]
                dedup_notes = list(dict.fromkeys(notes))[:5]
                rec_nf: dict[str, Any] = {
                    "name": cand["name"],
                    "apps": list(apps),
                    "signature": cand["signature"],
                    "docstring": cand["docstring"],
                    "code": cand["code"],
                    "soft_notes": dedup_notes,
                    "fuzzer_passed": False,
                }
                if v2_clean and v2_notes_meta:
                    unp = [n for a in apps for n in (v2_notes_meta.get(a, {}).get("unpruned") or [])]
                    rec_nf["unpruned_soft_notes"] = list(dict.fromkeys(unp))[:5]
                compiled.append(rec_nf)
            continue

        fuzzer_passed = False
        last_issues: list[str] = []
        max_rounds = 4 if (v2_clean and len(apps) == 1) else 3

        for repair_round in range(max_rounds):
            if cand is None:
                last_issues = ["Output did not contain a valid `def skill_<name>(apis, ...):` function."]
            elif cand["name"] in existing_names:
                last_issues = [f"Duplicate function name `{cand['name']}`; choose a unique name."]
            else:
                vres = fuzz_validate_bfcl_skill(cand["code"], cand["name"], apps, v2_clean=v2_clean)
                if vres["passed"]:
                    fuzzer_passed = True
                    last_issues = []
                    break
                last_issues = vres["issues"]

            if repair_round == max_rounds - 1:
                break

            messages.append({"role": "assistant", "content": resp.text})
            messages.append({
                "role": "user",
                "content": (
                    "Sandbox Counterfactual Verifier reported the following issues:\n"
                    + "\n".join(f"- {iss}" for iss in last_issues)
                    + "\n\nFix ALL listed issues (pure non-mutating reads only, guard every `apis.<app>.<tool>` call with "
                    "`hs_has_tool(apis, '<app>', '<tool>')`, all post-`apis` args defaulted, no unguarded `[0]`, "
                    "verify intermediate lookup results are not error messages/dicts before chaining, and zero state/directory/RNG changes) "
                    "and output ONLY the corrected ```python ... ``` block."
                ),
            })
            try:
                resp = client.chat(messages, max_tokens=1100)
            except Exception:
                break
            cand_defs = _extract_python_skill_defs_bfcl(resp.text)
            cand = cand_defs[0] if cand_defs else None

        if cand is not None and fuzzer_passed:
            existing_names.append(cand["name"])
            notes = []
            for a in apps:
                for n in soft_by_app.get(a, []):
                    if n not in notes:
                        notes.append(n)
            rec_ok: dict[str, Any] = {
                "name": cand["name"],
                "apps": list(apps),
                "signature": cand["signature"],
                "docstring": cand["docstring"],
                "code": cand["code"],
                "soft_notes": notes[:5],
                "fuzzer_passed": True,
            }
            if v2_clean and v2_notes_meta:
                unp_ok = [n for a in apps for n in (v2_notes_meta.get(a, {}).get("unpruned") or [])]
                rec_ok["unpruned_soft_notes"] = list(dict.fromkeys(unp_ok))[:5]
                rec_ok["soft_note_support"] = {
                    a: {
                        "n_pos": v2_notes_meta.get(a, {}).get("n_pos", 0),
                        "n_total": v2_notes_meta.get(a, {}).get("n_total", 0),
                        "mode": v2_notes_meta.get(a, {}).get("mode", ""),
                    }
                    for a in apps
                }
            compiled.append(rec_ok)

    return compiled


def audit_bfcl_same_prompt_round0(
    train_results: list[dict[str, Any]],
    client: LLMClient,
    full_skills: list[dict[str, Any]],
    max_skills: int = 12,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Same-Prompt Round-0 Verifier Audit (Codex Audit P0-3).

    Runs the EXACT same synthesis prompt as `Full HybridSkill` across the training clusters
    with `repair_rounds=0` (holding the initial candidate prompt progression aligned with
    `Full HybridSkill` so Round-0 candidates hit existing `http_cache` 1-to-1), records how
    many Round-0 candidates fail AST/3-regime checks vs. passed on Round 0, and returns
    `(round0_skills[:max_skills], audit_report)`.
    """
    schemas = load_bfcl_func_docs()
    soft_by_app = _induce_bfcl_soft_notes(train_results, schemas, client)
    summaries = [_extract_bfcl_trace_summary(r) for r in train_results]

    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cross_pairs: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for s in summaries:
        for a in s["apps"]:
            by_app[a].append(s)
        if len(s["apps"]) >= 2:
            p = tuple(sorted(s["apps"][:2]))
            cross_pairs[(p[0], p[1])].append(s)

    clusters: list[dict[str, Any]] = []
    ordered_apps = sorted(
        BFCL_USER_APPS,
        key=lambda a: (len(by_app.get(a, [])), a),
        reverse=True,
    )
    for app in ordered_apps:
        clusters.append({
            "apps": [app],
            "items": by_app.get(app, [])[:4],
            "variant": "state_snapshot",
        })
    for pair, p_items in sorted(cross_pairs.items(), key=lambda kv: len(kv[1]), reverse=True):
        clusters.append({
            "apps": list(pair),
            "items": p_items[:4],
            "variant": "cross_app_lookup",
        })

    full_by_apps = {tuple(s.get("apps") or []): s for s in full_skills}
    existing_full_prog: list[str] = []
    round0_skills: list[dict[str, Any]] = []
    seen_round0_names: set[str] = set()
    cluster_records: list[dict[str, Any]] = []

    # Inspect all clusters walked by Full HybridSkill (13 clusters: Cluster 0 rejected + 12 accepted)
    target_cluster_count = max(max_skills + 1, len(full_skills))
    for idx, cluster in enumerate(clusters[:target_cluster_count]):
        apps = cluster["apps"]
        schema_ref = _format_bfcl_schema_reference(apps, schemas)
        ex_blob = json.dumps(cluster["items"], ensure_ascii=False, indent=2)[:3600]

        if cluster["variant"] == "cross_app_lookup" and len(apps) >= 2:
            goal = (
                f"Write a pure, non-mutating cross-app state & batch entity lookup helper "
                f"`def skill_<name>(apis, targets: list[str] | str | None = None):` combining `apis.{apps[0]}` and `apis.{apps[1]}` "
                "that summarizes current state across both apps and resolves each item in `targets` individually (checking `hs_has_tool` before every call!)."
            )
        else:
            goal = (
                f"Write the primary pure, zero-side-effect state-snapshot & batch entity-resolution helper "
                f"`def skill_<name>(apis, targets: list[str] | str | None = None):` for `apis.{apps[0]}` that summarizes "
                "current working state/auth/entities in one call (e.g. `pwd` + `ls(a=True)` + `find(path='.')` for files, "
                "login + account + watchlist + order details for trading, login + credit cards + airports + budget for travel, "
                "all valid `displayCarStatus` options + `check_tire_pressure` for vehicle, or login + users/tweets/tickets) "
                "and resolves EACH individual string `t` in `targets` separately (e.g. ticker/company -> stock info without passing `'Stock not found'`, "
                "each city `t` -> `get_nearest_airport_by_city(location=t)` or `get_zipcode_based_on_city(city=t)`, each user `t` -> `get_user_id(user=t)`)."
            )

        sys_prompt = (
            "You are an expert Python SDK author compiling a verified HybridSkill function (`def skill_<name>(apis, targets: list[str] | str | None = None):`) for BFCL Multi-Turn.\n"
            "Pre-loaded globals available (do NOT redefine or import them):\n"
            "- `hs_has_tool(apis, app_name: str, tool_name: str) -> bool`: True iff `tool_name` is currently unlocked (not held out) in `app_name`.\n"
            "- `hs_yield(reason: str, candidates: list, hint: str, resume_data: dict | None = None) -> dict`: yields `[HYBRID_YIELD]` on ambiguous multi-matches.\n\n"
            "Strict Verifier Rules (enforced by automated sandbox testing):\n"
            "1. Signature MUST be `def skill_<descriptive_name>(apis, targets: list[str] | str | None = None):` (do NOT name any parameter `query`!). Normalize `item_list = [targets] if isinstance(targets, str) else [str(x).strip() for x in (targets or []) if str(x).strip()]` and resolve EACH item `t` in `item_list` individually into a dict `resolved[t] = ...`!\n"
            "2. **ZERO State / CWD / RNG Mutation (CRITICAL)**:\n"
            "   - Call ONLY pure read/inspection endpoints! NEVER call mutating endpoints (`cd`, `mkdir`, `touch`, `echo`, `mv`, `cp`, `rm`, `rmdir`, `place_order`, `cancel_order`, `fund_account`, `withdraw_funds`, `trading_login`, `authenticate_travel`, `register_credit_card`, `book_flight`, `cancel_booking`, `purchase_insurance`, `startEngine`, `lockDoors`, `fillFuelTank`, `adjustClimateControl`, `setHeadlights`, `post_tweet`, `create_ticket`, `close_ticket`, `resolve_ticket`, `edit_ticket`, `send_message`, `delete_message`, `add_contact`, etc.).\n"
            "   - NEVER call RNG-advancing endpoints (`get_current_speed`, `get_outside_temperature_from_google`) inside inspection helpers!\n"
            "3. **Held-Out Tool Guard (`hs_has_tool`)**: ALWAYS check `if hs_has_tool(apis, '<app>', '<tool>'):` before calling `apis.<app>.<tool>(...)` so held-out tools on `miss_func` turns never raise `AttributeError`!\n"
            "4. **Safe Resolution Rules**:\n"
            "   - Never use unguarded `items[0]`!\n"
            "   - For `trading_bot`: for each `t` in `item_list`, first try `get_stock_info(symbol=t.upper())`; if that returns an `'error'`, try `get_available_stocks(sector=t.strip().title())` (if `t` looks like a sector such as `'Technology'`, `'Healthcare'`, `'Automobile'`) or `get_symbol_by_name(name=t)` and ONLY call `get_stock_info` if the returned symbol is valid and `!= 'Stock not found'`!\n"
            "   - For `travel_booking` / `vehicle_control`: resolve each city `t` in `item_list` individually (never join multiple cities into one string!).\n"
            "5. Keep the function clean and compact (25-50 lines) with a clear docstring starting with `Apps: <canonical_app_names>`. Output ONLY one ```python ... ``` block."
        )
        user_prompt = (
            f"Target App(s): {apps}\n"
            f"Goal: {goal}\n"
            f"Existing skill names (do not duplicate): {existing_full_prog}\n\n"
            f"=== Public API Schemas ===\n{schema_ref}\n\n"
            f"=== Sample Train Rollout Context ===\n{ex_blob}\n\n"
            "Write the single `def skill_<name>(apis, ...):` function inside ```python ... ``` now."
        )
        resp = client.chat([{"role": "user", "content": sys_prompt + "\n\n" + user_prompt}], max_tokens=1100)
        cand_defs = _extract_python_skill_defs_bfcl(resp.text)
        cand = cand_defs[0] if cand_defs else None

        if cand is not None:
            vres = fuzz_validate_bfcl_skill(cand["code"], cand["name"], apps)
        else:
            vres = {"passed": False, "issues": ["Output did not contain a valid `def skill_<name>(apis, ...):` function."]}

        f_sk = full_by_apps.get(tuple(apps))
        code_same = bool(f_sk is not None and cand is not None and f_sk["code"].strip() == cand["code"].strip())
        cluster_records.append({
            "cluster_idx": idx,
            "apps": list(apps),
            "variant": cluster["variant"],
            "cached": bool(resp.cached),
            "round0_func_name": cand["name"] if cand else None,
            "round0_fuzzer_passed": bool(vres["passed"]),
            "round0_issues": list(vres["issues"]),
            "accepted_in_full_hybridskill": f_sk is not None,
            "code_identical_to_full": code_same,
        })

        if len(round0_skills) < max_skills and cand is not None and cand["name"] not in seen_round0_names:
            seen_round0_names.add(cand["name"])
            notes: list[str] = []
            for a in apps:
                for n in soft_by_app.get(a, []):
                    if n not in notes:
                        notes.append(n)
            round0_skills.append({
                "name": cand["name"],
                "apps": list(apps),
                "signature": cand["signature"],
                "docstring": cand["docstring"],
                "code": cand["code"],
                "soft_notes": notes[:5],
                "fuzzer_passed": bool(vres["passed"]),
                "round0_issues": list(vres["issues"]),
            })

        if f_sk is not None:
            existing_full_prog.append(str(f_sk["name"]))

    first_12 = cluster_records[:max_skills]
    r0_names = [s["name"] for s in round0_skills]
    full_names = [str(s["name"]) for s in full_skills]
    differs_from_full = (
        r0_names != full_names
        or any(
            r["code"].strip() != f["code"].strip()
            for r, f in zip(round0_skills, full_skills)
        )
    )
    audit_report = {
        "benchmark": "BFCL_v4_multi_turn",
        "max_skills": max_skills,
        "num_clusters_inspected": len(cluster_records),
        "first_12_clusters_round0_passed": sum(1 for c in first_12 if c["round0_fuzzer_passed"]),
        "first_12_clusters_round0_failed": sum(1 for c in first_12 if not c["round0_fuzzer_passed"]),
        "all_inspected_round0_passed": sum(1 for c in cluster_records if c["round0_fuzzer_passed"]),
        "all_inspected_round0_failed": sum(1 for c in cluster_records if not c["round0_fuzzer_passed"]),
        "all_round0_calls_hit_http_cache": all(c["cached"] for c in cluster_records),
        "differs_from_full_hybridskill": differs_from_full,
        "round0_skill_names": r0_names,
        "full_skill_names": full_names,
        "clusters": cluster_records,
    }
    return round0_skills, audit_report


# ---------------------------------------------------------------------------
# 8. Artifact Loading & Per-Method Runtime Config Builder
# ---------------------------------------------------------------------------

BFCL_ARTIFACT_FILENAMES: dict[str, str] = {
    "awm": "awm_workflows.json",
    "wikiskill": "wikiskill_cards.json",
    "trove": "trove_skills.json",
    "asi": "asi_skills.json",
    "awm_routed": "awm_workflows.json",
    "wikiskill_routed": "wikiskill_cards.json",
    "trove_routed": "trove_skills.json",
    "asi_routed": "asi_skills.json",
    "hybridskill": "hybridskill_skills.json",
    "hs_no_fuzzer": "hs_no_fuzzer_skills.json",
    "hs_no_yield": "hs_no_yield_skills.json",
    "hs_no_write_stage": "hs_no_write_stage_skills.json",
    "hs_unrouted_all": "hybridskill_skills.json",
    "hs_pure_noguard": "hybridskill_skills.json",
    "hs_soft_only": "hybridskill_skills.json",
    "hs_hard_only_nosoft": "hybridskill_skills.json",
    "hs_unrouted_fixed_notes": "hybridskill_skills.json",
    "hs_unverified_same_prompt": "hs_same_prompt_round0.json",
    "hs_static_turn0_router": "hybridskill_skills.json",
    "hs_unpruned_soft_notes": "hs_unpruned_soft_notes_skills.json",
}


def load_bfcl_method_artifacts(
    method_name: str,
    artifacts_dir: str | Path = ROOT_DIR / "artifacts_bfcl",
) -> list[dict[str, Any]]:
    if method_name in ("codeact", "raw_plus_guard", "hs_primitives_only"):
        return []
    if method_name not in BFCL_ARTIFACT_FILENAMES:
        raise ValueError(f"Unknown BFCL method `{method_name}`. Expected {ALL_BFCL_METHODS}.")
    art_p = Path(artifacts_dir)
    fpath = art_p / BFCL_ARTIFACT_FILENAMES[method_name]
    if not fpath.exists() and method_name == "hs_unpruned_soft_notes":
        fallback_p = art_p / "hybridskill_skills.json"
        if fallback_p.exists():
            fpath = fallback_p
    if not fpath.exists():
        raise FileNotFoundError(
            f"Missing induced BFCL artifact `{fpath}` for `{method_name}`. Run `scripts/run_bfcl.py --mode induce` first!"
        )
    data = json.loads(fpath.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in `{fpath}`.")
    return data


def _format_soft_notes_only(skills: list[dict[str, Any]], max_soft_notes: int = 6) -> str:
    soft_notes: list[str] = []
    for sk in skills:
        for n in sk.get("soft_notes") or []:
            ns = str(n).strip()
            if ns and ns not in soft_notes:
                soft_notes.append(ns)
    if not soft_notes:
        return ""
    lines = ["### App Judgment & Multi-Turn Readiness Guardrails (Soft Layer):"]
    for ns in soft_notes[:max_soft_notes]:
        lines.append(f"- {ns}")
    return "\n".join(lines)


def _format_skill_catalog(
    skills: list[dict[str, Any]],
    heading: str,
    include_soft_notes: bool = False,
    max_soft_notes: int = 6,
) -> str:
    if not skills:
        return ""
    lines = [f"### {heading}:"]
    soft_notes: list[str] = []
    for sk in skills:
        sig = str(sk.get("signature") or f"{sk.get('name', 'skill')}(apis, ...)").strip()
        sig = re.sub(r"^def\s+", "", sig).rstrip(":")
        call_sig = sig if sig.startswith("skills.") else f"skills.{sig}"
        doc = " ".join(ln.strip() for ln in str(sk.get("docstring") or "").splitlines() if ln.strip())[:420]
        apps = ", ".join(sk.get("apps") or [])
        tag = f" [apps: {apps}]" if apps else ""
        lines.append(f"- `{call_sig}`{tag}: {doc}")
        if include_soft_notes:
            for n in sk.get("soft_notes") or []:
                ns = str(n).strip()
                if ns and ns not in soft_notes:
                    soft_notes.append(ns)
    if include_soft_notes and soft_notes:
        lines.append("")
        lines.append("### App Judgment & Multi-Turn Readiness Guardrails (Soft Layer):")
        for ns in soft_notes[:max_soft_notes]:
            lines.append(f"- {ns}")
    return "\n".join(lines)


_PROMPT_MODE_MAP: dict[str, str] = {
    "base": "",
    "guard_only": BFCL_COMPLETION_GUARD_ONLY_ADDENDUM,
    "guard_only_v2_clean": BFCL_COMPLETION_GUARD_ONLY_V2_CLEAN_ADDENDUM,
    "monolithic": BFCL_MONOLITHIC_SKILL_ADDENDUM,
    "full": BFCL_HYBRIDSKILL_PROMPT_ADDENDUM,
    "pure_noguard": BFCL_HYBRIDSKILL_PURE_NOGUARD_ADDENDUM,
    "no_write_stage": BFCL_HYBRIDSKILL_NO_WRITE_STAGE_ADDENDUM,
    "no_yield": BFCL_HYBRIDSKILL_NO_YIELD_ADDENDUM,
    "v2_clean": BFCL_HYBRIDSKILL_V2_CLEAN_ADDENDUM,
    "v2_clean_noguard": BFCL_HYBRIDSKILL_V2_CLEAN_NOGUARD_ADDENDUM,
    "v2_primitives_only": BFCL_PRIMITIVES_ONLY_V2_CLEAN_ADDENDUM,
}


def _resolve_prompt_from_mode(prompt_mode: str) -> str:
    if prompt_mode not in _PROMPT_MODE_MAP:
        raise ValueError(
            f"Unsupported `override_prompt_mode` `{prompt_mode}`. Valid: {sorted(_PROMPT_MODE_MAP.keys())}"
        )
    return BASE_BFCL_SYSTEM_PROMPT + _PROMPT_MODE_MAP[prompt_mode]


def _validate_bfcl_override_allowance(
    method_name: str,
    *,
    override_guard: bool | None,
    override_write_stage: bool | None,
    override_prompt_mode: str | None,
) -> None:
    if method_name in EXTERNAL_BFCL_BASELINES and (
        override_guard is not None
        or override_write_stage is not None
        or override_prompt_mode is not None
    ):
        raise ValueError(
            f"External baseline `{method_name}` cannot be altered with `override_guard`, "
            f"`override_write_stage`, or `override_prompt_mode` (strict baseline fidelity; "
            f"use `raw_plus_guard` or a HybridSkill control variant instead)."
        )


def _compute_bfcl_invariant_template_spec(
    method_name: str,
    *,
    override_guard: bool | None = None,
    override_write_stage: bool | None = None,
    override_prompt_mode: str | None = None,
    v2_clean: bool = False,
) -> dict[str, Any]:
    """Compute task-invariant `(system_prompt, base_prelude_template, method_flags)` for a method."""
    if method_name not in ALL_BFCL_METHODS:
        raise ValueError(f"Unknown method `{method_name}`. Expected {ALL_BFCL_METHODS}.")
    _validate_bfcl_override_allowance(
        method_name,
        override_guard=override_guard,
        override_write_stage=override_write_stage,
        override_prompt_mode=override_prompt_mode,
    )

    if method_name in ("codeact", "awm", "wikiskill", "awm_routed", "wikiskill_routed"):
        sys_prompt = _resolve_prompt_from_mode("base")
        flags: dict[str, Any] = {
            "method_name": method_name,
            "prompt_mode": "base",
            "enable_completion_guard": False,
            "enable_write_stage": False,
            "enable_yield": False,
            "include_soft_notes": False,
            "max_soft_notes": 0,
            "unrouted_all": False,
            "mount_hard_skills": False,
        }
        if method_name in ("awm_routed", "wikiskill_routed"):
            flags["domain_routed_k"] = 3
            flags["v2_clean"] = bool(v2_clean)
        return {
            "system_prompt": sys_prompt,
            "base_prelude_template": "",
            "method_flags": flags,
        }

    if method_name == "raw_plus_guard":
        if override_write_stage is not None and bool(override_write_stage):
            raise ValueError("`raw_plus_guard` does not mount HybridSkill `hs_stage_write`; `override_write_stage=True` is unsupported.")
        eff_guard = True if override_guard is None else bool(override_guard)
        default_g_mode = ("guard_only_v2_clean" if v2_clean else "guard_only") if eff_guard else "base"
        p_mode = override_prompt_mode or default_g_mode
        guard_prelude_src = BFCL_GUARD_ONLY_V2_CLEAN_PRELUDE_CODE if v2_clean else BFCL_COMPLETION_GUARD_ONLY_PRELUDE_CODE
        base_prelude = (guard_prelude_src + "\n") if eff_guard else ""
        flags_rg: dict[str, Any] = {
            "method_name": method_name,
            "prompt_mode": p_mode,
            "enable_completion_guard": eff_guard,
            "enable_write_stage": False,
            "enable_yield": eff_guard,
            "include_soft_notes": False,
            "max_soft_notes": 0,
            "unrouted_all": False,
            "mount_hard_skills": False,
        }
        if v2_clean:
            flags_rg["v2_clean"] = True
        return {
            "system_prompt": _resolve_prompt_from_mode(p_mode),
            "base_prelude_template": base_prelude,
            "method_flags": flags_rg,
        }

    if method_name == "hs_primitives_only":
        eff_guard = False if override_guard is None else bool(override_guard)
        p_mode = override_prompt_mode or "v2_primitives_only"
        base_prelude = build_bfcl_hybrid_prelude(
            [],
            enable_yield=True,
            enable_write_stage=False,
            enable_completion_guard=eff_guard,
            v2_clean=True,
        )
        return {
            "system_prompt": _resolve_prompt_from_mode(p_mode),
            "base_prelude_template": base_prelude,
            "method_flags": {
                "method_name": method_name,
                "prompt_mode": p_mode,
                "enable_completion_guard": eff_guard,
                "enable_write_stage": False,
                "enable_yield": True,
                "include_soft_notes": False,
                "max_soft_notes": 0,
                "unrouted_all": False,
                "mount_hard_skills": False,
                "v2_clean": True,
            },
        }

    if method_name in ("trove", "asi", "trove_routed", "asi_routed"):
        sys_prompt = _resolve_prompt_from_mode("monolithic")
        base_prelude = build_bfcl_monolithic_prelude([])
        flags_mono: dict[str, Any] = {
            "method_name": method_name,
            "prompt_mode": "monolithic",
            "enable_completion_guard": False,
            "enable_write_stage": False,
            "enable_yield": False,
            "include_soft_notes": False,
            "max_soft_notes": 0,
            "unrouted_all": False,
            "mount_hard_skills": True,
        }
        if method_name in ("trove_routed", "asi_routed"):
            flags_mono["domain_routed_k"] = 3
            flags_mono["v2_clean"] = bool(v2_clean)
        return {
            "system_prompt": sys_prompt,
            "base_prelude_template": base_prelude,
            "method_flags": flags_mono,
        }

    eff_v2 = bool(v2_clean) or method_name in ("hs_static_turn0_router", "hs_unpruned_soft_notes")
    is_unrouted = method_name in ("hs_unrouted_all", "hs_unrouted_fixed_notes")
    default_yield = method_name != "hs_no_yield"
    default_write_stage = False if eff_v2 else (method_name != "hs_no_write_stage")
    default_guard = method_name not in ("hs_pure_noguard", "hs_no_write_stage", "hs_no_yield")

    enable_yield = default_yield
    enable_write_stage = default_write_stage if override_write_stage is None else bool(override_write_stage)
    enable_completion_guard = default_guard if override_guard is None else bool(override_guard)

    if override_prompt_mode is not None:
        p_mode = override_prompt_mode
    elif eff_v2:
        if method_name == "hs_no_yield":
            p_mode = "no_yield"
        elif not enable_completion_guard:
            p_mode = "v2_clean_noguard"
        else:
            p_mode = "v2_clean"
    elif method_name == "hs_no_yield":
        p_mode = "no_yield"
    elif method_name == "hs_no_write_stage":
        p_mode = "no_write_stage"
    elif method_name == "hs_pure_noguard":
        p_mode = "pure_noguard"
    else:
        p_mode = "full"

    sys_prompt = _resolve_prompt_from_mode(p_mode)
    base_prelude = build_bfcl_hybrid_prelude(
        [],
        enable_yield=enable_yield,
        enable_write_stage=enable_write_stage,
        enable_completion_guard=enable_completion_guard,
        v2_clean=eff_v2,
    )

    turn_adaptive = bool(
        eff_v2
        and not is_unrouted
        and method_name != "hs_static_turn0_router"
    )
    soft_note_key = "unpruned_soft_notes" if method_name == "hs_unpruned_soft_notes" else "soft_notes"

    if method_name == "hs_soft_only":
        flags_so: dict[str, Any] = {
            "method_name": method_name,
            "prompt_mode": p_mode,
            "enable_completion_guard": enable_completion_guard,
            "enable_write_stage": enable_write_stage,
            "enable_yield": enable_yield,
            "include_soft_notes": True,
            "max_soft_notes": 6,
            "unrouted_all": False,
            "mount_hard_skills": False,
        }
        if eff_v2:
            flags_so["v2_clean"] = True
            flags_so["turn_adaptive"] = turn_adaptive
            flags_so["soft_note_key"] = soft_note_key
        return {
            "system_prompt": sys_prompt,
            "base_prelude_template": base_prelude,
            "method_flags": flags_so,
        }

    include_soft = enable_yield and (method_name != "hs_hard_only_nosoft")
    max_notes = 24 if method_name == "hs_unrouted_all" else 6
    flags_hs: dict[str, Any] = {
        "method_name": method_name,
        "prompt_mode": p_mode,
        "enable_completion_guard": enable_completion_guard,
        "enable_write_stage": enable_write_stage,
        "enable_yield": enable_yield,
        "include_soft_notes": include_soft,
        "max_soft_notes": max_notes if include_soft else 0,
        "unrouted_all": is_unrouted,
        "mount_hard_skills": True,
    }
    if eff_v2:
        flags_hs["v2_clean"] = True
        flags_hs["turn_adaptive"] = turn_adaptive
        flags_hs["soft_note_key"] = soft_note_key
    return {
        "system_prompt": sys_prompt,
        "base_prelude_template": base_prelude,
        "method_flags": flags_hs,
    }


def get_bfcl_method_fingerprint_digests(
    method_name: str,
    artifacts_dir: str | Path = ROOT_DIR / "artifacts_bfcl",
    *,
    override_guard: bool | None = None,
    override_write_stage: bool | None = None,
    override_prompt_mode: str | None = None,
    v2_clean: bool | None = None,
) -> dict[str, Any]:
    """Return strictly task-invariant digests for run-level provenance fingerprinting."""
    eff_v2 = is_bfcl_v2_clean_mode(artifacts_dir=artifacts_dir, v2_clean=v2_clean)
    inv = _compute_bfcl_invariant_template_spec(
        method_name,
        override_guard=override_guard,
        override_write_stage=override_write_stage,
        override_prompt_mode=override_prompt_mode,
        v2_clean=eff_v2,
    )
    art_dir = Path(artifacts_dir)
    if method_name in BFCL_ARTIFACT_FILENAMES:
        target_art = art_dir / BFCL_ARTIFACT_FILENAMES[method_name]
        if not target_art.exists() and method_name == "hs_unpruned_soft_notes":
            target_art = art_dir / "hybridskill_skills.json"
        primary_sha = sha256_file_if_exists(target_art)
        if method_name in ("wikiskill", "wikiskill_routed"):
            wiki_sha = sha256_file_if_exists(art_dir / "wikiskill_wiki.json")
            method_art_sha = sha256_json_canonical({"cards": primary_sha, "wiki": wiki_sha}) if wiki_sha else primary_sha
        else:
            method_art_sha = primary_sha
    else:
        method_art_sha = ""
    return {
        "method_flags": inv["method_flags"],
        "system_prompt_sha256": sha256_text(inv["system_prompt"]),
        "base_prelude_template_sha256": sha256_text(inv["base_prelude_template"]),
        "method_artifact_sha256": method_art_sha,
    }


def _finalize_bfcl_config(
    *,
    system_prompt: str,
    prelude_code: str,
    base_prelude_template: str,
    extra_user_context: str,
    selected_names: list[str],
    method_flags: dict[str, Any],
    turn_adaptive_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out = {
        "system_prompt": system_prompt,
        "prelude_code": prelude_code,
        "extra_user_context": extra_user_context,
        "selected_names": selected_names,
        "method_flags": method_flags,
        "system_prompt_sha256": sha256_text(system_prompt),
        "prelude_sha256": sha256_text(prelude_code),
        "base_prelude_template_sha256": sha256_text(base_prelude_template),
    }
    if turn_adaptive_config is not None:
        out["turn_adaptive_config"] = turn_adaptive_config
    return out


def build_bfcl_method_config(
    method_name: str,
    involved_classes: list[str] | None = None,
    first_turn_query: str = "",
    artifacts_dir: str | Path = ROOT_DIR / "artifacts_bfcl",
    preloaded_items: list[dict[str, Any]] | None = None,
    *,
    override_guard: bool | None = None,
    override_write_stage: bool | None = None,
    override_prompt_mode: str | None = None,
    v2_clean: bool | None = None,
    live_apps: list[str] | None = None,
) -> dict[str, Any]:
    """Build `(system_prompt, prelude_code, extra_user_context, selected_names, method_flags, *_sha256)`."""
    eff_v2 = is_bfcl_v2_clean_mode(artifacts_dir=artifacts_dir, v2_clean=v2_clean)
    inv = _compute_bfcl_invariant_template_spec(
        method_name,
        override_guard=override_guard,
        override_write_stage=override_write_stage,
        override_prompt_mode=override_prompt_mode,
        v2_clean=eff_v2,
    )
    sys_prompt: str = inv["system_prompt"]
    base_prelude_template: str = inv["base_prelude_template"]
    method_flags: dict[str, Any] = inv["method_flags"]
    inv_classes = list(involved_classes or [])

    if method_name in ("codeact", "raw_plus_guard", "hs_primitives_only"):
        return _finalize_bfcl_config(
            system_prompt=sys_prompt,
            prelude_code=base_prelude_template,
            base_prelude_template=base_prelude_template,
            extra_user_context="",
            selected_names=[],
            method_flags=method_flags,
        )

    items = (
        preloaded_items
        if preloaded_items is not None
        else load_bfcl_method_artifacts(method_name, artifacts_dir)
    )

    if method_name in ("awm", "awm_routed"):
        if method_name == "awm":
            selected = select_top_k_bfcl_skills(
                first_turn_query, items, involved_classes=inv_classes, k=4
            )
        else:
            cand_live = live_apps if live_apps is not None else [BFCL_CLASS_TO_APP[c] for c in inv_classes if c in BFCL_CLASS_TO_APP]
            t_doms = infer_bfcl_turn_domains_v2(first_turn_query, live_apps=cand_live or None)
            selected = select_bfcl_skills_covering_domains(first_turn_query, items, target_domains=t_doms, k=3)[:3]
        lines = ["### Retrieved Agent Workflow Memory (Reusable Reference Workflows):"]
        for wf in selected:
            steps_s = " -> ".join(wf.get("steps") or [])
            lines.append(f"- **{wf.get('name')}** ({', '.join(wf.get('apps') or [])}): {wf.get('description', '')}")
            if steps_s:
                lines.append(f"  Workflow: {steps_s}")
        return _finalize_bfcl_config(
            system_prompt=sys_prompt,
            prelude_code="",
            base_prelude_template=base_prelude_template,
            extra_user_context="\n".join(lines) if selected else "",
            selected_names=[str(w.get("name", "")) for w in selected],
            method_flags=method_flags,
        )

    if method_name in ("wikiskill", "wikiskill_routed"):
        if method_name == "wikiskill":
            selected = select_top_k_bfcl_skills(
                first_turn_query, items, involved_classes=inv_classes, k=4
            )
        else:
            cand_live = live_apps if live_apps is not None else [BFCL_CLASS_TO_APP[c] for c in inv_classes if c in BFCL_CLASS_TO_APP]
            t_doms = infer_bfcl_turn_domains_v2(first_turn_query, live_apps=cand_live or None)
            selected = select_bfcl_skills_covering_domains(first_turn_query, items, target_domains=t_doms, k=3)[:3]
        lines = ["### Retrieved WikiSkill Procedural Guides (`SKILL.md`):"]
        for card in selected:
            lines.append(f"#### [{card.get('name')}] (Apps: {', '.join(card.get('apps') or [])})")
            lines.append(str(card.get("skill_md") or "").strip())
        return _finalize_bfcl_config(
            system_prompt=sys_prompt,
            prelude_code="",
            base_prelude_template=base_prelude_template,
            extra_user_context="\n\n".join(lines) if selected else "",
            selected_names=[str(c.get("name", "")) for c in selected],
            method_flags=method_flags,
        )

    if method_name in ("trove", "asi", "trove_routed", "asi_routed"):
        is_trove = method_name.startswith("trove")
        heading_ext = (
            "Available TroVE Python Toolbox (`skills.*`)"
            if is_trove
            else "Available Induced ASI Python Skills (`skills.*`)"
        )
        if method_name in ("trove", "asi"):
            k_ext = min(len(items), 8) if is_trove else 5
            selected = select_top_k_bfcl_skills(
                first_turn_query, items, involved_classes=inv_classes, k=k_ext
            )
        else:
            cand_live = live_apps if live_apps is not None else [BFCL_CLASS_TO_APP[c] for c in inv_classes if c in BFCL_CLASS_TO_APP]
            t_doms = infer_bfcl_turn_domains_v2(first_turn_query, live_apps=cand_live or None)
            selected = select_bfcl_skills_covering_domains(first_turn_query, items, target_domains=t_doms, k=3)[:3]
        prelude = build_bfcl_monolithic_prelude(selected)
        catalog = _format_skill_catalog(selected, heading_ext)
        return _finalize_bfcl_config(
            system_prompt=sys_prompt,
            prelude_code=prelude,
            base_prelude_template=base_prelude_template,
            extra_user_context=catalog,
            selected_names=[str(s.get("name", "")) for s in selected],
            method_flags=method_flags,
        )

    # `hybridskill` (Ours), Legacy Bundle Ablations, Orthogonal Controls, & V2 Clean Controls
    use_v2_runtime = bool(method_flags.get("v2_clean", False))
    is_unrouted = bool(method_flags["unrouted_all"])
    enable_yield = bool(method_flags["enable_yield"])
    enable_write_stage = bool(method_flags["enable_write_stage"])
    enable_completion_guard = bool(method_flags["enable_completion_guard"])
    include_soft = bool(method_flags["include_soft_notes"])
    max_notes = int(method_flags["max_soft_notes"] or 6)
    p_mode = str(method_flags["prompt_mode"])
    note_key = str(method_flags.get("soft_note_key") or "soft_notes")

    if use_v2_runtime and not is_unrouted:
        # Zero reliance on episode-level `involved_classes` metadata in `v2_clean`!
        cand_live = list(live_apps) if live_apps is not None else list(BFCL_USER_APPS)
        t0_doms = infer_bfcl_turn_domains_v2(first_turn_query, live_apps=cand_live)
        t0_k = max(2, min(4, len(t0_doms) + 1))
        selected = select_bfcl_skills_covering_domains(
            first_turn_query,
            items,
            target_domains=t0_doms,
            k=t0_k,
        )
        ta_cfg = {
            "enabled": True,
            "dynamic_turns": bool(method_flags.get("turn_adaptive", True)),
            "candidate_pool": list(items),
            "mount_hard_skills": bool(method_flags["mount_hard_skills"]),
            "include_soft_notes": include_soft,
            "soft_note_key": note_key,
            "max_soft_notes": max_notes if include_soft else 0,
        }
        t0_notes = (
            _collect_domain_soft_notes(
                selected,
                items,
                t0_doms,
                note_key=note_key,
                max_notes=max_notes,
            )
            if include_soft
            else []
        )
        t0_ctx = _format_turn_skill_update_block(
            0,
            t0_doms,
            selected if method_flags["mount_hard_skills"] else [],
            t0_notes,
        )
        # Note: when `run_bfcl_episode(..., turn_adaptive_config=ta_cfg)` runs, `base_prelude_template`
        # is mounted first and Turn-0..M-1 skills are mounted live from `env.active_apps` + `u_{t,j}`!
        # We also populate `prelude_code` for direct standalone `BFCLEpisodeEnvironment` unit-test callers.
        direct_prelude = (
            base_prelude_template
            if not method_flags["mount_hard_skills"]
            else build_bfcl_hybrid_prelude(
                selected,
                enable_yield=enable_yield,
                enable_write_stage=enable_write_stage,
                enable_completion_guard=enable_completion_guard,
                v2_clean=True,
            )
        )
        return _finalize_bfcl_config(
            system_prompt=sys_prompt,
            prelude_code=direct_prelude,
            base_prelude_template=base_prelude_template,
            extra_user_context=t0_ctx,
            selected_names=([str(s.get("name", "")) for s in selected] if method_flags["mount_hard_skills"] else []),
            method_flags=method_flags,
            turn_adaptive_config=ta_cfg,
        )

    if is_unrouted:
        selected = list(items)
    else:
        active_apps = {BFCL_CLASS_TO_APP[c] for c in inv_classes if c in BFCL_CLASS_TO_APP}
        app_matched = [
            s for s in items
            if set(s.get("apps") or []) and set(s.get("apps") or []).issubset(active_apps)
        ]
        if not app_matched:
            app_matched = [s for s in items if set(s.get("apps") or []) & active_apps]
        k_cap = (
            max(2, len(active_apps) + 1)
            if method_name in ("hybridskill", "hs_no_fuzzer", "hs_no_yield", "hs_no_write_stage")
            else min(3, max(2, len(active_apps) + 1))
        )
        selected = select_top_k_bfcl_skills(
            first_turn_query,
            app_matched,
            involved_classes=inv_classes,
            k=k_cap,
        )

    if method_name == "hs_soft_only":
        catalog = _format_soft_notes_only(selected, max_soft_notes=6)
        return _finalize_bfcl_config(
            system_prompt=sys_prompt,
            prelude_code=base_prelude_template,
            base_prelude_template=base_prelude_template,
            extra_user_context=catalog,
            selected_names=[],
            method_flags=method_flags,
        )

    prelude = build_bfcl_hybrid_prelude(
        selected,
        enable_yield=enable_yield,
        enable_write_stage=enable_write_stage,
        enable_completion_guard=enable_completion_guard,
        v2_clean=use_v2_runtime,
    )
    if p_mode == "no_yield":
        heading = "Mounted Python Inspection Helpers (`skills.*`)"
    elif p_mode == "no_write_stage" or use_v2_runtime:
        heading = "Mounted HybridSkills (`skills.*` — pure state-inspection shortcuts; use `apis.<app>.*` for actions)"
    else:
        heading = "Mounted HybridSkills (`skills.*` — pure state-inspection shortcuts; use `apis.<app>.*` or `hs_stage_write` for actions)"

    catalog = _format_skill_catalog(
        selected,
        heading,
        include_soft_notes=include_soft,
        max_soft_notes=max_notes,
    )
    return _finalize_bfcl_config(
        system_prompt=sys_prompt,
        prelude_code=prelude,
        base_prelude_template=base_prelude_template,
        extra_user_context=catalog,
        selected_names=[str(s.get("name", "")) for s in selected],
        method_flags=method_flags,
    )
