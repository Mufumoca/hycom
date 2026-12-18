"""Cross-process 2-slot CPU concurrency guard for 4-vCPU VPS hygiene.

Ensures that even when multiple benchmark runners (AppWorld, WorkBench, BFCL v3)
run simultaneously, at most `MAX_GLOBAL_SLOTS = 2` episode executions are active
across the local repository workspace, with `os.nice(15)` and single-thread BLAS.
Re-entrant within the same process/thread so nested `acquire_global_cpu_slot()` calls
never self-deadlock.
"""

from __future__ import annotations

import contextlib
import ctypes
import fcntl
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Iterator

MAX_GLOBAL_SLOTS = 2
_DEFAULT_LOCK_DIR = Path(__file__).resolve().parents[1] / "cache" / ".cpu_slots"
_LOCAL_STATE = threading.local()

SINGLE_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _cap_loaded_blas_threads_to_one() -> None:
    """Dynamically cap already-loaded OpenBLAS/MKL shared libraries to 1 thread."""
    maps_path = f"/proc/{os.getpid()}/maps"
    if not os.path.exists(maps_path):
        return
    seen_libs: set[str] = set()
    try:
        with open(maps_path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                parts = line.strip().split()
                if len(parts) < 6:
                    continue
                so_path = parts[-1]
                low = os.path.basename(so_path).lower()
                if ("openblas" in low or "libmkl_rt" in low) and so_path not in seen_libs:
                    seen_libs.add(so_path)
                    try:
                        dll = ctypes.CDLL(so_path)
                        for sym in (
                            "openblas_set_num_threads",
                            "scipy_openblas_set_num_threads64_",
                            "scipy_openblas_set_num_threads",
                            "MKL_Set_Num_Threads",
                        ):
                            fn = getattr(dll, sym, None)
                            if fn is not None:
                                fn(ctypes.c_int(1))
                    except Exception:
                        pass
    except OSError:
        pass


def enforce_low_cpu_priority() -> None:
    """Force single-thread math libraries (env + loaded BLAS DLLs) and lower scheduling priority."""
    for var in SINGLE_THREAD_ENV_VARS:
        os.environ[var] = "1"
    _cap_loaded_blas_threads_to_one()
    try:
        cur_nice = os.nice(0)
        if cur_nice < 15:
            os.nice(15 - cur_nice)
    except OSError:
        pass


def _resolve_lock_dir() -> Path:
    custom = os.environ.get("HYBRIDSKILL_LOCK_DIR", "").strip()
    if custom:
        return Path(custom)
    return _DEFAULT_LOCK_DIR


@contextlib.contextmanager
def acquire_global_cpu_slot(max_slots: int = MAX_GLOBAL_SLOTS) -> Iterator[int]:
    """Acquire one of `max_slots` global flock files before running an episode.

    Re-entrant within the same thread: if this thread already holds a slot, yields
    that slot immediately without acquiring a second lock (preventing outer+inner deadlocks).
    Supports read-only filesystem environments when existing lock files are present.
    """
    enforce_low_cpu_priority()
    already_held = getattr(_LOCAL_STATE, "held_slot_pair", None)
    if already_held is not None and already_held[0] == os.getpid():
        yield int(already_held[1])
        return

    lock_dir = _resolve_lock_dir()
    readonly_fallback = False
    try:
        lock_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        if lock_dir.is_dir():
            readonly_fallback = True
        else:
            fallback_base = os.environ.get("HYBRIDSKILL_TEST_TMPDIR", "").strip()
            if fallback_base:
                lock_dir = Path(fallback_base) / ".cpu_slots"
                lock_dir.mkdir(parents=True, exist_ok=True)
            else:
                lock_dir = Path(tempfile.gettempdir()) / "hybridskill_cpu_slots"
                lock_dir.mkdir(parents=True, exist_ok=True)

    n = max(1, min(int(max_slots), MAX_GLOBAL_SLOTS))
    while True:
        for slot_idx in range(n):
            lock_path = lock_dir / f"slot_{slot_idx}.lock"
            try:
                if readonly_fallback:
                    fd = os.open(str(lock_path), os.O_RDONLY)
                else:
                    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            except OSError:
                if not readonly_fallback and lock_path.exists():
                    fd = os.open(str(lock_path), os.O_RDONLY)
                else:
                    raise
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            _LOCAL_STATE.held_slot_pair = (os.getpid(), slot_idx)
            try:
                yield slot_idx
            finally:
                _LOCAL_STATE.held_slot_pair = None
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)
            return
        time.sleep(0.15)
