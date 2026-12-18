"""Portable OpenAI-compatible HTTP client for HyCoM evaluation & trajectory encoding.

Provides endpoint validation, no-redirect transport, SHA256 effective-payload caching,
atomic cross-process call quota reservation, and flock JSONL provenance ledgers.
Strictly uses `time.perf_counter()` so timer accounting remains invariant when evaluation
environments mock wall-clock time. Never logs or prints API keys.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
import tempfile
import time
from typing import Any
import urllib.parse

import requests

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class LLMConfig:
    base_url: str = os.environ.get("HYCOM_BASE_URL", "https://api.openai.com/v1")
    model: str = os.environ.get("HYCOM_MODEL", "gpt-6-luna")
    api_key_env: str = "OPENAI_API_KEY"
    max_completion_tokens: int = 1200
    temperature: float = 0.0
    reasoning_effort: str = "none"
    cache_dir: str = os.path.join(_REPO_ROOT, "cache", "http_cache")
    ledger_path: str = os.path.join(_REPO_ROOT, "outputs", "http_ledger.jsonl")
    max_calls: int = 30000
    timeout_s: float = 90.0
    max_retries: int = 4
    allow_local_mock: bool = False
    allow_legacy_empty_cached_model: bool = False
    run_id: str = ""
    task_id: str = ""


def _load_local_dotenv() -> dict[str, str]:
    """Load key=value pairs from `<repo>/.env` without logging secrets."""
    env_path = os.path.join(_REPO_ROOT, ".env")
    out: dict[str, str] = {}
    if not os.path.exists(env_path):
        return out
    try:
        with open(env_path, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                out[k.strip()] = v.strip().strip("\"'")
    except OSError:
        pass
    return out


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cached: bool
    latency_s: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _validate_url_clean(parsed: urllib.parse.ParseResult, raw_url: str) -> tuple[str, str, str, int | None, str]:
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(f"Disallowed URL components (userinfo/query/fragment) in base_url `{raw_url}`.")
    scheme = (parsed.scheme or "").lower()
    netloc = (parsed.netloc or "").lower()
    hostname = (parsed.hostname or "").lower()
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in base_url `{raw_url}`.") from exc
    path = (parsed.path or "").rstrip("/")
    if not scheme or not netloc or not hostname:
        raise ValueError(f"Malformed base_url `{raw_url}`.")
    if scheme == "http" and hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"Plain HTTP is permitted only on localhost/127.0.0.1 (got `{raw_url}`).")
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme `{scheme}` in base_url `{raw_url}`.")
    return scheme, netloc, hostname, port, path


def _normalize_http_base_url(raw_url: str) -> str:
    parsed = urllib.parse.urlparse((raw_url or "").strip())
    scheme, _netloc, hostname, port, path = _validate_url_clean(parsed, raw_url)
    if (scheme == "https" and port in (None, 443)) or (scheme == "http" and port in (None, 80)):
        host_part = hostname
    else:
        host_part = f"{hostname}:{port}"
    return f"{scheme}://{host_part}{path}"


def _classify_backbone(
    model: str,
    base_url: str,
    *,
    allow_local_mock: bool = False,
) -> str:
    raw_m = (model or "").strip()
    if not raw_m:
        raise ValueError("`model` must be non-empty.")
    raw_u = (base_url or "").strip()
    parsed = urllib.parse.urlparse(raw_u)
    scheme, _netloc, hostname, _port, _path = _validate_url_clean(parsed, raw_u)
    if allow_local_mock and scheme == "http" and hostname in ("127.0.0.1", "localhost", "::1"):
        return "local_mock"
    low = raw_m.lower()
    if "deepseek" in low:
        return "deepseek"
    if "glm" in low:
        return "glm"
    return "openai_compat"


def _validate_config(config: LLMConfig) -> str:
    kind = _classify_backbone(
        config.model,
        config.base_url,
        allow_local_mock=bool(config.allow_local_mock),
    )
    if isinstance(config.temperature, bool) or not math.isfinite(float(config.temperature)) or float(config.temperature) != 0.0:
        raise ValueError(f"Deterministic evaluation requires temperature=0.0 (got {config.temperature!r}).")
    return kind


def _payload_sha256(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _extract_reasoning_tokens(usage: dict[str, Any]) -> int | None:
    if not isinstance(usage, dict):
        return None
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
        return int(details["reasoning_tokens"])
    if usage.get("reasoning_tokens") is not None:
        return int(usage["reasoning_tokens"])
    return None


def _extract_message_text(body: dict[str, Any]) -> str:
    choices = body.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content)


def _write_cache_atomic(target_path: str, data: dict[str, Any]) -> None:
    parent_dir = os.path.dirname(target_path)
    os.makedirs(parent_dir, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent_dir,
            prefix=".tmp_cache_",
            suffix=".json",
            delete=False,
        ) as tmp_fh:
            tmp_path = tmp_fh.name
            json.dump(data, tmp_fh, ensure_ascii=False)
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())
        os.replace(tmp_path, target_path)
    except OSError:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _perf_sleep(seconds: float) -> None:
    if seconds <= 0:
        return
    deadline = time.perf_counter() + seconds
    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            break
        time.sleep(min(remaining, 0.25))


class LLMClient:
    """Thread- and process-safe HTTP client for OpenAI-compatible chat completions."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self._backbone_kind = _validate_config(self.config)
        os.makedirs(self.config.cache_dir, exist_ok=True)
        ledger_parent = os.path.dirname(os.path.abspath(self.config.ledger_path))
        if ledger_parent:
            os.makedirs(ledger_parent, exist_ok=True)
        self.live_calls: int = 0
        self.cached_calls: int = 0
        self._session = requests.Session()

    def _build_payload(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> dict[str, Any]:
        kind = _validate_config(self.config)
        eff_max = int(max_tokens) if max_tokens is not None else int(self.config.max_completion_tokens)
        if kind == "deepseek":
            return {
                "model": self.config.model,
                "messages": messages,
                "max_tokens": eff_max,
                "temperature": 0.0,
                "thinking": {"type": "disabled"},
            }
        if kind == "glm":
            return {
                "model": self.config.model,
                "messages": messages,
                "max_tokens": eff_max,
                "temperature": 0.0,
                "reasoning_effort": (self.config.reasoning_effort or "none"),
            }
        return {
            "model": self.config.model,
            "messages": messages,
            "max_completion_tokens": eff_max,
            "temperature": 0.0,
            "reasoning_effort": (self.config.reasoning_effort or "none"),
        }

    def _canonical_cache_digest(self, payload: dict[str, Any]) -> str:
        cache_base = _normalize_http_base_url(self.config.base_url)
        canonical = json.dumps(
            {"base_url": cache_base, "payload": payload},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def _cache_path(self, payload: dict[str, Any]) -> str:
        digest = self._canonical_cache_digest(payload)
        shard_dir = os.path.join(self.config.cache_dir, digest[:2])
        os.makedirs(shard_dir, exist_ok=True)
        return os.path.join(shard_dir, f"{digest}.json")

    def _reserve_live_call_slot(self) -> int:
        max_allowed = int(self.config.max_calls)
        if self.live_calls >= max_allowed:
            raise RuntimeError(f"LLMClient max_calls guardrail reached in-process ({max_allowed}).")
        quota_path = f"{self.config.ledger_path}.quota"
        fd = os.open(quota_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                raw = os.read(fd, 64).decode("utf-8", errors="ignore").strip()
                current = max(int(raw) if raw.isdigit() else 0, self.live_calls)
                if current >= max_allowed:
                    raise RuntimeError(f"LLMClient atomic max_calls quota reached ({current} >= {max_allowed}).")
                nxt = current + 1
                os.lseek(fd, 0, os.SEEK_SET)
                os.ftruncate(fd, 0)
                os.write(fd, str(nxt).encode("ascii"))
                os.fsync(fd)
                return nxt
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _append_ledger(
        self,
        *,
        cached: bool,
        prompt_tokens: int,
        completion_tokens: int,
        latency_s: float,
        response_model: str,
        request_id: str,
        temperature: float,
        reasoning_tokens: int | None,
        effective_payload_sha256: str,
        run_id: str,
        task_id: str,
        status: int | str,
        attempt: int,
    ) -> None:
        entry = {
            "ts_perf": round(time.perf_counter(), 6),
            "model": self.config.model,
            "response_model": response_model,
            "temperature": temperature,
            "reasoning_tokens": reasoning_tokens,
            "effective_payload_sha256": effective_payload_sha256,
            "request_id": request_id[:32],
            "run_id": run_id,
            "task_id": task_id,
            "status": status,
            "attempt": attempt,
            "cached": cached,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_s": round(latency_s, 6),
        }
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with open(self.config.ledger_path, "a", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                fh.write(line)
                fh.flush()
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _resolve_endpoint_and_headers(self, kind: str) -> tuple[str, dict[str, str]]:
        eff_base_url = _normalize_http_base_url(self.config.base_url)
        if kind == "local_mock":
            api_key = "mock"
        else:
            api_key = os.environ.get(self.config.api_key_env) or _load_local_dotenv().get(
                self.config.api_key_env, ""
            )
            if not api_key:
                raise RuntimeError(f"Missing required credential env var `{self.config.api_key_env}`.")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        return f"{eff_base_url}/chat/completions", headers

    def _try_load_validated_cache(
        self,
        *,
        cpath: str,
        default_sha: str,
        eff_temp: float,
        eff_run_id: str,
        eff_task_id: str,
        attempt: int,
        t0: float,
    ) -> LLMResponse | None:
        if not os.path.exists(cpath):
            return None
        try:
            with open(cpath, "r", encoding="utf-8") as fh:
                cached_obj = json.load(fh)
            if not isinstance(cached_obj, dict):
                return None
            text = str(cached_obj.get("text", ""))
            prompt_toks = int(cached_obj.get("prompt_tokens", 0))
            comp_toks = int(cached_obj.get("completion_tokens", 0))
        except (OSError, ValueError, KeyError):
            return None

        raw_cached_rm = str(cached_obj.get("response_model") or "").strip()
        raw_cached_rt = cached_obj.get("reasoning_tokens")
        latency = time.perf_counter() - t0
        resp = LLMResponse(
            text=text,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            cached=True,
            latency_s=latency,
        )
        self.cached_calls += 1
        self._append_ledger(
            cached=True,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            latency_s=latency,
            response_model=raw_cached_rm,
            request_id=str(cached_obj.get("request_id") or ""),
            temperature=eff_temp,
            reasoning_tokens=int(raw_cached_rt) if raw_cached_rt is not None else None,
            effective_payload_sha256=str(cached_obj.get("effective_payload_sha256") or default_sha),
            run_id=eff_run_id,
            task_id=eff_task_id,
            status=200,
            attempt=attempt,
        )
        return resp

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int | None = None,
        bypass_cache: bool = False,
        *,
        run_id: str | None = None,
        task_id: str | None = None,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        kind = _validate_config(self.config)
        eff_run_id = str(run_id if run_id is not None else self.config.run_id)
        eff_task_id = str(task_id if task_id is not None else self.config.task_id)

        payload = self._build_payload(messages=messages, max_tokens=max_tokens)
        init_sha = _payload_sha256(payload)
        init_cpath = self._cache_path(payload)

        if not bypass_cache:
            cached_hit = self._try_load_validated_cache(
                cpath=init_cpath,
                default_sha=init_sha,
                eff_temp=float(payload.get("temperature", 0.0)),
                eff_run_id=eff_run_id,
                eff_task_id=eff_task_id,
                attempt=0,
                t0=t0,
            )
            if cached_hit is not None:
                return cached_hit

        url, headers = self._resolve_endpoint_and_headers(kind)
        base_attempts = max(3, int(self.config.max_retries) + 1)
        last_err = ""

        for attempt in range(base_attempts):
            eff_cpath = self._cache_path(payload)
            eff_sha = _payload_sha256(payload)
            eff_temp = float(payload.get("temperature", 0.0))
            self._reserve_live_call_slot()
            req_t0 = time.perf_counter()
            try:
                http_resp = self._session.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.config.timeout_s,
                    allow_redirects=False,
                )
                self.live_calls += 1
                status = int(http_resp.status_code)
                latency = time.perf_counter() - req_t0
                req_id = str(http_resp.headers.get("x-request-id") or "")
                if status == 200:
                    body = http_resp.json()
                    raw_resp_model = str(body.get("model") or self.config.model).strip()
                    if not req_id:
                        req_id = str(body.get("id") or "")
                    usage = body.get("usage") or {}
                    prompt_toks = int(usage.get("prompt_tokens") or 0)
                    comp_toks = int(usage.get("completion_tokens") or 0)
                    reasoning_toks = _extract_reasoning_tokens(usage)
                    text = _extract_message_text(body)
                    if "<think>" in text and "</think>" in text:
                        text = text.split("</think>", 1)[1].lstrip()
                    cache_record = {
                        "model": self.config.model,
                        "response_model": raw_resp_model,
                        "temperature": eff_temp,
                        "reasoning_tokens": reasoning_toks,
                        "effective_payload_sha256": eff_sha,
                        "request_id": req_id[:32],
                        "text": text,
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                    }
                    _write_cache_atomic(eff_cpath, cache_record)
                    self._append_ledger(
                        cached=False,
                        prompt_tokens=prompt_toks,
                        completion_tokens=comp_toks,
                        latency_s=latency,
                        response_model=raw_resp_model,
                        request_id=req_id,
                        temperature=eff_temp,
                        reasoning_tokens=reasoning_toks,
                        effective_payload_sha256=eff_sha,
                        run_id=eff_run_id,
                        task_id=eff_task_id,
                        status=200,
                        attempt=attempt,
                    )
                    return LLMResponse(
                        text=text,
                        prompt_tokens=prompt_toks,
                        completion_tokens=comp_toks,
                        cached=False,
                        latency_s=latency,
                    )
                last_err = f"HTTP {status}: {(http_resp.text or '')[:300]}"
                self._append_ledger(
                    cached=False,
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_s=latency,
                    response_model="",
                    request_id=req_id,
                    temperature=eff_temp,
                    reasoning_tokens=None,
                    effective_payload_sha256=eff_sha,
                    run_id=eff_run_id,
                    task_id=eff_task_id,
                    status=status,
                    attempt=attempt,
                )
                if 300 <= status < 400:
                    raise RuntimeError(f"Disallowed HTTP redirect ({status}) from `{url}`.")
                if status not in (408, 429) and status < 500:
                    raise RuntimeError(f"LLM API error ({last_err})")
            except requests.RequestException as exc:
                self.live_calls += 1
                last_err = f"{type(exc).__name__}: request failed against {url}"
            _perf_sleep(min(8.0, 0.5 * (2**attempt)))

        raise RuntimeError(f"LLM API failed after {base_attempts} attempts: {last_err}")
