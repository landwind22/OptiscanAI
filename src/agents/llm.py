"""LLM layer for RetinalAI agents: local quantized GGUF (llama.cpp / Ollama) + deterministic fallback.

Provider chain:
    - When ``LOCAL_LLM__ENABLED=true`` and ``LOCAL_LLM__BASE_URL`` is set:
      Local GGUF (llama.cpp / Ollama OpenAI-compatible API) -> Deterministic rules
    - Otherwise:
      Deterministic rules
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
import time
import weakref
from collections import OrderedDict
from typing import Any

import httpx

from src.serving.circuit_breaker import (
    CircuitBreaker,
    CircuitState,
    get_circuit_breaker_registry,
)

logger = logging.getLogger(__name__)

_local_clients: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, tuple[tuple[str, float], httpx.AsyncClient]
] = weakref.WeakKeyDictionary()
_local_semaphores: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[int, asyncio.Semaphore]
] = weakref.WeakKeyDictionary()
_response_cache: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
_state_lock = threading.Lock()
_cache_hits: int = 0
_cache_misses: int = 0

_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>|$)\s*", re.DOTALL | re.IGNORECASE)


def _cfg():
    from backend.app.core.config import settings

    return settings


def _local_enabled() -> bool:
    cfg = _cfg().local_llm
    return bool(cfg.enabled and cfg.base_url.strip())


def _strip_think_tags(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text or "").strip()


def _record_llm(provider: str, duration_ms: float, success: bool) -> None:
    try:
        from backend.app.core.telemetry import record_llm_metrics

        record_llm_metrics(provider=provider, duration_ms=duration_ms, success=success)
    except Exception:
        pass


def _get_breaker(provider: str) -> CircuitBreaker:
    registry = get_circuit_breaker_registry()
    return registry.get_or_create(
        f"llm_{provider}",
        failure_threshold=3,
        recovery_timeout_s=30.0,
        half_open_max_calls=1,
    )


def _get_local_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    limit = max(1, int(_cfg().local_llm.max_concurrent))
    with _state_lock:
        per_loop = _local_semaphores.get(loop)
        if per_loop is None:
            per_loop = {}
            _local_semaphores[loop] = per_loop
        sem = per_loop.get(limit)
        if sem is None:
            sem = asyncio.Semaphore(limit)
            per_loop[limit] = sem
        return sem


def _cache_key(system: str, prompt: str, max_tokens: int) -> str:
    cfg = _cfg().local_llm
    raw = json.dumps(
        [
            cfg.model,
            cfg.base_url,
            cfg.temperature,
            cfg.disable_thinking,
            system,
            prompt,
            max_tokens,
        ],
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_get(key: str) -> dict[str, Any] | None:
    global _cache_hits, _cache_misses
    ttl = _cfg().local_llm.cache_ttl_seconds
    with _state_lock:
        if ttl <= 0:
            _cache_misses += 1
            return None
        entry = _response_cache.get(key)
        if entry is None:
            _cache_misses += 1
            return None
        expires_at, value = entry
        if time.monotonic() >= expires_at:
            _response_cache.pop(key, None)
            _cache_misses += 1
            return None
        _response_cache.move_to_end(key)
        _cache_hits += 1
        out = dict(value)
        out["cached"] = True
        return out


def _cache_put(key: str, value: dict[str, Any]) -> None:
    cfg = _cfg().local_llm
    if cfg.cache_ttl_seconds <= 0 or cfg.cache_max_entries <= 0:
        return
    with _state_lock:
        _response_cache[key] = (time.monotonic() + cfg.cache_ttl_seconds, dict(value))
        _response_cache.move_to_end(key)
        while len(_response_cache) > cfg.cache_max_entries:
            _response_cache.popitem(last=False)


def get_fallback_chain() -> list[str]:
    if _local_enabled():
        return ["local_gguf", "deterministic_rules"]
    return ["deterministic_rules"]


def get_provider() -> str:
    return "local_gguf" if _local_enabled() else "none"


def get_model() -> str:
    if _local_enabled():
        return _cfg().local_llm.model
    return "deterministic_fallback"


def _get_local_client() -> httpx.AsyncClient:
    cfg = _cfg().local_llm
    loop = asyncio.get_running_loop()
    base_url = cfg.base_url.rstrip("/")
    timeout_s = float(cfg.timeout_seconds)
    desired_key = (base_url, timeout_s)
    with _state_lock:
        entry = _local_clients.get(loop)
        if entry is not None:
            key, client = entry
            if not client.is_closed and key == desired_key:
                return client
            if not client.is_closed:
                loop.create_task(client.aclose())
        client = httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout_s,
        )
        _local_clients[loop] = (desired_key, client)
        return client


def reset_providers() -> None:
    """Drop cached clients, semaphores, breakers, and response cache."""
    global _cache_hits, _cache_misses
    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None
    with _state_lock:
        if running_loop is not None:
            entry = _local_clients.pop(running_loop, None)
            if entry is not None and not entry[1].is_closed:
                running_loop.create_task(entry[1].aclose())
        _local_clients.clear()
        _local_semaphores.clear()
        _response_cache.clear()
        _cache_hits = 0
        _cache_misses = 0
        registry = get_circuit_breaker_registry()
        for name in ("llm_local_gguf", "local_llm_agent"):
            cb = registry.get(name)
            if cb is not None:
                cb.reset()


def is_available() -> bool:
    return _local_enabled()


def _health_url(openai_url: str) -> str:
    base = openai_url.rstrip("/")
    return f"{base[:-3]}/health" if base.endswith("/v1") else f"{base}/health"


def _health_urls(openai_url: str) -> list[str]:
    base = openai_url.rstrip("/")
    root = base[:-3] if base.endswith("/v1") else base
    candidates = [f"{root}/health", f"{root}/v1/models", f"{root}/api/tags"]
    return list(dict.fromkeys(candidates))


def _model_present_in_payload(url: str, payload: Any, model: str) -> bool:
    if not isinstance(payload, dict):
        return False
    accepted = {model, f"{model}:latest"}
    if url.endswith("/v1/models"):
        entries = payload.get("data")
        if not isinstance(entries, list):
            return False
        return any(isinstance(e, dict) and e.get("id") in accepted for e in entries)
    if url.endswith("/api/tags"):
        entries = payload.get("models")
        if not isinstance(entries, list):
            return False
        return any(isinstance(e, dict) and e.get("name") in accepted for e in entries)
    return True


async def _probe_server_health(openai_url: str, model: str, timeout_s: float) -> dict[str, Any]:
    last_status: int | None = None
    last_error: str | None = None
    deadline = time.monotonic() + max(0.1, float(timeout_s))
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            for url in _health_urls(openai_url):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    last_error = "TimeoutException"
                    break
                try:
                    resp = await client.get(url, timeout=remaining)
                    last_status = resp.status_code
                    if resp.status_code == 200:
                        if url.endswith("/health"):
                            return {
                                "enabled": True,
                                "reachable": True,
                                "status_code": 200,
                                "model": model,
                                "base_url": openai_url,
                            }
                        try:
                            payload = resp.json()
                        except ValueError:
                            last_error = "invalid_json"
                            continue
                        if _model_present_in_payload(url, payload, model):
                            return {
                                "enabled": True,
                                "reachable": True,
                                "status_code": 200,
                                "model": model,
                                "base_url": openai_url,
                            }
                        last_error = "model_not_loaded"
                except Exception as exc:
                    last_error = type(exc).__name__
    except Exception as exc:
        last_error = type(exc).__name__
    result: dict[str, Any] = {
        "enabled": True,
        "reachable": False,
        "model": model,
        "base_url": openai_url,
    }
    if last_status is not None:
        result["status_code"] = last_status
    if last_error is not None:
        result["error"] = last_error
    return result


async def check_local_llm_health(timeout_s: float = 2.0) -> dict[str, Any]:
    cfg = _cfg().local_llm
    if not _local_enabled():
        return {"enabled": False, "reachable": False, "model": cfg.model}
    return await _probe_server_health(cfg.base_url, cfg.model, timeout_s)


async def check_embedding_health(timeout_s: float = 2.0) -> dict[str, Any]:
    cfg = _cfg().local_llm
    if not (cfg.enabled and cfg.embedding_url.strip()):
        return {"enabled": False, "reachable": False, "model": cfg.embedding_model}
    return await _probe_server_health(cfg.embedding_url, cfg.embedding_model, timeout_s)


def get_runtime_status() -> dict[str, Any]:
    with _state_lock:
        registry = get_circuit_breaker_registry()
        cb = registry.get("llm_local_gguf")
        breakers = {
            "local_gguf": (
                cb.get_status() if cb is not None else {"name": "llm_local_gguf", "state": "closed"}
            )
        }
        provider = get_provider()
        return {
            "active_provider": provider,
            "active_model": get_model(),
            "fallback_chain": get_fallback_chain(),
            "circuit_breakers": breakers,
            "cache": {
                "entries": len(_response_cache),
                "max_entries": _cfg().local_llm.cache_max_entries,
                "ttl_seconds": _cfg().local_llm.cache_ttl_seconds,
                "hits": _cache_hits,
                "misses": _cache_misses,
            },
        }


CLINICAL_SYSTEM_PROMPT = """You are a clinical AI assistant embedded in the RetinalAI screening platform.
You analyze retinal disease predictions from a multi-label GNN classifier (45 diseases) and provide:

1. Clinical interpretation of findings in context
2. Referral priority reasoning (EMERGENCY / URGENT / ROUTINE / FOLLOW_UP)
3. Treatment considerations based on detected disease combinations
4. Risk assessment considering disease co-occurrence patterns

You have access to a clinical knowledge graph with 144 disease relationships calibrated
for Ugandan and East African disease prevalence.

Rules:
- Always state this is AI-assisted screening, not diagnosis
- Flag any sight-threatening conditions immediately
- Consider disease co-occurrence (e.g., DR + HR + CME = complex diabetic eye disease)
- Reference severity levels: 1=mild, 2=moderate, 3=severe
- Be concise and structured — this output feeds directly into clinical reports"""


async def invoke(
    prompt: str,
    system: str = CLINICAL_SYSTEM_PROMPT,
    max_tokens: int = 1024,
    tools: list[dict] | None = None,
) -> dict[str, Any]:
    """Invoke the local GGUF LLM with circuit breaker, semaphore, TTL cache, and fallback."""
    if not _local_enabled():
        return {
            "text": "",
            "tool_calls": [],
            "model": "deterministic_fallback",
            "provider": "none",
            "fallback": True,
        }

    cache_key: str | None = None
    if not tools:
        cache_key = _cache_key(system, prompt, max_tokens)
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

    breaker = _get_breaker("local_gguf")
    if breaker.state == CircuitState.OPEN:
        logger.warning("Circuit breaker OPEN for local_gguf — falling back to deterministic rules")
    else:

        async def _run_local() -> dict[str, Any]:
            res = await _invoke_local_gguf(prompt, system, max_tokens, tools)
            if res["fallback"]:
                raise RuntimeError(res.get("error") or "local_gguf_fallback")
            return res

        try:
            result = await breaker.call(_run_local)
            if cache_key is not None and not result["fallback"]:
                _cache_put(cache_key, result)
            return result
        except Exception as exc:
            logger.info("local_gguf call failed (%s), falling back to deterministic rules", exc)

    return {
        "text": "",
        "tool_calls": [],
        "model": "deterministic_fallback",
        "provider": "none",
        "fallback": True,
    }


async def call_llm(
    prompt: str,
    max_tokens: int = 1024,
    system: str = CLINICAL_SYSTEM_PROMPT,
) -> str:
    result = await invoke(prompt, system=system, max_tokens=max_tokens)
    return result.get("text", "")


def _to_openai_tools(tools: list[dict]) -> list[dict[str, Any]]:
    converted = []
    for tool in tools:
        schema = tool.get("parameters") or tool.get("input_schema") or {"type": "object"}
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": schema,
                },
            }
        )
    return converted


async def _invoke_local_gguf(
    prompt: str, system: str, max_tokens: int, tools: list[dict] | None
) -> dict[str, Any]:
    cfg = _cfg().local_llm
    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": cfg.temperature,
    }
    if cfg.disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["reasoning_effort"] = "none"
    if tools:
        payload["tools"] = _to_openai_tools(tools)

    sem = _get_local_semaphore()
    t0 = time.perf_counter()
    try:
        async with sem:
            client = _get_local_client()
            resp = await client.post("/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
        elapsed_ms = (time.perf_counter() - t0) * 1000

        choices = data.get("choices") or []
        choice = choices[0] if choices else {}
        finish_reason = choice.get("finish_reason")
        message = choice.get("message", {}) if isinstance(choice, dict) else {}
        text = _strip_think_tags(message.get("content") or "")

        parsed_tool_calls: list[dict[str, Any]] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments")
            if raw_args is None:
                args = {}
            elif isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                    args = parsed if isinstance(parsed, dict) else {}
                except json.JSONDecodeError:
                    args = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            parsed_tool_calls.append(
                {
                    "id": tc.get("id") or fn.get("name", ""),
                    "name": fn.get("name", ""),
                    "input": args,
                }
            )

        if finish_reason == "length" and not parsed_tool_calls:
            _record_llm("local_gguf", elapsed_ms, False)
            logger.warning("Local GGUF response truncated (finish_reason=length)")
            return {
                "text": "",
                "tool_calls": [],
                "model": cfg.model,
                "provider": "local_gguf",
                "fallback": True,
                "error": "length_truncation",
            }

        if not text and not parsed_tool_calls:
            _record_llm("local_gguf", elapsed_ms, False)
            return {
                "text": "",
                "tool_calls": [],
                "model": cfg.model,
                "provider": "local_gguf",
                "fallback": True,
                "error": "empty_response",
            }

        raw_usage = data.get("usage") or {}
        usage = {
            "input_tokens": raw_usage.get("prompt_tokens"),
            "output_tokens": raw_usage.get("completion_tokens"),
        }
        _record_llm("local_gguf", elapsed_ms, True)
        return {
            "text": text,
            "tool_calls": parsed_tool_calls,
            "model": data.get("model") or cfg.model,
            "provider": "local_gguf",
            "fallback": False,
            "usage": usage,
            "latency_ms": round(elapsed_ms, 2),
        }
    except Exception as e:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        _record_llm("local_gguf", elapsed_ms, False)
        logger.warning("Local GGUF error: %s: %s", type(e).__name__, e)
        return {
            "text": "",
            "tool_calls": [],
            "model": cfg.model,
            "provider": "local_gguf",
            "fallback": True,
            "error": str(e),
        }
