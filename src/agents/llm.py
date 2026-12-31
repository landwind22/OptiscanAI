"""LLM layer for RetinalAI agents: Local quantized GGUF (llama.cpp) + Gemini fallback.

Provider chain:
    - When ``LOCAL_LLM__ENABLED=true`` and ``LOCAL_LLM__PREFER_LOCAL=true``:
      Local GGUF (llama.cpp OpenAI-compatible API) -> Gemini -> Deterministic rules
    - Otherwise:
      Gemini -> Local GGUF (if enabled) -> Deterministic rules

Deterministic rules guarantee the system always works with zero LLM connectivity.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
import time
from collections import OrderedDict, deque
from typing import Any

import httpx

from src.serving.circuit_breaker import (
    CircuitBreaker,
    CircuitState,
    get_circuit_breaker_registry,
)

logger = logging.getLogger(__name__)

_gemini_client = None
_gemini_ok: bool | None = None
_local_client: httpx.AsyncClient | None = None
_local_client_key: tuple[int, str, str, float] | None = None
_local_semaphores: dict[tuple[int, int], asyncio.Semaphore] = {}
_active_provider: str = "none"
_limiter: "_RateLimiter | None" = None
_response_cache: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
_state_lock = threading.Lock()
_cache_hits: int = 0
_cache_misses: int = 0

_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>|$)\s*", re.DOTALL | re.IGNORECASE)


def _cfg():
    from backend.app.core.config import settings

    return settings


def _api_key() -> str:
    raw = _cfg().gemini_api_key
    return (raw.get_secret_value() if hasattr(raw, "get_secret_value") else str(raw)).strip()


def _local_api_key() -> str:
    raw = _cfg().local_llm.api_key
    return (raw.get_secret_value() if hasattr(raw, "get_secret_value") else str(raw)).strip()


def _local_enabled() -> bool:
    cfg = _cfg().local_llm
    return bool(cfg.enabled and cfg.base_url.strip())


def _llm_timeout_ms() -> int:
    return int(_cfg().llm_timeout_seconds * 1000)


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
    recovery = 30.0 if provider == "local_gguf" else 60.0
    return registry.get_or_create(
        f"llm_{provider}",
        failure_threshold=3,
        recovery_timeout_s=recovery,
        half_open_max_calls=1,
    )


def _get_local_semaphore() -> asyncio.Semaphore:
    loop_id = id(asyncio.get_running_loop())
    limit = max(1, int(_cfg().local_llm.max_concurrent))
    key = (loop_id, limit)
    sem = _local_semaphores.get(key)
    if sem is None:
        if len(_local_semaphores) > 8:
            _local_semaphores.clear()
        sem = asyncio.Semaphore(limit)
        _local_semaphores[key] = sem
    return sem


def _cache_key(chain: list[str], system: str, prompt: str, max_tokens: int) -> str:
    cfg = _cfg()
    raw = json.dumps(
        [
            chain,
            cfg.local_llm.model if _local_enabled() else "",
            cfg.local_llm.base_url if _local_enabled() else "",
            cfg.local_llm.temperature,
            cfg.local_llm.disable_thinking,
            cfg.gemini_model,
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


class _RateLimiter:

    def __init__(self, rpm: int) -> None:
        self._rpm = rpm
        self._calls: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        if self._rpm <= 0:
            return
        async with self._lock:
            while True:
                now = time.monotonic()
                while self._calls and now - self._calls[0] >= 60.0:
                    self._calls.popleft()
                if len(self._calls) < self._rpm:
                    self._calls.append(now)
                    return
                wait = 60.0 - (now - self._calls[0])
                logger.debug("Gemini RPM cap reached — waiting %.1fs", wait)
                await asyncio.sleep(wait)


def _output_budget(max_tokens: int) -> int:
    s = _cfg()
    return max(max_tokens + s.gemini_thinking_headroom, s.gemini_min_output_tokens)


def get_fallback_chain() -> list[str]:
    s = _cfg()
    chain: list[str] = []
    if _local_enabled() and s.local_llm.prefer_local:
        chain.append("local_gguf")
        if _api_key():
            chain.append("gemini")
    else:
        if _api_key():
            chain.append("gemini")
        if _local_enabled():
            chain.append("local_gguf")
    chain.append("deterministic_rules")
    return chain


def get_model() -> str:
    _init_providers()
    s = _cfg()
    if _active_provider == "local_gguf":
        return s.local_llm.model
    if _active_provider == "gemini":
        return s.gemini_model
    return "deterministic_fallback"


def get_provider() -> str:
    _init_providers()
    return _active_provider


def _get_local_client() -> httpx.AsyncClient:
    global _local_client, _local_client_key
    cfg = _cfg().local_llm
    loop_id = id(asyncio.get_running_loop())
    base_url = cfg.base_url.rstrip("/")
    api_key = _local_api_key()
    timeout_s = float(cfg.timeout_seconds)
    desired_key = (loop_id, base_url, api_key, timeout_s)
    if _local_client is None or _local_client.is_closed or _local_client_key != desired_key:
        old = _local_client
        if old is not None and not old.is_closed:
            try:
                asyncio.get_running_loop().create_task(old.aclose())
            except RuntimeError:
                pass
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        _local_client = httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=timeout_s,
        )
        _local_client_key = desired_key
    return _local_client


def _resolve_active_provider() -> str:
    s = _cfg()
    local_on = _local_enabled()
    gem_on = bool(_gemini_ok and _gemini_client is not None)
    if local_on and s.local_llm.prefer_local:
        return "local_gguf"
    if gem_on:
        return "gemini"
    if local_on:
        return "local_gguf"
    return "none"


def _init_providers() -> None:
    global _gemini_client, _gemini_ok, _active_provider, _limiter

    if _gemini_ok is not None:
        _active_provider = _resolve_active_provider()
        return

    s = _cfg()
    key = _api_key()
    if not key:
        _gemini_ok = False
        _active_provider = _resolve_active_provider()
        if _active_provider == "local_gguf":
            logger.info(
                "Local GGUF provider enabled (model=%s, url=%s); no GEMINI_API_KEY",
                s.local_llm.model,
                s.local_llm.base_url,
            )
        else:
            logger.info("No LLM provider configured — agents use deterministic fallback")
        return

    try:
        from google import genai
        from google.genai import types

        _gemini_client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=_llm_timeout_ms()),
        )
        _limiter = _RateLimiter(s.gemini_rpm)
        _gemini_ok = True
        _active_provider = _resolve_active_provider()
        logger.info(
            "LLM providers ready (primary=%s, gemini_model=%s, local_model=%s)",
            _active_provider,
            s.gemini_model,
            s.local_llm.model if _local_enabled() else "disabled",
        )
    except Exception as e:
        logger.warning("Gemini init failed: %s", e)
        _gemini_ok = False
        _active_provider = _resolve_active_provider()


def reset_providers() -> None:
    """Drop cached clients, semaphores, breakers, and response cache."""
    global _gemini_client, _gemini_ok, _local_client, _local_client_key
    global _active_provider, _limiter, _cache_hits, _cache_misses
    client = _local_client
    if client is not None and not client.is_closed:
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(client.aclose())
        except RuntimeError:
            pass
    _gemini_client = None
    _gemini_ok = None
    _local_client = None
    _local_client_key = None
    _local_semaphores.clear()
    _active_provider = "none"
    _limiter = None
    _response_cache.clear()
    _cache_hits = 0
    _cache_misses = 0
    for name in ("local_gguf", "gemini"):
        cb = get_circuit_breaker_registry().get(f"llm_{name}")
        if cb is not None:
            cb.reset()


def is_available() -> bool:
    _init_providers()
    return _active_provider != "none"


def _health_url(openai_url: str) -> str:
    base = openai_url.rstrip("/")
    return f"{base[:-3]}/health" if base.endswith("/v1") else f"{base}/health"


async def check_local_llm_health(timeout_s: float = 2.0) -> dict[str, Any]:
    cfg = _cfg().local_llm
    if not _local_enabled():
        return {"enabled": False, "reachable": False, "model": cfg.model}
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.get(_health_url(cfg.base_url))
            return {
                "enabled": True,
                "reachable": resp.status_code == 200,
                "status_code": resp.status_code,
                "model": cfg.model,
                "base_url": cfg.base_url,
            }
    except Exception as exc:
        return {
            "enabled": True,
            "reachable": False,
            "model": cfg.model,
            "base_url": cfg.base_url,
            "error": type(exc).__name__,
        }


async def check_embedding_health(timeout_s: float = 2.0) -> dict[str, Any]:
    cfg = _cfg().local_llm
    if not (cfg.enabled and cfg.embedding_url.strip()):
        return {"enabled": False, "reachable": False, "model": cfg.embedding_model}
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.get(_health_url(cfg.embedding_url))
            return {
                "enabled": True,
                "reachable": resp.status_code == 200,
                "status_code": resp.status_code,
                "model": cfg.embedding_model,
                "base_url": cfg.embedding_url,
            }
    except Exception as exc:
        return {
            "enabled": True,
            "reachable": False,
            "model": cfg.embedding_model,
            "base_url": cfg.embedding_url,
            "error": type(exc).__name__,
        }


def get_runtime_status() -> dict[str, Any]:
    with _state_lock:
        _init_providers()
        registry = get_circuit_breaker_registry()
        breakers = {}
        for name in ("local_gguf", "gemini"):
            cb = registry.get(f"llm_{name}")
            breakers[name] = (
                cb.get_status() if cb is not None else {"name": f"llm_{name}", "state": "closed"}
            )
        return {
            "active_provider": _active_provider,
            "active_model": (
                _cfg().local_llm.model
                if _active_provider == "local_gguf"
                else (
                    _cfg().gemini_model
                    if _active_provider == "gemini"
                    else "deterministic_fallback"
                )
            ),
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
    """Invoke the configured LLM chain with circuit breakers, semaphore, TTL cache, and fallback."""
    _init_providers()
    s = _cfg()

    order = (
        ("local_gguf", "gemini")
        if (_local_enabled() and s.local_llm.prefer_local)
        else ("gemini", "local_gguf")
    )

    cache_key: str | None = None
    if not tools:
        cache_key = _cache_key(list(order), system, prompt, max_tokens)
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

    for provider in order:
        if provider == "local_gguf" and not _local_enabled():
            continue
        if provider == "gemini" and not (_gemini_ok and _gemini_client is not None):
            continue

        breaker = _get_breaker(provider)
        if breaker.state == CircuitState.OPEN:
            logger.warning("Circuit breaker OPEN for %s — skipping to next provider", provider)
            continue

        async def _run_provider(prov: str = provider) -> dict[str, Any]:
            if prov == "local_gguf":
                res = await _invoke_local_gguf(prompt, system, max_tokens, tools)
            else:
                res = await _invoke_gemini(prompt, system, max_tokens, tools)
            if res["fallback"]:
                raise RuntimeError(res.get("error") or f"{prov}_fallback")
            return res

        try:
            result = await breaker.call(_run_provider)
            if cache_key is not None and not result["fallback"]:
                _cache_put(cache_key, result)
            return result
        except Exception as exc:
            logger.info("%s call failed (%s), continuing fallback chain", provider, exc)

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


def _to_gemini_tools(tools: list[dict]) -> list:
    from google.genai import types

    declarations = []
    for tool in tools:
        schema = tool.get("parameters") or tool.get("input_schema") or {}
        declarations.append(
            types.FunctionDeclaration(
                name=tool["name"],
                description=tool.get("description", ""),
                parameters=schema,
            )
        )
    return [types.Tool(function_declarations=declarations)]


async def _invoke_gemini(
    prompt: str, system: str, max_tokens: int, tools: list[dict] | None
) -> dict[str, Any]:
    from google.genai import types

    s = _cfg()
    model = s.gemini_model
    t0 = time.perf_counter()
    try:
        config: dict[str, Any] = {
            "system_instruction": system,
            "max_output_tokens": _output_budget(max_tokens),
            "temperature": s.gemini_temperature,
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        if tools:
            config["tools"] = _to_gemini_tools(tools)

        if _limiter is not None:
            await _limiter.acquire()

        response = await _gemini_client.aio.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(**config),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000

        text = (response.text or "").strip()
        tool_calls = [
            {"id": fc.id or fc.name, "name": fc.name, "input": dict(fc.args or {})}
            for fc in (response.function_calls or [])
        ]

        candidates = response.candidates or []
        finish = getattr(candidates[0], "finish_reason", None) if candidates else None
        if finish is not None and str(finish).endswith("MAX_TOKENS") and not tool_calls:
            logger.warning(
                "Gemini response truncated (finish_reason=MAX_TOKENS, %d chars) — "
                "raise gemini_thinking_headroom; discarding partial output",
                len(text),
            )
            _record_llm("gemini", elapsed_ms, False)
            return {
                "text": "",
                "tool_calls": [],
                "model": model,
                "provider": "gemini",
                "fallback": True,
                "error": "max_tokens_truncation",
            }

        usage = {}
        if response.usage_metadata:
            um = response.usage_metadata
            usage = {
                "input_tokens": um.prompt_token_count,
                "output_tokens": um.candidates_token_count,
                "thinking_tokens": getattr(um, "thoughts_token_count", None),
            }

        _record_llm("gemini", elapsed_ms, True)
        return {
            "text": text,
            "tool_calls": tool_calls,
            "model": response.model_version or model,
            "provider": "gemini",
            "fallback": False,
            "usage": usage,
            "latency_ms": round(elapsed_ms, 2),
        }
    except Exception as e:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        _record_llm("gemini", elapsed_ms, False)
        logger.warning("Gemini API error: %s: %s", type(e).__name__, e)
        return {
            "text": "",
            "tool_calls": [],
            "model": "",
            "provider": "gemini",
            "fallback": True,
            "error": str(e),
        }
