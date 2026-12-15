"""Async multi-provider LLM client with strict timeouts, concurrency bounds, and safe fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from vera.config import Settings

logger = logging.getLogger(__name__)

_PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-3-5-sonnet-20241022",
    "openai": "gpt-4o-mini",
    "deepseek": "deepseek-chat",
    "groq": "llama-3.3-70b-versatile",
    "openrouter": "anthropic/claude-3.5-haiku",
    "ollama": "llama3.1",
}

_PROVIDER_ENV_KEYS: list[tuple[str, tuple[str, ...]]] = [
    ("gemini", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
    ("anthropic", ("ANTHROPIC_API_KEY",)),
    ("openai", ("OPENAI_API_KEY",)),
    ("deepseek", ("DEEPSEEK_API_KEY",)),
    ("groq", ("GROQ_API_KEY",)),
    ("openrouter", ("OPENROUTER_API_KEY",)),
]

_OPENAI_COMPAT_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "deepseek": "https://api.deepseek.com/v1/chat/completions",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from raw LLM text, tolerating fences and prose."""
    if not raw_text or not isinstance(raw_text, str):
        return None

    text = raw_text.strip()
    if not text:
        return None

    # 1. Direct parse
    parsed = _try_parse_dict(text)
    if parsed is not None:
        return parsed

    # 2. Markdown code fences (prefer blocks starting with '{')
    for match in _FENCE_RE.finditer(text):
        candidate = match.group(1).strip()
        parsed = _try_parse_dict(candidate)
        if parsed is not None:
            return parsed

    # 3. Balanced brace scan respecting JSON string quoting & escapes
    for candidate in _iter_balanced_objects(text):
        parsed = _try_parse_dict(candidate)
        if parsed is not None:
            return parsed

    return None


def _try_parse_dict(candidate: str) -> dict[str, Any] | None:
    if not candidate:
        return None
    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Fallback: strip trailing commas before closing brackets/braces
    cleaned = _TRAILING_COMMA_RE.sub(r"\1", candidate)
    if cleaned != candidate:
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def _iter_balanced_objects(text: str) -> list[str]:
    results: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth = 0
        in_str = False
        escaped = False
        j = i
        while j < n:
            ch = text[j]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        results.append(text[i : j + 1])
                        break
            j += 1
        i = (j + 1) if depth == 0 else (i + 1)
    return results


class LLMClient:
    """Async multi-provider LLM JSON adapter with bounded concurrency and zero-crash fallback."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._default_timeout_s = float(getattr(settings, "llm_call_timeout_seconds", 7.5) or 7.5)
        self._max_concurrency = max(1, int(getattr(settings, "llm_max_concurrency", 6) or 6))

        self._provider, self._api_key, self._model, self._ollama_url = self._resolve_provider(settings)
        self._configured = bool(
            (self._provider == "ollama" and self._ollama_url)
            or (self._provider in _PROVIDER_DEFAULT_MODELS and self._provider != "ollama" and self._api_key)
        )

        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._semaphore: asyncio.Semaphore | None = None
        self._sem_loop: asyncio.AbstractEventLoop | None = None

    @staticmethod
    def _resolve_provider(settings: Settings) -> tuple[str, str, str, str]:
        raw_provider = (getattr(settings, "llm_provider", "") or "").strip().lower()
        api_key = (getattr(settings, "llm_api_key", "") or "").strip()
        model = (getattr(settings, "llm_model", "") or "").strip()
        ollama_url = (getattr(settings, "ollama_url", "") or "").strip()

        env_provider = os.getenv("VERA_LLM_PROVIDER", "").strip().lower()
        if raw_provider in {"none", "off", "offline", "disabled", "deterministic"} or (
            not raw_provider and not api_key and env_provider in {"none", "off", "offline", "disabled", "deterministic"}
        ):
            return ("deterministic", "", model or "hybrid-deterministic-v1", "")

        if not ollama_url:
            ollama_url = os.getenv("OLLAMA_URL", "").strip()

        if raw_provider in {"google", "google_gemini"}:
            raw_provider = "gemini"

        if raw_provider and raw_provider != "auto":
            if raw_provider == "ollama":
                resolved_url = ollama_url or "http://localhost:11434"
                resolved_model = model or _PROVIDER_DEFAULT_MODELS["ollama"]
                return ("ollama", "", resolved_model, resolved_url)

            if raw_provider in _PROVIDER_DEFAULT_MODELS:
                if not api_key:
                    for prov, env_names in _PROVIDER_ENV_KEYS:
                        if prov == raw_provider:
                            for env_name in env_names:
                                candidate = os.getenv(env_name, "").strip()
                                if candidate:
                                    api_key = candidate
                                    break
                resolved_model = model or _PROVIDER_DEFAULT_MODELS[raw_provider]
                if api_key:
                    return (raw_provider, api_key, resolved_model, ollama_url)
                return ("deterministic", "", model or "hybrid-deterministic-v1", "")

        # Auto-detect from environment variables (or explicit key if set without provider)
        for prov, env_names in _PROVIDER_ENV_KEYS:
            for env_name in env_names:
                env_val = os.getenv(env_name, "").strip()
                if env_val:
                    return (prov, env_val, model or _PROVIDER_DEFAULT_MODELS[prov], ollama_url)

        if ollama_url:
            return ("ollama", "", model or _PROVIDER_DEFAULT_MODELS["ollama"], ollama_url)

        if api_key:
            # Heuristic fallback if only VERA_LLM_API_KEY was provided
            inferred = "openai"
            if api_key.startswith("sk-ant-"):
                inferred = "anthropic"
            elif api_key.startswith("AIza"):
                inferred = "gemini"
            elif api_key.startswith("gsk_"):
                inferred = "groq"
            elif api_key.startswith("sk-or-"):
                inferred = "openrouter"
            return (inferred, api_key, model or _PROVIDER_DEFAULT_MODELS[inferred], ollama_url)

        return ("deterministic", "", model or "hybrid-deterministic-v1", "")

    @property
    def is_configured(self) -> bool:
        return self._configured

    @property
    def provider_name(self) -> str:
        return self._provider if self._configured else "deterministic"

    @property
    def model_name(self) -> str:
        return self._model

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._sem_loop is not loop:
            self._semaphore = asyncio.Semaphore(self._max_concurrency)
            self._sem_loop = loop
        return self._semaphore

    def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._client_loop is not loop:
            limits = httpx.Limits(
                max_connections=max(16, self._max_concurrency * 3),
                max_keepalive_connections=max(8, self._max_concurrency * 2),
            )
            self._client = httpx.AsyncClient(
                limits=limits,
                follow_redirects=True,
                timeout=httpx.Timeout(self._default_timeout_s, connect=min(3.0, self._default_timeout_s)),
            )
            self._client_loop = loop
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            try:
                await self._client.aclose()
            except Exception:
                logger.debug("Ignoring error closing httpx.AsyncClient", exc_info=True)
        self._client = None
        self._client_loop = None

    async def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout_s: float | None = None,
        max_tokens: int = 700,
    ) -> dict[str, Any] | None:
        """Call the configured LLM provider with temperature=0 and return a parsed JSON dict or None."""
        if not self._configured:
            return None

        effective_timeout = self._default_timeout_s if timeout_s is None else float(timeout_s)
        if effective_timeout <= 0.25:
            return None

        sem = self._get_semaphore()

        async def _run() -> dict[str, Any] | None:
            async with sem:
                raw_text = await self._dispatch_request(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    timeout_s=effective_timeout,
                    max_tokens=max_tokens,
                )
                if not raw_text:
                    return None
                return extract_json_object(raw_text)

        try:
            return await asyncio.wait_for(_run(), timeout=effective_timeout)
        except asyncio.TimeoutError:
            logger.warning(
                "LLM generate_json timed out after %.2fs (provider=%s model=%s)",
                effective_timeout,
                self._provider,
                self._model,
            )
            return None
        except Exception as exc:
            logger.warning(
                "LLM generate_json failed (provider=%s model=%s): %s",
                self._provider,
                self._model,
                exc,
            )
            return None

    async def _dispatch_request(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout_s: float,
        max_tokens: int,
    ) -> str | None:
        client = self._get_client()
        req_timeout = httpx.Timeout(timeout_s, connect=min(3.0, timeout_s))

        if self._provider == "gemini":
            return await self._call_gemini(client, system_prompt, user_prompt, req_timeout, max_tokens)
        if self._provider == "anthropic":
            return await self._call_anthropic(client, system_prompt, user_prompt, req_timeout, max_tokens)
        if self._provider == "ollama":
            return await self._call_ollama(client, system_prompt, user_prompt, req_timeout, max_tokens)
        if self._provider in _OPENAI_COMPAT_URLS:
            return await self._call_openai_compat(client, system_prompt, user_prompt, req_timeout, max_tokens)
        return None

    async def _call_gemini(
        self,
        client: httpx.AsyncClient,
        system_prompt: str,
        user_prompt: str,
        timeout: httpx.Timeout,
        max_tokens: int,
    ) -> str | None:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self._model}:generateContent"
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
            },
        }
        resp = await client.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code >= 400:
            logger.warning("Gemini API HTTP %s: %s", resp.status_code, resp.text[:240])
            return None
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return None
        parts = (candidates[0].get("content") or {}).get("parts") or []
        texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text") and not p.get("thought")]
        if not texts:
            texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")]
        return "\n".join(texts).strip() or None

    async def _call_anthropic(
        self,
        client: httpx.AsyncClient,
        system_prompt: str,
        user_prompt: str,
        timeout: httpx.Timeout,
        max_tokens: int,
    ) -> str | None:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        resp = await client.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code >= 400:
            logger.warning("Anthropic API HTTP %s: %s", resp.status_code, resp.text[:240])
            return None
        data = resp.json()
        content = data.get("content") or []
        texts = [str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(texts).strip() or None

    async def _call_openai_compat(
        self,
        client: httpx.AsyncClient,
        system_prompt: str,
        user_prompt: str,
        timeout: httpx.Timeout,
        max_tokens: int,
    ) -> str | None:
        url = _OPENAI_COMPAT_URLS[self._provider]
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._provider == "openrouter":
            headers["X-Title"] = "vera-ai-engine"

        payload: dict[str, Any] = {
            "model": self._model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self._provider in {"openai", "deepseek", "groq"}:
            payload["response_format"] = {"type": "json_object"}
        if self._provider == "openai":
            payload["seed"] = 42

        resp = await client.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 400 and "response_format" in payload:
            # Retry once without response_format if the chosen model rejects json_object
            payload.pop("response_format", None)
            resp = await client.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code >= 400:
            logger.warning("%s API HTTP %s: %s", self._provider, resp.status_code, resp.text[:240])
            return None
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return None
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if isinstance(content, str):
            return content.strip() or None
        if isinstance(content, list):
            parts = [str(item.get("text", "")) for item in content if isinstance(item, dict) and item.get("text")]
            return "\n".join(parts).strip() or None
        return None

    async def _call_ollama(
        self,
        client: httpx.AsyncClient,
        system_prompt: str,
        user_prompt: str,
        timeout: httpx.Timeout,
        max_tokens: int,
    ) -> str | None:
        url = f"{self._ollama_url.rstrip('/')}/api/chat"
        payload: dict[str, Any] = {
            "model": self._model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0, "num_predict": max_tokens, "seed": 42},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = await client.post(url, json=payload, timeout=timeout)
        if resp.status_code >= 400:
            logger.warning("Ollama API HTTP %s: %s", resp.status_code, resp.text[:240])
            return None
        data = resp.json()
        msg = data.get("message") or {}
        content = msg.get("content")
        return str(content).strip() if content else None
