"""AI provider adapters for HomeAI."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import aiohttp
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .const import (
    AI_PROVIDER_DISABLED,
    AI_PROVIDER_GEMINI,
    AI_PROVIDER_OPENAI_COMPATIBLE,
    CONF_AI_API_KEY,
    CONF_AI_BASE_URL,
    CONF_AI_MODEL,
    CONF_AI_PROVIDER,
    CONF_AI_TIMEOUT_SEC,
)


@dataclass(slots=True)
class AIProviderResult:
    """Result returned by an AI provider call."""

    ok: bool
    content: dict[str, Any] | None = None
    provider: str = AI_PROVIDER_DISABLED
    model: str = ""
    elapsed_ms: int = 0
    error: str = ""


async def async_chat_json(
    hass: HomeAssistant,
    config: dict[str, Any],
    *,
    system_prompt: str,
    user_payload: dict[str, Any],
) -> AIProviderResult:
    """Send one structured request to the configured AI provider."""
    provider = str(config.get(CONF_AI_PROVIDER, AI_PROVIDER_DISABLED)).strip()
    model = str(config.get(CONF_AI_MODEL, "")).strip()
    timeout_sec = max(int(config.get(CONF_AI_TIMEOUT_SEC, 20)), 1)

    if provider == AI_PROVIDER_DISABLED:
        return AIProviderResult(
            ok=False,
            provider=provider,
            model=model,
            error="ai_provider_disabled",
        )

    started = time.monotonic()
    session = async_get_clientsession(hass)
    try:
        if provider == AI_PROVIDER_OPENAI_COMPATIBLE:
            content = await _call_openai_compatible(
                session,
                config,
                system_prompt=system_prompt,
                user_payload=user_payload,
                timeout_sec=timeout_sec,
            )
        elif provider == AI_PROVIDER_GEMINI:
            content = await _call_gemini(
                session,
                config,
                system_prompt=system_prompt,
                user_payload=user_payload,
                timeout_sec=timeout_sec,
            )
        else:
            return AIProviderResult(
                ok=False,
                provider=provider,
                model=model,
                error=f"unsupported_provider:{provider}",
            )
    except Exception as exc:
        return AIProviderResult(
            ok=False,
            provider=provider,
            model=model,
            elapsed_ms=_elapsed_ms(started),
            error=str(exc),
        )

    return AIProviderResult(
        ok=True,
        content=content,
        provider=provider,
        model=model,
        elapsed_ms=_elapsed_ms(started),
    )


async def _call_openai_compatible(
    session: aiohttp.ClientSession,
    config: dict[str, Any],
    *,
    system_prompt: str,
    user_payload: dict[str, Any],
    timeout_sec: int,
) -> dict[str, Any]:
    base_url = str(config.get(CONF_AI_BASE_URL, "")).strip().rstrip("/")
    model = str(config.get(CONF_AI_MODEL, "")).strip()
    if not base_url:
        raise ValueError("ai_base_url is required")
    if not model:
        raise ValueError("ai_model is required")

    headers = {"Content-Type": "application/json"}
    api_key = str(config.get(CONF_AI_API_KEY, "")).strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(user_payload, ensure_ascii=False),
            },
        ],
        "temperature": 0.2,
    }
    async with session.post(
        f"{base_url}/chat/completions",
        headers=headers,
        json=payload,
        timeout=aiohttp.ClientTimeout(total=timeout_sec),
    ) as response:
        body = await response.text()
        if response.status >= 400:
            raise ValueError(f"provider_http_{response.status}: {body[:300]}")
        data = json.loads(body)

    message = data.get("choices", [{}])[0].get("message", {})
    return _parse_json_content(message.get("content"))


async def _call_gemini(
    session: aiohttp.ClientSession,
    config: dict[str, Any],
    *,
    system_prompt: str,
    user_payload: dict[str, Any],
    timeout_sec: int,
) -> dict[str, Any]:
    api_key = str(config.get(CONF_AI_API_KEY, "")).strip()
    model = str(config.get(CONF_AI_MODEL, "")).strip() or "gemini-1.5-flash"
    if not api_key:
        raise ValueError("ai_api_key is required for Gemini")

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": json.dumps(user_payload, ensure_ascii=False)},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    async with session.post(
        url,
        json=payload,
        timeout=aiohttp.ClientTimeout(total=timeout_sec),
    ) as response:
        body = await response.text()
        if response.status >= 400:
            raise ValueError(f"provider_http_{response.status}: {body[:300]}")
        data = json.loads(body)

    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    text = "".join(str(part.get("text", "")) for part in parts)
    return _parse_json_content(text)


def _parse_json_content(content: Any) -> dict[str, Any]:
    """Parse a provider JSON response, including fenced JSON strings."""
    if isinstance(content, dict):
        return content
    text = str(content or "").strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("provider response must be a JSON object")
    return parsed


def _elapsed_ms(started: float) -> int:
    return round((time.monotonic() - started) * 1000)


async def async_chat_json_with_history(
    hass: HomeAssistant,
    config: dict[str, Any],
    *,
    system_prompt: str,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
) -> AIProviderResult:
    """Send a multi-turn request to the AI provider, returning parsed JSON."""
    provider = str(config.get(CONF_AI_PROVIDER, AI_PROVIDER_DISABLED)).strip()
    model = str(config.get(CONF_AI_MODEL, "")).strip()
    timeout_sec = max(int(config.get(CONF_AI_TIMEOUT_SEC, 20)), 1)

    if provider == AI_PROVIDER_DISABLED:
        return AIProviderResult(ok=False, provider=provider, model=model, error="ai_provider_disabled")

    started = time.monotonic()
    session = async_get_clientsession(hass)
    try:
        if provider == AI_PROVIDER_OPENAI_COMPATIBLE:
            content = await _call_openai_messages(
                session, config,
                system_prompt=system_prompt, messages=messages,
                temperature=temperature, timeout_sec=timeout_sec,
            )
        else:
            return AIProviderResult(ok=False, provider=provider, model=model, error=f"unsupported_provider:{provider}")
    except Exception as exc:
        return AIProviderResult(ok=False, provider=provider, model=model, elapsed_ms=_elapsed_ms(started), error=str(exc))

    return AIProviderResult(ok=True, content=content, provider=provider, model=model, elapsed_ms=_elapsed_ms(started))


async def async_chat_text(
    hass: HomeAssistant,
    config: dict[str, Any],
    *,
    system_prompt: str,
    messages: list[dict[str, str]],
    temperature: float = 0.7,
) -> AIProviderResult:
    """Send a multi-turn request and return plain text."""
    provider = str(config.get(CONF_AI_PROVIDER, AI_PROVIDER_DISABLED)).strip()
    model = str(config.get(CONF_AI_MODEL, "")).strip()
    timeout_sec = max(int(config.get(CONF_AI_TIMEOUT_SEC, 20)), 1)

    if provider == AI_PROVIDER_DISABLED:
        return AIProviderResult(ok=False, provider=provider, model=model, error="ai_provider_disabled")

    started = time.monotonic()
    session = async_get_clientsession(hass)
    try:
        if provider == AI_PROVIDER_OPENAI_COMPATIBLE:
            text = await _call_openai_text(
                session, config,
                system_prompt=system_prompt, messages=messages,
                temperature=temperature, timeout_sec=timeout_sec,
            )
        else:
            return AIProviderResult(ok=False, provider=provider, model=model, error=f"unsupported_provider:{provider}")
    except Exception as exc:
        return AIProviderResult(ok=False, provider=provider, model=model, elapsed_ms=_elapsed_ms(started), error=str(exc))

    return AIProviderResult(ok=True, content={"text": text}, provider=provider, model=model, elapsed_ms=_elapsed_ms(started))


async def async_classify_intent(
    hass: HomeAssistant,
    config: dict[str, Any],
    *,
    system_prompt: str,
    user_text: str,
) -> AIProviderResult:
    """Quickly classify user intent for routing."""
    return await async_chat_json_with_history(
        hass, config,
        system_prompt=system_prompt,
        messages=[{"role": "user", "content": f"\u7528\u6237\u8f93\u5165\uff1a{user_text}"}],
        temperature=0.2,
    )


async def _call_openai_messages(
    session: aiohttp.ClientSession,
    config: dict[str, Any],
    *,
    system_prompt: str,
    messages: list[dict[str, str]],
    temperature: float,
    timeout_sec: int,
) -> dict[str, Any]:
    base_url = str(config.get(CONF_AI_BASE_URL, "")).strip().rstrip("/")
    model = str(config.get(CONF_AI_MODEL, "")).strip()
    if not base_url:
        raise ValueError("ai_base_url is required")
    if not model:
        raise ValueError("ai_model is required")

    headers = {"Content-Type": "application/json"}
    api_key = str(config.get(CONF_AI_API_KEY, "")).strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system_prompt}, *messages],
        "temperature": temperature,
    }
    async with session.post(
        f"{base_url}/chat/completions",
        headers=headers, json=payload,
        timeout=aiohttp.ClientTimeout(total=timeout_sec),
    ) as response:
        body = await response.text()
        if response.status >= 400:
            raise ValueError(f"provider_http_{response.status}: {body[:300]}")
        data = json.loads(body)

    message = data.get("choices", [{}])[0].get("message", {})
    return _parse_json_content(message.get("content"))


async def _call_openai_text(
    session: aiohttp.ClientSession,
    config: dict[str, Any],
    *,
    system_prompt: str,
    messages: list[dict[str, str]],
    temperature: float,
    timeout_sec: int,
) -> str:
    base_url = str(config.get(CONF_AI_BASE_URL, "")).strip().rstrip("/")
    model = str(config.get(CONF_AI_MODEL, "")).strip()
    if not base_url:
        raise ValueError("ai_base_url is required")
    if not model:
        raise ValueError("ai_model is required")

    headers = {"Content-Type": "application/json"}
    api_key = str(config.get(CONF_AI_API_KEY, "")).strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system_prompt}, *messages],
        "temperature": temperature,
    }
    async with session.post(
        f"{base_url}/chat/completions",
        headers=headers, json=payload,
        timeout=aiohttp.ClientTimeout(total=timeout_sec),
    ) as response:
        body = await response.text()
        if response.status >= 400:
            raise ValueError(f"provider_http_{response.status}: {body[:300]}")
        data = json.loads(body)

    message = data.get("choices", [{}])[0].get("message", {})
    return str(message.get("content") or "").strip()
