"""Provider registry and HTTP client for Groq and OpenRouter (Phase 7)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

import httpx

GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"


class ProviderCallError(RuntimeError):
    """Raised when a live provider API call fails or is unconfigured."""


@dataclass(frozen=True)
class ProviderTarget:
    provider: str  # "groq" | "openrouter"
    model_slug: str


@dataclass(frozen=True)
class ProviderResult:
    provider: str
    model_slug: str
    content: str
    client_latency_ms: float
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]


# Direct catalog Model -> Groq model slug (verified against active Groq /v1/models)
GROQ_MODEL_MAP: dict[str, str] = {
    "GPT-4.1 mini": "openai/gpt-oss-20b",
    "GPT-4.1 nano": "openai/gpt-oss-20b",
    "GPT-4o mini": "openai/gpt-oss-20b",
    "o3-mini": "openai/gpt-oss-120b",
    "o3-mini (high)": "openai/gpt-oss-120b",
    "o4-mini (high)": "openai/gpt-oss-120b",
}

# Explicit catalog API ID / Model -> OpenRouter slug overrides
OPENROUTER_MODEL_OVERRIDES: dict[str, str] = {
    "grok-3-mini-beta": "x-ai/grok-4.3",
    "grok-3-mini-fast-beta": "x-ai/grok-4.3",
    "grok-3-beta": "x-ai/grok-4.3",
    "grok-4-0709": "x-ai/grok-4.5",
    "gpt-5-2025-08-07": "openai/gpt-5",
    "gpt-5-mini-2025-08-07": "openai/gpt-5-mini",
    "gpt-5-nano-2025-08-07": "openai/gpt-5-nano",
    "o3-2025-04-16": "openai/o3",
    "o3-mini-2025-01-31": "openai/o3",
    "o4-mini-2025-04-16": "openai/o3",
    "gpt-4o": "openai/gpt-4o",
    "gpt-4o-mini": "openai/gpt-4o-mini",
    "gpt-4.1": "openai/gpt-4.1",
    "gpt-4.1-mini": "openai/gpt-4.1-mini",
    "gpt-4.1-nano": "openai/gpt-4.1-nano",
    "gemini-2.5-pro": "google/gemini-2.5-pro",
    "gemini-2.5-flash": "google/gemini-2.5-flash",
    "deepseek-chat": "deepseek/deepseek-chat",
    "deepseek-reasoner": "deepseek/deepseek-r1",
    "claude-3-5-sonnet-20241022": "anthropic/claude-3.5-sonnet",
    "claude-3-7-sonnet-20250219": "anthropic/claude-3.7-sonnet",
    "claude-sonnet-4-20250514": "anthropic/claude-sonnet-4",
    "claude-sonnet-4-5-20250929": "anthropic/claude-sonnet-4.5",
    "claude-haiku-4-5-20251001": "anthropic/claude-haiku-4.5",
    "claude-3-haiku-20240307": "anthropic/claude-3-haiku",
    "claude-opus-4-1-20250805": "anthropic/claude-opus-4.1",
    "mistral-large-2411": "mistralai/mistral-large-2411",
    "mistral-medium-2505": "mistralai/mistral-medium-3",
    "open-mistral-nemo": "mistralai/mistral-nemo",
    "us.meta.llama4-maverick-17b-instruct-v1:0": "meta-llama/llama-4-maverick",
    "us.meta.llama4-scout-17b-instruct-v1:0": "meta-llama/llama-4-scout",
    "us.meta.llama3-3-70b-instruct-v1:0": "meta-llama/llama-3.3-70b-instruct",
    "meta.llama3-1-8b-instruct-v1:0": "meta-llama/llama-3.1-8b-instruct",
    "meta.llama3-1-70b-instruct-v1:0": "meta-llama/llama-3.1-70b-instruct",
}

COMPANY_TO_OPENROUTER_PREFIX: dict[str, str] = {
    "OpenAI": "openai",
    "Anthropic": "anthropic",
    "Google": "google",
    "xAI": "x-ai",
    "DeepSeek": "deepseek",
    "Mistral AI": "mistralai",
    "Meta": "meta-llama",
    "Moonshot": "moonshotai",
}


def configured_providers() -> list[str]:
    """Return provider names whose API keys are currently set in environment."""
    providers: list[str] = []
    if os.getenv("GROQ_API_KEY", "").strip():
        providers.append("groq")
    if os.getenv("OPENROUTER_API_KEY", "").strip():
        providers.append("openrouter")
    return providers


def resolve_provider_targets(
    model_name: str,
    api_id: str,
    company: str,
) -> list[ProviderTarget]:
    """Resolve ordered live provider targets (Groq / OpenRouter) for a catalog model."""
    targets: list[ProviderTarget] = []
    has_groq = bool(os.getenv("GROQ_API_KEY", "").strip())
    has_openrouter = bool(os.getenv("OPENROUTER_API_KEY", "").strip())

    if has_groq and model_name in GROQ_MODEL_MAP:
        targets.append(ProviderTarget(provider="groq", model_slug=GROQ_MODEL_MAP[model_name]))

    if has_openrouter:
        if api_id in OPENROUTER_MODEL_OVERRIDES:
            slug = OPENROUTER_MODEL_OVERRIDES[api_id]
        elif "/" in api_id:
            slug = api_id
        else:
            prefix = COMPANY_TO_OPENROUTER_PREFIX.get(company, company.lower().replace(" ", ""))
            slug = f"{prefix}/{api_id}"
        targets.append(ProviderTarget(provider="openrouter", model_slug=slug))

    return targets


def call_provider_chat(
    target: ProviderTarget,
    prompt: str,
    reasoning_level: str = "any",
    max_tokens: int = 512,
    timeout_s: float = 20.0,
) -> ProviderResult:
    """Execute a live chat completion call via Groq or OpenRouter."""
    if target.provider == "groq":
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        endpoint = GROQ_ENDPOINT
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
    elif target.provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        endpoint = OPENROUTER_ENDPOINT
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/firas397/VERDE",
            "X-Title": "VERDE Sustainable AI Router",
        }
    else:
        raise ProviderCallError(f"Unsupported provider: {target.provider!r}")

    if not api_key:
        raise ProviderCallError(f"Missing API key for provider '{target.provider}'.")

    slug_lower = target.model_slug.lower()
    is_reasoning_slug = any(
        tok in slug_lower for tok in ("gpt-5", "gpt-oss", "/o3", "r1", "grok-4", "thinking")
    )
    effective_max_tokens = (
        max(max_tokens, 1024)
        if (is_reasoning_slug or reasoning_level in ("medium", "high"))
        else max_tokens
    )

    body: dict[str, object] = {
        "model": target.model_slug,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": effective_max_tokens,
    }
    if target.provider == "openrouter" and reasoning_level in ("low", "medium", "high"):
        body["reasoning"] = {"effort": reasoning_level}

    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(endpoint, headers=headers, json=body)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except httpx.HTTPError as exc:
        raise ProviderCallError(f"{target.provider} network error: {exc}") from exc

    if resp.status_code >= 400:
        detail = resp.text[:300]
        raise ProviderCallError(f"{target.provider} HTTP {resp.status_code}: {detail}")

    data = resp.json()
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise ProviderCallError(f"{target.provider} returned unexpected payload: {str(data)[:200]}")

    message = choices[0].get("message") or {}
    content = str(message.get("content") or "").strip()
    if not content:
        raise ProviderCallError(f"{target.provider} returned empty content.")

    usage = data.get("usage") or {}
    prompt_tokens = int(usage["prompt_tokens"]) if "prompt_tokens" in usage else None
    completion_tokens = int(usage["completion_tokens"]) if "completion_tokens" in usage else None

    return ProviderResult(
        provider=target.provider,
        model_slug=target.model_slug,
        content=content,
        client_latency_ms=elapsed_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
