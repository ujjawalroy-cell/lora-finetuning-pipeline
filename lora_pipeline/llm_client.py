"""A tiny async client for OpenAI-compatible chat completion servers.

Ollama, vLLM, llama.cpp's server and OpenAI itself all speak the same
`POST {base_url}/chat/completions` protocol. Writing against that protocol (instead
of one vendor's SDK) is what lets the evaluation harness, the judge, the A/B server
and the load test switch between Ollama and vLLM by changing one URL.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass
class ChatResult:
    text: str
    latency_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


async def chat(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    messages: Sequence[dict[str, str]],
    *,
    api_key: str = "none",
    max_tokens: int = 64,
    temperature: float = 0.0,
    json_mode: bool = False,
    seed: int | None = 0,
    retries: int = 2,
    reasoning_effort: str | None = None,
) -> ChatResult:
    payload: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if seed is not None:
        payload["seed"] = seed
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if reasoning_effort is not None:
        # "Thinking" models (Gemma 4, Qwen 3.x) reason before answering by default.
        # Ollama and OpenAI accept this field; "none" turns thinking off.
        payload["reasoning_effort"] = reasoning_effort
    headers = {"Authorization": f"Bearer {api_key}"}

    last_error = "unknown error"
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        try:
            resp = await client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload, headers=headers)
            latency = time.perf_counter() - t0
            resp.raise_for_status()
            body = resp.json()
            msg = body["choices"][0]["message"]
            text = _THINK_RE.sub("", msg.get("content") or "").strip()
            usage = body.get("usage") or {}
            return ChatResult(
                text=text,
                latency_s=latency,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
            )
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                await asyncio.sleep(1.5 * (attempt + 1))
    return ChatResult(text="", latency_s=time.perf_counter() - t0, error=last_error)


async def chat_many(
    base_url: str,
    model: str,
    conversations: Sequence[Sequence[dict[str, str]]],
    *,
    concurrency: int = 4,
    timeout_s: float = 120.0,
    **kwargs: Any,
) -> list[ChatResult]:
    """Run many chat requests with bounded concurrency, preserving input order."""
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=timeout_s) as client:

        async def one(msgs: Sequence[dict[str, str]]) -> ChatResult:
            async with sem:
                return await chat(client, base_url, model, msgs, **kwargs)

        return await asyncio.gather(*(one(c) for c in conversations))
